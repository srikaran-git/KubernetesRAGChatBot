"""Hybrid Qdrant retrieval: dense + sparse, client-side weighted RRF, rerank, neighbor expansion.

Keep your existing file name/location. NOTE: adjust the reranker import path below
to wherever you saved reranker.py.

Typical use:
    top = retrieve("my question")                       # production
    top = retrieve("my question", strict=True)          # eval runs (no silent fallbacks)
    cands = search_candidates("my question", pool=30,   # grid-search fusion weights
                              w_dense=0.3, w_sparse=0.7, rrf_k=10, strict=True)
"""
import time
import uuid
from typing import Sequence

import logfire
from qdrant_client import QdrantClient, models

from app.config import settings
from app.services.retrieval.embeddings import embed_query
from app.services.retrieval.sparse_embeddings import embed_sparse_query
from app.services.retrieval.ranking_service import rerank_documents   # <- adjust path if needed


client = QdrantClient(
    url=settings.QDRANT_URL,
    api_key=settings.QDRANT_API_KEY,
    timeout=settings.QDRANT_TIMEOUT_SECONDS,
    # Avoid a network request merely from importing the retrieval module.
    # The actual search/index operation still reports server compatibility.
    check_compatibility=False,
)
HYBRID_COLLECTION = getattr(
    settings, "QDRANT_HYBRID_COLLECTION", "enterprise_rag_hybrid"
)

# Defaults can be overridden in settings or per call (useful for grid search in evals).
W_DENSE = float(getattr(settings, "HYBRID_W_DENSE", 0.4))
W_SPARSE = float(getattr(settings, "HYBRID_W_SPARSE", 0.6))
RRF_K = int(getattr(settings, "HYBRID_RRF_K", 60))
CANDIDATE_POOL = int(getattr(settings, "RETRIEVAL_POOL", 30))
MIN_STAGE_LIMIT = 30   # how many hits each stage (dense / sparse) contributes to fusion


# ── Collection setup and indexing ────────────────────────────────────────────
#
# Retrieval and ingestion share this module. Keep these functions here so the
# existing ingestion CLI can continue importing its indexing API while the
# newer retrieval helpers below use the same Qdrant collection configuration.

MAX_UPSERT_ATTEMPTS = 4
INITIAL_UPSERT_RETRY_DELAY_SECONDS = 2


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Load dense embedding support only when an ingestion batch starts."""
    from app.services.retrieval.embeddings import embed_texts as embed

    return embed(texts)


def embed_sparse_documents(texts: list[str]) -> list[dict[str, list]]:
    """Load FastEmbed only when an ingestion batch starts."""
    from app.services.retrieval.sparse_embeddings import embed_sparse_documents as embed

    return embed(texts)


def ensure_hybrid_collection(
    client: QdrantClient,
    collection_name: str,
    dense_dim: int,
) -> None:
    """Create or validate the named dense/sparse vector collection."""
    if dense_dim <= 0:
        raise ValueError("dense_dim must be positive")

    if client.collection_exists(collection_name):
        collection = client.get_collection(collection_name)
        vectors = collection.config.params.vectors
        try:
            existing_dim = vectors["dense"].size
        except (KeyError, TypeError, AttributeError) as error:
            raise RuntimeError(
                f"Collection '{collection_name}' does not have a named dense vector. "
                "Recreate it with --wipe."
            ) from error
        if existing_dim != dense_dim:
            raise RuntimeError(
                f"Collection '{collection_name}' uses {existing_dim}-dimension dense vectors, "
                f"but the configured embedding model produces {dense_dim}. "
                "Recreate it with --wipe before ingesting."
            )
    else:
        client.create_collection(
            collection_name=collection_name,
            vectors_config={
                "dense": models.VectorParams(
                    size=dense_dim,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(
                    index=models.SparseIndexParams(on_disk=False)
                )
            },
        )

    for field_name, field_schema in (
        ("source", models.PayloadSchemaType.KEYWORD),
        ("source_type", models.PayloadSchemaType.KEYWORD),
        ("source_scope", models.PayloadSchemaType.KEYWORD),
        ("chunk_index", models.PayloadSchemaType.INTEGER),
    ):
        client.create_payload_index(
            collection_name=collection_name,
            field_name=field_name,
            field_schema=field_schema,
            wait=True,
        )


def point_id(source: str, chunk_index: int) -> str:
    """Create a stable, idempotent ID for a source chunk."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"hybrid-rag:{source}:{chunk_index}"))


def is_transient_write_error(error: Exception) -> bool:
    message = str(error).lower()
    return any(
        marker in message
        for marker in (
            "timed out", "timeout", "connection was interrupted",
            "connection reset", "server disconnected", "service unavailable",
            "bad gateway", "gateway timeout", " 502", " 503", " 504",
        )
    )


def upsert_with_retry(
    client: QdrantClient,
    collection_name: str,
    points: list[models.PointStruct],
) -> None:
    """Retry only temporary failures; repeated IDs make retries safe."""
    for attempt in range(1, MAX_UPSERT_ATTEMPTS + 1):
        try:
            client.upsert(collection_name=collection_name, points=points, wait=True)
            return
        except Exception as error:
            if not is_transient_write_error(error) or attempt == MAX_UPSERT_ATTEMPTS:
                raise
            delay = INITIAL_UPSERT_RETRY_DELAY_SECONDS * (2 ** (attempt - 1))
            logfire.warning(
                "Qdrant upsert timed out or disconnected; retrying.",
                attempt=attempt,
                max_attempts=MAX_UPSERT_ATTEMPTS,
                delay_seconds=delay,
                error=str(error),
            )
            time.sleep(delay)


def index_chunks(
    client: QdrantClient,
    collection_name: str,
    chunks: Sequence[str],
    source: str,
    source_type: str = "general",
    source_scope: str | None = None,
    batch_size: int = 32,
) -> int:
    """Embed chunks and upsert dense and sparse vectors with source metadata."""
    clean_chunks = [chunk.strip() for chunk in chunks if chunk and chunk.strip()]
    if not clean_chunks:
        return 0
    if not source or not source.strip():
        raise ValueError("source is required")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")

    total = 0
    for start in range(0, len(clean_chunks), batch_size):
        batch = clean_chunks[start : start + batch_size]
        dense_vectors = embed_texts(batch)
        sparse_vectors = embed_sparse_documents(batch)
        if len(dense_vectors) != len(batch) or len(sparse_vectors) != len(batch):
            raise RuntimeError("Embedding count does not match chunk count")

        points = []
        for offset, (text, dense, sparse) in enumerate(zip(batch, dense_vectors, sparse_vectors)):
            chunk_index = start + offset
            points.append(
                models.PointStruct(
                    id=point_id(source, chunk_index),
                    vector={
                        "dense": dense,
                        "sparse": models.SparseVector(
                            indices=sparse["indices"], values=sparse["values"]
                        ),
                    },
                    payload={
                        "text": text,
                        "source": source,
                        "source_type": source_type,
                        "source_scope": source_scope or source_type,
                        "chunk_index": chunk_index,
                        "embedding_version": "gemini-embedding-001-1024d",
                        "embedding_dimension": len(dense),
                        "sparse_model": "Qdrant/bm25",
                    },
                )
            )
        upsert_with_retry(client, collection_name, points)
        total += len(points)

    client.delete(
        collection_name=collection_name,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="source", match=models.MatchValue(value=source)
                    ),
                    models.FieldCondition(
                        key="chunk_index", range=models.Range(gte=len(clean_chunks))
                    ),
                ]
            )
        ),
        wait=True,
    )
    return total


# ── Formatting ─────────────────────────────────────────────────────────────────

def format_point(point, score: float | None = None, dense_rank=None, sparse_rank=None) -> dict:
    payload = point.payload or {}
    if score is None:
        score = float(point.score) if getattr(point, "score", None) is not None else 0.0
    return {
        "point_id": str(point.id),
        "content": payload.get("text", ""),
        "source": payload.get("source", "Unknown"),
        "source_type": payload.get("source_type", "general"),
        "chunk_index": payload.get("chunk_index"),
        "score": float(score),
        "dense_rank": dense_rank,     # rank within the dense list (None = not retrieved by dense)
        "sparse_rank": sparse_rank,   # rank within the sparse list (None = not retrieved by sparse)
    }


def format_points(points) -> list[dict]:
    return [format_point(p) for p in points]


# ── Fusion ─────────────────────────────────────────────────────────────────────

def weighted_rrf(dense_pts, sparse_pts, w_dense=W_DENSE, w_sparse=W_SPARSE, k=RRF_K) -> list[dict]:
    """Weighted Reciprocal Rank Fusion done client-side so weights and k are tunable."""
    fused: dict = {}
    for stage, weight, pts in (
        ("dense_rank", w_dense, dense_pts),
        ("sparse_rank", w_sparse, sparse_pts),
    ):
        for rank, p in enumerate(pts, start=1):
            entry = fused.setdefault(
                p.id, {"point": p, "score": 0.0, "dense_rank": None, "sparse_rank": None}
            )
            entry["score"] += weight / (k + rank)
            entry[stage] = rank

    ranked = sorted(fused.values(), key=lambda e: e["score"], reverse=True)
    return [
        format_point(e["point"], e["score"], e["dense_rank"], e["sparse_rank"])
        for e in ranked
    ]


# ── Retrieval ──────────────────────────────────────────────────────────────────

def search_candidates(
    query: str,
    pool: int = CANDIDATE_POOL,
    *,
    w_dense: float = W_DENSE,
    w_sparse: float = W_SPARSE,
    rrf_k: int = RRF_K,
    strict: bool = False,
    exact: bool = False,
) -> list[dict]:
    """
    Dense + sparse retrieval fused with weighted RRF. Returns up to `pool` candidates
    (feed these to the reranker).

    strict=True : re-raise any failure. Use in evals so a silent dense-only fallback
                  can't contaminate "hybrid" numbers.
    exact=True  : exact (non-HNSW) dense search, a diagnostic for approximation error.
    """
    if not query or not query.strip():
        return []
    if pool < 1:
        raise ValueError("pool must be at least 1")

    # Embed once. Embedding failures are reported separately from search failures.
    try:
        dense_vec = embed_query(query)
    except Exception as e:
        logfire.error(f"Query embedding failed: {e}")
        if strict:
            raise
        return []

    stage_limit = max(pool, MIN_STAGE_LIMIT)
    dense_params = models.SearchParams(exact=True) if exact else None

    try:
        sparse = embed_sparse_query(query)
        dense_res, sparse_res = client.query_batch_points(
            collection_name=HYBRID_COLLECTION,
            requests=[
                models.QueryRequest(
                    query=dense_vec,
                    using="dense",
                    limit=stage_limit,
                    with_payload=True,
                    params=dense_params,
                ),
                models.QueryRequest(
                    query=models.SparseVector(
                        indices=sparse["indices"], values=sparse["values"]
                    ),
                    using="sparse",
                    limit=stage_limit,
                    with_payload=True,
                ),
            ],
        )
        fused = weighted_rrf(
            dense_res.points, sparse_res.points, w_dense, w_sparse, rrf_k
        )
        return fused[:pool]

    except Exception as hybrid_error:
        logfire.error(f"Hybrid Qdrant search failed: {hybrid_error}")
        if strict:
            raise
        # Graceful degradation: dense-only, reusing the vector we already have.
        try:
            response = client.query_points(
                collection_name=HYBRID_COLLECTION,
                query=dense_vec,
                using="dense",
                limit=pool,
                with_payload=True,
            )
            logfire.warning("Returned dense-only fallback results.")
            return format_points(response.points)
        except Exception as dense_error:
            logfire.error(f"Dense fallback search failed: {dense_error}")
            return []


def search_enterprise_knowledge(query: str, limit: int = 8, **kwargs) -> list[dict]:
    """Backward-compatible wrapper: top `limit` fused results (no reranking)."""
    if limit < 1:
        raise ValueError("limit must be at least 1")
    return search_candidates(query, pool=limit, **kwargs)[:limit]


# ── Neighbor expansion (small-to-big) ──────────────────────────────────────────

def ensure_payload_indexes() -> None:
    """Run once. Makes the source/chunk_index filters in expand_neighbors() fast."""
    client.create_payload_index(
        collection_name=HYBRID_COLLECTION,
        field_name="source",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )
    client.create_payload_index(
        collection_name=HYBRID_COLLECTION,
        field_name="chunk_index",
        field_schema=models.PayloadSchemaType.INTEGER,
    )


def expand_neighbors(
    hits: list[dict],
    window: int = 1,
    max_seeds: int = 3,
    reading_order: bool = True,
    strict: bool = False,
) -> list[dict]:
    """
    Add the chunks right before/after the top `max_seeds` hits (same source).
    Neighbors are flagged with is_neighbor=True. Returns a de-duplicated list.

    For retrieval metrics, evaluate the list BEFORE expansion; for generation
    metrics (faithfulness, correctness), evaluate with the expanded context.
    """
    if not hits or window < 1:
        return hits

    merged = {h["point_id"]: h for h in hits}
    try:
        for h in hits[:max_seeds]:
            src, idx = h.get("source"), h.get("chunk_index")
            if src is None or idx is None:
                continue
            points, _ = client.scroll(
                collection_name=HYBRID_COLLECTION,
                scroll_filter=models.Filter(
                    must=[
                        models.FieldCondition(key="source", match=models.MatchValue(value=src)),
                        models.FieldCondition(
                            key="chunk_index",
                            range=models.Range(gte=idx - window, lte=idx + window),
                        ),
                    ]
                ),
                limit=2 * window + 1,
                with_payload=True,
                with_vectors=False,
            )
            for p in points:
                if str(p.id) not in merged:
                    d = format_point(p, 0.0)
                    d["is_neighbor"] = True
                    merged[d["point_id"]] = d
    except Exception as e:
        logfire.error(f"Neighbor expansion failed: {e}")
        if strict:
            raise
        return hits

    out = list(merged.values())
    if reading_order:
        out.sort(
            key=lambda d: (
                str(d["source"]),
                d["chunk_index"] if d["chunk_index"] is not None else -1,
            )
        )
    return out


# ── Full pipeline ──────────────────────────────────────────────────────────────

def retrieve(
    query: str,
    top_n: int = 5,
    pool: int = CANDIDATE_POOL,
    expand_window: int = 0,
    strict: bool = False,
) -> list[dict]:
    """hybrid pool -> cross-encoder rerank -> top_n -> optional neighbor expansion."""
    candidates = search_candidates(query, pool=pool, strict=strict)
    top = rerank_documents(query, candidates, top_n=top_n, strict=strict)
    if expand_window:
        top = expand_neighbors(top, window=expand_window, strict=strict)
    return top
