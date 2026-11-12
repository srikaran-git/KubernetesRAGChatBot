"""
Diagnose (and optionally fix) the dense-vector setup in your Qdrant collection.

    python qdrant_check.py            # report only
    python qdrant_check.py --fix      # also L2-normalise stored dense vectors in place

Run from your project root so `app.*` imports work.
"""
import math
import sys

from qdrant_client import models

from app.services.retrieval import embeddings as emb
from app.services.retrieval.hybrid_index import (
    HYBRID_COLLECTION,
    client,
    search_enterprise_knowledge,
)

DENSE_NAME = "dense"
SPARSE_NAME = "sparse"


def norm(v) -> float:
    return math.sqrt(sum(x * x for x in v))


def as_dense(p):
    v = p.vector
    return v.get(DENSE_NAME) if isinstance(v, dict) else v


def report() -> str:
    info = client.get_collection(HYBRID_COLLECTION)
    print(f"Collection: {HYBRID_COLLECTION} | points: {info.points_count}")

    vectors = info.config.params.vectors
    dense_cfg = vectors[DENSE_NAME] if isinstance(vectors, dict) else vectors
    distance = str(dense_cfg.distance)
    print(f"Dense: size={dense_cfg.size}, distance={distance}")

    sparse_cfgs = info.config.params.sparse_vectors or {}
    sparse_cfg = sparse_cfgs.get(SPARSE_NAME)
    modifier = getattr(sparse_cfg, "modifier", None)
    print(f"Sparse: modifier={modifier}")
    if str(modifier).lower().endswith("idf"):
        print("  OK: IDF modifier is set.")
    else:
        print("  WARNING: no IDF modifier. fastembed BM25 vectors need Modifier.IDF.")

    # Stored vector norms (sample)
    pts, _ = client.scroll(
        HYBRID_COLLECTION, limit=50, with_payload=False, with_vectors=[DENSE_NAME]
    )
    norms = [norm(as_dense(p)) for p in pts if as_dense(p)]
    if norms:
        print(f"Stored dense norms (n={len(norms)}): "
              f"min={min(norms):.4f} mean={sum(norms)/len(norms):.4f} max={max(norms):.4f}")

    # Raw (un-normalised) query norm straight from Gemini vs. our normalised output
    emb.init()
    raw = emb.call_with_failover("embed_query", "test", task_type=emb.QUERY_TASK)
    print(f"Raw Gemini query norm: {norm(raw):.4f} | "
          f"after normalize(): {norm(emb.normalize(raw)):.4f}")

    print()
    if "cosine" in distance.lower():
        print("Verdict: distance is Cosine, so vector length does not affect ranking. "
              "Weak dense recall is NOT a normalisation bug; look at the eval questions "
              "and fusion/reranking instead.")
    else:
        print("Verdict: distance is NOT Cosine. Unnormalised vectors distort ranking. "
              "Run with --fix to normalise stored vectors (queries are already "
              "normalised by embeddings.py).")
    return distance


def fix(batch_size: int = 100) -> None:
    offset, fixed, seen = None, 0, 0
    while True:
        pts, offset = client.scroll(
            HYBRID_COLLECTION,
            limit=batch_size,
            offset=offset,
            with_payload=False,
            with_vectors=[DENSE_NAME],
        )
        updates = []
        for p in pts:
            v = as_dense(p)
            seen += 1
            if v and abs(norm(v) - 1.0) > 1e-3:
                updates.append(
                    models.PointVectors(id=p.id, vector={DENSE_NAME: emb.normalize(v)})
                )
        if updates:
            client.update_vectors(HYBRID_COLLECTION, points=updates)
            fixed += len(updates)
        if offset is None:
            break
    print(f"Checked {seen} points, normalised {fixed}.")


def set_idf() -> None:
    client.update_collection(
        collection_name=HYBRID_COLLECTION,
        sparse_vectors_config={
            SPARSE_NAME: models.SparseVectorParams(modifier=models.Modifier.IDF)
        },
    )

if __name__ == "__main__":
    report()
    if "--set-idf" in sys.argv:
        set_idf()
    if "--fix" in sys.argv:
        fix()
