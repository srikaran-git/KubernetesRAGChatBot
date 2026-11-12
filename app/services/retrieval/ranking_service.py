"""Cross-encoder reranking with a free, local model (no API key, no per-call cost).

Default model: BAAI/bge-reranker-v2-m3 (multilingual, strong quality, ~568M params).
CPU-only or latency-sensitive? Set RERANKER_MODEL = "BAAI/bge-reranker-base"
in your settings for a lighter model (~278M params).

Install:  pip install sentence-transformers
"""
import threading
import time

import logfire

from app.config import settings

RERANKER_MODEL = getattr(settings, "RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
RERANKER_MAX_LENGTH = 512   # 1200-char chunks are ~300 tokens, so this is enough
RERANKER_BATCH_SIZE = 16

_model = None
_model_lock = threading.Lock()


def get_reranker():
    """Load the cross-encoder once per process. Fails loudly: no silent model swap."""
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                import torch
                from sentence_transformers import CrossEncoder

                device = "cuda" if torch.cuda.is_available() else "cpu"
                logfire.info(f"Loading reranker '{RERANKER_MODEL}' on {device}...")
                _model = CrossEncoder(
                    RERANKER_MODEL,
                    max_length=RERANKER_MAX_LENGTH,
                    device=device,
                )
                logfire.info(f"Reranker ready: {RERANKER_MODEL} ({device}).")
    return _model


def warmup() -> None:
    """Call once at app startup so the first user request doesn't pay the load time."""
    get_reranker().predict([("warmup query", "warmup passage")], show_progress_bar=False)


def rerank_documents(
    query: str,
    docs: list[dict],
    top_n: int = 5,
    strict: bool = False,
) -> list[dict]:
    """
    Re-score retrieved chunks against the query and return the best `top_n`.

    `docs` are the dicts from format_points() in your retrieval file; each needs a
    "content" key. All other fields (point_id, source, chunk_index, ...) are kept,
    and a "rerank_score" field is added, so neighbor expansion and eval matching
    still work after reranking.

    strict=True  -> raise on failure (use this in evals so a failure can't hide
                    behind a silent fallback to the original order).
    strict=False -> log the error and return the first `top_n` in original order.
    """
    if not docs:
        return []

    start = time.time()
    try:
        model = get_reranker()
        pairs = [(query, d.get("content", "")) for d in docs]
        scores = model.predict(
            pairs,
            batch_size=RERANKER_BATCH_SIZE,
            show_progress_bar=False,
        )

        ranked = sorted(
            zip(docs, scores), key=lambda x: float(x[1]), reverse=True
        )[:top_n]
        results = [{**d, "rerank_score": float(s)} for d, s in ranked]

        logfire.info(
            f"[Reranker] {len(docs)} docs -> top {len(results)} in "
            f"{time.time() - start:.2f}s | top score {results[0]['rerank_score']:.3f}"
        )
        return results

    except Exception as e:
        logfire.error(f"[Reranker] Reranking failed: {e}")
        if strict:
            raise
        return docs[:top_n]