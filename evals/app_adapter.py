"""
Adapters that let eval_retrieval.py score your REAL pipeline.

Save as evals/app_adapter.py, then run from the project root:

    # hybrid retrieval only (compares your app's embeddings/search to the rebuilt ones)
    python evals/eval_retrieval.py --verbose --app-func evals.app_adapter:retrieve_no_rerank

    # full pipeline: hybrid retrieval + cross-encoder reranking
    python evals/eval_retrieval.py --verbose --app-func evals.app_adapter:retrieve

Both return Qdrant point IDs in final ranked order.
"""
from app.services.retrieval.qdrant_service import search_enterprise_knowledge
from app.services.retrieval.ranking_service import rerank_documents


def _candidates(question: str, pool: int, *, strict: bool = True):
    """Same candidate building as app/agent/nodes/retriever.py."""
    raw = search_enterprise_knowledge(question, limit=pool, strict=strict)
    if not raw:
        print(f"[adapter] EMPTY retrieval (search swallowed an error?): {question!r}")
    seen_ids, candidates = set(), []
    for r in raw:
        point_id = r.get("point_id")
        content = r.get("content", "").strip()
        if point_id and content and point_id not in seen_ids:
            seen_ids.add(point_id)
            candidates.append(r)
    return raw, candidates


def retrieve_no_rerank(question: str, k: int):
    raw, _ = _candidates(question, k)
    return [r["point_id"] for r in raw]


def retrieve(question: str, k: int):
    _, candidates = _candidates(question, k)
    # top_n = everything, so the eval can score the first 5 AND the full pool.
    # The first 5 are identical to what the app returns with top_n=5.
    reranked = rerank_documents(question, candidates, top_n=len(candidates), strict=True)
    ids = [result["point_id"] for result in reranked if result.get("point_id")]
    if len(ids) != len(reranked):
        print(f"[adapter] {len(reranked) - len(ids)} reranked passages lost their point ID: {question!r}")
    if reranked == candidates[: len(reranked)] and len(candidates) > 1:
        print(f"[adapter] reranker returned the input order unchanged (fallback or no reordering): {question!r}")
    return ids
