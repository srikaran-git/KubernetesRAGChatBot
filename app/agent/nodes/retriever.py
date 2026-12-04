import logfire

from app.agent.state import AgentState
from app.services.retrieval.qdrant_service import search_enterprise_knowledge
from app.services.retrieval.ranking_service import rerank_documents


def retrieve_node(state: AgentState):
    """Retrieve hybrid Qdrant candidates, then cross-encoder rerank them."""
    query = state["current_query"]

    with logfire.span("Hybrid Knowledge Retrieval"):
        logfire.info(f"Hybrid search query: {query}")
        raw_results = search_enterprise_knowledge(query, limit=10)
        logfire.info(f"Hybrid retrieval returned {len(raw_results)} candidates")

        # The reranker receives result dictionaries and preserves their source
        # metadata, avoiding an ambiguous text-to-result mapping.
        seen_ids, candidates = set(), []
        for result in raw_results:
            point_id = result.get("point_id")
            content = result.get("content", "").strip()
            if point_id and content and point_id not in seen_ids:
                seen_ids.add(point_id)
                candidates.append(result)

        with logfire.span("Cross-Encoder Reranking"):
            reranked_results = rerank_documents(query, candidates, top_n=5)

        formatted_docs = []
        for result in reranked_results:
            source = result.get("source", "Unknown")
            chunk_index = result.get("chunk_index")
            source_label = f"{source}" + (
                f" (chunk {chunk_index})" if chunk_index is not None else ""
            )
            formatted_docs.append(
                f"SOURCE: {source_label}\nCONTENT:\n{result.get('content', '')}"
            )

    return {
        "route": "retrieve_documents",
        "documents": formatted_docs,
        "status": f"Hybrid retrieval found {len(raw_results)} candidates.",
        "plan": state["plan"] + ["Hybrid Retrieval + RRF", "Cross-Encoder Reranking"],
    }
