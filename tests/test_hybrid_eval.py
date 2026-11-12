from unittest.mock import patch

from evals.hybrid_eval import evaluate


@patch("evals.hybrid_eval.search_enterprise_knowledge")
def test_evaluate_recall_precision_and_mrr(mock_search):
    mock_search.return_value = [
        {"source": "irrelevant.pdf"},
        {"source": "target.pdf"},
    ]
    metrics = evaluate(
        [{"query": "test question", "relevant_sources": ["target.pdf"]}],
        k=2,
    )
    assert metrics["examples"] == 1
    assert metrics["recall@2"] == 1.0
    assert metrics["precision@2"] == 0.5
    assert metrics["mrr@2"] == 0.5


@patch("evals.hybrid_eval.search_enterprise_knowledge")
def test_precision_uses_all_top_k_chunk_slots_not_unique_sources(mock_search):
    mock_search.return_value = [
        {"source": "target.pdf"},
        {"source": "target.pdf"},
        {"source": "irrelevant.pdf"},
    ]

    metrics = evaluate(
        [{"query": "test question", "relevant_sources": ["target.pdf"]}],
        k=3,
    )

    assert metrics["recall@3"] == 1.0
    assert metrics["precision@3"] == 2 / 3
    assert metrics["mrr@3"] == 1.0
