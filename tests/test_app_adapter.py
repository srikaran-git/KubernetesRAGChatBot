from unittest.mock import patch

from evals import app_adapter


@patch("evals.app_adapter.rerank_documents")
@patch("evals.app_adapter.search_enterprise_knowledge")
def test_retrieve_reranks_result_dicts_and_returns_point_ids(mock_search, mock_rerank):
    first = {"point_id": "one", "content": "first"}
    second = {"point_id": "two", "content": "second"}
    mock_search.return_value = [first, second]
    mock_rerank.return_value = [second, first]

    assert app_adapter.retrieve("question", 15) == ["two", "one"]
    mock_rerank.assert_called_once_with("question", [first, second], top_n=2, strict=True)
