from evals.eval_retrieval import context_at, precision_at


def test_precision_at_uses_requested_cutoff():
    ids = ["gold-1", "other", "gold-2"]
    gold = {"gold-1", "gold-2"}

    assert precision_at(ids, gold, 2) == 0.5
    assert precision_at(ids, gold, 10) == 0.2


def test_context_at_reports_gold_context_coverage():
    ids = ["gold-1", "other", "gold-2"]
    gold = {"gold-1", "gold-2", "gold-3"}

    assert context_at(ids, gold, 2) == 1 / 3
    assert context_at(ids, gold, 10) == 2 / 3
