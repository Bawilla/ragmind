import math

import pytest

from evals.metrics import mrr, ndcg_at_k, precision_at_k, recall_at_k
from evals.stats import bootstrap_ci, paired_bootstrap_diff

GOLD = {("a.pdf", 1), ("b.pdf", 2)}
RANKED = [("x.pdf", 0), ("a.pdf", 1), ("a.pdf", 1), ("b.pdf", 2), ("y.pdf", 3)]


def test_recall_counts_gold_pages_once():
    assert recall_at_k(RANKED, GOLD, 1) == 0.0
    assert recall_at_k(RANKED, GOLD, 3) == 0.5
    assert recall_at_k(RANKED, GOLD, 5) == 1.0


def test_mrr_and_precision():
    assert mrr(RANKED, GOLD) == 0.5
    assert mrr([("z.pdf", 0)], GOLD) == 0.0
    assert precision_at_k(RANKED, GOLD, 5) == pytest.approx(3 / 5)


def test_ndcg_perfect_and_partial():
    perfect = [("a.pdf", 1), ("b.pdf", 2)]
    assert ndcg_at_k(perfect, GOLD, 5, n_relevant=2) == pytest.approx(1.0)
    expected_dcg = 1 / math.log2(3) + 1 / math.log2(4) + 1 / math.log2(5)
    expected_idcg = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_at_k(RANKED, GOLD, 5, n_relevant=3) == pytest.approx(expected_dcg / expected_idcg)


def test_bootstrap_ci_brackets_mean_and_is_deterministic():
    vals = [0.0, 1.0] * 20
    m, lo, hi = bootstrap_ci(vals)
    assert m == 0.5 and lo < 0.5 < hi
    assert bootstrap_ci(vals) == (m, lo, hi)
    assert bootstrap_ci([0.7] * 10) == pytest.approx((0.7, 0.7, 0.7))


def test_paired_bootstrap_detects_consistent_improvement():
    a = [0.0, 0.2, 0.4, 0.6, 0.8] * 6
    b = [x + 0.1 for x in a]
    d, lo, hi = paired_bootstrap_diff(a, b)
    assert d == pytest.approx(0.1) and lo > 0
    with pytest.raises(ValueError):
        paired_bootstrap_diff([1.0], [1.0, 2.0])


def test_refusal_sweep_ignores_adversarial_items():
    from evals.sweep_refusal import sweep

    rows = [
        {"type": "factual", "answerable": True, "top_score": 0.9},
        {"type": "unanswerable", "answerable": False, "top_score": 0.1},
        # an injection prompt with a low score must not count as a refused answerable question
        {"type": "adversarial", "answerable": True, "top_score": 0.05},
        {"type": "adversarial", "answerable": False, "top_score": 0.01},
        # a paraphrase-probe item is reported on its own, not in the sweep
        {"type": "paraphrase", "answerable": True, "top_score": 0.02},
    ]
    (point,) = sweep(rows, [0.5])
    assert point["false_refusal"] == 0.0 and point["refusal_recall"] == 1.0
    assert point["n_refused"] == 1


def test_report_paired_rows_skip_adversarial_items():
    from evals.report import per_question

    run = {
        "rows": [
            {"id": "q1", "type": "factual", "answerable": True, "mrr": 1.0},
            {"id": "q2", "type": "unanswerable", "answerable": False, "mrr": 0.0},
            {"id": "adv-1", "type": "adversarial", "answerable": True, "mrr": 0.0},
            {"id": "para-1", "type": "paraphrase", "answerable": True, "mrr": 0.0},
        ]
    }
    assert per_question(run, "mrr") == {"q1": 1.0}
