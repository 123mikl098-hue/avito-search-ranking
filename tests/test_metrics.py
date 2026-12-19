import numpy as np
import pytest

from metrics import ndcg_at_k


def test_perfect_order_gives_one():
    assert ndcg_at_k(["s"] * 3, ["a", "b", "c"], [3, 1, 0], [3, 2, 1]) == pytest.approx(1.0)


def test_gain_is_linear_in_target():
    score = ndcg_at_k(["s"] * 2, ["a", "b"], [1, 3], [2, 1])
    ideal = 3 + 1 / np.log2(3)
    assert score == pytest.approx((1 + 3 / np.log2(3)) / ideal)


def test_ties_are_broken_by_smaller_item_id():
    first = ndcg_at_k(["s"] * 2, ["a", "b"], [1, 0], [0, 0])
    second = ndcg_at_k(["s"] * 2, ["a", "b"], [0, 1], [0, 0])
    assert first == pytest.approx(1.0)
    assert second == pytest.approx(1 / np.log2(3))


def test_searches_without_actions_are_skipped():
    score = ndcg_at_k(["s", "s", "t", "t"], ["a", "b", "c", "d"], [1, 0, 0, 0], [1, 0, 0, 1])
    assert score == pytest.approx(1.0)


def test_only_top_10_counts():
    items = [f"{i:02d}" for i in range(12)]
    target = [0] * 11 + [1]
    assert ndcg_at_k(["s"] * 12, items, target, -np.arange(12)) == 0
