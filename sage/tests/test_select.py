"""Zero-API tests for sage.select (SAGE selection ship-time selection rules)."""
import pytest

from sage.select import select_by_mean, common_ids, select_by_robust_vote, select


def _pool(**skills):
    """skill_name -> list of 0/1 over items  =>  {skill: {item_id: score}}."""
    return {name: {str(i): float(v) for i, v in enumerate(vals)} for name, vals in skills.items()}


# ---- select_by_mean ----

def test_mean_picks_highest_mean():
    pool = _pool(A=[1, 1, 1, 1], B=[1, 1, 0, 0], C=[0, 0, 0, 0])
    assert select_by_mean(pool) == "A"


def test_mean_tie_breaks_to_lexically_smallest():
    pool = _pool(B=[1, 1, 0, 0], A=[1, 0, 1, 0])  # both mean 0.5
    assert select_by_mean(pool) == "A"


def test_mean_single_skill():
    assert select_by_mean(_pool(only=[1, 0, 1])) == "only"


# ---- select_by_robust_vote ----

def test_robust_picks_dominant_skill():
    # A is correct everywhere B is, plus more -> A wins every duel.
    pool = _pool(A=[1, 1, 1, 1, 1, 1], B=[1, 1, 1, 0, 0, 0], C=[0, 0, 0, 0, 0, 0])
    assert select_by_robust_vote(pool, n_splits=100, seed=1) == "A"


def test_robust_single_skill():
    assert select_by_robust_vote(_pool(only=[1, 0, 1, 0])) == "only"


def test_robust_deterministic():
    pool = _pool(A=[1, 1, 0, 1, 0, 1], B=[1, 0, 1, 0, 1, 1], C=[0, 1, 1, 1, 0, 0])
    assert select_by_robust_vote(pool, n_splits=50, seed=7) == select_by_robust_vote(pool, n_splits=50, seed=7)


def test_robust_returns_pool_member():
    pool = _pool(A=[1, 0, 1, 0, 1, 0], B=[0, 1, 0, 1, 0, 1], C=[1, 1, 0, 0, 1, 1])
    assert select_by_robust_vote(pool, n_splits=30, seed=3) in pool


def test_robust_stable_on_equal_mean():
    # spiky vs steady, SAME mean (0.5) but different distribution; Copeland must be
    # deterministic and pick a valid member (the empirical spike-vs-steady direction is
    # measured on real data, not asserted here).
    pool = _pool(spiky=[1, 1, 1, 1, 0, 0, 0, 0], steady=[1, 0, 1, 0, 1, 0, 1, 0])
    pick = select_by_robust_vote(pool, n_splits=200, seed=42)
    assert pick in {"spiky", "steady"}
    assert pick == select_by_robust_vote(pool, n_splits=200, seed=42)


# ---- select dispatch ----

def test_select_mean():
    assert select(_pool(A=[1, 1, 1], B=[0, 0, 0]), rule="mean") == "A"


def test_select_robust():
    assert select(_pool(A=[1, 1, 1, 1], B=[0, 0, 0, 0]), rule="robust", n_splits=20, seed=1) == "A"


def test_select_unknown_rule_raises():
    with pytest.raises(ValueError):
        select(_pool(A=[1, 0]), rule="bogus")


# ---- common_ids ----

def test_common_ids_intersects():
    pool = {"A": {"x": 1.0, "y": 0.0}, "B": {"y": 1.0, "z": 0.0}}
    assert common_ids(pool) == ["y"]


def test_common_ids_empty_raises():
    with pytest.raises(ValueError):
        common_ids({"A": {"x": 1.0}, "B": {"y": 0.0}})
