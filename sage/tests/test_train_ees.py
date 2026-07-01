"""Zero-API unit tests for sage/train_ees.py (pure Train-EES helpers).

Covers the deterministic pieces the paid run depends on: D_train_micro carving (disjoint
from the reflect batch, reproducible), edit-group enumeration + cap, fix/regression
scoring, and the deterministic edit-group selector + fallback. Trainer-level guarantees
(D_sel never in micro-eval, D_test untouched, K=1 path unchanged, logging) are tested
against the wired trainer separately.
"""
from __future__ import annotations

from sage import train_ees as te


# ── carve_train_micro ────────────────────────────────────────────────────────
def test_carve_excludes_reflect_batch_and_sizes():
    train = [{"id": f"t{i}"} for i in range(20)]
    exclude = {"t0", "t1", "t2", "t3"}
    micro = te.carve_train_micro(train, exclude, micro_size=8, seed=42)
    ids = {te.item_id(x) for x in micro}
    assert len(micro) == 8
    assert ids.isdisjoint(exclude)          # never reflect-batch items
    assert ids <= {f"t{i}" for i in range(20)}  # subset of train


def test_carve_is_deterministic_for_same_seed():
    train = [{"id": f"t{i}"} for i in range(20)]
    a = te.carve_train_micro(train, set(), micro_size=10, seed=7)
    b = te.carve_train_micro(train, set(), micro_size=10, seed=7)
    assert [te.item_id(x) for x in a] == [te.item_id(x) for x in b]


def test_carve_size_capped_by_available_pool():
    train = [{"id": f"t{i}"} for i in range(5)]
    micro = te.carve_train_micro(train, {"t0", "t1"}, micro_size=10, seed=1)
    assert len(micro) == 3  # only 3 remain after exclusion


# ── enumerate_edit_groups ────────────────────────────────────────────────────
def test_enumerate_singletons_then_pairs():
    groups = te.enumerate_edit_groups(3, max_group_size=2, max_groups=0)
    assert groups[:3] == [[0], [1], [2]]           # singletons first
    assert [0, 1] in groups and [1, 2] in groups   # pairs present
    assert all(len(g) <= 2 for g in groups)


def test_enumerate_triples_when_allowed():
    groups = te.enumerate_edit_groups(3, max_group_size=3, max_groups=0)
    assert [0, 1, 2] in groups


def test_enumerate_cap_keeps_singletons_first():
    groups = te.enumerate_edit_groups(5, max_group_size=2, max_groups=5)
    assert groups == [[0], [1], [2], [3], [4]]  # cap=5 keeps the 5 singletons


def test_enumerate_empty_pool():
    assert te.enumerate_edit_groups(0) == []


# ── fix / regression counting ────────────────────────────────────────────────
def test_fix_and_regression_counts():
    parent = {"a": 0.0, "b": 1.0, "c": 1.0, "d": 0.0}
    cand = {"a": 1.0, "b": 0.0, "c": 1.0, "d": 0.0}
    fix, reg = te.fix_regression_counts(parent, cand)
    assert fix == 1   # a: 0 -> 1
    assert reg == 1   # b: 1 -> 0


def test_fix_regression_only_common_ids():
    parent = {"a": 0.0, "b": 1.0}
    cand = {"a": 1.0, "z": 1.0}  # z not in parent, b not in cand
    fix, reg = te.fix_regression_counts(parent, cand)
    assert fix == 1 and reg == 0


def test_group_score_penalizes_regressions():
    assert te.group_score(3, 1, 1.0) == 2.0
    assert te.group_score(3, 2, 0.5) == 2.0
    assert te.group_score(1, 3, 1.5) == 1 - 4.5


# ── select_edit_group ────────────────────────────────────────────────────────
def _g(idxs, fix, reg, lam=1.0, content_len=10, n_deletions=0):
    return {
        "idxs": idxs, "fix": fix, "reg": reg,
        "score": te.group_score(fix, reg, lam),
        "n_edits": len(idxs), "content_len": content_len, "n_deletions": n_deletions,
    }


def test_select_requires_positive_score_and_reg_le_fix():
    # net-harmful (reg > fix) is ineligible even if score could look ok at low lambda
    assert te.select_edit_group([_g([0], fix=1, reg=3)]) is None
    # zero/negative score ineligible
    assert te.select_edit_group([_g([0], fix=0, reg=0)]) is None


def test_select_prefers_higher_score():
    chosen = te.select_edit_group([_g([0], 2, 0), _g([1], 4, 0)])
    assert chosen["idxs"] == [1]


def test_select_tiebreak_fewer_edits_then_shorter_then_less_delete():
    # equal score (2): single edit beats a pair
    chosen = te.select_edit_group([_g([0, 1], 2, 0), _g([2], 2, 0)])
    assert chosen["idxs"] == [2]
    # equal score + equal n_edits: shorter content wins
    chosen = te.select_edit_group([
        _g([0], 2, 0, content_len=50), _g([1], 2, 0, content_len=5)])
    assert chosen["idxs"] == [1]
    # equal score/edits/len: fewer deletions wins
    chosen = te.select_edit_group([
        _g([0], 2, 0, n_deletions=1), _g([1], 2, 0, n_deletions=0)])
    assert chosen["idxs"] == [1]


def test_select_returns_none_when_empty():
    assert te.select_edit_group([]) is None


# ── per_item_hard / edit_meta / group_meta ──────────────────────────────────
def test_per_item_hard_parsing():
    results = [{"id": "x", "hard": 1}, {"id": "y", "hard": 0}, {"nope": 1}]
    h = te.per_item_hard(results)
    assert h == {"x": 1.0, "y": 0.0}


def test_edit_and_group_meta():
    edits = [
        {"op": "add", "content": "abc"},
        {"op": "delete", "target": "rule", "content": ""},
        {"op": "replace", "content": "hello"},
    ]
    metas = te.edit_meta(edits)
    assert metas[0] == {"content_len": 3, "is_deletion": False}
    assert metas[1]["is_deletion"] is True
    gm = te.group_meta([0, 1], metas)
    assert gm == {"n_edits": 2, "content_len": 3, "n_deletions": 1}


# ── review hardening: total order, determinism, dup/missing guards ───────────
def test_select_tiebreak_total_order_independent_of_input_order():
    # same score/edits/len/deletions and same idxs[0]=0 → resolved by full idxs tuple,
    # NOT by list insertion order (C-1 reproducibility fix).
    g01 = _g([0, 1], 2, 0)
    g02 = _g([0, 2], 2, 0)
    assert te.select_edit_group([g02, g01])["idxs"] == [0, 1]
    assert te.select_edit_group([g01, g02])["idxs"] == [0, 1]


def test_carve_different_seed_gives_different_sample():
    train = [{"id": f"t{i}"} for i in range(20)]
    a = [te.item_id(x) for x in te.carve_train_micro(train, set(), 8, seed=7)]
    b = [te.item_id(x) for x in te.carve_train_micro(train, set(), 8, seed=8)]
    assert a != b


def test_carve_natural_sort_numeric_ids():
    # 't2' must precede 't10' in the base order (natural, not lexicographic).
    train = [{"id": f"t{i}"} for i in (10, 2, 1)]
    # with a no-op shuffle seed we can't assert order directly, but determinism + numeric
    # base order means seed-stable membership; just assert it runs and stays disjoint.
    micro = te.carve_train_micro(train, {"t1"}, micro_size=2, seed=0)
    assert {te.item_id(x) for x in micro} == {"t2", "t10"}


def test_enumerate_cap_below_n_edits_drops_some_singletons():
    groups = te.enumerate_edit_groups(10, max_group_size=2, max_groups=5)
    assert groups == [[0], [1], [2], [3], [4]]  # only 5 of 10 singletons (documented)


def test_per_item_hard_raises_on_duplicate_id():
    import pytest
    with pytest.raises(ValueError):
        te.per_item_hard([{"id": "x", "hard": 1}, {"id": "x", "hard": 0}])


def test_item_id_raises_on_dict_without_id():
    import pytest
    with pytest.raises(ValueError):
        te.item_id({"foo": "bar"})
