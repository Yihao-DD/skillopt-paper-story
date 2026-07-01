"""Tests for the curriculum batch composer (Arm A: 20 hard-failure + 20 random).

Pure, zero-API. The composer picks ``n_hard`` items from a fixed hard-failure
pool plus ``n_random`` items from the remaining (non-hard) train items,
deterministically by ``seed``. Total batch size is held constant (= n_hard +
n_random, capped at the number of available items) even when a component is
short, so the per-step batch stays size-40 like the official random batch.
"""
import json

import pytest

from sage.curriculum import (
    compose_curriculum_batch,
    hard_pool_from_results,
    load_hard_pool,
    plan_curriculum_epoch,
    select_failure_evidence,
)


def _items(n):
    return [{"id": str(i), "instruction": f"task {i}"} for i in range(n)]


def test_composes_n_hard_from_pool_plus_n_random_from_rest():
    items = _items(100)
    hard_ids = {str(i) for i in range(30)}  # ids 0..29 are the hard pool
    batch = compose_curriculum_batch(items, hard_ids, n_hard=20, n_random=20, seed=1)
    ids = [it["id"] for it in batch]
    assert len(batch) == 40
    assert len(set(ids)) == 40  # no duplicate items in a batch
    assert sum(1 for i in ids if i in hard_ids) == 20
    assert sum(1 for i in ids if i not in hard_ids) == 20


def test_deterministic_for_same_seed():
    items = _items(100)
    hard_ids = {str(i) for i in range(30)}
    a = compose_curriculum_batch(items, hard_ids, n_hard=20, n_random=20, seed=7)
    b = compose_curriculum_batch(items, hard_ids, n_hard=20, n_random=20, seed=7)
    assert [it["id"] for it in a] == [it["id"] for it in b]


def test_different_seed_changes_selection():
    items = _items(100)
    hard_ids = {str(i) for i in range(30)}
    a = compose_curriculum_batch(items, hard_ids, n_hard=20, n_random=20, seed=1)
    b = compose_curriculum_batch(items, hard_ids, n_hard=20, n_random=20, seed=2)
    assert [it["id"] for it in a] != [it["id"] for it in b]


def test_small_hard_pool_fills_remainder_keeping_total():
    items = _items(100)
    hard_ids = {"0", "1", "2", "3", "4"}  # only 5 hard failures available
    batch = compose_curriculum_batch(items, hard_ids, n_hard=20, n_random=20, seed=1)
    ids = [it["id"] for it in batch]
    assert len(batch) == 40  # total held constant despite short hard pool
    assert len(set(ids)) == 40
    assert {"0", "1", "2", "3", "4"}.issubset(set(ids))  # all available hard used


def test_empty_hard_pool_degrades_to_random_batch():
    items = _items(100)
    batch = compose_curriculum_batch(items, set(), n_hard=20, n_random=20, seed=1)
    assert len(batch) == 40
    assert len({it["id"] for it in batch}) == 40


def test_caps_at_total_available_items():
    items = _items(30)
    hard_ids = {str(i) for i in range(10)}
    batch = compose_curriculum_batch(items, hard_ids, n_hard=20, n_random=20, seed=1)
    assert len(batch) == 30  # cannot exceed available items
    assert len({it["id"] for it in batch}) == 30


# ── plan_curriculum_epoch: one epoch of curriculum batches ──────────────────
# Mirrors SplitDataLoader.plan_train_epoch's batch count and per-batch seed
# formula (seed + epoch*1000 + batch_idx + 1) so curriculum slots into the
# official schedule; only the per-batch *composition* differs.


def test_plan_curriculum_epoch_count_and_seeds_match_official_formula():
    items = _items(100)
    hard_ids = {str(i) for i in range(30)}
    plan = plan_curriculum_epoch(
        items, hard_ids, n_hard=20, n_random=20,
        epoch=0, steps_per_epoch=2, accumulation=1, seed=42,
    )
    assert len(plan) == 2
    seeds = [s for (s, _payload) in plan]
    assert seeds == [43, 44]  # seed + epoch*1000 + batch_idx + 1


def test_plan_curriculum_epoch_composes_each_batch():
    items = _items(100)
    hard_ids = {str(i) for i in range(30)}
    plan = plan_curriculum_epoch(
        items, hard_ids, n_hard=20, n_random=20,
        epoch=1, steps_per_epoch=2, accumulation=1, seed=42,
    )
    for _seed, payload in plan:
        ids = [it["id"] for it in payload]
        assert len(payload) == 40
        assert sum(1 for i in ids if i in hard_ids) == 20
        assert sum(1 for i in ids if i not in hard_ids) == 20


def test_plan_curriculum_epoch_accumulation_multiplies_batches():
    items = _items(100)
    plan = plan_curriculum_epoch(
        items, set(), n_hard=20, n_random=20,
        epoch=0, steps_per_epoch=2, accumulation=2, seed=42,
    )
    assert len(plan) == 4


def test_plan_curriculum_epoch_deterministic():
    items = _items(100)
    hard_ids = {str(i) for i in range(30)}
    kw = dict(n_hard=20, n_random=20, epoch=0, steps_per_epoch=2, accumulation=1, seed=42)
    a = plan_curriculum_epoch(items, hard_ids, **kw)
    b = plan_curriculum_epoch(items, hard_ids, **kw)
    assert [(s, [it["id"] for it in p]) for s, p in a] == [(s, [it["id"] for it in p]) for s, p in b]


# ── load_hard_pool: read hard-failure task ids from a JSON file ─────────────


def test_load_hard_pool_accepts_list_and_coerces_to_str(tmp_path):
    p = tmp_path / "hard.json"
    p.write_text(json.dumps(["32438", "398-14", 47766]), encoding="utf-8")
    assert load_hard_pool(str(p)) == ["32438", "398-14", "47766"]


def test_load_hard_pool_accepts_object_form(tmp_path):
    p = tmp_path / "hard.json"
    p.write_text(json.dumps({"hard_pool_ids": ["a", "b"]}), encoding="utf-8")
    assert load_hard_pool(str(p)) == ["a", "b"]


def test_load_hard_pool_missing_or_empty_returns_empty():
    assert load_hard_pool("") == []
    assert load_hard_pool("/no/such/file_xyz_12345.json") == []


# ── select_failure_evidence: Arm B candidate-1 evidence slice ───────────────
# Reuses compose_curriculum_batch with the rollout's FAILED task ids as the hard
# pool: n_hard failed-task results + n_random from the passed rest. A result is a
# failure when its `hard` grade is falsy (SSB sets hard=1 only on all-cases-pass).


def _results(n, n_failed):
    return [{"id": str(i), "hard": 0 if i < n_failed else 1} for i in range(n)]


def test_select_failure_evidence_samples_n_hard_when_enough():
    results = _results(100, n_failed=30)
    ev, info = select_failure_evidence(results, n_hard=20, n_random=0, seed=1)
    assert len(ev) == 20
    assert all(not r["hard"] for r in ev)  # pure failures, no passed padding
    assert info["n_hard_actual"] == 20
    assert info["fallback_reason"] is None


def test_select_failure_evidence_uses_all_when_between_min_and_n_hard():
    results = _results(100, n_failed=12)  # 5 <= 12 < 20
    ev, info = select_failure_evidence(results, n_hard=20, n_random=0, seed=1)
    assert len(ev) == 12  # ALL failures, NOT padded up to n_hard
    assert all(not r["hard"] for r in ev)
    assert info["n_hard_actual"] == 12
    assert info["fallback_reason"] is None


def test_select_failure_evidence_no_random_padding():
    results = _results(100, n_failed=8)  # 8 failures
    ev, info = select_failure_evidence(results, n_hard=20, n_random=0, seed=1)
    assert len(ev) == 8  # exactly the 8 failures, no random anchors added
    assert all(not r["hard"] for r in ev)


def test_select_failure_evidence_fallback_when_too_few():
    results = _results(100, n_failed=3)  # < min_hard (5)
    ev, info = select_failure_evidence(results, n_hard=20, n_random=0, seed=1)
    assert ev is None  # caller reverts candidate 1 to the normal full-evidence proposal
    assert info["fallback_reason"] == "insufficient_hard_failures"
    assert info["n_hard_actual"] == 3


def test_select_failure_evidence_deterministic():
    results = _results(100, n_failed=30)
    a, _ = select_failure_evidence(results, n_hard=20, n_random=0, seed=3)
    b, _ = select_failure_evidence(results, n_hard=20, n_random=0, seed=3)
    assert [r["id"] for r in a] == [r["id"] for r in b]


def test_select_failure_evidence_missing_hard_key_counts_as_failure():
    results = [{"id": "a"}] + [{"id": f"f{i}", "hard": 0} for i in range(4)] + [{"id": "p", "hard": 1}]
    ev, info = select_failure_evidence(results, n_hard=20, n_random=0, seed=1)
    assert ev is not None  # 5 failures == min_hard
    assert info["n_hard_actual"] == 5
    assert "a" in {r["id"] for r in ev}  # missing `hard` is treated as a failure


def test_select_failure_evidence_optional_random_appended_when_requested():
    results = _results(100, n_failed=30)
    ev, info = select_failure_evidence(results, n_hard=20, n_random=10, seed=1)
    assert len(ev) == 30  # 20 hard + 10 passed (only when n_random > 0)
    assert sum(1 for r in ev if not r["hard"]) == 20
    assert sum(1 for r in ev if r["hard"]) == 10
    assert info["n_hard_actual"] == 20


# ── SpreadsheetBenchDataLoader integration ──────────────────────────────────
# Faithfulness guard: with curriculum OFF (default) the dataloader must produce
# byte-identical batches to the official SplitDataLoader; with it ON, batches
# are curriculum-composed while keeping the official per-batch seed formula.
# importorskip is per-test so the pure tests above always run.


def _ssb_loader_classes():
    dl = pytest.importorskip("skillopt.envs.spreadsheetbench.dataloader")
    base = pytest.importorskip("skillopt.datasets.base")
    return dl.SpreadsheetBenchDataLoader, base.SplitDataLoader


def _with_train(cls, train):
    loader = cls(split_dir="unused")
    loader._splits = {"train": train, "val": [], "test": []}
    return loader


def test_dataloader_curriculum_off_matches_official_random_batch():
    SSB, Base = _ssb_loader_classes()
    train = _items(80)
    kw = dict(epoch=0, steps_per_epoch=2, accumulation=1, batch_size=40, seed=42)
    got = _with_train(SSB, train).plan_train_epoch(**kw)
    expected = _with_train(Base, train).plan_train_epoch(**kw)
    assert [(b.seed, [it["id"] for it in b.payload]) for b in got] == \
           [(b.seed, [it["id"] for it in b.payload]) for b in expected]


def test_dataloader_curriculum_on_composes_hard_plus_random():
    SSB, _Base = _ssb_loader_classes()
    train = _items(80)
    hard_ids = {str(i) for i in range(30)}
    loader = _with_train(SSB, train)
    loader._curriculum_mode = "hard_random"
    loader._curriculum_hard_ids = sorted(hard_ids)
    loader._curriculum_n_hard = 20
    loader._curriculum_n_random = 20
    batches = loader.plan_train_epoch(
        epoch=0, steps_per_epoch=2, accumulation=1, batch_size=40, seed=42,
    )
    assert [b.seed for b in batches] == [43, 44]  # official seed formula preserved
    for b in batches:
        ids = [it["id"] for it in b.payload]
        assert len(ids) == 40
        assert sum(1 for i in ids if i in hard_ids) == 20


# ── hard_pool_from_results: Arm A pre-pass record builder ───────────────────
# Turns a rollout (the 0.607 skill on D_train) into the hard_pool.json record:
# failed task ids + pass/fail vector. A task is a FAILURE when `hard` is falsy.


def test_hard_pool_from_results_extracts_failures_and_vector():
    results = [
        {"id": "a", "hard": 0}, {"id": "b", "hard": 1},
        {"id": "c", "hard": 0}, {"id": "d", "hard": 1},
    ]
    rec = hard_pool_from_results(results)
    assert rec["n_total"] == 4
    assert rec["n_failed"] == 2
    assert rec["task_ids"] == ["a", "c"]  # sorted failed ids = the hard pool
    assert rec["pass_fail_vector"] == {"a": 0, "b": 1, "c": 0, "d": 1}


def test_hard_pool_from_results_missing_hard_is_failure():
    rec = hard_pool_from_results([{"id": "x"}, {"id": "y", "hard": 1}])
    assert rec["task_ids"] == ["x"]
    assert rec["n_failed"] == 1


def test_load_hard_pool_accepts_task_ids_key(tmp_path):
    p = tmp_path / "hp.json"
    p.write_text(
        json.dumps({"skill_hash": "abc", "task_ids": ["a", "c"], "pass_fail_vector": {}}),
        encoding="utf-8",
    )
    assert load_hard_pool(str(p)) == ["a", "c"]
