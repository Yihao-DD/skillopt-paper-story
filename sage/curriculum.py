"""Curriculum batch composer for the Conservative-Polish arm (Arm A).

Pure, dependency-free. Composes a train batch (or proposal-evidence slice) of
``n_hard`` items drawn from a fixed hard-failure pool plus ``n_random`` items
drawn from the remaining (non-hard) items, deterministically by ``seed``.

Faithfulness: this is OFF by default in the trainer. The official random-batch
path (``datasets.base.SplitDataLoader.plan_train_epoch``) is untouched unless a
curriculum config knob is set; see the SpreadsheetBench dataloader wiring.

Design choice (documented for the experiment): the "random" component is sampled
from the NON-hard complement, so a batch is a clean hard | random partition with
no duplicate items. When a component is short, the deficit is filled from the
other side so the total batch size stays constant (= ``n_hard + n_random``,
capped at the number of available items).
"""
from __future__ import annotations

import json
import os
import random
from typing import Iterable


def _item_id(item: dict) -> str:
    return str(item.get("id"))


def compose_curriculum_batch(
    items: list[dict],
    hard_ids: Iterable[str],
    *,
    n_hard: int,
    n_random: int,
    seed: int,
) -> list[dict]:
    """Return a deterministic batch: ``n_hard`` from the hard pool + ``n_random``
    from the remaining items.

    Parameters
    ----------
    items : list[dict]
        All candidate train items; each must carry a string ``"id"``.
    hard_ids : Iterable[str]
        Ids of hard-failure tasks (the focused pool). Order-insensitive.
    n_hard, n_random : int
        Target counts for each component.
    seed : int
        Deterministic shuffle seed.
    """
    hard_set = {str(x) for x in hard_ids}
    hard_items = [it for it in items if _item_id(it) in hard_set]
    rest_items = [it for it in items if _item_id(it) not in hard_set]

    rng = random.Random(seed)
    rng.shuffle(hard_items)
    rng.shuffle(rest_items)

    total = min(n_hard + n_random, len(items))

    take_hard = min(n_hard, len(hard_items))
    chosen = hard_items[:take_hard] + rest_items[: total - take_hard]
    # Rest exhausted before reaching the target -> backfill from leftover hard.
    if len(chosen) < total:
        chosen += hard_items[take_hard: take_hard + (total - len(chosen))]
    return chosen


def plan_curriculum_epoch(
    train_items: list[dict],
    hard_ids: Iterable[str],
    *,
    n_hard: int,
    n_random: int,
    epoch: int,
    steps_per_epoch: int,
    accumulation: int,
    seed: int,
) -> list[tuple[int, list[dict]]]:
    """Plan one epoch of curriculum batches as ``(batch_seed, payload)`` pairs.

    Mirrors ``datasets.base.SplitDataLoader.plan_train_epoch``: the batch count
    is ``steps_per_epoch * accumulation`` and each batch seed is
    ``seed + epoch * 1000 + batch_idx + 1`` — so a curriculum run occupies the
    SAME schedule slots as the official random-batch run. Only the per-batch
    composition differs (hard | random instead of a shuffled-split slice).
    """
    hard_ids = list(hard_ids)
    total_batches = steps_per_epoch * accumulation
    out: list[tuple[int, list[dict]]] = []
    for batch_idx in range(total_batches):
        batch_seed = seed + epoch * 1000 + batch_idx + 1
        payload = compose_curriculum_batch(
            train_items, hard_ids, n_hard=n_hard, n_random=n_random, seed=batch_seed,
        )
        out.append((batch_seed, payload))
    return out


def load_hard_pool(path: str) -> list[str]:
    """Load hard-failure task ids from a JSON file (read-only, zero-cost).

    Accepts a JSON list of ids, or an object carrying them under
    ``"hard_pool_ids"`` (or ``"ids"``). Ids are coerced to ``str``. An empty
    path or a missing file returns ``[]`` (curriculum then degrades to random).
    """
    if not path or not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = data.get("hard_pool_ids", data.get("task_ids", data.get("ids", [])))
    return [str(x) for x in (data or [])]


def select_failure_evidence(
    rollout_results: list[dict],
    *,
    n_hard: int,
    n_random: int = 0,
    seed: int,
    min_hard: int = 5,
    hard_field: str = "hard",
) -> "tuple[list[dict] | None, dict]":
    """Failure-focused evidence slice for Arm B candidate 1 (pure by default).

    Returns ``(evidence, info)`` where ``info`` carries
    ``{"n_hard_actual": int, "fallback_reason": str | None}``. A result is a
    FAILURE when its ``hard`` grade is falsy (SpreadsheetBench sets ``hard`` to 1
    only when every test case passes). Tiered fallback — NO random padding unless
    ``n_random > 0`` is explicitly requested (diluting the slice with passing
    tasks defeats the failure-focus, so it is opt-in only):

      - ``hard_count >= n_hard``            -> sample ``n_hard`` failures
      - ``min_hard <= hard_count < n_hard`` -> use ALL failures (no padding);
        ``n_hard_actual = hard_count``
      - ``hard_count < min_hard``           -> ``evidence is None`` and
        ``fallback_reason = "insufficient_hard_failures"`` so the caller reverts
        candidate 1 to the normal full-evidence proposal.

    When ``n_random > 0``, that many random results from the PASSED rest are
    appended (Arm B uses ``n_random=0`` to keep the slice purely failure-focused).
    """
    rng = random.Random(seed)
    failures = [r for r in rollout_results if not r.get(hard_field)]
    hard_count = len(failures)
    if hard_count < min_hard:
        return None, {"n_hard_actual": hard_count, "fallback_reason": "insufficient_hard_failures"}
    fshuf = list(failures)
    rng.shuffle(fshuf)
    chosen = fshuf[:n_hard]
    info = {"n_hard_actual": len(chosen), "fallback_reason": None}
    if n_random > 0:
        passed = [r for r in rollout_results if r.get(hard_field)]
        rng.shuffle(passed)
        chosen = chosen + passed[:n_random]
    return chosen, info


def hard_pool_from_results(results: list[dict], *, hard_field: str = "hard") -> dict:
    """Build the Arm A hard-pool record from a rollout of the init skill on D_train.

    A task is a FAILURE when its ``hard`` grade is falsy. Returns
    ``{n_total, n_failed, task_ids (sorted failed ids = the hard pool),
    pass_fail_vector {id: 0|1}}``. The caller stamps ``skill_hash`` / ``skill_path``
    before writing ``hard_pool.json`` (consumed by ``load_hard_pool``).
    """
    pass_fail = {str(r.get("id")): int(bool(r.get(hard_field))) for r in results}
    failed = sorted(tid for tid, ok in pass_fail.items() if not ok)
    return {
        "n_total": len(pass_fail),
        "n_failed": len(failed),
        "task_ids": failed,
        "pass_fail_vector": pass_fail,
    }
