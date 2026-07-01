"""Train-grounded edit-level EES (extra-budget) — PURE helpers.

Candidate 1 of a width-2 ``beam_proposal="train_ees"`` step is built by EDIT-LEVEL
micro-eval on a held-out slice of the TRAIN split (``D_train_micro``) — never D_sel,
never D_test. From the merged edit pool we form small edit groups, apply each to the
parent, micro-roll it out on D_train_micro, and keep the group that best fixes parent
failures without regressing (``score = fix - lambda*reg``). The chosen group is applied
to the parent to form candidate 1, which then competes with candidate 0 (the normal
proposal) in the EXISTING D_sel gate.

FAITHFULNESS (enforced by the trainer that calls this):
- D_sel is ONLY the final candidate gate — never touched in the edit micro-eval here.
- D_test is never read during training.
- This is an EXTRA-BUDGET method (the micro-evals are NEW train rollouts). Never claim
  equal budget.

This module is PURE — no API, no file/data I/O. The trainer injects rollout results
(per-item hard dicts) and edit metadata. Unit-tested in sage/tests/test_train_ees.py.

Determinism matters: this feeds a paid, reproducible run. ``carve_train_micro`` is stable
for a fixed seed (natural-key base order then seeded shuffle) and ``select_edit_group``
is a TOTAL order (the full ``idxs`` tuple breaks every tie; ``enumerate_edit_groups``
emits unique, lexicographically ordered index sets).
"""
from __future__ import annotations

import re
from itertools import combinations
from random import Random

# Train rollout "hard" is 0/1; >= this counts as solved.
SOLVED = 0.5


def _natural_key(s: str):
    """Split a string id into (text, number) runs so numeric ids sort numerically
    ('t2' < 't10') and mixed ids ('188-39') stay deterministic."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def item_id(item) -> str:
    """Stable id for a train item: dict with 'id', an env-item object with an ``.id``
    attribute, or a bare id. Full-train and batch env items are the SAME type, so ids
    match for the disjointness check. Raises on a dict lacking 'id' — a silent ''
    collision would corrupt the disjointness/duplication sets."""
    if isinstance(item, dict):
        if "id" not in item:
            raise ValueError(f"train item missing 'id': {item!r}")
        return str(item["id"])
    got = getattr(item, "id", None)
    return str(got) if got is not None else str(item)


def per_item_hard(results) -> dict[str, float]:
    """Map id -> hard (0/1) from a rollout result list ([{'id','hard',...}]). Raises on a
    duplicate id — a silent last-wins overwrite would corrupt fix/regression counts."""
    out: dict[str, float] = {}
    for r in results or []:
        if isinstance(r, dict) and "id" in r:
            rid = str(r["id"])
            if rid in out:
                raise ValueError(f"duplicate id in rollout results: {rid!r}")
            out[rid] = float(r.get("hard", 0.0) or 0.0)
    return out


def carve_train_micro(train_items, exclude_ids, micro_size, seed):
    """Deterministic ``micro_size`` train items DISJOINT from ``exclude_ids`` (the current
    reflect rollout batch). Reproducible given ``seed``: natural-key base order then a
    seeded shuffle, so the chosen set is stable for a given (run seed, excluded batch).
    Returns the chosen items (a sub-list of train_items)."""
    excl = {str(x) for x in exclude_ids or ()}
    pool = [it for it in train_items if item_id(it) not in excl]
    pool = sorted(pool, key=lambda it: _natural_key(item_id(it)))  # stable base order
    Random(seed).shuffle(pool)                                      # deterministic
    n = max(0, int(micro_size))
    return pool[:n]


def enumerate_edit_groups(n_edits: int, max_group_size: int = 2, max_groups: int | None = 24):
    """Index-groups over ``n_edits`` edits: all singletons first, then pairs (then triples
    if ``max_group_size >= 3``), capped at ``max_groups`` (0/None = uncapped).

    Singletons are emitted first so they're preferred under the cap; larger groups are
    bonus. NOTE: if ``max_groups < n_edits`` the cap slices INTO the singletons (you get
    only ``max_groups`` of them) — callers should keep ``max_groups >= n_edits`` to keep
    every single edit in play."""
    if n_edits <= 0:
        return []
    size = max(1, int(max_group_size))
    groups: list[list[int]] = [[i] for i in range(n_edits)]
    for g in range(2, size + 1):
        groups.extend([list(c) for c in combinations(range(n_edits), g)])
    if max_groups and int(max_groups) > 0:
        return groups[: int(max_groups)]
    return groups


def fix_regression_counts(parent_hard: dict, cand_hard: dict):
    """Sum over their id intersection (order irrelevant): ``fix`` = parent wrong &
    candidate right; ``reg`` = parent right & candidate wrong."""
    ids = set(parent_hard) & set(cand_hard)
    fix = sum(1 for i in ids if parent_hard[i] < SOLVED <= cand_hard[i])
    reg = sum(1 for i in ids if cand_hard[i] < SOLVED <= parent_hard[i])
    return fix, reg


def group_score(fix: int, reg: int, lam: float) -> float:
    """EES group score: fixes minus lambda-weighted regressions."""
    return float(fix) - float(lam) * float(reg)


def select_edit_group(scored):
    """Pick the live EES edit group from scored dicts, or None (caller falls back).

    Each scored dict must carry: ``idxs`` (non-empty edit index list), ``fix``, ``reg``,
    ``score``, ``n_edits``, ``content_len``, ``n_deletions`` (caller's responsibility).

    Eligible iff ``score > 0`` AND ``reg <= fix`` (a real, non-net-harmful improvement).
    Among eligible, prefer (in order): higher score, fewer edits, shorter total content,
    fewer deletions of existing rules, then the full ``idxs`` tuple — a TOTAL deterministic
    order (no insertion-order dependence), since enumerate_edit_groups emits unique,
    lexicographically ordered index sets.
    """
    eligible = [g for g in scored if g["score"] > 0 and g["reg"] <= g["fix"]]
    if not eligible:
        return None
    return min(
        eligible,
        key=lambda g: (
            -float(g["score"]),
            int(g["n_edits"]),
            int(g["content_len"]),
            int(g["n_deletions"]),
            tuple(g["idxs"]),
        ),
    )


def edit_meta(edits):
    """Per-edit (content_len, is_deletion) from raw merged edit dicts ({op,target,content})."""
    metas = []
    for e in edits:
        op = str(e.get("op", "")).lower() if isinstance(e, dict) else ""
        content = str(e.get("content", "")) if isinstance(e, dict) else ""
        metas.append({"content_len": len(content), "is_deletion": op in ("delete", "remove")})
    return metas


def group_meta(idxs, metas):
    """Aggregate (n_edits, content_len, n_deletions) for an index group."""
    return {
        "n_edits": len(idxs),
        "content_len": sum(metas[i]["content_len"] for i in idxs),
        "n_deletions": sum(1 for i in idxs if metas[i]["is_deletion"]),
    }
