"""SAGE gateed Localized Reflect — L3 core (SAGE: localized credit assignment).

Pure, zero-API helpers the ``beam_proposal='dg'`` path composes. See
``handoff/DRIFT-GUARD-DESIGN.md`` for the full design.

Background
----------
SkillOpt's reflect edits the whole skill blob from aggregated failures and never
checks whether an edit *broke a previously-correct item* — prior work's named
**regression** (EMNLP'24, 2410.08601). This module measures that regression from
the **free** per-item ``D_sel`` signal that beam/gate already computes (candidate
vs incumbent, hard 0/1) and turns the scalar accept gate into a *regression-aware* one.

For paired per-item outcomes on the shared ``D_sel`` (incumbent = reference):

* ``b`` = **regressions** = items the incumbent got right but the candidate got wrong.
* ``c`` = **fixes**       = items the incumbent got wrong but the candidate got right.

The vanilla SkillOpt gate accepts iff candidate mean > incumbent mean, which on
hard 0/1 is exactly ``c > b``. The regression-aware predicate generalizes it to

    accept  iff  (c - lam*b) > 0   AND   regression rate = b / (#incumbent-correct) <= tau

where ``lam >= 1`` makes a regression cost ``lam`` fixes and ``tau`` caps
catastrophic regression. **On hard 0/1 grades, ``lam=1`` and ``tau=1`` produce the
SAME accept/reject/accept_new_best action as the vanilla gate** (``c - 1*b > 0``
⟺ ``c > b`` ⟺ ``cand_mean > inc_mean``; and ``b <= #incumbent-correct`` always,
so ``regression rate <= 1`` never binds) — the faithful no-op default. The equivalence relies
on the hard-grade precondition (a grade of exactly 0.5 is treated as wrong here).

Faithfulness
------------
Reads ``D_sel`` only (never ``D_test``); ``lam``/``tau`` are calibrated on
non-test data. The significance option reuses the exact sign test in
``sage.evidence`` (no new statistics).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from sage.evidence import exact_sign_test_p_value

# A grade strictly above this counts as "correct" (hard 0/1; robust to soft floats).
_CORRECT = 0.5


@dataclass(frozen=True)
class PairedCounts:
    """Paired regression/fix tally of a candidate vs the incumbent on D_sel."""

    n: int                      # paired items (intersection of item ids)
    b: int                      # regressions: incumbent-correct & candidate-wrong
    c: int                      # fixes: incumbent-wrong & candidate-correct
    n_incumbent_correct: int    # items the incumbent got right (regression rate denominator)


def paired_counts(
    cand_items: Mapping[str, float],
    incumbent_items: Mapping[str, float],
) -> PairedCounts:
    """Tally regressions ``b`` and fixes ``c`` over the paired item intersection.

    Only ids present in BOTH maps are paired (defensive — under the fixed
    ``D_sel`` they coincide). "Correct" means grade > 0.5.
    """
    ids = set(cand_items) & set(incumbent_items)
    b = c = n_inc_correct = 0
    for i in ids:
        inc_ok = float(incumbent_items[i]) > _CORRECT
        cand_ok = float(cand_items[i]) > _CORRECT
        if inc_ok:
            n_inc_correct += 1
            if not cand_ok:
                b += 1
        elif cand_ok:
            c += 1
    return PairedCounts(n=len(ids), b=b, c=c, n_incumbent_correct=n_inc_correct)


def regression_rate(counts: PairedCounts) -> float:
    """prior work regression rate: fraction of previously-correct items that regressed.

    ``0.0`` when the incumbent had nothing correct (no correct answers to break).
    """
    if counts.n_incumbent_correct <= 0:
        return 0.0
    return counts.b / counts.n_incumbent_correct


def fix_rate(counts: PairedCounts) -> float:
    """Fraction of previously-WRONG items the candidate fixed (``c`` over
    incumbent-wrong). ``0.0`` when the incumbent had nothing wrong."""
    n_incumbent_wrong = counts.n - counts.n_incumbent_correct
    if n_incumbent_wrong <= 0:
        return 0.0
    return counts.c / n_incumbent_wrong


def pool_paired_counts(counts_list: list[PairedCounts]) -> PairedCounts:
    """Sum a list of per-event ``PairedCounts`` into one pooled tally.

    ``regression_rate``/``fix_rate`` on the result give the pooled (across accept events /
    steps / seeds) regression and fix rates — the primary diagnostic, far less
    noisy than any single small-``D_sel`` step. Empty list → all-zero counts.
    """
    return PairedCounts(
        n=sum(x.n for x in counts_list),
        b=sum(x.b for x in counts_list),
        c=sum(x.c for x in counts_list),
        n_incumbent_correct=sum(x.n_incumbent_correct for x in counts_list),
    )


def sage_accept(
    counts: PairedCounts,
    *,
    lam: float = 1.0,
    tau: float = 1.0,
    require_significant: bool = False,
    alpha: float = 0.05,
) -> bool:
    """Regression-aware accept predicate (see module docstring).

    ``lam=1, tau=1, require_significant=False`` gives the same accept/reject
    decision as the vanilla net gate (``c > b``) on hard 0/1 grades. ``lam > 1``
    is regression-averse; ``tau < 1`` hard-caps the
    regression rate; ``require_significant`` additionally demands the fix-vs-
    regression asymmetry pass a one-sided exact sign test (abstain under noise).
    """
    net_ok = (counts.c - lam * counts.b) > 0
    regression_ok = regression_rate(counts) <= tau
    if not (net_ok and regression_ok):
        return False
    if require_significant:
        return exact_sign_test_p_value(counts.c, counts.b) < alpha
    return True


def _counts_diag(counts: PairedCounts) -> dict:
    """JSON-able per-comparison record for step instrumentation."""
    return {
        "n": counts.n,
        "b": counts.b,
        "c": counts.c,
        "n_incumbent_correct": counts.n_incumbent_correct,
        "regression_rate": regression_rate(counts),
        "fix_rate": fix_rate(counts),
    }


def sage_gate_action(
    cand_items: Mapping[str, float],
    current_items: Mapping[str, float],
    best_items: Mapping[str, float],
    *,
    lam: float = 1.0,
    tau: float = 1.0,
    require_significant: bool = False,
    alpha: float = 0.05,
) -> tuple[str, dict]:
    """Regression-aware analogue of ``sage.evidence.paired_gate_action``.

    Accept into the trajectory if the candidate regression-aware-beats the *current*
    skill; mark a new best if it ALSO regression-aware-beats the *best* skill. Returns
    ``(action, diag)`` where ``action`` is ``"accept_new_best" | "accept" |
    "reject"`` and ``diag`` is a JSON-able dict for per-step instrumentation
    (``would_accept_plain`` records the vanilla net direction regardless, so the
    regression ablation is logged even when the gate rejects). On hard 0/1 grades,
    ``lam=1, tau=1`` makes every action match the vanilla scalar gate.
    """
    vs_current = paired_counts(cand_items, current_items)
    accept = sage_accept(
        vs_current, lam=lam, tau=tau, require_significant=require_significant, alpha=alpha
    )
    diag: dict = {
        "lam": lam,
        "tau": tau,
        "require_significant": require_significant,
        "alpha": alpha,
        "vs_current": _counts_diag(vs_current),
        # ablation: vanilla net (c>b), lam-net alone (pre-tau). With the final
        # action this disentangles whether a reject came from lam or the tau cap.
        "would_accept_plain": vs_current.c > vs_current.b,
        "would_accept_net": (vs_current.c - lam * vs_current.b) > 0,
    }
    if not accept:
        diag["vs_best"] = None
        return "reject", diag

    vs_best = paired_counts(cand_items, best_items)
    new_best = sage_accept(
        vs_best, lam=lam, tau=tau, require_significant=require_significant, alpha=alpha
    )
    diag["vs_best"] = _counts_diag(vs_best)
    return ("accept_new_best" if new_best else "accept"), diag
