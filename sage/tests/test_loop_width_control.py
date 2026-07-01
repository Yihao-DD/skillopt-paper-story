"""Width control arm — decouple the archive cell-count from ``k`` (``n_cells``).

Reviewer's attribution arm: isolate "candidate WIDTH / best-of-K" from "behavioral
ARCHIVE". ``run_search(k=4, n_cells=1)`` runs the K>1 width branch (≈k proposals per
step) but with a SINGLE-cell, 1-bin archive — every proposal lands in cell 0 and the
per-cell strict ``>`` gate on that one cell IS the global strict gate (best-of-K, no
behavioral diversity). This is the "k1wide" control between greedy K=1 and full QD K=4.

Red lines (zero API, fakes mirror ``test_loop_*.py``):
  - BEHAVIOR-PRESERVING (critical): ``n_cells=None`` is byte-identical to the explicit
    current default ``(1 if k==1 else 16)`` for both k=1 and k=4 → the refactor is a no-op
    (same best_skill / best_score / history / n_occupied).
  - K1-WIDE semantics: k=4 + n_cells=1 → exactly 1 occupied cell, width (n_proposed >
    expensive_evals), and exactly eval_budget expensive evals (budget parity). Contrast:
    k=4 + n_cells=None may occupy >1 cell on the same spread-out producer.
  - K1-WIDE still goes through the K>1 branch (n_proposed > 0, unlike K=1 where it is 0).
"""
from __future__ import annotations

from sage.loop import CandidateProducer, run_search

# 16 candidates whose code lands in DISTINCT native cells (spans both descriptor axes),
# so a 16-cell archive occupies many cells but a 1-cell archive collapses to one. Mirrors
# the adaptive-bins fixture's (lines, n_ops) spread.
_COMBOS = [(40 + (i % 4) * 30, 1 + (i // 4) * 4) for i in range(16)]


def _code(lines: int, nops: int) -> str:
    ops = ["ws.cell(1, 1)"] * nops               # ".cell(" -> op-density signal
    return "\n".join(ops + ["x = 1"] * max(0, lines - nops))


def _spread_producer() -> CandidateProducer:
    """K>1 producer: each apply() yields a fresh distinct skill carrying its index, whose
    probe maps to a distinct native cell. Deterministic (index-driven), so two runs with
    identical settings produce identical histories — required by the behavior-preserving test."""
    n = {"i": 0}

    def propose(skill, *, step, target_cell=None, ledger=None, meta=""):
        return {"edits": [{"text": "+"}]}

    def apply(skill, patch):
        i = n["i"]
        n["i"] += 1
        return f"S|{i}"                            # fresh distinct skill carrying its index

    def score(skill):
        return 0.5 + 0.001 * int(skill.rsplit("|", 1)[-1])   # mild monotone, all distinct

    def probe(skill):
        lines, nops = _COMBOS[int(skill.rsplit("|", 1)[-1]) % 16]
        return [{"code": _code(lines, nops)}]

    return CandidateProducer(propose=propose, apply=apply, score=score, probe=probe)


def _width_producer() -> CandidateProducer:
    """K>1 producer where every proposal in a step is a FRESH distinct skill but maps to the
    SAME behavior point (constant b => one cell). Under QD this is where behavior-dedup bites
    (one survivor/step); under a beam (n_cells=1) all distinct skills are scored (skill-dedup
    only). The skill is always new (no cache-hit stall, budget fills cleanly)."""
    n = {"i": 0}

    def propose(skill, *, step, target_cell=None, ledger=None, meta=""):
        return {"edits": [{"text": "+"}]}

    def apply(skill, patch):
        i = n["i"]
        n["i"] += 1
        return f"W|{i}"                            # fresh distinct skill (no cache hit)

    def score(skill):
        return 0.5 + 0.001 * int(skill.rsplit("|", 1)[-1])

    def probe(skill):
        return [{"code": _code(60, 2)}]            # CONSTANT behavior => all proposals dedup together

    return CandidateProducer(propose=propose, apply=apply, score=score, probe=probe)


def _k1_producer() -> CandidateProducer:
    """K=1 producer: step-distinct candidates (no cache-hit stall), all reject vs a high
    baseline so the history is a clean run of rejects (deterministic for the no-op test)."""
    def propose(skill, *, step, target_cell=None, ledger=None, meta=""):
        return {"edits": [{"text": f".x{step}"}]}

    def apply(skill, patch):
        return skill + "".join(e["text"] for e in patch.get("edits", []))

    return CandidateProducer(propose=propose, apply=apply, score=lambda s: 0.1)


def _hist(res):
    """History as plain comparable tuples (step, action, cell, skill, score)."""
    return [(h.step, h.action, h.cell, h.candidate.skill, round(h.candidate.score, 9)) for h in res.history]


# ── BEHAVIOR-PRESERVING (CRITICAL): n_cells=None == the explicit current default ──────────

def test_behavior_preserving_k1_none_equals_explicit_default() -> None:
    """k=1: n_cells=None must be byte-identical to n_cells=1 (the current default)."""
    kw = dict(k=1, baseline_skill="B", baseline_score=0.9, eval_budget=4, num_epochs=2)
    none = run_search(producer=_k1_producer(), n_cells=None, **kw)
    explicit = run_search(producer=_k1_producer(), n_cells=1, **kw)   # 1 if k==1
    assert none.archive.best_skill == explicit.archive.best_skill
    assert none.best_score == explicit.best_score
    assert none.n_occupied == explicit.n_occupied
    assert _hist(none) == _hist(explicit)


def test_behavior_preserving_k4_none_equals_explicit_default() -> None:
    """k=4: n_cells=None must be byte-identical to n_cells=16 (the current default)."""
    kw = dict(k=4, baseline_skill="S|0", baseline_score=0.4, eval_budget=12,
              candidates_per_step=4, baseline_cell=0)
    none = run_search(producer=_spread_producer(), n_cells=None, **kw)
    explicit = run_search(producer=_spread_producer(), n_cells=16, **kw)   # 16 if k>1
    assert none.archive.best_skill == explicit.archive.best_skill
    assert none.best_score == explicit.best_score
    assert none.n_occupied == explicit.n_occupied
    assert _hist(none) == _hist(explicit)
    assert none.n_occupied > 1                       # sanity: the 16-cell default DOES spread


# ── K1-WIDE semantics: width WITHOUT a behavioral archive ────────────────────────────────

def test_k1wide_occupies_exactly_one_cell() -> None:
    res = run_search(k=4, n_cells=1, baseline_skill="S|0", baseline_score=0.4,
                     eval_budget=12, candidates_per_step=4, baseline_cell=0,
                     producer=_spread_producer())
    assert res.n_occupied == 1                       # single-cell archive collapses the spread


def test_k1wide_default_behavior_screen_dedups_width() -> None:
    """DEFAULT beam (behavior screen = the +5.9 deduped beam): the width producer (distinct
    skills, identical behavior) collapses to ~1 survivor/step => n_proposed > expensive_evals."""
    res = run_search(k=4, n_cells=1, baseline_skill="W|0", baseline_score=0.4,
                     eval_budget=12, candidates_per_step=4, baseline_cell=0,
                     producer=_width_producer())
    assert res.dedup_mode == "behavior"
    assert res.n_proposed > res.expensive_evals      # behavior screen dropped the collisions
    assert res.n_behavior_dedup_dropped > 0


def test_k1wide_hash_screen_restores_full_width() -> None:
    """beam_screen='hash' (pure beam) scores all distinct skills => full width, no behavior drops."""
    res = run_search(k=4, n_cells=1, baseline_skill="W|0", baseline_score=0.4,
                     eval_budget=12, candidates_per_step=4, baseline_cell=0,
                     producer=_width_producer(), beam_screen="hash")
    assert res.dedup_mode == "hash"
    assert res.n_behavior_dedup_dropped == 0
    assert len([h for h in res.history if h.step == 1]) == 4   # full width: all 4 scored in step 1


def test_k1wide_consumes_exactly_eval_budget() -> None:
    res = run_search(k=4, n_cells=1, baseline_skill="S|0", baseline_score=0.4,
                     eval_budget=12, candidates_per_step=4, baseline_cell=0,
                     producer=_spread_producer())
    assert res.expensive_evals == 12                 # budget parity with the other arms


def test_k4_without_n_cells_may_occupy_more_than_one_cell() -> None:
    """Contrast to the single-cell width arm: the SAME producer with the default 16-cell
    archive spreads across multiple cells — that is exactly the behavioral diversity the
    width control removes."""
    res = run_search(k=4, n_cells=None, baseline_skill="S|0", baseline_score=0.4,
                     eval_budget=12, candidates_per_step=4, baseline_cell=0,
                     producer=_spread_producer())
    assert res.n_occupied > 1


# ── K1-WIDE goes through the K>1 branch (not the inline K=1 path) ─────────────────────────

def test_k1wide_uses_k_gt_1_branch_unlike_k1() -> None:
    """K=1 never proposes a width batch (n_proposed stays 0); k1wide (k=4) does."""
    k1 = run_search(k=1, baseline_skill="B", baseline_score=0.9, eval_budget=4,
                    producer=_k1_producer())
    assert k1.n_proposed == 0                        # inline K=1 path: one candidate/step, not batched

    wide = run_search(k=4, n_cells=1, baseline_skill="S|0", baseline_score=0.4,
                      eval_budget=4, candidates_per_step=4, baseline_cell=0,
                      producer=_spread_producer())
    assert wide.n_proposed > 0                        # K>1 width branch: proposals are batched
