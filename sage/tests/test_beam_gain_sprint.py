"""Zero-API guarantees for the gain-sprint Beam-K arms.

Two new arms extend the guarded Beam-K block, varying ONLY the within-step
proposal/screen and nothing about the K=1 official path:

  arm1  k4-structured  : beam_proposal="structured" → each candidate k analyzes
                         the SAME shared rollout through a distinct ROLE lens
                         (BEAM_ROLES[k]) instead of seed-only diversity.
  arm2  k8-to-top4     : beam_screen="probe_topk" → cheap TRAIN-probe score screen
                         keeps the top `beam_screen_keep` of K before full sel-eval.

These tests pin the pure logic (role-prompt construction; top-k tie-break) and
guard the trainer wiring, all without any API/model call.
"""
import inspect

from skillopt.engine.trainer import BEAM_ROLES


# ── arm1: structured proposal roles ──────────────────────────────────────────

def test_beam_roles_are_four_distinct_named_lenses():
    # The user's spec: exactly these four revision lenses.
    assert len(BEAM_ROLES) == 4
    names = [r["name"] for r in BEAM_ROLES]
    assert len(set(names)) == 4, "role names must be distinct"
    joined = " ".join(names).lower()
    for kw in ("conservative", "failure", "aggressive", "generaliz"):
        assert kw in joined, f"missing role keyword {kw!r} in {names}"
    # Every role carries a non-empty steering suffix, all distinct.
    suffixes = [r["suffix"] for r in BEAM_ROLES]
    assert all(s.strip() for s in suffixes)
    assert len(set(suffixes)) == 4, "role suffixes must be distinct"


def test_structured_role_prompts_are_distinct_and_role_scoped():
    # Mirror the trainer's construction: base analyst prompt + role suffix, one
    # per candidate k. A regression that reused one role for all k (or dropped
    # the suffix) would collapse these to fewer than 4 distinct prompts.
    base_err = "BASE-ERROR-PROMPT"
    base_succ = "BASE-SUCCESS-PROMPT"
    beam_width = 4
    role_prompts = [
        {
            "name": BEAM_ROLES[k % len(BEAM_ROLES)]["name"],
            "error_system": base_err + BEAM_ROLES[k % len(BEAM_ROLES)]["suffix"],
            "success_system": base_succ + BEAM_ROLES[k % len(BEAM_ROLES)]["suffix"],
        }
        for k in range(beam_width)
    ]
    assert len({r["error_system"] for r in role_prompts}) == 4
    assert len({r["success_system"] for r in role_prompts}) == 4
    # Each candidate's prompt is base + its own role suffix (no cross-talk).
    for k in range(beam_width):
        assert role_prompts[k]["error_system"].startswith(base_err)
        assert role_prompts[k]["success_system"].startswith(base_succ)
        assert BEAM_ROLES[k]["suffix"] in role_prompts[k]["error_system"]


# ── arm2: probe_topk screen (8 → top-4) ──────────────────────────────────────

def _probe_topk_survivors(cands, keep):
    """Replicate trainer.py's probe_topk survivor selection exactly:
    top `keep` by probe_hard (ties → lowest k), survivors kept in proposal order.
    """
    keep = min(keep, len(cands))
    kept_ks = {
        c["k"] for c in sorted(cands, key=lambda c: (-c["probe_hard"], c["k"]))[:keep]
    }
    return [c for c in cands if c["k"] in kept_ks]


def _cands(hard_by_k):
    return [{"k": k, "probe_hard": h} for k, h in enumerate(hard_by_k)]


def test_probe_topk_keeps_highest_scoring_in_k_order():
    # 8 candidates; the four 0.8s (k=1,2,4,6) are the unambiguous top-4.
    cands = _cands([0.5, 0.8, 0.8, 0.3, 0.8, 0.6, 0.8, 0.1])
    survivors = _probe_topk_survivors(cands, keep=4)
    assert [c["k"] for c in survivors] == [1, 2, 4, 6]  # preserved k order


def test_probe_topk_tie_break_prefers_lowest_k():
    # k=0 wins outright; the keep-boundary tie at 0.5 (k=1,2,3,4) must resolve to
    # the LOWEST k's (1,2), matching the beam winner tie-break convention.
    cands = _cands([0.9, 0.5, 0.5, 0.5, 0.5])
    survivors = _probe_topk_survivors(cands, keep=3)
    assert [c["k"] for c in survivors] == [0, 1, 2]


def test_probe_topk_keep_ge_width_keeps_all():
    cands = _cands([0.1, 0.2, 0.3])
    assert [c["k"] for c in _probe_topk_survivors(cands, keep=8)] == [0, 1, 2]


# ── trainer wiring guards (regression: the arms must stay wired) ──────────────

def _trainer_src():
    return inspect.getsource(__import__("skillopt.engine.trainer", fromlist=["x"]))


def test_trainer_wires_structured_role_injection():
    src = _trainer_src()
    # structured mode builds per-candidate role prompts...
    assert 'beam_proposal == "structured"' in src
    assert "beam_role_prompts" in src
    # ...and _propose_one forwards them as the analyst system prompts.
    assert '"error_system"' in src and '"success_system"' in src
    assert "**_role_kwargs" in src


def test_trainer_has_probe_topk_screen():
    src = _trainer_src()
    assert 'beam_screen == "probe_topk"' in src
    # screens on TRAIN, never test; keeps top beam_screen_keep.
    assert "beam_train_env" in src and "beam_screen_keep" in src
