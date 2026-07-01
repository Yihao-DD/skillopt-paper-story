"""Behavior-preserving guarantee for the parallel Beam-K proposal loop.

The acceleration branch runs the K per-step proposal passes
(reflect -> merge -> rank -> apply) CONCURRENTLY via
``skillopt.engine.trainer._run_rollouts_parallel`` instead of serially. That is
only safe if the PARALLEL result is identical to the SERIAL result, which holds
iff:

  (a) each candidate is a pure function of k -- seed_k = f(k), it reads only the
      SHARED read-only rollout evidence, and writes only to its own beam_k{k}/
      dir (a property of the trainer worker `_propose_one`, reviewed separately);
  (b) the aggregation preserves k order and the winner tie-break is
      deterministic.

This test pins down (b): even under shuffled completion order and gate-score
ties, the ordered candidate list -- and therefore the FINAL SELECTED SKILL HASH
-- is identical serial vs parallel. It also asserts the trainer actually
dispatches the proposal loop through the parallel helper (so a regression back to
the serial `for k in range(beam_width)` loop fails this test).
"""
import inspect
import time

from skillopt.engine.trainer import _run_rollouts_parallel
from skillopt.utils import skill_hash

K = 6
# Gate scores with a TIE at the max (k=1,3,4 all 0.70) so the tie-break
# (mean gate_score, ties -> lowest k) must resolve to k=1 in both paths.
GATE = {0: 0.50, 1: 0.70, 2: 0.30, 3: 0.70, 4: 0.70, 5: 0.60}
NO_PATCH_K = 2  # this candidate "produces no patch" -> dropped (returns None)


def _make_propose():
    def propose(k):
        # Delay decreasing in k => completion order is ~reverse of k order,
        # proving the aggregation does NOT depend on which worker finishes first.
        time.sleep(0.02 * (K - k))
        if k == NO_PATCH_K:
            return None
        skill = f"# candidate {k}\n" + "edit-" * (k + 1) + "\n"  # deterministic in k
        return {"k": k, "skill": skill, "hash": skill_hash(skill), "gate_score": GATE[k]}

    return propose


def _winner(cands):
    # Mirrors trainer.py: best survivor = mean gate_score, ties -> lowest k.
    return min(cands, key=lambda c: (-c["gate_score"], c["k"]))


def test_parallel_proposal_preserves_order_and_final_hash():
    propose = _make_propose()
    serial = [c for c in (propose(k) for k in range(K)) if c is not None]
    parallel = [c for c in _run_rollouts_parallel(list(range(K)), propose) if c is not None]

    # k order preserved; the no-patch candidate (k=2) dropped in both paths.
    assert [c["k"] for c in parallel] == [c["k"] for c in serial] == [0, 1, 3, 4, 5]
    assert [c["hash"] for c in parallel] == [c["hash"] for c in serial]

    # THE REQUIREMENT: identical final selected skill hash, serial vs parallel.
    assert _winner(parallel)["hash"] == _winner(serial)["hash"]
    # ...resolved by the deterministic tie-break to the lowest-k 0.70 (k=1).
    assert _winner(parallel)["k"] == 1


def test_parallel_proposal_all_no_patch_is_empty():
    def propose_none(_k):
        return None

    out = _run_rollouts_parallel(list(range(4)), propose_none)
    assert out == [None, None, None, None]
    assert [c for c in out if c is not None] == []


def test_trainer_dispatches_proposal_through_parallel_helper():
    # Regression guard: the DEFAULT (seed/structured) proposal loop must go
    # through the parallel helper, not a serial reflect/merge/rank/apply loop.
    # (beam_proposal='adaptive' adds an INTENTIONAL sequential path — candidate 1
    # depends on candidate 0 — but the parallel dispatch below stays the default.)
    src = inspect.getsource(__import__("skillopt.engine.trainer", fromlist=["x"]))
    assert "def _propose_one(k, extra_suffix=None, evidence_k=None):" in src
    assert "_run_rollouts_parallel(list(range(beam_width)), _propose_one)" in src
