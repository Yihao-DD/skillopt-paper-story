"""Lineage / causal-event logging (pure instrumentation, zero API).

The ``events=`` channel on :func:`~sage.loop.run_search` appends ONE dict per scored
candidate so a post-hoc walk (``tools/stepping_stone_report.py``) can ask whether
QD's final global-best skill descends from an ancestor that GREEDY WOULD HAVE
REJECTED (a stepping stone). These tests pin two things:

  1. BEHAVIOR PRESERVATION (the red line): logging must not change the search. The
     same fake producer + args, run once with ``events=None`` and once with
     ``events=[]``, must yield byte-identical archive/history outcomes.
  2. FIELD CORRECTNESS: ``would_greedy_accept`` / ``became_global_best`` /
     ``qd_action`` / parent↔candidate hash linkage match a known scripted sequence,
     including the stepping-stone signal (a candidate scoring BELOW the global best
     accepted into an empty cell → would_greedy_accept False, qd_action
     "accept_new_cell").
"""
from __future__ import annotations

from dataclasses import dataclass, field

from sage.ledger import skill_fingerprint
from sage.loop import CandidateProducer, run_search


# ── Behavior tags: distinct probe code → distinct descriptor cells (uniform grid).
HI = "ws.cell(1, 1)\nws.cell(2, 1)\nws.cell(3, 1)\n"  # high op-density → cell 3
LO = "x = 1\ny = 2\nz = 3\nw = 4\n"                    # ~0 op-density   → cell 0


@dataclass
class ScriptedProducer:
    """Deterministic K>1 producer driven by an explicit (tag, score) script.

    ``apply`` walks the script in order, producing a DISTINCT skill per call whose
    suffix encodes its behavior tag (``A`` = HI cell, ``B`` = LO cell) so the probe
    is a pure function of the skill. ``score`` returns the scripted score for that
    same call. With ``candidates_per_step=1`` exactly one scripted candidate is
    scored per step, so the event stream is fully predictable.
    """

    script: list[tuple[str, float]]   # [(tag in {"A","B"}, score), ...]
    _i: int = field(default=0)

    def propose(self, skill, *, step, target_cell=None, ledger=None):
        return {"edits": [{"text": f".s{step}"}]}

    def apply(self, skill, patch):
        tag, _score = self.script[min(self._i, len(self.script) - 1)]
        i = self._i
        self._i += 1
        return f"{skill}->{i}{tag}"   # distinct text + behavior tag suffix

    def score(self, skill):
        # Score keyed off the suffix tag set when this skill was produced.
        for j in range(len(self.script) - 1, -1, -1):
            tag, sc = self.script[j]
            if skill.endswith(f"{j}{tag}"):
                return sc
        return self.script[-1][1]

    def probe(self, skill):
        return [{"code": HI if skill.rstrip().endswith("A") else LO}]

    def as_producer(self) -> CandidateProducer:
        return CandidateProducer(propose=self.propose, apply=self.apply,
                                 score=self.score, probe=self.probe)


def _flat_scores_producer(scores: list[float]) -> CandidateProducer:
    """K=1-friendly producer: step-distinct skills, scripted scores in call order."""
    calls = {"i": 0}

    def propose(skill, *, step, target_cell=None, ledger=None):
        return {"edits": [{"text": f".x{step}"}]}   # step-distinct → no cache stall

    def apply(skill, patch):
        return skill + "".join(e["text"] for e in patch.get("edits", []))

    def score(skill):
        s = scores[min(calls["i"], len(scores) - 1)]
        calls["i"] += 1
        return s

    return CandidateProducer(propose=propose, apply=apply, score=score)


# ──────────────────────────────────────────────────────────────────────────────
# 1. BEHAVIOR-PRESERVING (CRITICAL): events=None vs events=[] are search-identical.
# ──────────────────────────────────────────────────────────────────────────────
def test_logging_does_not_change_search_k_gt_1() -> None:
    script = [("B", 0.40), ("A", 0.90), ("B", 0.45), ("A", 0.95), ("B", 0.30), ("A", 0.70)]

    def make():
        return ScriptedProducer(list(script)).as_producer()

    common = dict(k=16, baseline_skill="BASE", baseline_score=0.50, eval_budget=6,
                  baseline_cell=3, candidates_per_step=1)
    r_off = run_search(producer=make(), events=None, **common)
    captured: list[dict] = []
    r_on = run_search(producer=make(), events=captured, **common)

    # Search outcomes must be byte-identical with and without instrumentation.
    assert r_off.archive.best_skill == r_on.archive.best_skill
    assert r_off.archive.best_score == r_on.archive.best_score
    assert len(r_off.history) == len(r_on.history)
    assert r_off.n_occupied == r_on.n_occupied
    assert [(h.step, h.action, h.cell) for h in r_off.history] == \
           [(h.step, h.action, h.cell) for h in r_on.history]
    # And the events list got exactly one entry per scored candidate.
    assert len(captured) == len(r_on.history)


def test_logging_does_not_change_search_k1() -> None:
    scores = [0.40, 0.60, 0.55, 0.70]
    common = dict(k=1, baseline_skill="BASE", baseline_score=0.50, eval_budget=len(scores))
    r_off = run_search(producer=_flat_scores_producer(list(scores)), events=None, **common)
    captured: list[dict] = []
    r_on = run_search(producer=_flat_scores_producer(list(scores)), events=captured, **common)

    assert r_off.archive.best_skill == r_on.archive.best_skill
    assert r_off.archive.best_score == r_on.archive.best_score
    assert r_off.n_occupied == r_on.n_occupied == 1
    assert [(h.step, h.action) for h in r_off.history] == [(h.step, h.action) for h in r_on.history]
    assert len(captured) == len(r_on.history)


# ──────────────────────────────────────────────────────────────────────────────
# 2. FIELD CORRECTNESS — known scripted sequence (incl. stepping-stone signal).
# ──────────────────────────────────────────────────────────────────────────────
def test_field_correctness_and_stepping_stone_signal_k_gt_1() -> None:
    # Baseline seeded in cell 3 (HI) at 0.50. Script, one candidate per step:
    #   step1: B,0.40 → cell 0 EMPTY, 0.40 < gbs 0.50 → accept_new_cell, NOT greedy-accept
    #          (THE STEPPING STONE: below global best but accepted into a fresh cell)
    #   step2: A,0.95 → cell 3 occupied(0.50), 0.95 > 0.50 → accept_replace, greedy-accept,
    #          became_global_best
    #   step3: B,0.45 → cell 0 occupied(0.40), 0.45 > 0.40 accept but 0.45 < gbs 0.95 →
    #          accept_replace, NOT greedy-accept, NOT global best
    #   step4: A,0.70 → cell 3 occupied(0.95), 0.70 < 0.95 → reject
    script = [("B", 0.40), ("A", 0.95), ("B", 0.45), ("A", 0.70)]
    events: list[dict] = []
    res = run_search(k=16, baseline_skill="BASE", baseline_score=0.50, eval_budget=4,
                     producer=ScriptedProducer(list(script)).as_producer(),
                     baseline_cell=3, candidates_per_step=1, events=events)

    assert res.expensive_evals == 4
    assert len(events) == 4
    e1, e2, e3, e4 = events

    # step1 — the stepping stone.
    assert e1["candidate_cell"] == 0
    assert e1["cell_elite_score_before"] is None           # empty cell
    assert e1["global_best_score_before"] == 0.50
    assert e1["would_greedy_accept"] is False              # 0.40 !> 0.50
    assert e1["qd_action"] == "accept_new_cell"
    assert e1["became_global_best"] is False

    # step2 — strict new global best (greedy would also take it).
    assert e2["candidate_cell"] == 3
    assert e2["cell_elite_score_before"] == 0.50
    assert e2["global_best_score_before"] == 0.50
    assert e2["would_greedy_accept"] is True
    assert e2["qd_action"] == "accept_replace"
    assert e2["became_global_best"] is True

    # step3 — replaces its cell elite but below the (now 0.95) global best.
    assert e3["candidate_cell"] == 0
    assert e3["cell_elite_score_before"] == 0.40
    assert e3["global_best_score_before"] == 0.95
    assert e3["would_greedy_accept"] is False              # 0.45 !> 0.95
    assert e3["qd_action"] == "accept_replace"
    assert e3["became_global_best"] is False

    # step4 — rejected.
    assert e4["qd_action"] == "reject"
    assert e4["would_greedy_accept"] is False
    assert e4["became_global_best"] is False

    # Parent↔candidate hash linkage: every parent the baseline produced from is BASE,
    # and step2's parent (cell 3 elite at the time) is the baseline skill itself.
    assert e1["parent_hash"] == skill_fingerprint("BASE")
    assert e2["candidate_hash"] == skill_fingerprint("BASE->1A")
    assert e1["candidate_hash"] != e1["parent_hash"]
    # Behavior vector is rounded and recorded.
    assert e1["behavior_vector"] == [round(0.021367521367521368, 6), 0.0]


def test_k1_events_have_proposal_index_zero_and_greedy_equiv() -> None:
    # At K=1 every accept is a strict new global best, so would_greedy_accept must
    # track became_global_best exactly, qd_action is accept_replace/reject (cell 0 is
    # never empty after baseline), and proposal_index is always 0.
    scores = [0.40, 0.60, 0.55, 0.70]   # vs baseline 0.50: rej, acc, rej, acc
    events: list[dict] = []
    res = run_search(k=1, baseline_skill="BASE", baseline_score=0.50, eval_budget=4,
                     producer=_flat_scores_producer(list(scores)), events=events)

    assert len(events) == 4
    assert all(ev["proposal_index"] == 0 for ev in events)
    assert all(ev["arm"] == "K=1" for ev in events)
    assert all(ev["candidate_cell"] == 0 for ev in events)
    # K=1 cell 0 always occupied (baseline) → never accept_new_cell.
    assert all(ev["qd_action"] in ("accept_replace", "reject") for ev in events)
    for ev in events:
        # greedy gate == archive accept at K=1: accepted iff strictly beat global best.
        accepted = ev["qd_action"].startswith("accept")
        assert ev["became_global_best"] == (accepted and ev["would_greedy_accept"])
    # Specifically: 0.40 rej, 0.60 acc(gb), 0.55 rej (vs 0.60), 0.70 acc(gb).
    assert [ev["qd_action"] for ev in events] == ["reject", "accept_replace", "reject", "accept_replace"]
    assert [ev["became_global_best"] for ev in events] == [False, True, False, True]
