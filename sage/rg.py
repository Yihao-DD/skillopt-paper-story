"""RG-SkillOpt pure orchestration helpers (Reliability-Governed SkillOpt).

Zero-API building blocks the trainer's ``rg`` proposal mode composes:

- comp 2 evidence triage routing: ``triage_route`` / ``triage_keep`` over LLM
  failure labels. Only genuinely skill-addressable failures (skill_gap,
  format_error, validation_gap) become reflection evidence; execution_lapse is
  down-weighted; flaky / ill-posed failures (tool_timeout, ambiguous_task,
  data_issue) and any unknown label are excluded so they never get written into
  the skill body.
- comp 3 reflection consensus: ``edit_support_counts`` (each edit's 1/3, 2/3, 3/3
  support across the independent reflections) + ``consensus_edits`` (keep only
  edits supported by >= ``min_support``).
- comp 4 width policy: ``decide_proposal_width`` (upfront, n_sel-gated — below the
  reliability size floor never propose width) + ``govern_selection`` (per-step,
  reuses the reliability governor to decide whether to trust best-of-K or fall
  back to candidate-0).

The LLM steps themselves (triage classification, the 3x reflection calls) live in
the trainer; these helpers are the deterministic glue, so they are unit-tested.
"""
from __future__ import annotations

from collections.abc import Callable

# ── comp 2: evidence triage taxonomy ─────────────────────────────────────────
# Failure categories emitted by the LLM triage step over FAILED rollouts.
TRIAGE_KEEP = ("skill_gap", "format_error", "validation_gap")   # main reflection evidence
TRIAGE_DOWNWEIGHT = ("execution_lapse",)                        # included but down-weighted
TRIAGE_EXCLUDE = ("tool_timeout", "ambiguous_task", "data_issue")  # never enter the skill


def triage_route(labels: dict) -> dict:
    """Route triaged failure ids into ``keep`` / ``downweight`` / ``exclude``.

    ``labels``: ``{task_id: category}``. Any category that is not an explicit
    keep/downweight one (including unknown labels) is excluded — we never write an
    un-classifiable failure into the skill."""
    keep: set = set()
    downweight: set = set()
    exclude: set = set()
    for tid, label in labels.items():
        if label in TRIAGE_KEEP:
            keep.add(tid)
        elif label in TRIAGE_DOWNWEIGHT:
            downweight.add(tid)
        else:
            exclude.add(tid)
    return {"keep": keep, "downweight": downweight, "exclude": exclude}


def triage_keep(labels: dict) -> set:
    """Task ids whose failure is a genuine, skill-addressable gap (skill_gap /
    format_error / validation_gap) — the failures allowed to drive skill-body
    edits as the main reflection evidence."""
    return triage_route(labels)["keep"]


# ── comp 3: reflection consensus (>= min_support / N) ─────────────────────────

def edit_support_counts(patch_sets: list, *, key: Callable) -> list:
    """Per distinct edit signature, the ``(representative_edit, support_count)``
    where support = number of reflections containing it (a signature repeated
    within ONE reflection counts once). First-seen order. The trainer logs the
    count to record each edit's 1/3, 2/3, 3/3 support level."""
    rep: dict = {}
    support: dict = {}
    order: list = []
    for s in patch_sets:
        seen: set = set()
        for e in s:
            sig = key(e)
            if sig not in rep:
                rep[sig] = e
                support[sig] = 0
                order.append(sig)
            if sig not in seen:
                support[sig] += 1
                seen.add(sig)
    return [(rep[sig], support[sig]) for sig in order]


def consensus_edits(
    patch_sets: list,
    *,
    min_support: int = 2,
    key: Callable,
) -> list:
    """Keep one representative edit per signature supported by >= ``min_support``
    of the independent reflections (first-seen order). ``key(edit)`` is the
    signature used to match "the same edit" across reflections."""
    return [e for e, c in edit_support_counts(patch_sets, key=key) if c >= min_support]


# ── comp 4: width policy ──────────────────────────────────────────────────────

def decide_proposal_width(n_sel: int, *, min_n_sel: int = 30) -> int:
    """Upfront, benchmark-level proposal width. Below the reliability size floor
    (e.g. LiveMath D_sel=18) never propose width; otherwise propose K2 and let
    ``govern_selection`` decide per step whether to trust it."""
    return 1 if n_sel < min_n_sel else 2


def govern_selection(cand_results: dict, *, seed: int = 0, **gov_kwargs) -> bool:
    """Per-step post-propose governor: may we trust best-of-K over candidate-0?

    ``cand_results``: ``{candidate_id: [0/1 hard per D_sel item]}`` (shared item
    order). Returns True iff the D_sel reliably ranks the candidates (the
    reliability governor on this step's per-candidate per-item D_sel results).
    Never looks at D_test."""
    from sage.reliability import allow_width, reliability_metrics
    return allow_width(reliability_metrics(cand_results, seed=seed), **gov_kwargs)
