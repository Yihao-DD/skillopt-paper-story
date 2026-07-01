"""Integrated SAGE search loop (T008 / REORG S4–S7).

Threads ONE frozen baseline, ONE shared :class:`~sage.budget.EvalCounter`
(equal expensive-eval budget — BRIEF §4 red line), and ONE cosine edit-budget
schedule through both arms:

  K=1  → single-cell :class:`~sage.archive.Archive` == SkillOpt (regression C0,
         ADR-0001): every accept is a new best, parent == best == current.
  K>1  → archive: a UCB rule (``sage.scheduler.choose_parent_cell``) picks the
         parent cell; each candidate's *trajectory* descriptor (ADR-0006, never
         skill text) picks a target cell; behavior-duplicate candidates are
         dropped BEFORE the expensive eval (``sage.budget.deduplicate_by_behavior``)
         so the budget buys distinct behaviors; per-cell strict ``>`` gate.

The per-candidate pipeline reuses SkillOpt's pure helpers — cosine ``edit_budget``
(``optimizer.scheduler``) → ``rank_and_select`` (``optimizer.clip``; deterministic,
zero-API when the edit pool is within budget) → gate via :class:`Archive`
(== ``evaluation.gate``). It is split into a cheap propose stage
(:func:`_propose_candidate`) and an expensive, counted score stage
(:func:`_score_proposed`) so K>1 can dedup between the two.

The model/env is INJECTED via :class:`CandidateProducer` so the loop runs with
zero API in tests; the production adapter (later) wires the four callables to
SkillOpt's rollout / reflect / apply / eval.

Equal-budget invariant: ``run_search`` is driven by ``eval_budget`` and stops the
instant the shared counter reaches it, so K=1 and K>1 consume the *same* number
of expensive evaluations regardless of candidates-per-step or dedup.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

from skillopt.optimizer.scheduler import build_scheduler  # pure (math only)

from sage.archive import Archive
from sage.budget import BehaviorCandidate, EvalCounter, deduplicate_by_behavior
from sage.descriptor import CellGrid, descriptor
from sage.ledger import LedgerEntry, RejectionLedger, skill_fingerprint
from sage.scheduler import choose_parent_cell

Patch = dict
Traj = dict


def _default_rank_and_select(skill: str, patch: Patch, *, max_edits: int, update_mode: str = "patch") -> Patch:
    """Lazy wrapper over SkillOpt's ``rank_and_select`` (imports the model layer
    only when actually called, keeping ``import sage.loop`` model-free)."""
    from skillopt.optimizer.clip import rank_and_select

    return rank_and_select(skill, patch, max_edits, update_mode=update_mode)


def _patch_summary(patch: Patch | None) -> str:
    """Compact, schema-agnostic summary of the tried direction (ledger headline)."""
    edits = (patch or {}).get("edits", []) or []
    parts = []
    for e in edits[:2]:
        if isinstance(e, dict):
            text = e.get("text") or e.get("code") or " ".join(str(v) for v in e.values())
        else:
            text = e
        parts.append(str(text)[:60])
    out = "; ".join(parts)
    if len(edits) > 2:
        out += f"; …(+{len(edits) - 2})"
    return out


def _lineage_event(
    *,
    arm: str,
    epoch: int,
    step: int,
    proposal_index: int,
    parent_skill: str,
    parent_cell: int,
    parent_score: float,
    pc: "ProposedCandidate",
    score: float,
    accepted: bool,
    global_best_score_before: float,
    cell_elite_score_before: float | None,
) -> dict:
    """Build ONE causal/lineage event per scored candidate (pure instrumentation).

    Records the (parent → candidate) edge, the BEFORE-update incumbent context, and
    the counterfactual ``would_greedy_accept`` (== SkillOpt's strict global-best gate)
    so a post-hoc walk can ask whether QD's final best descends from an ancestor that
    greedy would have rejected (a stepping stone). Computes NOTHING that touches the
    search — it only reads values the loop already has and the archive snapshot taken
    BEFORE ``archive.update`` (see the two call sites). ``became_global_best`` is true
    only when this candidate was both accepted AND strictly beat the prior global best.
    """
    return {
        "arm": arm,
        "epoch": epoch,
        "step": step,
        "proposal_index": proposal_index,
        "parent_hash": skill_fingerprint(parent_skill),
        "parent_cell": parent_cell,
        "parent_score": parent_score,
        "parent_is_global_best": abs(parent_score - global_best_score_before) < 1e-12,
        "candidate_hash": skill_fingerprint(pc.skill),
        "candidate_score": score,
        "candidate_cell": pc.cell,
        "target_cell": pc.parent_cell,
        "behavior_vector": [round(x, 6) for x in pc.b],
        "global_best_score_before": global_best_score_before,
        "cell_elite_score_before": cell_elite_score_before,
        "would_greedy_accept": bool(score > global_best_score_before),
        "qd_action": (
            "accept_new_cell"
            if (accepted and cell_elite_score_before is None)
            else ("accept_replace" if accepted else "reject")
        ),
        "became_global_best": bool(accepted and score > global_best_score_before),
        "edit_budget": pc.edit_budget,
        "n_edits": pc.n_edits,
        "skill_token_count": len(pc.skill.split()),
    }


@dataclass
class CandidateProducer:
    """Injected model/env contract (production = SkillOpt adapter; tests = fakes).

    All scores are in *metric space* (already projected to hard / soft / mixed),
    matching :func:`skillopt.evaluation.gate.evaluate_gate`'s ``current_score``.
    """

    propose: Callable[..., Patch]          # (skill, *, step, target_cell) -> patch {edits:[...]}
    apply: Callable[[str, Patch], str]     # (skill, selected_patch) -> new skill
    score: Callable[[str], float]          # (skill) -> selection-set metric score
    probe: Optional[Callable[[str], list[Traj]]] = None   # (skill) -> probe trajs; K>1 only
    rank_and_select: Callable[..., Patch] = _default_rank_and_select
    # Epoch-wise slow update (原文 §3.6); both None => no slow update (flat loop).
    slow_update: Optional[Callable[[str, str], str]] = None   # (prev_epoch_skill, curr_best) -> guidance
    apply_slow: Optional[Callable[[str, str], str]] = None    # (skill, guidance) -> skill+guidance
    # Epoch-wise optimizer meta skill (原文 §3.6, 缺口 2); None => off. Accumulates across
    # epochs and is threaded to propose; does NOT modify the skill document (unlike slow).
    meta_update: Optional[Callable[[str, str, str], str]] = None  # (prev_epoch_skill, curr_best, prev_meta) -> new_meta


@dataclass(frozen=True)
class ProposedCandidate:
    """A candidate after the cheap pipeline (propose → rank_and_select → apply →
    descriptor), before the expensive selection-set score."""

    skill: str
    b: tuple[float, ...]
    cell: int
    edit_budget: int
    n_edits: int
    parent_cell: int
    patch: Patch | None = None   # the selected patch (RCV ledger records the direction)


@dataclass(frozen=True)
class CandidateResult:
    skill: str
    score: float
    edit_budget: int
    n_edits: int
    cell: int
    b: tuple[float, ...]


@dataclass(frozen=True)
class StepRecord:
    step: int
    action: str          # Archive.update action: "accept" | "reject"
    cell: int
    candidate: CandidateResult


@dataclass
class SearchResult:
    arm: str
    archive: Archive
    counter: EvalCounter
    history: list[StepRecord] = field(default_factory=list)
    n_proposed: int = 0          # cheap proposals generated (>= expensive_evals when dedup fires)
    cross_cell_pickups: int = 0  # accepted candidates whose target cell != parent cell
    precheck_skips: int = 0      # RCV pre_check skipped candidates (never spent budget)
    n_hash_dedup_dropped: int = 0      # proposals dropped pre-score as identical-skill duplicates (both modes)
    n_behavior_dedup_dropped: int = 0  # proposals dropped pre-score by behavior-dedup (QD only; 0 in beam)
    dedup_mode: str = "none"           # "skill_hash" (beam, grid_cells==1) | "behavior" (QD) | "none" (K=1)
    ledger: RejectionLedger | None = None  # RCV outcome record (None when off / K=1)

    @property
    def n_occupied(self) -> int:
        return len(self.archive.occupied_cells())

    @property
    def n_dedup_dropped(self) -> int:
        """Total proposals dropped before scoring (hash + behavior) — back-compat sum."""
        return self.n_hash_dedup_dropped + self.n_behavior_dedup_dropped

    @property
    def expensive_evals(self) -> int:
        return self.counter.expensive_evals

    @property
    def best_score(self) -> float:
        return self.archive.best_score

    @property
    def edit_budgets(self) -> list[int]:
        return [r.candidate.edit_budget for r in self.history]


def _propose_candidate(
    skill: str,
    *,
    parent_cell: int,
    edit_budget: int,
    producer: CandidateProducer,
    k: int,
    step: int,
    target_cell: int | None = None,
    update_mode: str = "patch",
    ledger: RejectionLedger | None = None,
    meta: str = "",
    grid: "CellGrid | None" = None,
) -> ProposedCandidate:
    """Cheap stage: propose → ``rank_and_select`` (to ``edit_budget``) → apply →
    behavior cell (K>1). No expensive eval here. ``ledger`` (rejected buffer, 缺口 3)
    and ``meta`` (optimizer memory, 缺口 2) are forwarded to ``propose`` only when
    active, so producers that don't consume them keep a minimal contract. ``grid``
    (task #11) bins the K>1 cell via a calibrated :class:`CellGrid` when provided
    (else the fixed cell_of grid)."""
    kw: dict = {"step": step, "target_cell": target_cell}
    if ledger is not None:
        kw["ledger"] = ledger
    if meta:
        kw["meta"] = meta
    patch = producer.propose(skill, **kw)
    selected = producer.rank_and_select(skill, patch, max_edits=edit_budget, update_mode=update_mode)
    cand_skill = producer.apply(skill, selected)
    if k == 1 or producer.probe is None:
        b: tuple[float, ...] = (0.0, 0.0)
        cell = 0
    else:
        d = descriptor(producer.probe(cand_skill))
        b = d.b
        cell = grid.cell_of(b) if grid is not None else d.cell
    return ProposedCandidate(
        skill=cand_skill, b=tuple(b), cell=cell, edit_budget=edit_budget,
        n_edits=len(selected.get("edits", [])), parent_cell=parent_cell,
        patch=selected,
    )


def _score_proposed(pc: ProposedCandidate, *, producer: CandidateProducer, counter: EvalCounter, selection_size: int) -> float:
    """Expensive stage: counted on the shared counter (cache-hit on identical skill)."""
    bc = BehaviorCandidate(skill=pc.skill, b=pc.b, cell=pc.cell)
    scores = counter.evaluate_expensive([bc], selection_size, scorer=lambda c: producer.score(c.skill))
    return scores[bc.skill_hash]


def produce_and_score_candidate(
    skill: str,
    *,
    edit_budget: int,
    producer: CandidateProducer,
    counter: EvalCounter,
    k: int,
    step: int,
    selection_size: int = 1,
    target_cell: int | None = None,
    update_mode: str = "patch",
) -> CandidateResult:
    """One candidate: cheap propose + expensive score.

    LOW-LEVEL primitive: it does NOT maintain the epoch-local rejected buffer (缺口 3)
    or the optimizer meta skill (缺口 2) — ``run_search`` inlines the K=1 path so it can
    thread both. Use this only for a single isolated propose+score; for the faithful
    search loop call ``run_search``.
    """
    pc = _propose_candidate(skill, parent_cell=0, edit_budget=edit_budget, producer=producer,
                            k=k, step=step, target_cell=target_cell, update_mode=update_mode)
    score = _score_proposed(pc, producer=producer, counter=counter, selection_size=selection_size)
    return CandidateResult(skill=pc.skill, score=score, edit_budget=pc.edit_budget,
                           n_edits=pc.n_edits, cell=pc.cell, b=pc.b)


def _select_parent_cell(archive: Archive, cell_visits: dict[int, int], *, gamma: float, beta: float) -> int:
    """UCB over occupied cells: predicted_gain = cell elite score, exploration by
    visit count (``sage.scheduler.choose_parent_cell``)."""
    stats = {
        c: {"predicted_gain": archive.elite(c).score, "eval_count": cell_visits.get(c, 0), "novelty": 0.0}
        for c in archive.occupied_cells()
    }
    return choose_parent_cell(stats, gamma=gamma, beta=beta)


def run_search(
    *,
    k: int,
    baseline_skill: str,
    baseline_score: float,
    eval_budget: int,
    producer: CandidateProducer,
    counter: EvalCounter | None = None,
    max_lr: int = 4,
    min_lr: int = 2,
    candidates_per_step: int | None = None,
    selection_size: int = 1,
    update_mode: str = "patch",
    baseline_cell: int = 0,
    dedup_epsilon: float = 0.0,
    parent_gamma: float = 0.1,
    parent_beta: float = 0.1,
    use_ledger: bool = False,
    pre_check: Optional[Callable[[ProposedCandidate, RejectionLedger], bool]] = None,
    num_epochs: int = 1,
    adaptive_bins: bool = False,
    warmup_evals: int | None = None,
    baseline_b: tuple[float, float] | None = None,
    events: list | None = None,
    n_cells: int | None = None,
    beam_screen: str = "behavior",   # beam (grid_cells==1) candidate screen: behavior | hash | none
) -> SearchResult:
    """Run one arm until the shared counter spends ``eval_budget`` expensive evals.

    Both arms called with the same ``eval_budget`` consume exactly that many
    expensive evaluations (equal-budget red line). The cosine schedule anneals the
    edit budget over this arm's step horizon (``eval_budget // cps``).

    Rejected buffer (缺口 3, 原文 §3.5): an epoch-local
    :class:`~sage.ledger.RejectionLedger` is maintained for BOTH arms by default and
    forwarded to ``producer.propose`` as ``ledger=`` so the optimizer can avoid
    already-failed directions. It resets each epoch (原文 trainer step_buffer) and
    only changes propose INPUT — never the gate — so K=1 stays decision-equivalent
    to SkillOpt (gate parity: ``test_k1_reduces_to_skillopt``); the paper's K=1 has
    a buffer too, so threading it is *more* faithful, not less.

    RCV (ADR-0007): ``use_ledger=True`` (K>1 only) additionally EXPOSES that buffer
    as ``res.ledger`` for analysis and enables ``pre_check(pc, ledger) -> bool`` to
    veto a candidate BEFORE the expensive eval (False = skip; fail-open on
    exceptions; a step never skips ALL survivors, so the equal budget always fills).
    K=1 ignores the RCV flags (``res.ledger`` stays None) but still gets the buffer.

    Width control (``n_cells``): the behavioral archive's cell count is normally
    derived from ``k`` (1 for K=1, 16 for K>1). ``n_cells`` decouples that knob so
    an arm can have width (K>1 → multiple proposals/step) WITHOUT a behavioral
    archive: ``run_search(k=4, n_cells=1)`` runs the K>1 width branch but with a
    single-cell, 1-bin archive — every proposal lands in cell 0 and the per-cell
    strict ``>`` gate on that one cell IS the global strict gate (best-of-K, no
    behavioral diversity). This isolates "candidate width / best-of-K" from
    "behavioral archive" for QD attribution. ``n_cells=None`` (default) is exactly
    the prior behavior (every line below is byte-identical), so existing arms are
    unaffected.
    """
    if eval_budget < 1:
        raise ValueError("eval_budget must be >= 1")
    if beam_screen not in ("behavior", "hash", "none"):
        raise ValueError(f"beam_screen must be behavior|hash|none, got {beam_screen!r}")
    if k > 1 and pre_check is not None and not use_ledger:
        raise ValueError("pre_check requires use_ledger=True (it vets against the ledger)")
    counter = counter if counter is not None else EvalCounter()
    cps = candidates_per_step if candidates_per_step is not None else (1 if k == 1 else k)
    # K=1 == single-cell SkillOpt; K>1 = full descriptor grid (nbins=4 -> 16). ``n_cells``
    # overrides this knob (width control): n_cells=1 + k>1 => width branch, no archive.
    grid_cells = n_cells if n_cells is not None else (1 if k == 1 else 16)
    total_steps = max(1, eval_budget // cps)
    scheduler = build_scheduler("cosine", max_lr=max_lr, min_lr=min_lr, total_steps=total_steps)
    archive = Archive(k=grid_cells, baseline_skill=baseline_skill, baseline_score=baseline_score, baseline_cell=baseline_cell)
    # 缺口 3 (原文 §3.5): epoch-local rejected buffer, created per epoch below — BOTH arms.
    # res.ledger stays the RCV artifact (None unless use_ledger & K>1) so faithful runs keep it off.
    result = SearchResult(arm=("K=1" if k == 1 else f"K={k}"), archive=archive, counter=counter, ledger=None)
    result.dedup_mode = "none" if k == 1 else (beam_screen if grid_cells == 1 else "behavior")
    expose_ledger = use_ledger and k > 1
    cell_visits: dict[int, int] = {}

    # 自适应 binning (task #11): K>1 calibrates a frozen quantile CellGrid from the
    # first `warmup_evals` candidates' behavior points (= normal evals, NO extra spend
    # → equal-budget red line intact), re-bins the archive once, then bins by it. The
    # task-calibrated [0,1] grid collapses a narrow search band to ~2-4 cells; this
    # restores ~13 (offline-validated). K=1 and adaptive_bins=False keep the uniform
    # grid == native cell_of (back-compat red line).
    grid = CellGrid.uniform(nbins=(1 if grid_cells == 1 else 4))
    adaptive_active = adaptive_bins and k > 1 and grid_cells > 1 and baseline_b is not None
    calibrated = not adaptive_active
    warmup_bs: list = []
    warmup_target = warmup_evals if warmup_evals is not None else max(1, eval_budget // 3)
    # Calibrate WITHIN epoch 0, before any epoch-boundary slow force_set mutates elites
    # (which would leave elite_b's b stale for the re-bin). Cap to one epoch's budget.
    warmup_target = min(warmup_target, max(1, eval_budget // num_epochs))
    elite_b: dict[int, tuple] = {int(baseline_cell): baseline_b} if adaptive_active else {}

    step = 0
    max_steps = eval_budget * 4 + 16  # hard cap: avoid an infinite loop if the producer can't make new candidates
    per_epoch = max(1, eval_budget // num_epochs)
    active_meta = ""  # 缺口 2: optimizer memory, threaded to propose, refreshed each epoch boundary
    # RCV (use_ledger & K>1) accumulates across epochs into ONE exposed ledger (its original
    # whole-run semantics); the faithful buffer below stays epoch-local (reset each epoch).
    rcv_ledger = RejectionLedger() if expose_ledger else None
    if rcv_ledger is not None:
        result.ledger = rcv_ledger

    for epoch in range(num_epochs):
        # Slow update (原文 §3.6) compares this epoch's STARTING skill vs its end-of-epoch best.
        epoch_start_skill = archive.best_skill if archive.occupied_cells() else baseline_skill
        # 缺口 3: rejected buffer is epoch-local (原文 trainer.py:954 resets step_buffer each epoch);
        # under RCV it IS the single accumulating ledger so res.ledger keeps every epoch's outcomes.
        buffer = rcv_ledger if rcv_ledger is not None else RejectionLedger()
        epoch_target = eval_budget if epoch == num_epochs - 1 else min(eval_budget, (epoch + 1) * per_epoch)
        stalls = 0
        while counter.expensive_evals < epoch_target and step < max_steps:
            before = counter.expensive_evals
            step += 1
            edit_budget = scheduler.step()

            if k == 1:
                # parent == best == current (ADR-0001); one candidate per step.
                # Inlined (not produce_and_score_candidate) so the epoch buffer is threaded
                # to propose and appended after the gate — 缺口 3, faithful to SkillOpt K=1.
                parent_skill, parent_score = archive.best_skill, archive.best_score
                pc = _propose_candidate(parent_skill, parent_cell=0, edit_budget=edit_budget,
                                        producer=producer, k=k, step=step, update_mode=update_mode,
                                        ledger=buffer, meta=active_meta)
                score = _score_proposed(pc, producer=producer, counter=counter, selection_size=selection_size)
                # Lineage snapshot (pure reads, BEFORE the update) — task: causal-event log.
                gbs_before = archive.best_score          # incumbent greedy would compare against
                cell_elite_before = (archive.elite(pc.cell).score
                                     if pc.cell in archive.occupied_cells() else None)
                upd = archive.update(pc.skill, score, step=step, cell=pc.cell)
                cr = CandidateResult(skill=pc.skill, score=score, edit_budget=pc.edit_budget,
                                     n_edits=pc.n_edits, cell=pc.cell, b=pc.b)
                result.history.append(StepRecord(step=step, action=upd.action, cell=upd.cell, candidate=cr))
                if events is not None:
                    events.append(_lineage_event(
                        arm=result.arm, epoch=epoch, step=step, proposal_index=0,
                        parent_skill=parent_skill, parent_cell=0, parent_score=parent_score,
                        pc=pc, score=score, accepted=(upd.action == "accept"),
                        global_best_score_before=gbs_before, cell_elite_score_before=cell_elite_before))
                buffer.append(LedgerEntry(
                    step=step, action=upd.action, score=score, parent_score=parent_score,
                    cell=pc.cell, parent_cell=0, b=pc.b, n_edits=pc.n_edits,
                    edits_summary=_patch_summary(pc.patch),
                    parent_hash=skill_fingerprint(parent_skill), cand_hash=skill_fingerprint(pc.skill),
                ))
            else:
                parent_cell = _select_parent_cell(archive, cell_visits, gamma=parent_gamma, beta=parent_beta)
                cell_visits[parent_cell] = cell_visits.get(parent_cell, 0) + 1
                parent_elite = archive.elite(parent_cell)
                parent, parent_score = parent_elite.skill, parent_elite.score
                proposals = [
                    _propose_candidate(parent, parent_cell=parent_cell, edit_budget=edit_budget,
                                       producer=producer, k=k, step=step, update_mode=update_mode,
                                       ledger=buffer, meta=active_meta, grid=grid)
                    for _ in range(cps)
                ]
                result.n_proposed += len(proposals)
                by_skill = {p.skill: p for p in proposals}
                bcs = [BehaviorCandidate(skill=p.skill, b=p.b, cell=p.cell) for p in proposals]
                if grid_cells == 1 and beam_screen != "behavior":
                    # Pure beam (no behavioral screen). hash = drop only identical skills (the
                    # pure-K4 NEGATIVE DIAGNOSTIC: overfits noisy D_sel — see handoff §12.9);
                    # none = score every proposal (identical skills still cache-hit at eval).
                    if beam_screen == "hash":
                        survivors = [BehaviorCandidate(skill=p.skill, b=p.b, cell=p.cell)
                                     for p in by_skill.values()]
                        result.n_hash_dedup_dropped += len(proposals) - len(survivors)
                    else:  # none
                        survivors = bcs
                else:
                    # behavior screen (DEFAULT for the beam = the +5.9 deduped beam; ALWAYS for the
                    # QD archive, grid_cells>1): drop behavior-descriptor collisions BEFORE the eval.
                    # For the beam this is a diversity regularizer against D_sel overfit (load-bearing).
                    survivors = deduplicate_by_behavior(bcs, dedup_epsilon)
                    result.n_behavior_dedup_dropped += len(proposals) - len(survivors)
                evaluated_this_step = 0
                for idx, bc in enumerate(survivors):
                    if counter.expensive_evals >= epoch_target:
                        break
                    pc = by_skill[bc.skill]
                    if pre_check is not None:   # pre_check implies use_ledger (validated above)
                        try:
                            skip = not bool(pre_check(pc, buffer))
                        except Exception:
                            skip = False  # fail-open: infrastructure must never lose a candidate
                        # Never skip ALL survivors in a step (the equal budget must fill).
                        if skip and evaluated_this_step == 0 and idx == len(survivors) - 1:
                            skip = False
                        if skip:
                            result.precheck_skips += 1
                            continue
                    evaluated_this_step += 1
                    score = _score_proposed(pc, producer=producer, counter=counter, selection_size=selection_size)
                    # Lineage snapshot (pure reads, BEFORE the update) — task: causal-event log.
                    gbs_before = archive.best_score
                    cell_elite_before = (archive.elite(pc.cell).score
                                         if pc.cell in archive.occupied_cells() else None)
                    upd = archive.update(pc.skill, score, step=step, cell=pc.cell)
                    cr = CandidateResult(skill=pc.skill, score=score, edit_budget=pc.edit_budget,
                                         n_edits=pc.n_edits, cell=pc.cell, b=pc.b)
                    result.history.append(StepRecord(step=step, action=upd.action, cell=upd.cell, candidate=cr))
                    if events is not None:
                        events.append(_lineage_event(
                            arm=result.arm, epoch=epoch, step=step, proposal_index=idx,
                            parent_skill=parent, parent_cell=parent_cell, parent_score=parent_score,
                            pc=pc, score=score, accepted=(upd.action == "accept"),
                            global_best_score_before=gbs_before, cell_elite_score_before=cell_elite_before))
                    if upd.action == "accept" and pc.cell != pc.parent_cell:
                        result.cross_cell_pickups += 1
                    buffer.append(LedgerEntry(
                        step=step, action=upd.action, score=score, parent_score=parent_score,
                        cell=pc.cell, parent_cell=pc.parent_cell, b=pc.b,
                        n_edits=pc.n_edits, edits_summary=_patch_summary(pc.patch),
                        parent_hash=skill_fingerprint(parent), cand_hash=skill_fingerprint(pc.skill),
                    ))
                    if adaptive_active and not calibrated:
                        warmup_bs.append(pc.b)            # collect the warmup distribution
                        if upd.action == "accept":
                            elite_b[upd.cell] = pc.b      # track each elite's b for the re-bin

                # ── task #11: once the warmup window is spent, calibrate the frozen grid
                # from the candidates seen so far and re-bin the archive (best per new cell).
                if adaptive_active and not calibrated and counter.expensive_evals >= warmup_target:
                    grid = CellGrid.calibrate(warmup_bs, nbins=4)
                    rebinned: dict = {}
                    for c in archive.occupied_cells():
                        b = elite_b.get(c)
                        if b is None:
                            continue
                        e = archive.elite(c)
                        nc = grid.cell_of(b)
                        if nc not in rebinned or e.score > rebinned[nc][0].score:
                            rebinned[nc] = (e, b)
                    archive.replace_elites({nc: e for nc, (e, _b) in rebinned.items()})
                    elite_b = {nc: b for nc, (_e, b) in rebinned.items()}
                    cell_visits.clear()
                    calibrated = True

            # Spend the FULL equal budget: tolerate unproductive (all-cache-hit) steps
            # by resampling; give up only after several consecutive stalls.
            if counter.expensive_evals == before:
                stalls += 1
                if stalls >= 8:
                    break
            else:
                stalls = 0

        # ── Epoch boundary (原文 §3.6): capture the end-of-epoch best BEFORE the slow
        # update mutates the archive, so slow AND meta both compare against the same
        # pre-injection last-step skill (matches trainer's epoch_last_step_skill).
        epoch_best = archive.best_skill
        # Slow update: inject longitudinal guidance into ALL elites UNCONDITIONALLY (no gate).
        # num_epochs==1 => this never fires (flat loop == prior behavior).
        if num_epochs > 1 and producer.slow_update is not None and archive.occupied_cells():
            guidance = producer.slow_update(epoch_start_skill, epoch_best)
            if guidance:
                # 原文 slow lesson 是全局领域知识 → 注入 ALL occupied elites（不只 best），
                # 使下个 epoch 任何 UCB-parent 都带 lesson（对齐原文 current 带 lesson）。
                # force-accept: 保各格原 score、只换 skill 文本（原文不重评）。
                for cell in archive.occupied_cells():
                    e = archive.elite(cell)
                    injected = (producer.apply_slow(e.skill, guidance)
                                if producer.apply_slow is not None else e.skill + guidance)
                    archive.force_set(cell, injected, e.score, step)
        # ── 缺口 2: optimizer meta skill (原文 §3.6) — cross-epoch optimizer memory.
        # Accumulates (prev_meta -> new_meta), threaded to propose next epoch; does NOT
        # modify the skill document (unlike slow). num_epochs==1 => never fires.
        if num_epochs > 1 and producer.meta_update is not None and archive.occupied_cells():
            active_meta = producer.meta_update(epoch_start_skill, epoch_best, active_meta) or active_meta
    return result
