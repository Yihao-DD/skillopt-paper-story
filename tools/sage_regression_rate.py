#!/usr/bin/env python3
"""_dg_acr.py — pooled regression rate reader for SAGE gate (SAGE gate) runs.

Reads ``outputs/<tag>/history.json`` from ``--gate regression`` runs and reports, pooled
across steps and seeds, the PRIMARY metric for SAGE gate — pooled regression rate (regressions
per incumbent-correct), which is NOT bounded by the val noise floor (single steps are
noisy, the pool is stable). Zero-API, read-only, held-out-only: it only re-reads the
per-item D_sel tallies the gate already logged (``gate_select.vs_current``); it never
touches D_test.

What it reports per regression tag, then pooled across all tags:
  * FALLBACK RATE — steps where the regression gate fell back to strict because a per-item
    vector was missing (logged as gate_select.fallback). Verifies the slow-update
    carry-over fix: this should be FAR below the ~75% smoke baseline. A high rate here
    means the carry-over is not covering some path and the regression gate barely fired.
  * SHIPPED pooled regression rate — candidates the regression gate accepted into the trajectory
    (action in accept / accept_new_best). This is the headline "regression rate↓".
  * VANILLA-COUNTERFACTUAL pooled regression rate — what a plain net gate (would_accept_plain)
    would have shipped on the SAME proposal stream. (vanilla_regression rate - shipped_regression rate) is the
    regression gate's in-run mechanism effect. NOTE: counterfactual — after the first flip
    the real vanilla trajectory would diverge, so read it as a per-step ablation, not a
    second real trajectory.
  * BLOCKED pooled regression rate — candidates vanilla would accept but regression rejected. Should be
    HIGH if the gate is doing its job (catching the high-regression edits).

STRICT baseline runs do NOT log per-item regression counts (the strict branch never tallies
b/c), so their TRUE trajectory regression rate cannot be read here — it would have to be recomputed
from each step's selection_eval/ raw per-item results (not implemented; flagged). For a
DRIFT-vs-STRICT trajectory comparison use the within-run vanilla counterfactual above,
plus post-hoc_ship.py for the test-accuracy / budget side.

Usage (from repo root):
  python tools/_dg_acr.py --tags lm_dg2w2_s1,lm_dg2w2_s2,lm_dg2w2_s3
  SKILLOPT_OUT=SkillOpt/outputs python tools/_dg_acr.py --tags ...
"""
from __future__ import annotations

import argparse
import json
import os
import sys

# Make `qd` importable when run from the repo root.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from sage.gate import PairedCounts, regression_rate, pool_paired_counts  # noqa: E402

_ACCEPT_ACTIONS = {"accept", "accept_new_best"}


def _default_out_root() -> str:
    """Mirror the driver: outputs live under SkillOpt/outputs unless SKILLOPT_OUT set."""
    env = os.environ.get("SKILLOPT_OUT")
    if env:
        return env
    return os.path.join(_REPO_ROOT, "SkillOpt", "outputs")


def load_history(out_root: str, tag: str) -> list[dict]:
    path = os.path.join(out_root, tag, "history.json")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"history.json not found for tag {tag!r}: {path}")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a list of step records, got {type(data).__name__}")
    return data


def _counts_from_vs(vs: dict) -> PairedCounts:
    """Rebuild a PairedCounts from a logged gate_select.vs_current/vs_best dict."""
    return PairedCounts(
        n=int(vs.get("n", 0)),
        b=int(vs.get("b", 0)),
        c=int(vs.get("c", 0)),
        n_incumbent_correct=int(vs.get("n_incumbent_correct", 0)),
    )


def analyze_tag(history: list[dict]) -> dict:
    """Bucket a single regression run's steps and tally counts. Pure / defensive."""
    n_steps = len(history)
    n_fallback = 0
    n_active = 0           # steps where regression actually fired (vs_current present)
    n_skipped = 0          # non-gated steps (skip_no_patches, strict-mode, etc.)
    shipped, vanilla, blocked = [], [], []  # lists of PairedCounts

    for step in history:
        gs = step.get("gate_select") or {}
        if "fallback" in gs:
            n_fallback += 1
            continue
        vs = gs.get("vs_current")
        if not vs:                      # strict step / skip / no per-item tally
            n_skipped += 1
            continue
        n_active += 1
        counts = _counts_from_vs(vs)
        action = step.get("action", "")
        wap = bool(gs.get("would_accept_plain"))
        if action in _ACCEPT_ACTIONS:
            shipped.append(counts)
        if wap:
            vanilla.append(counts)
        if wap and action not in _ACCEPT_ACTIONS:
            blocked.append(counts)

    gated = n_fallback + n_active
    return {
        "n_steps": n_steps,
        "n_fallback": n_fallback,
        "n_active": n_active,
        "n_skipped": n_skipped,
        "fallback_rate": (n_fallback / gated) if gated else 0.0,
        "shipped": pool_paired_counts(shipped),
        "vanilla": pool_paired_counts(vanilla),
        "blocked": pool_paired_counts(blocked),
        "n_shipped": len(shipped),
        "n_vanilla": len(vanilla),
        "n_blocked": len(blocked),
    }


def _fmt_acr(label: str, counts: PairedCounts, n_events: int) -> str:
    if counts.n_incumbent_correct <= 0:
        return f"  {label:<24} n/a (no incumbent-correct items; {n_events} events)"
    return (
        f"  {label:<24} regression rate={regression_rate(counts):.3f}  "
        f"(b={counts.b} / inc_correct={counts.n_incumbent_correct}, "
        f"c={counts.c}, {n_events} events)"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tags", required=True,
                    help="Comma-separated regression run tags (e.g. lm_dg2w2_s1,lm_dg2w2_s2,lm_dg2w2_s3).")
    ap.add_argument("--out-root", default=None,
                    help="Outputs root (default: $SKILLOPT_OUT or <repo>/SkillOpt/outputs).")
    args = ap.parse_args()

    out_root = args.out_root or _default_out_root()
    tags = [t.strip() for t in args.tags.split(",") if t.strip()]
    if not tags:
        sys.exit("[dg-regression_rate] no tags given")

    per_tag, all_shipped, all_vanilla, all_blocked = [], [], [], []
    tot_fallback = tot_active = 0

    for tag in tags:
        try:
            hist = load_history(out_root, tag)
        except (FileNotFoundError, ValueError) as e:
            print(f"[dg-regression_rate] SKIP {tag}: {e}")
            continue
        a = analyze_tag(hist)
        per_tag.append((tag, a))
        all_shipped.append(a["shipped"]); all_vanilla.append(a["vanilla"]); all_blocked.append(a["blocked"])
        tot_fallback += a["n_fallback"]; tot_active += a["n_active"]

        print(f"\n=== {tag} ===")
        print(f"  steps={a['n_steps']}  gated={a['n_fallback']+a['n_active']}  "
              f"fallback={a['n_fallback']} ({a['fallback_rate']*100:.0f}%)  "
              f"regression-active={a['n_active']}  skipped={a['n_skipped']}")
        if a["n_active"] == 0:
            print("  (no regression-active steps — strict run, or every step fell back / was skipped)")
            continue
        print(_fmt_acr("shipped (regression)", a["shipped"], a["n_shipped"]))
        print(_fmt_acr("vanilla counterfactual", a["vanilla"], a["n_vanilla"]))
        print(_fmt_acr("blocked by regression", a["blocked"], a["n_blocked"]))

    if not per_tag:
        sys.exit("[dg-regression_rate] no readable tags")

    p_ship = pool_paired_counts(all_shipped)
    p_van = pool_paired_counts(all_vanilla)
    p_blk = pool_paired_counts(all_blocked)
    gated = tot_fallback + tot_active
    print("\n=== POOLED across tags ===")
    print(f"  total gated steps={gated}  fallback={tot_fallback} "
          f"({(tot_fallback/gated*100) if gated else 0:.0f}%)  regression-active={tot_active}")
    print(_fmt_acr("shipped (regression)", p_ship, sum(a['n_shipped'] for _, a in per_tag)))
    print(_fmt_acr("vanilla counterfactual", p_van, sum(a['n_vanilla'] for _, a in per_tag)))
    print(_fmt_acr("blocked by regression", p_blk, sum(a['n_blocked'] for _, a in per_tag)))
    if p_ship.n_incumbent_correct > 0 and p_van.n_incumbent_correct > 0:
        delta = regression_rate(p_van) - regression_rate(p_ship)
        print(f"\n  regression mechanism effect (in-run counterfactual): "
              f"vanilla_regression rate - regression_regression rate = {regression_rate(p_van):.3f} - {regression_rate(p_ship):.3f} = {delta:+.3f}")
        print("  (positive = regression shipped a lower-regression trajectory than a plain net gate would have)")
    print("\n  NOTE: strict-baseline true-trajectory regression rate is NOT read here (strict logs no b/c);")
    print("        use this within-run vanilla counterfactual, + post-hoc_ship.py for test/budget.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
