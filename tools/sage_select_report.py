#!/usr/bin/env python3
"""Offline post-hoc ship (SAGE selection): apply selection rules over a run's trajectory using
CACHED per-item val/test results (zero new API) and report the shipped TEST per rule vs the
greedy ship, per seed + pooled McNemar.

Reads outputs/posthoc_<tag>_<skill>_{val,test}/results.jsonl (written by posthoc_select.py).
Selection uses sage.select {mean, robust}. Anti-oracle: rules select on the VAL;
we only REPORT the picked skill's TEST. Greedy ship = <shipped> (default best_skill).

Usage (repo root):
  SKILLOPT_OUT=SkillOpt/outputs \
  python tools/post-hoc_ship.py \
    --tags lm_selA_v18_s1,lm_selA_v18_s2,lm_selA_v18_s3 --rules mean,robust
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
from math import comb
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from sage.select import INCUMBENT, select  # noqa: E402

OUT = os.environ.get("SKILLOPT_OUT", str(REPO / "SkillOpt" / "outputs"))


def parse_skill_name(dirname: str, tag: str, val_suffix: str = "val") -> str:
    """Extract ``skill_vNNNN`` from a ``posthoc_<tag>_skill_vNNNN_<val_suffix>`` dir name.

    Mirrors :func:`tools.sage_eval_versions.val_out_tag`. Keeping the suffix explicit lets
    the val18 and val60 cache families be read separately for the eval-power ablation.
    """
    return dirname[len(f"posthoc_{tag}_"):-len(f"_{val_suffix}")]


def load_id_subset(path: str) -> set[str]:
    """Load a set of item ids from a split file.

    Supports the two SkillOpt split layouts: JSON (``items.json`` — a list of ids, a
    list of dicts with ``id``, or ``{"items"|"data": [...]}``) and CSV (``val.csv`` —
    a column named ``id`` or ``uid``, else the first column). Ids are stringified to
    match the cached ``results.jsonl`` ids.

    Used by ``--val-ids`` to restrict the val pool to a subset of the cached val
    results — e.g. the val18 ids that are a subset of the cached val60 results — so the
    val18-vs-val60 eval-power ablation runs OFFLINE on the val60 cache (zero new evals).
    """
    if path.lower().endswith(".csv"):
        with open(path, encoding="utf-8") as f:
            r = csv.DictReader(f)
            cols = r.fieldnames or []
            col = next((c for c in ("id", "uid") if c in cols), cols[0] if cols else None)
            return {str(row[col]) for row in r} if col else set()
    d = json.load(open(path, encoding="utf-8"))
    rows = d if isinstance(d, list) else (d.get("items") or d.get("data") or [])
    return {str(r.get("id") if isinstance(r, dict) else r) for r in rows}


def load_items(d: str) -> dict[str, float] | None:
    p = os.path.join(d, "results.jsonl")
    if not os.path.exists(p):
        return None
    m: dict[str, float] = {}
    with open(p, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            rid = r.get("id")
            if rid is not None:
                m[str(rid)] = float(r.get("hard", 0) or 0)
    return m or None


def exact_mcnemar(a: dict, b: dict):
    ids = sorted(set(a) & set(b))
    nb = sum(1 for i in ids if a[i] > b[i])  # a(greedy)-only
    nc = sum(1 for i in ids if b[i] > a[i])  # b(rule)-only
    n = nb + nc
    p = min(1.0, 2.0 * sum(comb(n, i) for i in range(min(nb, nc) + 1)) / (2 ** n)) if n else 1.0
    return len(ids), nb, nc, p


def parse_rule(spec: str) -> tuple[str, str, dict]:
    """'significant@0.10' -> ('significant@0.10', 'significant', {'alpha': 0.10}); 'lower_bound@2' -> (.., 'lower_bound', {'z': 2.0}).

    Bare 'mean'/'robust'/'significant'/'lower_bound' -> ({}). The optional @param tunes the significance-aware
    rules (significant: alpha; lower_bound: z) so a whole sweep runs in one invocation. The full spec is the label.
    """
    base, _, param = spec.partition("@")
    kw: dict = {}
    if param:
        if base == "significant":
            kw["alpha"] = float(param)
        elif base == "lower_bound":
            kw["z"] = float(param)
        else:
            raise SystemExit(f"[ship] rule {base!r} takes no @param (got {spec!r})")
    return spec, base, kw


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", required=True, help="comma list of run tags (one per seed)")
    ap.add_argument("--shipped", default="best_skill", help="the greedy ship skill stem")
    ap.add_argument("--rules", default="mean,robust,significant,lower_bound",
                    help="comma list; significance-aware rules take an optional @param "
                         "(significant@<alpha>, lower_bound@<z>), e.g. mean,significant@0.05,significant@0.10,lower_bound@1,lower_bound@2")
    ap.add_argument("--val-suffix", default="val",
                    help="which val cache family to read (must match posthoc_select.py "
                         "--val-suffix): 'val' (default/back-compat), 'val18', 'val60'. "
                         "Lets the val18-vs-val60 eval-power ablation read each side.")
    ap.add_argument("--val-ids", default=None,
                    help="optional JSON of item ids (or items.json) — restrict the val "
                         "pool to these ids before selecting. For the val18-vs-val60 "
                         "ablation: point at data/<pre>_v18/val/items.json to subset the "
                         "cached val60 results to val18 (zero new evals; test unchanged).")
    args = ap.parse_args()
    val_keep = load_id_subset(args.val_ids) if args.val_ids else None
    if val_keep is not None:
        print(f"[ship] --val-ids: restricting val pool to {len(val_keep)} ids from {args.val_ids}")
    tags = [t.strip() for t in args.tags.split(",")]
    specs = [parse_rule(s.strip()) for s in args.rules.split(",")]  # (label, base, kwargs)
    labels = [lbl for lbl, _, _ in specs]
    needs_inc = any(base in ("significant", "lower_bound") for _, base, _ in specs)

    pooled: dict[str, dict[str, float]] = {"greedy": {}, **{lbl: {} for lbl in labels}}
    seed_wins: dict[str, list[int]] = {lbl: [] for lbl in labels}   # per-seed 1 if rule>greedy (sign test)
    seed_d: dict[str, list[float]] = {lbl: [] for lbl in labels}    # per-seed held-out test delta
    abstain: dict[str, int] = {lbl: 0 for lbl in labels}            # seeds the rule shipped the incumbent
    print(f"[ship] out={OUT}")
    for si, tag in enumerate(tags):
        pool_val: dict[str, dict[str, float]] = {}
        test_of: dict[str, dict[str, float]] = {}
        for vd in sorted(glob.glob(os.path.join(OUT, f"posthoc_{tag}_skill_v*_{args.val_suffix}"))):
            name = parse_skill_name(os.path.basename(vd), tag, args.val_suffix)
            if name == "skill_v0000":  # exclude the hand-written seed; C selects over the optimizer's EDITS
                continue
            vi = load_items(vd)
            ti = load_items(os.path.join(OUT, f"posthoc_{tag}_{name}_test"))
            if vi and ti:
                pool_val[name], test_of[name] = vi, ti
        gtest = load_items(os.path.join(OUT, f"posthoc_{tag}_{args.shipped}_test"))
        gval = load_items(os.path.join(OUT, f"posthoc_{tag}_{args.shipped}_{args.val_suffix}"))  # incumbent val (sig ref)
        if val_keep is not None:
            # Restrict the VAL selection to the id subset (e.g. val18 ⊂ cached val60).
            # Test is left untouched: we change ONLY which items the rule selects on.
            pool_val = {n: {i: v for i, v in m.items() if i in val_keep} for n, m in pool_val.items()}
            pool_val = {n: m for n, m in pool_val.items() if m}  # drop skills with no overlap
            if gval is not None:
                gval = {i: v for i, v in gval.items() if i in val_keep}
        if not pool_val or gtest is None:
            print(f"[ship] {tag}: MISSING cached results (pool={len(pool_val)} greedy={gtest is not None})")
            continue
        if needs_inc and gval is None:
            print(f"[ship] {tag}: WARN no cached {args.shipped}_val -> significant/lower_bound abstain (ship greedy)")
        gm_seed = sum(gtest.values()) / len(gtest)
        line = f"[ship] {tag}: greedy_full={gm_seed:.4f}"
        for lbl, base, kw in specs:
            inc = gval if base in ("significant", "lower_bound") else None
            if base in ("significant", "lower_bound") and inc is None:
                pick = INCUMBENT  # no incumbent val cached -> cannot run the test -> abstain
            else:
                pick = select(pool_val, rule=base, incumbent=inc, **kw)
            if pick == INCUMBENT:
                ptest, shown = gtest, "ABSTAIN->greedy"
                abstain[lbl] += 1
            else:
                ptest, shown = test_of[pick], pick
            ids = sorted(set(ptest) & set(gtest))  # compare on the shared items only
            pmean = sum(ptest[i] for i in ids) / len(ids)
            gmean = sum(gtest[i] for i in ids) / len(ids)
            d = pmean - gmean
            line += f" | {lbl}->{shown} test={pmean:.4f} (d={d:+.4f})"
            seed_wins[lbl].append(1 if d > 0 else 0)
            seed_d[lbl].append(d)
            for k, v in ptest.items():
                pooled[lbl][f"{si}:{k}"] = v
        for k, v in gtest.items():
            pooled["greedy"][f"{si}:{k}"] = v
        print(line)

    g = pooled["greedy"]
    if not g:
        print("[ship] nothing pooled")
        return 1
    gm = sum(g.values()) / len(g)
    n_seeds = len(seed_wins[labels[0]]) if labels else 0
    print(f"=== POOLED ({len(g)} items across {n_seeds} seeds) ===  greedy acc={gm:.4f}")
    print("  [note] pooled-item McNemar is ANTICONSERVATIVE (test items reused across seeds, pairs not")
    print("         independent). seed-level sign test treats seeds as the unit; noLose counts d>=0 seeds")
    print("         (significant/lower_bound abstain to greedy => d=0 => never a strict loss).")
    for lbl in labels:
        rr = pooled[lbl]
        rm = sum(rr.values()) / len(rr)
        _, nb, nc, p = exact_mcnemar(g, rr)
        wins = sum(seed_wins[lbl])
        nolose = sum(1 for d in seed_d[lbl] if d >= -1e-9)
        sp = (sum(comb(n_seeds, i) for i in range(wins, n_seeds + 1)) / (2 ** n_seeds)) if n_seeds else 1.0
        mean_d = sum(seed_d[lbl]) / len(seed_d[lbl]) if seed_d[lbl] else 0.0
        sig = "SIG" if p < 0.05 else "ns"
        ssig = "SIG" if sp < 0.05 else "ns"
        print(f"  {lbl:12s} acc={rm:.4f} d_pool={rm - gm:+.4f} d_seedmean={mean_d:+.4f}  "
              f"discord {nb}:{nc} net={nc - nb} pooledMcN p={p:.4f}[{sig}]  "
              f"seed {wins}/{n_seeds}>g sign_p={sp:.4f}[{ssig}] noLose {nolose}/{n_seeds} abstain {abstain[lbl]}/{n_seeds}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
