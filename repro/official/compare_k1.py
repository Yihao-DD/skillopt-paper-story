#!/usr/bin/env python3
"""Compare official-harness K=1 vs qd-harness K=1 on the SAME 280 SpreadsheetBench test items.

Both harnesses emit an identical ``results.jsonl`` ({"id","hard",...}) from the official
SpreadsheetBench evaluator, over the identical 280-item test split (verified: qd
``summary.test_tasks`` == official ``data/spreadsheetbench_split/test``). This aligns the two
by ``id`` and runs an exact-binomial McNemar test on the paired hard outcomes — the
apples-to-apples "does the search SCHEDULE change the result?" measure. The environment
(rollout/evaluator/prompts/model) is already shared (see README), so any delta here is the
schedule, not the harness.

Usage
-----
    python repro/official/compare_k1.py \
        --official-run SkillOpt/outputs/ssb_official_k1_s1 \
        --qd-run runs/full-attr-faithful-s1 --qd-arm k1
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


def load_results(path: Path) -> dict[str, int]:
    """results.jsonl -> {id: hard(0/1)}."""
    out: dict[str, int] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            out[str(r["id"])] = int(float(r.get("hard", 0)) > 0.5)
    return out


def find_qd_arm_results(qd_run: Path, arm: str) -> tuple[Path, dict[str, int], float, float]:
    """Map a qd arm -> its test_eval/sel/<hash>/results.jsonl.

    The per-skill rollout dir is named by skill hash, not arm, so we identify the arm's
    file by matching its mean hard to ``summary.test_eval[arm]`` (robust, no hash guessing).
    """
    summ = json.loads((qd_run / "summary.json").read_text(encoding="utf-8"))
    if arm not in summ.get("test_eval", {}):
        sys.exit(f"arm {arm!r} not in {qd_run}/summary.json test_eval={list(summ.get('test_eval', {}))}")
    target = float(summ["test_eval"][arm])
    best = None  # (abs_err, path, results, mean)
    for rj in sorted((qd_run / "test_eval" / "sel").glob("*/results.jsonl")):
        res = load_results(rj)
        mean = sum(res.values()) / len(res) if res else -1.0
        err = abs(mean - target)
        if best is None or err < best[0]:
            best = (err, rj, res, mean)
    if best is None:
        sys.exit(f"no qd test_eval results under {qd_run}/test_eval/sel/")
    return best[1], best[2], best[3], target


def mcnemar_exact_p(b: int, c: int) -> float:
    """Two-sided exact-binomial McNemar p over discordant pairs (stdlib only)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    cdf = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2.0 * cdf)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--official-run", required=True, help="e.g. SkillOpt/outputs/ssb_official_k1_s1")
    ap.add_argument("--qd-run", required=True, help="e.g. runs/full-attr-faithful-s1")
    ap.add_argument("--qd-arm", default="k1", choices=["k1", "k1wide", "k4", "baseline"])
    ap.add_argument("--out", default="", help="optional path to write the report JSON")
    args = ap.parse_args()

    off_path = Path(args.official_run) / "test_eval" / "results.jsonl"
    if not off_path.is_file():
        sys.exit(f"official results not found: {off_path} (run --mode full first)")
    off = load_results(off_path)
    qd_path, qd, qd_mean, qd_target = find_qd_arm_results(Path(args.qd_run), args.qd_arm)

    ids = sorted(set(off) & set(qd))
    only_off = sorted(set(off) - set(qd))
    only_qd = sorted(set(qd) - set(off))
    if not ids:
        sys.exit("no overlapping ids between official and qd results")

    both = sum(1 for i in ids if off[i] and qd[i])
    neither = sum(1 for i in ids if not off[i] and not qd[i])
    off_only = sum(1 for i in ids if off[i] and not qd[i])   # official right, qd wrong  (b)
    qd_only = sum(1 for i in ids if not off[i] and qd[i])    # qd right, official wrong  (c)
    p = mcnemar_exact_p(off_only, qd_only)

    off_acc = sum(off[i] for i in ids) / len(ids)
    qd_acc = sum(qd[i] for i in ids) / len(ids)
    agree = (both + neither) / len(ids)

    report = {
        "n_paired": len(ids),
        "only_in_official": only_off,
        "only_in_qd": only_qd,
        "qd_arm": args.qd_arm,
        "official_acc": round(off_acc, 4),
        "qd_acc": round(qd_acc, 4),
        "delta_official_minus_qd": round(off_acc - qd_acc, 4),
        "agreement": round(agree, 4),
        "both_correct": both,
        "both_wrong": neither,
        "official_right_qd_wrong": off_only,
        "qd_right_official_wrong": qd_only,
        "mcnemar_exact_p": round(p, 5),
        "interpretation": (
            "schedule effect NOT significant (environments match -> qd K=1 ~= official K=1)"
            if p > 0.05 else
            "schedule effect SIGNIFICANT -> qd K=1 != official K=1, investigate which schedule wins"
        ),
        "_sources": {
            "official_results": str(off_path),
            "qd_results": str(qd_path),
            "qd_mean_recomputed": round(qd_mean, 4),
            "qd_summary_target": qd_target,
        },
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if only_off or only_qd:
        print(f"\n[WARN] id-set mismatch: {len(only_off)} only-official, {len(only_qd)} only-qd", file=sys.stderr)
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
