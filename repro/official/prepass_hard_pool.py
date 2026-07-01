#!/usr/bin/env python3
"""Arm A hard-pool pre-pass: roll out ONE fixed skill on the SpreadsheetBench
TRAIN split and write hard_pool.json = the task ids the skill FAILS (hard==0).

This is the only paid step Arm A needs before launch. It is a PURE evaluation of
one skill on D_train: it never touches D_sel or D_test, runs no optimizer, and
applies no edits. The resulting hard_pool.json feeds Arm A's curriculum batch
(20 hard failures + 20 random per step).

Faithful eval conditions (match the real runs): mode=multi, max_turns=30,
exec_timeout=600, max_completion_tokens=16384, target temperature=0 + seed=42.

Usage (run on the server, from the deploy dir):
    python repro/official/prepass_hard_pool.py --key dion \
        --skill outputs/r1_k4none_s1c/best_skill.md \
        --out hard_pool_k4none_s1.json --workers 24
    python repro/official/prepass_hard_pool.py --key dion --skill ... --dry
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SKILLOPT_DIR = REPO_ROOT / "SkillOpt"
ENV_FILE = REPO_ROOT / ".env"

sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SKILLOPT_DIR))


def load_env_file(path: Path) -> dict:
    """Parse a KEY=VALUE .env file (split on first '='; strip quotes/comments)."""
    out: dict = {}
    if not path.is_file():
        return out
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--key", choices=["env", "dion", "yh", "yw", "tt", "xx", "xnyu", "x2"], default="env")
    ap.add_argument("--skill", type=str, required=True,
                    help="Path to the skill .md to evaluate (e.g. r1_k4none_s1c best_skill.md).")
    ap.add_argument("--out", type=str, default="hard_pool.json", help="Output hard_pool.json path.")
    ap.add_argument("--train-items", type=str,
                    default=str(SKILLOPT_DIR / "data" / "spreadsheetbench_split" / "train" / "items.json"))
    ap.add_argument("--data-root", type=str,
                    default=str(SKILLOPT_DIR / "data" / "spreadsheetbench_verified_400"))
    ap.add_argument("--rollout-out", type=str,
                    default=str(SKILLOPT_DIR / "outputs" / "_prepass_hardpool"))
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--max-completion-tokens", type=int, default=16384)
    ap.add_argument("--max-turns", type=int, default=30)
    ap.add_argument("--exec-timeout", type=int, default=600)
    ap.add_argument("--mode", type=str, default="multi", choices=["single", "multi"])
    ap.add_argument("--dry", action="store_true", help="Print resolved config and exit; spend nothing.")
    args = ap.parse_args()

    env_vars = load_env_file(ENV_FILE)
    for k, v in env_vars.items():
        os.environ.setdefault(k, v)
    if args.key != "env":
        kname = f"MODEL_KEY_{args.key.upper()}"
        if kname not in env_vars:
            sys.exit(f"[prepass] {kname} not in .env "
                     f"(have: {[k for k in env_vars if k.startswith('MODEL_KEY_')]})")
        os.environ["AZURE_OPENAI_API_KEY"] = env_vars[kname]
    # Faithful eval determinism — match run_ssb_official.py's child env.
    os.environ.setdefault("TARGET_TEMPERATURE", "0")
    os.environ.setdefault("TARGET_SEED", "42")
    os.environ["PYTHONIOENCODING"] = "utf-8"

    skill_path = Path(args.skill)
    if not skill_path.is_file():
        sys.exit(f"[prepass] skill not found: {skill_path}")
    skill = skill_path.read_text(encoding="utf-8")
    skill_hash = hashlib.sha256(skill.encode("utf-8")).hexdigest()[:16]

    from skillopt.envs.spreadsheetbench.rollout import load_items
    items = load_items(args.train_items)

    print("=" * 72)
    print(f"[prepass] skill={skill_path}  hash={skill_hash}  n_train={len(items)}")
    print(f"[prepass] key={args.key}  mode={args.mode}  workers={args.workers}  "
          f"max_turns={args.max_turns}  max_tokens={args.max_completion_tokens}  "
          f"exec_timeout={args.exec_timeout}")
    print(f"[prepass] train_items={args.train_items}")
    print(f"[prepass] data_root={args.data_root}")
    print(f"[prepass] out={args.out}")
    print("=" * 72)
    if args.dry:
        print("[prepass] --dry: not executing (no rollouts, no spend).")
        return 0

    from sage.adapter_skillopt import configure_model
    from sage.curriculum import hard_pool_from_results
    from skillopt.envs.spreadsheetbench.adapter import SpreadsheetBenchAdapter

    cfg = configure_model()
    print("[prepass] model:", cfg)
    adapter = SpreadsheetBenchAdapter(
        data_root=args.data_root,
        mode=args.mode,
        workers=args.workers,
        max_turns=args.max_turns,
        exec_timeout=args.exec_timeout,
        max_completion_tokens=args.max_completion_tokens,
    )
    # PURE eval rollout of the init skill on D_train — no D_sel, no D_test, no edits.
    results = adapter.rollout(items, skill, os.path.join(args.rollout_out, skill_hash))

    record = hard_pool_from_results(results)
    record["skill_hash"] = skill_hash
    record["skill_path"] = str(skill_path)
    record["split"] = "train"
    record["eval"] = {
        "mode": args.mode,
        "max_turns": args.max_turns,
        "exec_timeout": args.exec_timeout,
        "max_completion_tokens": args.max_completion_tokens,
        "target_temperature": os.environ.get("TARGET_TEMPERATURE"),
        "target_seed": os.environ.get("TARGET_SEED"),
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
    print(f"[prepass] wrote {args.out}: n_total={record['n_total']} "
          f"n_failed={record['n_failed']} (hard pool size)")
    if record["n_failed"] == 0:
        print("[prepass] WARNING: 0 failures — hard pool empty; curriculum would degrade to random.")
    elif record["n_failed"] < 20:
        print(f"[prepass] NOTE: only {record['n_failed']} failures (<20) — curriculum will use all "
              "of them + random fill to reach n_hard.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
