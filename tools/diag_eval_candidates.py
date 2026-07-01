#!/usr/bin/env python3
"""Diagnostic (zero-training): eval EVERY saved skill version of a greedy run on the
held-out TEST split via SkillOpt's faithful ``scripts/eval_only.py`` — to test whether
the noisy strict accept-gate LOST a better skill (a REJECTED candidate scores higher on
test than the shipped ``best_skill``) or correctly rejected everything (all candidates
<= shipped). This adjudicates the search-bound-vs-signal-bound crux on OUR data.

NOT a method change — diagnostic only (no gold in any prompt; just re-runs test rollouts
for skills the run already produced).

Usage (repo root):
  python tools/diag_eval_candidates.py --tag lm_k1_s1 --env livemathematicianbench --key xx
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SKILLOPT_DIR = REPO_ROOT / "SkillOpt"
ENV_FILE = REPO_ROOT / ".env"
_HARD = re.compile(r"hard=([0-9.]+)")


def load_env(path: Path) -> dict:
    out = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if s and not s.startswith("#") and "=" in s:
            k, v = s.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="run tag under SkillOpt/outputs")
    ap.add_argument("--env", default="livemathematicianbench")
    ap.add_argument("--key", default="xx")
    ap.add_argument("--split", default="valid_unseen", help="valid_unseen = held-out TEST")
    ap.add_argument("--split-dir", default=None)
    ap.add_argument("--repeats", type=int, default=1, help="eval each skill N times to average out temp-0 noise")
    ap.add_argument("--target-backend", default="openai_chat",
                    help="target backend: openai_chat (base model) or qwen_chat (cross-model eval)")
    ap.add_argument("--target-model", default="base-chat",
                    help="target model, e.g. base-chat or qwen3-vl-plus")
    ap.add_argument("--qwen-key-var", default="QWEN_KEY",
                    help=".env var holding the DashScope key (used when --target-backend qwen_chat)")
    ap.add_argument("--limit", type=int, default=0,
                    help="if >0, subsample the held-out test split to the first N items (cost control)")
    args = ap.parse_args()

    env = load_env(ENV_FILE)
    key = env.get(f"MODEL_KEY_{args.key.upper()}") or env.get("AZURE_OPENAI_API_KEY", "")
    endpoint = env.get("AZURE_OPENAI_ENDPOINT", "https://api.openai.com/v1")
    split_dir = args.split_dir or f"data/{args.env}_split"
    if args.limit and args.limit > 0:
        src = SKILLOPT_DIR / split_dir
        sub_name = f"data/_sub{args.limit}_{args.env}"
        found = False
        for name in ("train", "val", "test"):
            srcd = src / name
            if not srcd.is_dir():
                continue
            outd = SKILLOPT_DIR / sub_name / name
            outd.mkdir(parents=True, exist_ok=True)
            jf = srcd / "items.json"
            if jf.is_file():  # json-split envs (livemath / ssb / searchqa)
                items = json.loads(jf.read_text(encoding="utf-8"))
                if name == "test":
                    items = items[: args.limit]
                (outd / "items.json").write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
                found = True
            else:  # csv-split envs (officeqa) — keep header + first N rows (csv module = newline-safe)
                for cf in srcd.glob("*.csv"):
                    with open(cf, newline="", encoding="utf-8") as fh:
                        rows = list(csv.reader(fh))
                    if name == "test" and len(rows) > args.limit + 1:
                        rows = rows[: args.limit + 1]
                    with open(outd / cf.name, "w", newline="", encoding="utf-8") as fh:
                        csv.writer(fh).writerows(rows)
                    found = True
        if not found:
            sys.exit(f"[diag] --limit: no items.json or *.csv under {src}/(train|val|test)")
        split_dir = sub_name
        print(f"[diag] subsampled test to first {args.limit} items -> split_dir={split_dir}")

    run = SKILLOPT_DIR / "outputs" / args.tag
    skills = sorted((run / "skills").glob("skill_v*.md"))
    best = run / "best_skill.md"
    if best.is_file():
        skills.append(best)
    if not skills:
        sys.exit(f"[diag] no skills under {run}/skills")

    cenv = dict(os.environ)
    cenv["AZURE_OPENAI_API_KEY"] = key
    cenv["AZURE_OPENAI_ENDPOINT"] = endpoint
    cenv["TARGET_TEMPERATURE"] = "0"
    is_qwen = args.target_backend == "qwen_chat"
    if is_qwen:
        qkey = env.get(args.qwen_key_var, "")
        if not qkey:
            sys.exit(f"[diag] qwen_chat target needs {args.qwen_key_var} in .env (DashScope key)")
        cenv["TARGET_BACKEND"] = "qwen_chat"
        cenv["TARGET_QWEN_CHAT_BASE_URL"] = "https://dashscope.aliyuncs.com/compatible-mode/v1"
        cenv["TARGET_QWEN_CHAT_API_KEY"] = qkey
        cenv["TARGET_QWEN_CHAT_TEMPERATURE"] = "0"

    print(f"[diag] tag={args.tag} env={args.env} split={args.split} skills={len(skills)} repeats={args.repeats} key={args.key}")
    res: dict[str, float | None] = {}
    for sk in skills:
        rel = sk.relative_to(SKILLOPT_DIR)
        name = sk.stem
        runs: list[float] = []
        for rep in range(args.repeats):
            cmd = [
                sys.executable, "scripts/eval_only.py",
                "--config", f"configs/{args.env}/default.yaml",
                "--skill", str(rel),
                "--split", args.split,
                "--split_dir", split_dir,
                "--out_root", f"outputs/diag_{args.tag}_{name}_r{rep}",
                "--target_backend", args.target_backend, "--target_model", args.target_model,
                "--optimizer_backend", "openai_chat", "--optimizer_model", "base-chat",
                "--azure_openai_api_key", key,
                "--azure_openai_endpoint", endpoint,
                "--azure_openai_auth_mode", "openai_compatible",
                "--optimizer_azure_openai_auth_mode", "openai_compatible",
                "--reasoning_effort", "",
            ]
            if not is_qwen:
                cmd += ["--target_azure_openai_auth_mode", "openai_compatible"]
            r = subprocess.run(cmd, cwd=str(SKILLOPT_DIR), env=cenv, capture_output=True, text=True)
            m = _HARD.findall(r.stdout)
            if m:
                runs.append(float(m[-1]))
            else:
                print(f"[diag]   {name} rep{rep} FAIL rc={r.returncode} {r.stderr[-200:]}", flush=True)
        score = sum(runs) / len(runs) if runs else None
        res[name] = score
        detail = "/".join(f"{x:.3f}" for x in runs) if runs else "FAIL"
        shown = f"{score:.4f}  (runs: {detail})" if score is not None else "FAIL"
        print(f"[diag]   {name:16s} -> {shown}", flush=True)

    print("=== SUMMARY (skill -> test hard) ===")
    for k, v in res.items():
        print(f"  {k:16s} {v if v is None else round(v, 4)}")

    vals = {k: v for k, v in res.items() if isinstance(v, float)}
    shipped = vals.get("best_skill")
    cand = {k: v for k, v in vals.items() if k.startswith("skill_v") and k != "skill_v0000"}
    if shipped is not None and cand:
        top = max(cand, key=cand.get)
        print(f"[diag] shipped(best_skill)={shipped:.4f}  best_rejected_candidate={top}={cand[top]:.4f}  "
              f"delta={cand[top] - shipped:+.4f}")
        print("[diag] VERDICT: " + (
            "a REJECTED candidate BEATS shipped on test -> noisy gate LOST a better skill (headroom exists)"
            if cand[top] > shipped else
            "no rejected candidate beats shipped -> gate did NOT lose a better skill (no acceptance headroom)"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
