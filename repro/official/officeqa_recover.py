#!/usr/bin/env python3
"""officeqa robust answer-recovery (deployment-time output layer) — beats naive K1.

SkillOpt's officeqa K1 leaves ~47% of answers EMPTY: the 24-turn agent reasons to
the answer but never emits it in the parsed field. This recovers them. For each K1
row with an EMPTY predicted_answer, a cheap LLM extracts the final answer FROM THE
CACHED TRACE (extract-only, no re-solving), scored vs gold with the env's own
evaluator. Monotone-safe: only empties (already hard=0) are touched, so the
corrected accuracy is >= naive K1. "SkillOpt K1 + extraction layer" vs naive K1 =
a real, cheap, likely model-general gain (Qwen-officeqa should have the same gap).

Usage (on box, from repo root):
  python repro/official/officeqa_recover.py --k1-tag officeqa_k1_s1 --key xx --tag oqa_recover
  python repro/official/officeqa_recover.py ... --max-empty 8 --tag oqa_smoke   # cheap smoke
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SKILLOPT_DIR = REPO_ROOT / "SkillOpt"
ENV_FILE = REPO_ROOT / ".env"

def load_env_file(path: Path) -> dict:
    if not path.is_file():
        sys.exit(f"[oqa] .env not found at {path}")
    out = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def load_evaluator():
    path = SKILLOPT_DIR / "skillopt" / "envs" / "officeqa" / "evaluator.py"
    spec = importlib.util.spec_from_file_location("_oqa_eval", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def load_gold() -> dict:
    p = SKILLOPT_DIR / "data" / "officeqa_split" / "test" / "test.csv"
    gold = {}
    with open(p, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            gold[str(row["uid"]).strip()] = str(row.get("answer", "")).strip()
    return gold


def load_k1_rows(tag: str) -> list[dict]:
    p = SKILLOPT_DIR / "outputs" / tag / "test_eval" / "results.jsonl"
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k1-tag", default="officeqa_k1_s1", help="Run tag with cached officeqa K1 test_eval.")
    ap.add_argument("--key", choices=["env", "dion", "yh", "yw", "tt", "xx", "xnyu", "x2"], default="xx")
    ap.add_argument("--max-empty", type=int, default=0, help="0=all empties; >0 caps (smoke).")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--tag", default="oqa_recover")
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()

    env_vars = load_env_file(ENV_FILE)
    key_val = env_vars.get("AZURE_OPENAI_API_KEY", "")
    if args.key != "env":
        kname = f"MODEL_KEY_{args.key.upper()}"
        if kname not in env_vars:
            sys.exit(f"[oqa] {kname} not in .env")
        key_val = env_vars[kname]
    endpoint = env_vars.get("AZURE_OPENAI_ENDPOINT", "https://api.openai.com/v1")

    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(SKILLOPT_DIR))
    os.chdir(SKILLOPT_DIR)
    os.environ["TARGET_TEMPERATURE"] = "0"
    os.environ["AZURE_OPENAI_ENDPOINT"] = endpoint
    os.environ["AZURE_OPENAI_API_KEY"] = key_val

    ev = load_evaluator()
    gold = load_gold()
    rows = load_k1_rows(args.k1_tag)

    def is_empty(r: dict) -> bool:
        return not str(r.get("predicted_answer", "")).strip()

    empties = [r for r in rows if is_empty(r)]
    if args.max_empty > 0:
        empties = empties[: args.max_empty]
    n = len(rows)
    orig_correct = sum(int(r.get("hard", 0)) for r in rows)
    print("=" * 72)
    print(f"[oqa] k1_tag={args.k1_tag} n={n} orig_acc={orig_correct / n:.4f} "
          f"empties={sum(1 for r in rows if is_empty(r))} recovering={len(empties)} key={args.key}")
    print("=" * 72)
    if args.dry:
        print("[oqa] --dry: no model calls.")
        return 0

    from skillopt.model import chat_target, set_reasoning_effort, set_target_backend, set_target_deployment
    from skillopt.model.azure_openai import configure_azure_openai
    from sage.finalizer import FINALIZER_SYS, build_finalizer_user, parse_finalized
    configure_azure_openai(auth_mode="openai_compatible", endpoint=endpoint, api_key=key_val)
    set_target_backend("openai_chat")
    set_target_deployment(env_vars.get("TARGET_MODEL", "base-chat"))
    set_reasoning_effort(None)

    def recover(r: dict) -> dict:
        # Trace-Faithful Finalizer (sage/finalizer): extract-only re-emit from the cached
        # trace; NONE sentinel -> keep empty. Byte-identical prompt/parse to the proven
        # +13.4 path, now routed through the reusable component.
        q = str(r.get("question", "") or r.get("task_description", ""))
        rid = str(r.get("id"))
        try:
            out, _ = chat_target(system=FINALIZER_SYS, user=build_finalizer_user(q, str(r.get("response", ""))),
                                 max_completion_tokens=200, retries=4, stage="rollout")
        except Exception as e:  # noqa: BLE001
            return {"id": rid, "recovered": 0, "extracted": "", "error": str(e)[:200]}
        ext = parse_finalized(out)
        if ext is None:
            return {"id": rid, "recovered": 0, "extracted": ""}
        g = gold.get(rid, "")
        em = int(ev.evaluate(ext, g)["em"]) if g else 0
        return {"id": rid, "recovered": em, "extracted": ext, "gold": g}

    t0 = time.time()
    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(recover, r): r for r in empties}
        for i, fut in enumerate(as_completed(futs), 1):
            results.append(fut.result())
            if i % 20 == 0:
                print(f"[oqa] {i}/{len(empties)} done ({time.time() - t0:.0f}s)")

    n_extracted = sum(1 for r in results if r.get("extracted") and not r["extracted"].upper().startswith("NONE"))
    n_recovered = sum(r["recovered"] for r in results)
    corrected_correct = orig_correct + n_recovered
    summary = {
        "tag": args.tag, "k1_tag": args.k1_tag, "n": n,
        "orig_acc": round(orig_correct / n, 4),
        "n_empty": sum(1 for r in rows if is_empty(r)), "n_recovered_attempted": len(empties),
        "n_extracted_nonnull": n_extracted, "n_recovered_correct": n_recovered,
        "corrected_acc": round(corrected_correct / n, 4),
        "delta": round((corrected_correct - orig_correct) / n, 4), "wall_s": round(time.time() - t0, 1),
    }
    out_dir = SKILLOPT_DIR / "outputs" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(out_dir / "results.jsonl", "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("=" * 72)
    print(f"[oqa] orig K1 acc = {summary['orig_acc']:.4f}  ({orig_correct}/{n})")
    print(f"[oqa] empties={summary['n_empty']} recovered_attempted={len(empties)} "
          f"extracted_nonnull={n_extracted} recovered_CORRECT={n_recovered}")
    print(f"[oqa] corrected K1 acc = {summary['corrected_acc']:.4f}  (delta {summary['delta']:+.4f})")
    print(f"[oqa] summary: outputs/{args.tag}/summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
