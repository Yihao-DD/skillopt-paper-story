"""并行跑多个 run_experiment seed，自动分配三把本地 model key。

策略（用户 2026-06-14）：单任务默认 dion（第三把）；并行任务把 dion/yh/yw 轮转分给各进程。
轮转顺序 = [dion, yh, yw]，所以 job 0 始终 dion（满足"不能并行时首选第三个"）。

用法（'--' 之后的参数原样透传给 scripts/run_experiment.py）：
  python tools/run_parallel.py --seeds 1 2 3 -- --full --gate-split val --gen-split train \
         --num-epochs 2 --n 10 --tag attr-smoke
每个 seed 起一个进程，追加 --seed <S> --key <K>；若透传里有 --tag，则各进程 tag → <tag>-s<S> 防覆盖。
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

KEYS = ["dion", "yh", "yw"]  # job 0 -> dion（单任务默认第三把）


def main() -> int:
    argv = sys.argv[1:]
    passthru: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        passthru = argv[i + 1:]
        argv = argv[:i]
    ap = argparse.ArgumentParser(description="并行跑多 seed，自动分配 3 把 model key（dion/yh/yw 轮转）")
    ap.add_argument("--seeds", type=int, nargs="+", required=True, help="要并行跑的 seed 列表")
    a = ap.parse_args(argv)

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    script = os.path.join(root, "scripts", "run_experiment.py")
    base_tag = passthru[passthru.index("--tag") + 1] if "--tag" in passthru else None

    procs = []
    for i, s in enumerate(a.seeds):
        key = KEYS[i % len(KEYS)]
        cmd = [sys.executable, script, *passthru, "--seed", str(s), "--key", key]
        if base_tag is not None:
            cmd[cmd.index("--tag") + 1] = f"{base_tag}-s{s}"
        print(f"[launch] seed={s} key={key} :: {' '.join(cmd[2:])}", flush=True)
        procs.append((s, key, subprocess.Popen(cmd, cwd=root)))

    rc = 0
    for s, key, p in procs:
        c = p.wait()
        print(f"[done] seed={s} key={key} exit={c}", flush=True)
        rc = rc or c
    return rc


if __name__ == "__main__":
    sys.exit(main())
