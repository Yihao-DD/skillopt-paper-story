#!/usr/bin/env python3
"""Build the uniform ALFWorld selection splits (alfworld_sel_v18 / alfworld_sel_v60).

Mirrors the other benchmarks' sel_v18/v60 layout: train35 / val18 ⊂ val60 / test82,
drawn from ALFWorld's train / valid_seen / valid_unseen pools. The ``gamefile`` is an
ABSOLUTE path on purpose — TextWorld resolves relative paths against the cwd, so a
relative path would break at run time. val ⊥ test (val from valid_seen, test from
valid_unseen), an anti-oracle selection set.

Requires the downloaded ALFWorld data (set ``ALFWORLD_DATA`` or pass --alfworld-data);
run ``sage_launch_alfworld.py --setup`` to install alfworld + download the data first.

Usage:
    python tools/build_alfworld_splits.py --alfworld-data /path/to/alfworld_data
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import random
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_BASE = REPO_ROOT / "SkillOpt" / "data"


def games(alfworld_data: str, split: str) -> list[str]:
    pattern = os.path.join(alfworld_data, "json_2.1.1", split, "**", "game.tw-pddl")
    return sorted(glob.glob(pattern, recursive=True))


def item(alfworld_data: str, gamefile: str) -> dict:
    rel = os.path.relpath(gamefile, alfworld_data).replace("\\", "/")  # json_2.1.1/<split>/<task>/<trial>/game.tw-pddl
    return {"id": rel.replace("/", "__"), "gamefile": gamefile}         # absolute gamefile, stable id


def ttype(gamefile: str) -> str:
    return gamefile.replace("\\", "/").split("/")[-3].rsplit("-", 4)[0]  # task folder -> task type prefix


def writedir(out_dir: str, train: list, val: list, test: list) -> None:
    for name, items in (("train", train), ("val", val), ("test", test)):
        os.makedirs(os.path.join(out_dir, name), exist_ok=True)
        with open(os.path.join(out_dir, name, "items.json"), "w", encoding="utf-8") as fh:
            json.dump(items, fh, ensure_ascii=False, indent=2)


def build(alfworld_data: str, out_base: str, seed: int,
          train_size: int, val_sizes: list[int], test_size: int) -> None:
    tr, se, us = games(alfworld_data, "train"), games(alfworld_data, "valid_seen"), games(alfworld_data, "valid_unseen")
    print(f"pools: train={len(tr)} valid_seen={len(se)} valid_unseen={len(us)}")
    rng = random.Random(seed)
    rng.shuffle(tr)
    rng.shuffle(se)
    rng.shuffle(us)

    max_val = max(val_sizes)
    train = [item(alfworld_data, g) for g in tr[:train_size]]
    val_pool = [item(alfworld_data, g) for g in se[:max_val]]   # nested: smaller val is a prefix of larger
    test = [item(alfworld_data, g) for g in us[:test_size]]

    for vs in sorted(val_sizes):
        out_dir = os.path.join(out_base, f"alfworld_sel_v{vs}")
        writedir(out_dir, train, val_pool[:vs], test)
        print(f"built alfworld_sel_v{vs}: train/val/test = {len(train)}/{len(val_pool[:vs])}/{len(test)}")

    val_ids = {i["id"] for i in val_pool}
    test_ids = {i["id"] for i in test}
    print("val disjoint from test:", val_ids.isdisjoint(test_ids))
    print("train task types:", dict(collections.Counter(ttype(g["gamefile"]) for g in train)))
    print("test  task types:", dict(collections.Counter(ttype(g["gamefile"]) for g in test)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build ALFWorld sel_v18 / sel_v60 selection splits.")
    ap.add_argument("--alfworld-data", default=os.environ.get("ALFWORLD_DATA"),
                    help="downloaded ALFWorld data dir (or env ALFWORLD_DATA)")
    ap.add_argument("--out-base", default=str(DEFAULT_OUT_BASE),
                    help="dir to write alfworld_sel_v<N> under (default: SkillOpt/data)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--train-size", type=int, default=35)
    ap.add_argument("--val-sizes", type=int, nargs="+", default=[18, 60])
    ap.add_argument("--test-size", type=int, default=82)
    args = ap.parse_args(argv)

    if not args.alfworld_data:
        raise SystemExit("[alfworld-splits] ALFWORLD_DATA not set; pass --alfworld-data")
    if not os.path.isdir(os.path.join(args.alfworld_data, "json_2.1.1")):
        raise SystemExit(f"[alfworld-splits] no json_2.1.1/ under {args.alfworld_data}; "
                         "run sage_launch_alfworld.py --setup to download the data first")

    build(args.alfworld_data, args.out_base, args.seed,
          args.train_size, args.val_sizes, args.test_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
