"""SpreadsheetBench task dataloader."""
from __future__ import annotations

import hashlib
import json
import os

from skillopt.datasets.base import BatchSpec, SplitDataLoader


class SpreadsheetBenchDataLoader(SplitDataLoader):
    """SpreadsheetBench dataloader.

    Each split directory contains a .json file (JSON array of task items).
    Spreadsheet files referenced by items live under a separate ``data_root``.
    """

    def __init__(
        self,
        split_dir: str = "",
        data_path: str = "",
        split_mode: str = "ratio",
        split_ratio: str = "2:1:7",
        split_seed: int = 42,
        split_output_dir: str = "",
        data_root: str = "",
        seed: int = 42,
        limit: int = 0,
        **kwargs,
    ) -> None:
        super().__init__(
            split_dir=split_dir,
            data_path=data_path,
            split_mode=split_mode,
            split_ratio=split_ratio,
            split_seed=split_seed,
            split_output_dir=split_output_dir,
            seed=seed,
            limit=limit,
        )
        self.data_root = data_root
        # Curriculum batching (Arm A "Conservative Polish"). OFF by default: the
        # official random-batch path (super().plan_train_epoch) is byte-identical
        # unless `curriculum_mode` is set in the config.
        self._curriculum_mode = "off"
        self._curriculum_hard_ids: list[str] = []
        self._curriculum_n_hard = 20
        self._curriculum_n_random = 20

    def setup(self, cfg: dict) -> None:
        super().setup(cfg)
        self._curriculum_mode = str(cfg.get("curriculum_mode", "off") or "off").strip().lower()
        self._curriculum_n_hard = int(cfg.get("curriculum_n_hard", 20) or 20)
        self._curriculum_n_random = int(cfg.get("curriculum_n_random", 20) or 20)
        if self._curriculum_mode != "off":
            from sage.curriculum import load_hard_pool

            self._curriculum_hard_ids = load_hard_pool(
                str(cfg.get("curriculum_hard_pool", "") or "")
            )
            self._log_curriculum_info(cfg)

    def _log_curriculum_info(self, cfg: dict) -> None:
        """Record the curriculum knobs + hard pool + init-skill hash (Arm A spec)."""
        info = {
            "curriculum_mode": self._curriculum_mode,
            "n_hard": self._curriculum_n_hard,
            "n_random": self._curriculum_n_random,
            "hard_pool_size": len(self._curriculum_hard_ids),
            "hard_pool_ids": self._curriculum_hard_ids,
            "init_skill_hash": self._init_skill_hash(cfg),
        }
        print(
            f"  [curriculum] mode={self._curriculum_mode} "
            f"n_hard={self._curriculum_n_hard} n_random={self._curriculum_n_random} "
            f"hard_pool={len(self._curriculum_hard_ids)} "
            f"init_skill_hash={info['init_skill_hash']}"
        )
        out_root = str(cfg.get("out_root", "") or "")
        if out_root:
            try:
                os.makedirs(out_root, exist_ok=True)
                with open(os.path.join(out_root, "curriculum_info.json"), "w", encoding="utf-8") as f:
                    json.dump(info, f, ensure_ascii=False, indent=2)
            except OSError:
                pass

    @staticmethod
    def _init_skill_hash(cfg: dict) -> str:
        path = str(cfg.get("skill_init", "") or "")
        if not path or not os.path.isfile(path):
            return ""
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()[:16]

    def plan_train_epoch(self, *, epoch, steps_per_epoch, accumulation, batch_size, seed, **kwargs):
        # OFF (default) → official random-batch schedule, byte-identical.
        if self._curriculum_mode != "hard_random":
            return super().plan_train_epoch(
                epoch=epoch,
                steps_per_epoch=steps_per_epoch,
                accumulation=accumulation,
                batch_size=batch_size,
                seed=seed,
                **kwargs,
            )
        # ON → each batch = n_hard from the fixed hard pool + n_random from the
        # rest, on the SAME schedule slots / per-batch seeds as the official run.
        from sage.curriculum import plan_curriculum_epoch

        planned = plan_curriculum_epoch(
            list(self.train_items),
            self._curriculum_hard_ids,
            n_hard=self._curriculum_n_hard,
            n_random=self._curriculum_n_random,
            epoch=epoch,
            steps_per_epoch=steps_per_epoch,
            accumulation=accumulation,
            seed=seed,
        )
        return [
            BatchSpec(
                phase="train",
                split="train",
                seed=bseed,
                batch_size=len(payload),
                payload=payload,
            )
            for bseed, payload in planned
        ]
