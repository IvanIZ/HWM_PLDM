"""Train HWM's high-level model on the cached latents of one level-1 export.

Usage (after ``source hwm_univtac/env.sh``):
    python hwm_univtac/scripts/train_level2.py --machine hwm_univtac/configs/spark.json --config hwm_univtac/configs/hwm_franka.json \
        --level1-run <run dir> --export wm_best.pt --run-dir <hwm_root>/level2/<name>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from hwm_univtac.common import git_state, latents_folder, load_json
from hwm_univtac.level2.latents import LatentEpisodes
from hwm_univtac.level2.model import HighLevelModel, Level2Config
from hwm_univtac.level2.training import Level2TrainConfig, train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--machine", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--level1-run", required=True, type=Path)
    parser.add_argument("--export", required=True)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    machine, config = load_json(args.machine), load_json(args.config)
    folder = latents_folder(machine, args.level1_run, args.export)
    cache_meta = load_json(folder / "meta.json")
    level1 = load_json(args.level1_run / "config.json")
    device = torch.device(args.device)
    train_data, val_data = LatentEpisodes(folder / "train.npz", device), LatentEpisodes(folder / "val.npz", device)
    train_cfg = Level2TrainConfig(**config["level2_training"])
    torch.manual_seed(train_cfg.seed)
    model = HighLevelModel(Level2Config(**config["level2_model"]), action_mean=level1["action_mean"], action_std=level1["action_std"],
                           proprio_mean=level1["proprio_mean"], proprio_std=level1["proprio_std"])
    counts = {name: sum(p.numel() for p in module.parameters()) for name, module in
              (("action_encoder", model.action_encoder), ("predictor", model.predictor))}
    print(f"parameters {counts}; train {len(train_data)} episodes, val {len(val_data)}", flush=True)
    provenance = {"config": str(args.config), "latents": str(folder), "latents_meta": cache_meta, "parameters": counts,
                  "hwm_repo": git_state(Path(__file__).resolve().parents[2])}
    print(json.dumps(train(model, train_data, val_data, train_cfg, args.run_dir, provenance=provenance)), flush=True)


if __name__ == "__main__":
    main()
