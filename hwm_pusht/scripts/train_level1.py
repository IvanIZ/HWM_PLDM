"""Level 1 with the frozen trunk: build the feature store if needed, then train through wm-dagger's Trainer.

Usage (after ``source hwm_pusht/env.sh``):
    python hwm_pusht/scripts/train_level1.py --machine hwm_pusht/configs/spark.json \
        --config hwm_pusht/configs/level1_frozen_trunk_ens5_clean.json --run-dir <models_root>/pusht/<run> --steps 20000
The run directory receives config.json, metrics.jsonl, wm_step_*.pt, wm_best.pt, wm_best_aux.pt, wm_final.pt, checkpoint.pt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from common import git_commit, load_json                                    # wm-dagger/scripts
from wm_dagger.adapters.datasets.feature_replay import KeyedSampler
from wm_dagger.adapters.world_models.pusht_trainable import HISTORY, WINDOW, ObjectiveConfig
from wm_dagger.learning.trainer import Trainer, TrainerConfig
from wm_dagger.replay.buffer import ReplayBuffer
from wm_dagger.replay.split import read_split

from hwm_pusht.level1.frozen_trunk import FEATURE_KEY, LABEL_KEYS, FrozenTrunkPushT, build_feature_store
from hwm_univtac.level1.frozen_encoders import copy_split


def feature_store(machine: dict, task: str) -> ReplayBuffer:
    return ReplayBuffer(Path(machine["hwm_root"]) / "features" / f"{task}_imagenet_trunk")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--machine", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--steps", required=True, type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    args.config = args.config.resolve()
    machine, config = load_json(args.machine), load_json(args.config)
    device = torch.device(args.device)
    objective = ObjectiveConfig(**config["objective"])
    images = ReplayBuffer(Path(machine["episodes_root"]) / config["task"])
    split = read_split(images, config["split"])
    features = feature_store(machine, config["task"])
    episode_ids = split["episodes"]["train"] + split["episodes"]["val"]
    if any(episode_id not in features for episode_id in episode_ids):
        trunk = FrozenTrunkPushT(config["model_cfg"], objective, pretrained=machine["pretrained"]).network
        print(json.dumps(build_feature_store(images, features, trunk, episode_ids, device=device)), flush=True)
        del trunk
    copy_split(images, features, config["split"])
    split = read_split(features, config["split"])

    torch.manual_seed(config["seed"])
    model = FrozenTrunkPushT(config["model_cfg"], objective, pretrained=machine["pretrained"], device=device)
    model.fit_normalization(features, split["episodes"]["train"])
    sampler = KeyedSampler(split["episodes"]["train"], keys=(FEATURE_KEY, *LABEL_KEYS), max_start_padding=HISTORY, seed=config["seed"])
    trainer_cfg = TrainerConfig(sequence_length=WINDOW, **config["trainer"])
    run_info = {
        "experiment_config": str(args.config), "experiment_config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "machine": machine["machine"], "split": {"name": config["split"], "sha256": split["sha256"]},
        "wm_dagger": git_commit(Path(machine["wm_dagger_root"])), "hwm_repo": git_commit(Path(__file__).resolve().parents[2]),
        "torch": torch.__version__, "device": args.device, "encoder": "frozen trunk", "feature_store": str(features.root),
    }
    trainer = Trainer(model, sampler, features, trainer_cfg, args.run_dir, val_episode_ids=split["episodes"]["val"], run_info=run_info)
    if args.resume:
        trainer.load_checkpoint()
    print(f"train {len(split['episodes']['train'])} episodes / val {len(split['episodes']['val'])}; "
          f"windows {len(sampler.index(features, trainer_cfg.sequence_length))}", flush=True)
    started = time.time()
    summary = trainer.run(args.steps)
    print(json.dumps({"final_step": trainer.step_count, "seconds": round(time.time() - started, 1), **summary}), flush=True)


if __name__ == "__main__":
    main()
