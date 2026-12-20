"""Cache the level-1 latents of a frozen-trunk run from the feature store: the run's projector on the stored trunk
features, in evaluation mode and fp32. The cache has ``hwm_univtac``'s format, with the pusher state [x, y, vx, vy]
under its ``joints`` key, so ``hwm_univtac/scripts/train_level2.py`` trains level 2 on it.

Usage (after ``source hwm_pusht/env.sh``):
    python hwm_pusht/scripts/build_latents.py --machine hwm_pusht/configs/spark.json --level1-run <run dir> --export wm_best.pt
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from wm_dagger.replay.buffer import ReplayBuffer
from wm_dagger.replay.split import read_split

from hwm_pusht.level1.frozen_trunk import FEATURE_KEY, load_level1
from hwm_univtac.common import latents_folder, load_json, sha256_of
from hwm_univtac.level2.latents import write_cache


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--machine", required=True, type=Path)
    parser.add_argument("--level1-run", required=True, type=Path)
    parser.add_argument("--export", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    machine, config = load_json(args.machine), load_json(args.level1_run / "config.json")
    features = ReplayBuffer(config["run"]["feature_store"])
    split = read_split(features, config["run"]["split"]["name"])
    if split["sha256"] != config["run"]["split"]["sha256"]:
        raise ValueError("the store's split differs from the one the level-1 run trained on")
    model = load_level1(args.level1_run, args.export, args.device)

    def encode(episode_ids: list[str]) -> dict[str, np.ndarray]:
        z, pusher, actions = [], [], []
        for episode_id in episode_ids:
            arrays = features.arrays(episode_id)
            cached = torch.as_tensor(np.array(arrays[FEATURE_KEY]), device=model.device)[None]
            z.append(model.network.encode_frames(cached)[0].cpu().numpy())
            pusher.append(np.concatenate((arrays["agent_pos"], arrays["agent_vel"]), axis=1).astype(np.float32))
            actions.append(np.asarray(arrays["actions"], dtype=np.float32))
        return {"z": np.concatenate(z), "joints": np.concatenate(pusher), "actions": np.concatenate(actions),
                "steps": np.asarray([len(a) for a in actions], dtype=np.int64), "episode_ids": np.asarray(episode_ids)}

    started = time.time()
    partitions = {name: encode(split["episodes"][name]) for name in ("train", "val")}
    folder = latents_folder(machine, args.level1_run, args.export)
    write_cache(folder, partitions, {
        "level1_run": str(args.level1_run), "export": args.export, "export_sha256": sha256_of(args.level1_run / args.export),
        "task": "pusht", "source": "feature store", "feature_store": str(features.root),
        "split": config["run"]["split"]["name"], "split_sha256": split["sha256"],
        "episodes": {name: len(arrays["steps"]) for name, arrays in partitions.items()}, "complete": True,
        "frames": {name: int(len(arrays["z"])) for name, arrays in partitions.items()},
        "seconds": round(time.time() - started, 1), "created": time.strftime("%Y-%m-%d %H:%M:%S")})
    print(f"wrote {folder} in {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
