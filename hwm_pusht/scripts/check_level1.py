"""Read-outs of a level-1 export on stored episodes: the block pose read from true and rolled-out latents (pose head
and ridge probe) and the prediction loss, on the split's two partitions and on the noisy replays of ``--noisy-tag``
grouped by noise level. The noisy replays are test data only; their features are added to the store when missing.

Usage (after ``source hwm_pusht/env.sh``):
    python hwm_pusht/scripts/check_level1.py --machine hwm_pusht/configs/spark.json --level1-run <run dir> --export wm_best.pt \
        --noisy-tag dinowm_val --out <run dir>/check_wm_best.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from wm_dagger.adapters.world_models.pusht_trainable import HISTORY, WINDOW
from wm_dagger.evaluation import prediction_error
from wm_dagger.replay.buffer import ReplayBuffer
from wm_dagger.replay.split import read_split

from hwm_pusht.level1.frozen_trunk import build_feature_store, load_level1
from hwm_univtac.common import load_json

KEPT = ("windows", "pred_loss", "pred_loss_k", "pose_head_pos_err_px_obs", "pose_head_angle_err_rad_obs", "pose_head_pos_err_px_roll_k",
        "pose_head_angle_err_rad_roll_k", "probe_pos_err_px_obs", "probe_angle_err_rad_obs", "probe_pos_err_px_roll_k",
        "probe_angle_err_rad_roll_k", "latent_std_median")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--machine", required=True, type=Path)
    parser.add_argument("--level1-run", required=True, type=Path)
    parser.add_argument("--export", required=True)
    parser.add_argument("--noisy-tag", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    machine, config = load_json(args.machine), load_json(args.level1_run / "config.json")
    model = load_level1(args.level1_run, args.export, args.device)
    features = ReplayBuffer(config["run"]["feature_store"])
    images = ReplayBuffer(Path(machine["episodes_root"]) / "pusht")
    split = read_split(features, config["run"]["split"]["name"])
    sets = {"train": split["episodes"]["train"], "val": split["episodes"]["val"]}
    for episode_id in images.episode_ids():
        if episode_id.startswith(f"{args.noisy_tag}-"):
            noise = images.meta(episode_id)["metadata"]["noise_std_px"]
            if noise > 0:
                sets.setdefault(f"{args.noisy_tag} noise {noise:g} px", []).append(episode_id)
    noisy = [episode_id for name, ids in sets.items() if name not in ("train", "val") for episode_id in ids]
    print(json.dumps(build_feature_store(images, features, model.network, noisy, device=model.device)), flush=True)
    result = {}
    for name, episode_ids in sets.items():
        metrics = prediction_error(model, features, episode_ids, sequence_length=WINDOW, max_start_padding=HISTORY, batch_size=100)
        result[name] = {"episodes": len(episode_ids), **{key: metrics[key] for key in KEPT}}
        print(f"{name}: head {metrics['pose_head_pos_err_px_obs']:.1f} px / {metrics['pose_head_angle_err_rad_obs']:.3f} rad, "
              f"probe {metrics['probe_pos_err_px_obs']:.1f} px / {metrics['probe_angle_err_rad_obs']:.3f} rad, "
              f"pred_loss {metrics['pred_loss']:.4f} ({metrics['windows']} windows)", flush=True)
    args.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
