"""What the frozen trunk's features hold of the block pose, apart from any trained projector: a ridge probe and a small
MLP probe from the 512-d features to the pose, fit on the split's training episodes and read on its validation ones.
With ``--level1-run`` and ``--export`` the probes read that export's 48-d latents instead (its projector on the features).

Usage (after ``source hwm_pusht/env.sh``): python hwm_pusht/tools/probe_features.py <feature store> <split name> [--device cpu]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from wm_dagger.adapters.world_models.pusht_trainable import pose_errors, pose_features
from wm_dagger.replay.buffer import ReplayBuffer
from wm_dagger.replay.split import read_split


def load(store: ReplayBuffer, episode_ids, device) -> tuple[torch.Tensor, torch.Tensor]:
    arrays = [store.arrays(episode_id) for episode_id in episode_ids]
    features = torch.as_tensor(np.concatenate([a["features"] for a in arrays]), device=device)
    return features, pose_features(torch.as_tensor(np.concatenate([a["state"] for a in arrays]), device=device))


def report(name: str, predicted: torch.Tensor, target: torch.Tensor) -> None:
    position, angle = pose_errors(predicted, target)
    print(f"  {name:28s} {position.mean():6.1f} px (median {position.median():5.1f})   {angle.mean():.3f} rad (median {angle.median():.3f})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("store", type=Path)
    parser.add_argument("split")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--level1-run", type=Path)
    parser.add_argument("--export")
    args = parser.parse_args()
    store = ReplayBuffer(args.store)
    split = read_split(store, args.split)["episodes"]
    (x, y), (xv, yv) = (load(store, split[name], args.device) for name in ("train", "val"))
    if args.level1_run is not None:
        from hwm_pusht.level1.frozen_trunk import load_level1
        network = load_level1(args.level1_run, args.export, args.device).network
        with torch.no_grad():
            x, xv = network.encode_frames(x[None])[0], network.encode_frames(xv[None])[0]
    mean, std = x.mean(0), x.std(0).clamp_min(1e-6)
    x, xv = (x - mean) / std, (xv - mean) / std
    print(f"{len(x)} training frames, {len(xv)} validation frames")

    bias = lambda rows: torch.cat((rows, torch.ones(len(rows), 1, device=rows.device)), dim=1).double()
    for ridge in (1e-3, 1e-1, 1.0):
        gram = bias(x).T @ bias(x) + ridge * len(x) * torch.eye(x.shape[1] + 1, dtype=torch.float64, device=x.device)
        weights = torch.linalg.solve(gram, bias(x).T @ y.double())
        print(f"ridge {ridge:g}")
        report("training", (bias(x) @ weights).float(), y)
        report("validation", (bias(xv) @ weights).float(), yv)

    torch.manual_seed(0)
    probe = nn.Sequential(nn.Linear(x.shape[1], 1024), nn.GELU(), nn.Linear(1024, 1024), nn.GELU(), nn.Linear(1024, 4)).to(args.device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    for epoch in range(1, args.epochs + 1):
        for rows in torch.randperm(len(x), device=x.device).split(512):
            loss = nn.functional.smooth_l1_loss(probe(x[rows]), y[rows], beta=0.05)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        schedule.step()
        if epoch in (10, 30, 100, args.epochs):
            with torch.no_grad():
                print(f"MLP {x.shape[1]}-1024-1024-4, epoch {epoch}")
                report("training", probe(x), y)
                report("validation", probe(xv), yv)


if __name__ == "__main__":
    main()
