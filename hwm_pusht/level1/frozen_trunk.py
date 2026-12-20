"""wm-dagger's Push-T world model (the v3 recipe) with its ResNet-18 trunk frozen at the ImageNet weights.

The frozen trunk (FrozenBatchNorm, no augmentation) is a fixed function of a frame, so its 512-d features are computed
once into a feature store: the image store's episode ids, actions and labels, with one ``features`` array per episode
in place of the frames. wm-dagger's ``Trainer`` and the Push-T objective then run unchanged on that store; the
projector, the predictors and the pose head train. The network takes frames or cached features, so one export serves
training and planning. ``model_cfg["ensemble"]`` above 1 trains that many predictors on the shared projector and head.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from wm_dagger.adapters.world_models._pusht_network import EMBED_DIM, PushTNetwork, preprocess
from wm_dagger.adapters.world_models.pusht_trainable import POSE_KEY, ObjectiveConfig, TrainablePushTWM, pose_features
from wm_dagger.replay.buffer import ReplayBuffer
from wm_dagger.types import Episode, SequenceBatch

from hwm_univtac.ensemble import EnsemblePredictor, each_member

FEATURE_KEY = "features"
FEATURE_DIM = 512
LABEL_KEYS = ("agent_pos", "agent_vel", POSE_KEY)


class FrozenTrunkNetwork(PushTNetwork):
    """``PushTNetwork`` whose ``encode_frames`` takes uint8 frames [B, T, 3, H, W] or the trunk's features [B, T, 512]."""

    def trunk_features(self, vision: torch.Tensor) -> torch.Tensor:
        images = preprocess(vision, self.image_hw)
        batch, time_ = images.shape[:2]
        flat = images.flatten(0, 1).contiguous(memory_format=torch.channels_last)
        return self.vision_encoder(flat).reshape(batch, time_, FEATURE_DIM)

    def encode_frames(self, vision: torch.Tensor) -> torch.Tensor:
        features = self.trunk_features(vision) if vision.dtype == torch.uint8 else vision
        if features.ndim != 3 or features.shape[-1] != FEATURE_DIM:
            raise ValueError("expected uint8 frames [batch, time, 3, height, width] or trunk features [batch, time, 512]")
        batch, time_ = features.shape[:2]
        return self.projector(features.flatten(0, 1)).reshape(batch, time_, EMBED_DIM)


class FrozenTrunkPushT(TrainablePushTWM):
    """``TrainablePushTWM`` trained on feature-store batches; it plans from frames."""

    def __init__(self, model_cfg: Mapping[str, Any], objective: ObjectiveConfig, *,
                 pretrained: Mapping[str, str | Path] | None = None, device: str | torch.device = "cpu"):
        super().__init__(model_cfg, objective, pretrained=pretrained, device=device)
        self.network.__class__ = FrozenTrunkNetwork         # same parameters and initialization as the end-to-end model
        self.network.vision_encoder.requires_grad_(False)
        if model_cfg.get("ensemble", 1) > 1:
            self.network.predictor = EnsemblePredictor(self.network.predictor, model_cfg["ensemble"]).to(self.device)

    def loss(self, batch: SequenceBatch) -> tuple[torch.Tensor, dict[str, float]]:
        """With an ensemble, the objective averaged over its predictors: one pass per predictor on the same batch, so
        the shared parts learn from the mean (each pass draws its own SIGReg projections). The projector's running
        statistics move in the first pass only."""
        if not isinstance(self.network.predictor, EnsemblePredictor):
            return super().loss(batch)
        norms = [module for module in self.network.projector.modules() if isinstance(module, torch.nn.BatchNorm1d)]
        momenta = [norm.momentum for norm in norms]
        passes = []
        for _ in each_member(self.network.predictor):
            passes.append(super().loss(batch))
            for norm in norms:
                norm.momentum = 0.0
        for norm, momentum in zip(norms, momenta):
            norm.momentum = momentum
        return (torch.stack([loss for loss, _ in passes]).mean(),
                {key: sum(metrics[key] for _, metrics in passes) / len(passes) for key in passes[0][1]})

    def _tensors(self, batch: SequenceBatch) -> dict[str, torch.Tensor]:
        observations = batch.observations
        for key in (FEATURE_KEY, *LABEL_KEYS):
            if key not in observations:
                raise KeyError(f"feature-store batches need observation {key!r}")
        to = lambda key: torch.as_tensor(np.asarray(observations[key]), device=self.device).float()
        return {"vision": to(FEATURE_KEY), "pusher": torch.cat((to("agent_pos"), to("agent_vel")), dim=-1),
                "pose": pose_features(to(POSE_KEY)),
                "actions": torch.as_tensor(np.asarray(batch.actions), device=self.device).float()}

    def parameter_groups(self) -> list[dict[str, Any]]:
        return [{"name": "new_modules", "params": [p for p in self.network.parameters() if p.requires_grad]}]

    # what hwm_univtac's planners read from a level-1 world model
    @property
    def model(self) -> FrozenTrunkNetwork:
        return self.network

    def normalize_actions(self, raw_actions: Any) -> torch.Tensor:
        actions = torch.as_tensor(raw_actions, dtype=torch.float32, device=self.device)
        return (actions - self.network.action_mean[0]) / self.network.action_std[0]

    def denormalize_actions(self, actions_norm: Any) -> torch.Tensor:
        actions = torch.as_tensor(actions_norm, dtype=torch.float32, device=self.device)
        return actions * self.network.action_std[0] + self.network.action_mean[0]

    def export_config(self) -> dict[str, Any]:
        return {**super().export_config(), "encoder": "trunk frozen at the pretrained weights; trained on cached trunk features"}


def load_level1(run_dir: str | Path, export: str, device: str | torch.device) -> FrozenTrunkPushT:
    """A level-1 export of a run directory, ready to encode frames and roll out (strict state dict)."""
    run_dir = Path(run_dir)
    config = json.loads((run_dir / "config.json").read_text())
    model = FrozenTrunkPushT(config["model_cfg"], ObjectiveConfig(**config["objective"]), device=device)
    state = torch.load(run_dir / export, map_location="cpu", weights_only=True)["state_dict"]
    model.network.load_state_dict(state, strict=True)
    model.normalization = config["normalization"]
    return model.eval()


@torch.no_grad()
def build_feature_store(images: ReplayBuffer, features: ReplayBuffer, network: FrozenTrunkNetwork, episode_ids: Sequence[str], *,
                        device: torch.device, log_every: int = 500) -> dict[str, Any]:
    """Write every episode not yet in ``features``; the trunk runs in fp32, as the planner encodes a frame."""
    network.to(device).eval()
    started = time.time()
    added = 0
    for number, episode_id in enumerate(episode_ids, 1):
        if episode_id in features:
            continue
        arrays = images.arrays(episode_id)
        frames = torch.as_tensor(np.array(arrays["vision"]), device=device)[None]
        cached = network.trunk_features(frames)[0].float().cpu().numpy()
        labels = {key: np.asarray(arrays[key]) for key in LABEL_KEYS}
        observations = [{FEATURE_KEY: cached[t], **{key: value[t] for key, value in labels.items()}} for t in range(len(cached))]
        meta = images.meta(episode_id)
        features.add([Episode(episode_id, observations, list(np.asarray(arrays["actions"])), meta["success"], meta["metadata"])])
        added += 1
        if number % log_every == 0:
            print(f"[features] {number}/{len(episode_ids)} episodes ({time.time() - started:.0f} s)", flush=True)
    return {"episodes": len(episode_ids), "added": added, "seconds": round(time.time() - started, 1)}
