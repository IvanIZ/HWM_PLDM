"""Model A with both pretrained encoders frozen, trained on cached trunk features.

The frozen trunks (FrozenBatchNorm, no augmentation) are fixed functions of the stored frames, so their 3 x 512
features are computed once into a feature store: an episode store with the image store's episode ids, labels and
actions and one ``features`` array per episode. wm-dagger's ``Trainer`` and ``TrainableModelA`` objective then run
unchanged on that store; only the projector, predictor and heads train. Exports are ordinary Model A checkpoints.
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from wm_dagger.adapters.world_models._model_a_network import OBSERVATION_KEYS, ModelANetwork, preprocess
from wm_dagger.adapters.world_models.model_a_trainable import LABEL_KEYS, PROPRIO_DIM, ObjectiveConfig, TrainableModelA
from wm_dagger.replay.buffer import ReplayBuffer
from wm_dagger.replay.split import SPLITS_DIR
from wm_dagger.types import Episode, SequenceBatch

from ..ensemble import EnsemblePredictor, each_member

FEATURE_KEY = "features"
FEATURE_DIM = 1536
FEATURE_CARRIER = "vision"      # objective_terms hands encode_frames the three image keys; the features ride in this one


def trunk_features(network: ModelANetwork, observations: Mapping[str, torch.Tensor]) -> torch.Tensor:
    """Frames [B, T, 3, H, W] per stream -> fused trunk features [B, T, 1536]: ``ModelANetwork.encode_frames`` before its projector."""
    features = []
    for key in OBSERVATION_KEYS:
        images = preprocess(observations[key], network.image_hw, vision=key == "vision")
        batch, time_ = images.shape[:2]
        encoder = network.vision_encoder if key == "vision" else network.tactile_encoder
        flat = images.flatten(0, 1).contiguous(memory_format=torch.channels_last)
        features.append(encoder(flat).reshape(batch, time_, 512))
    return torch.cat(features, dim=-1)


class CachedFeatureNetwork(ModelANetwork):
    """Model A whose ``encode_frames`` takes the cached trunk features in place of frames."""

    def encode_frames(self, observations: Mapping[str, torch.Tensor]) -> torch.Tensor:
        fused = observations[FEATURE_CARRIER]
        if fused.ndim != 3 or fused.shape[-1] != FEATURE_DIM or not fused.is_floating_point():
            raise ValueError("expected cached trunk features [batch, time, 1536]")
        batch, time_ = fused.shape[:2]
        return self.projector(fused.flatten(0, 1)).reshape(batch, time_, self.embed_dim)


class FrozenEncoderModelA(TrainableModelA):
    """``TrainableModelA`` on feature-store batches; the trunks keep their pretrained weights. ``model_cfg["ensemble"]``
    above 1 trains that many predictors on the shared projector and heads."""

    def __init__(self, model_cfg: Mapping[str, Any], objective: ObjectiveConfig, *, pretrained: Mapping[str, str | Path],
                 device: str | torch.device = "cpu"):
        super().__init__(model_cfg, objective, pretrained=pretrained, device=device)
        self.network.__class__ = CachedFeatureNetwork       # same parameters and initialization as the fine-tuned model
        self.network.vision_encoder.requires_grad_(False)
        self.network.tactile_encoder.requires_grad_(False)
        if model_cfg.get("ensemble", 1) > 1:
            self.network.predictor = EnsemblePredictor(self.network.predictor, model_cfg["ensemble"]).to(self.device)

    def loss(self, batch: SequenceBatch) -> tuple[torch.Tensor, dict[str, float]]:
        """With an ensemble, Model A's loss averaged over its predictors: one pass per predictor on the same batch, so
        the shared parts learn from the mean (each pass draws its own SIGReg projections). The projector's running
        statistics move in the first pass only."""
        if not isinstance(self.network.predictor, EnsemblePredictor):
            return super().loss(batch)
        norms = [module for module in self.network.projector.modules() if isinstance(module, torch.nn.BatchNorm1d)]
        momenta = [norm.momentum for norm in norms]
        passes = []
        for index in each_member(self.network.predictor):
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
        as_float = lambda key: torch.as_tensor(np.asarray(observations[key]), device=self.device).float()
        tensors = {key: None for key in OBSERVATION_KEYS}
        tensors[FEATURE_CARRIER] = as_float(FEATURE_KEY)
        tensors["joints"] = as_float("joints")[..., :PROPRIO_DIM]
        tensors["depth16"] = as_float("depth16")
        tensors["marker_pos"] = as_float("marker_pos")
        tensors["marker_vis"] = torch.as_tensor(np.asarray(observations["marker_vis"]), device=self.device).bool()
        tensors["actions"] = torch.as_tensor(np.asarray(batch.actions), device=self.device).float()
        padding = np.zeros(len(batch.actions), dtype=np.int64) if batch.start_padding is None else np.asarray(batch.start_padding)
        tensors["start_padding"] = torch.as_tensor(padding, device=self.device).long()
        return tensors

    def parameter_groups(self) -> list[dict[str, Any]]:
        return [{"name": "new_modules", "params": [p for p in self.network.parameters() if p.requires_grad]}]

    def export_config(self) -> dict[str, Any]:
        return {**super().export_config(), "encoders": "frozen at the pretrained weights; trained on cached trunk features"}


@torch.no_grad()
def build_feature_store(images: ReplayBuffer, features: ReplayBuffer, network: ModelANetwork, episode_ids: Sequence[str], *,
                        device: torch.device, bf16: bool = True, log_every: int = 200) -> dict[str, Any]:
    """Write every episode not yet in ``features``; trunks run as in training (bf16 autocast, channels-last)."""
    network.to(device).eval()
    started = time.time()
    added = 0
    for number, episode_id in enumerate(episode_ids, 1):
        if episode_id in features:
            continue
        arrays = images.arrays(episode_id)
        frames = {key: torch.as_tensor(np.asarray(arrays[key]), device=device)[None] for key in OBSERVATION_KEYS}
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
            fused = trunk_features(network, frames)[0].float().cpu().numpy()
        labels = {key: np.asarray(arrays[key]) for key in LABEL_KEYS}
        observations = [{FEATURE_KEY: fused[t], **{key: value[t] for key, value in labels.items()}} for t in range(len(fused))]
        meta = images.meta(episode_id)
        features.add([Episode(episode_id, observations, list(np.asarray(arrays["actions"])), meta["success"], meta["metadata"])])
        added += 1
        if number % log_every == 0:
            print(f"[features] {number}/{len(episode_ids)} episodes ({time.time() - started:.0f} s)", flush=True)
    return {"episodes": len(episode_ids), "added": added, "seconds": round(time.time() - started, 1), "bf16": bf16}


def copy_split(images: ReplayBuffer, features: ReplayBuffer, name: str) -> None:
    target = features.root / SPLITS_DIR / f"{name}.json"
    if not target.exists():
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(images.root / SPLITS_DIR / f"{name}.json", target)
