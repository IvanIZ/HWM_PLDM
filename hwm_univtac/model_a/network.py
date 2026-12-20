"""Checkpoint-compatible Model A network: inference graph plus the training-side readouts.

Copied unchanged from wm-dagger (a9df7a0), src/wm_dagger/adapters/world_models/_model_a_network.py.
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn
from torchvision.models import resnet18
from torchvision.ops.misc import FrozenBatchNorm2d
from torchvision.transforms.v2 import functional as TF

OBSERVATION_KEYS = ("vision", "tactile_left", "tactile_right")
NUM_FINGERS = 2
DEPTH_HW = (16, 16)
EMBED_DIM = 48
CORE_DIM = 144
STATE_DIM = 152
ACTION_DIM = 8
PROPRIO_DIM = 8
HISTORY_LEN = 3


def markov_state(embeddings: torch.Tensor) -> torch.Tensor:
    """Three observation times, with first-frame padding at episode start."""
    if embeddings.ndim != 3 or not 1 <= embeddings.shape[1] <= 3:
        raise ValueError("embeddings must have shape [batch, 1..3, embedding]")
    if embeddings.shape[1] < 3:
        padding = embeddings[:, :1].expand(-1, 3 - embeddings.shape[1], -1)
        embeddings = torch.cat((padding, embeddings), dim=1)
    first = embeddings[:, 1:] - embeddings[:, :-1]
    second = first[:, 1:] - first[:, :-1]
    return torch.cat((embeddings[:, -1], first[:, -1], second[:, -1]), dim=-1)


def preprocess(images: torch.Tensor, image_hw: tuple[int, int], *, vision: bool) -> torch.Tensor:
    """Preserve the evaluated model's scaling, antialiased resize and channel order."""
    if images.ndim != 5 or images.shape[2] != 3:
        raise ValueError("images must have shape [batch, time, 3, height, width]")
    images = images.float()
    if images.max() > 1.5:
        images = images / 255.0
    batch, time = images.shape[:2]
    images = images.flatten(0, 1)
    if images.shape[-2:] != image_hw:
        images = TF.resize(images, list(image_hw), interpolation=TF.InterpolationMode.BILINEAR,
                           antialias=True)
    if vision:
        mean = images.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
        std = images.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
        images = (images - mean) / std
    return images.reshape(batch, time, 3, *image_hw)


class _MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, *, batchnorm=False):
        super().__init__()
        layers = [nn.Linear(input_dim, hidden_dim)]
        if batchnorm:
            layers.append(nn.BatchNorm1d(hidden_dim))
        layers.extend((nn.GELU(), nn.Linear(hidden_dim, output_dim)))
        self.net = nn.Sequential(*layers)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.net(value)


class _Predictor(nn.Module):
    def __init__(self, state_dim: int, hidden_width: int, depth: int):
        super().__init__()
        layers = []
        width = state_dim + 16
        for _ in range(depth):
            layers.extend((nn.Linear(width, hidden_width), nn.GELU()))
            width = hidden_width
        layers.append(nn.Linear(width, state_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, state: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat((state, condition), dim=-1))


class ModelANetwork(nn.Module):
    """Only the evaluated VT Model A family; auxiliary weights load strictly."""

    def __init__(self, config: dict):
        super().__init__()
        expected = {"version": "A", "embed_dim": 48, "action_dim": 8,
                    "use_tactile": True, "projector_norm": "batchnorm",
                    "backbone_dim_per_stream": 512}
        for key, value in expected.items():
            if config[key] != value:
                raise ValueError(f"unsupported Model A {key}: {config[key]!r}")
        self.embed_dim = EMBED_DIM
        self.core_dim = CORE_DIM
        self.num_markers = int(config["num_markers"])
        self.image_hw = tuple(config["image_hw"])
        self.vision_encoder = resnet18(weights=None, norm_layer=FrozenBatchNorm2d)
        self.vision_encoder.fc = nn.Identity()
        self.tactile_encoder = resnet18(weights=None, num_classes=512, norm_layer=FrozenBatchNorm2d)
        self.projector = _MLP(1536, config["projector_hidden_dim"], 48, batchnorm=True)
        self.predictor = _Predictor(144, config["predictor_hidden_width"], config["predictor_depth"])
        self.depth_head = _MLP(48, config["aux_hidden"], 2 * 16 * 16)
        self.motion_head = _MLP(144, config["aux_hidden"], 2 * config["num_markers"] * 2)
        self.vision_encoder.to(memory_format=torch.channels_last)
        self.tactile_encoder.to(memory_format=torch.channels_last)
        for name in ("action_mean", "proprio_mean"):
            self.register_buffer(name, torch.zeros(1, 8))
        for name in ("action_std", "proprio_std"):
            self.register_buffer(name, torch.ones(1, 8))
        self.register_buffer("depth_scale", torch.ones(2))
        self.register_buffer("motion_scale", torch.ones(2))

    def encode_frames(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        features = []
        for key in ("vision", "tactile_left", "tactile_right"):
            images = preprocess(observations[key], self.image_hw, vision=key == "vision")
            batch, time = images.shape[:2]
            encoder = self.vision_encoder if key == "vision" else self.tactile_encoder
            flat = images.flatten(0, 1).contiguous(memory_format=torch.channels_last)
            features.append(encoder(flat).reshape(batch, time, 512))
        fused = torch.cat(features, dim=-1)
        return self.projector(fused.flatten(0, 1)).reshape(batch, time, 48)

    def predict_step(self, state: torch.Tensor, action_norm: torch.Tensor) -> torch.Tensor:
        core, joints = state[..., :144], state[..., 144:]
        proprio = (joints.float() - self.proprio_mean) / self.proprio_std
        next_core = self.predictor(core, torch.cat((proprio, action_norm), dim=-1))
        action_raw = action_norm.float() * self.action_std + self.action_mean
        next_joints = torch.cat((joints.float()[..., :7] + action_raw[..., :7],
                                action_raw[..., 7:8]), dim=-1)
        return torch.cat((next_core, next_joints), dim=-1)

    def set_normalization(self, **buffers: torch.Tensor) -> None:
        """Overwrite action/proprio statistics and aux target scales (training-only values)."""
        for name, value in buffers.items():
            if name not in ("action_mean", "action_std", "proprio_mean", "proprio_std", "depth_scale", "motion_scale"):
                raise KeyError(f"unknown normalization buffer {name!r}")
            target = getattr(self, name)
            value = torch.as_tensor(value, dtype=torch.float32).reshape(target.shape)
            if not torch.isfinite(value).all():
                raise ValueError(f"{name} contains non-finite values")
            if name.endswith(("std", "scale")) and (value <= 0).any():
                raise ValueError(f"{name} must be strictly positive")
            target.copy_(value.to(target.device))

    def encode_history(self, observation_history: Sequence[dict], device: torch.device) -> torch.Tensor:
        """Up to three raw observations (oldest first) -> planning state [1, 152]; fewer are first-frame padded."""
        if not observation_history:
            raise ValueError("at least one observation is required")
        history = observation_history[-HISTORY_LEN:]
        streams = {}
        for key in OBSERVATION_KEYS:
            frames = [torch.as_tensor(observation[key], device=device) for observation in history]
            if any(frame.dtype != torch.uint8 or frame.ndim != 3 or frame.shape[0] != 3 for frame in frames):
                raise ValueError(f"{key} must contain CHW uint8 images")
            streams[key] = torch.stack(frames).unsqueeze(0)
        core = markov_state(self.encode_frames(streams))
        joints = torch.as_tensor(history[-1]["joints"], dtype=torch.float32, device=device)
        if joints.ndim != 1 or joints.shape[0] < PROPRIO_DIM or not torch.isfinite(joints[:PROPRIO_DIM]).all():
            raise ValueError("joints must contain at least eight finite raw coordinates")
        return torch.cat((core, joints[:PROPRIO_DIM].unsqueeze(0)), dim=-1)

    def rollout(self, state: torch.Tensor, actions_norm: torch.Tensor) -> torch.Tensor:
        """[1 or N, 152] origin and normalized actions [N, H, 8] -> imagined states [N, H, 152] (origin excluded)."""
        if actions_norm.ndim != 3 or actions_norm.shape[-1] != ACTION_DIM or actions_norm.shape[1] < 1:
            raise ValueError("actions must have shape [candidates, positive horizon, 8]")
        if state.ndim != 2 or state.shape[-1] != STATE_DIM or state.shape[0] not in (1, actions_norm.shape[0]):
            raise ValueError("origin must have shape [1 or candidates, 152]")
        state = state.expand(actions_norm.shape[0], -1)
        predictions = []
        for action in actions_norm.unbind(1):
            state = self.predict_step(state, action)
            predictions.append(state)
        return torch.stack(predictions, dim=1)

    def decode_depth(self, latent: torch.Tensor) -> torch.Tensor:
        """z [..., 48] -> per-finger indentation depth in scaled units [..., 2, 16, 16]."""
        return self.depth_head(latent).reshape(*latent.shape[:-1], NUM_FINGERS, *DEPTH_HW)

    def decode_motion(self, core: torch.Tensor) -> torch.Tensor:
        """Markov state [..., 144] -> per-finger marker displacement in scaled units [..., 2, M, 2]."""
        return self.motion_head(core).reshape(*core.shape[:-1], NUM_FINGERS, self.num_markers, 2)
