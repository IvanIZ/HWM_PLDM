"""Frozen adapter for a Model A export (a run directory's config.json and one wm_*.pt).

Copied from wm-dagger (a9df7a0), src/wm_dagger/adapters/world_models/model_a.py; only the imports and the
unused training stub differ.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Sequence

import torch

from ..contracts import Observation
from .network import ModelANetwork


class ModelAWorldModel:
    """Encode raw observations; roll out NORMALIZED candidate actions.

    Observations contain CHW uint8 ``vision``, ``tactile_left``, ``tactile_right``
    and raw ``joints`` (first eight channels). State is [core144 | raw joints8].
    Planner costs must use only the first ``core_dim`` coordinates. Returned
    trajectories exclude the origin. Plan/environment actions remain physical.
    """

    core_dim = 144
    state_dim = 152
    action_dim = 8
    history_len = 3
    decision_dt = 0.1

    def __init__(self, config_path: str | Path, checkpoint_path: str | Path, *,
                 expected_sha256: str, device: str | torch.device = "cpu"):
        self.config_path = Path(config_path)
        self.checkpoint_path = Path(checkpoint_path)
        self.config = json.loads(self.config_path.read_text())
        if (self.config["version"] != "A" or self.config["stride"] != 6
                or self.config["action_representation"] != "arm_delta_gripper_abs_stride6"):
            raise ValueError("Model A requires its stride-six arm-delta/absolute-gripper contract")
        digest = hashlib.sha256()
        with self.checkpoint_path.open("rb") as checkpoint:
            for chunk in iter(lambda: checkpoint.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        self.checkpoint_sha256 = digest.hexdigest()
        if self.checkpoint_sha256 != expected_sha256:
            raise ValueError("checkpoint SHA-256 does not match the configured artifact")
        self.device = torch.device(device)
        self.model = ModelANetwork(self.config["model_cfg"])
        checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(checkpoint["state_dict"], strict=True)
        for name in ("action_mean", "action_std", "proprio_mean", "proprio_std",
                     "depth_scale", "motion_scale"):
            actual = getattr(self.model, name)
            expected = torch.as_tensor(self.config[name], dtype=torch.float32).reshape(actual.shape)
            if not torch.equal(actual, expected):
                raise ValueError(f"checkpoint/config mismatch for {name}")
            if not torch.isfinite(actual).all() or (name.endswith(("std", "scale")) and (actual <= 0).any()):
                raise ValueError(f"invalid normalization buffer: {name}")
        self.model.to(self.device).eval().requires_grad_(False)
        self.action_mean = self.model.action_mean[0]
        self.action_std = self.model.action_std[0]

    def normalize_actions(self, raw_actions) -> torch.Tensor:
        actions = torch.as_tensor(raw_actions, dtype=torch.float32, device=self.device)
        return (actions - self.action_mean) / self.action_std

    def denormalize_actions(self, actions_norm) -> torch.Tensor:
        actions = torch.as_tensor(actions_norm, dtype=torch.float32, device=self.device)
        return actions * self.action_std + self.action_mean

    @torch.no_grad()
    def encode(self, observation_history: Sequence[Observation]) -> torch.Tensor:
        return self.model.encode_history(observation_history, self.device)

    @torch.no_grad()
    def rollout(self, state, actions) -> torch.Tensor:
        """[1 or N,152] and normalized [N,H,8] -> predicted [N,H,152]."""
        origin = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
        return self.model.rollout(origin, actions)
