"""Level-1 latents of every stored episode, computed once with the frozen level-1 model.

Level 2 trains in level 1's latent space with level 1 frozen, so it needs only these: per episode the single-frame
latents ``z`` [T + 1, 48] (evaluation mode, fp32, as the planner encodes), the raw joints [T + 1, 8] and the raw
actions [T, 8]. The Markov state of frame t is built from z[t-2], z[t-1], z[t] with first-frame padding, exactly as
``ModelANetwork.encode_history`` does at an episode's start.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch

from ..model_a.frozen import ModelAWorldModel
from ..model_a.network import OBSERVATION_KEYS, PROPRIO_DIM, markov_state


def padded_core(z: torch.Tensor) -> torch.Tensor:
    """Latents [..., T, 48] -> Markov states [..., T, 144] with first-frame padding."""
    first = z[..., :1, :]
    padded = torch.cat((first, first, z), dim=-2)
    windows = padded.unfold(-2, 3, 1).movedim(-1, -2)                 # [..., T, 3, 48]
    return markov_state(windows.reshape(-1, 3, z.shape[-1])).reshape(*z.shape[:-1], -1)


@torch.no_grad()
def encode_episodes(world_model: ModelAWorldModel, replay, episode_ids: Sequence[str], *, log_every: int = 300) -> dict[str, np.ndarray]:
    """Concatenated ``z``, ``joints``, ``actions`` with per-episode ``steps``; frame rows of episode i start at offsets[i]."""
    z, joints, actions, steps = [], [], [], []
    started = time.time()
    for number, episode_id in enumerate(episode_ids, 1):
        arrays = replay.arrays(episode_id)
        frames = {key: torch.as_tensor(np.array(arrays[key]), device=world_model.device)[None] for key in OBSERVATION_KEYS}
        z.append(world_model.model.encode_frames(frames)[0].float().cpu().numpy())
        joints.append(np.asarray(arrays["joints"], dtype=np.float32)[:, :PROPRIO_DIM])
        actions.append(np.asarray(arrays["actions"], dtype=np.float32))
        steps.append(len(actions[-1]))
        if number % log_every == 0:
            print(f"[latents] {number}/{len(episode_ids)} episodes ({time.time() - started:.0f} s)", flush=True)
    return {"z": np.concatenate(z), "joints": np.concatenate(joints), "actions": np.concatenate(actions),
            "steps": np.asarray(steps, dtype=np.int64), "episode_ids": np.asarray(list(episode_ids))}


def write_cache(folder: Path, partitions: dict[str, dict[str, np.ndarray]], meta: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, arrays in partitions.items():
        np.savez(folder / f"{name}.npz", **arrays)
    (folder / "meta.json").write_text(json.dumps(meta, indent=1))


class LatentEpisodes:
    """Episodes' latents as padded tensors on a device: ``core`` [E, Tmax + 1, 144], ``joints`` [E, Tmax + 1, 8],
    ``actions`` [E, Tmax, 8] (raw) and ``steps`` [E]. ``source`` is one partition of the cache (its ``.npz`` path) or the
    same arrays in memory, as ``encode_episodes`` returns them."""

    def __init__(self, source: str | Path | Mapping[str, np.ndarray], device: torch.device):
        data = np.load(source) if isinstance(source, (str, Path)) else source
        steps = data["steps"]
        frame_offsets = np.concatenate([[0], np.cumsum(steps + 1)])
        action_offsets = np.concatenate([[0], np.cumsum(steps)])
        episodes, longest = len(steps), int(steps.max())
        z = torch.zeros(episodes, longest + 1, data["z"].shape[1])
        joints = torch.zeros(episodes, longest + 1, data["joints"].shape[1])
        actions = torch.zeros(episodes, longest, data["actions"].shape[1])
        for e, count in enumerate(steps):
            z_e = torch.from_numpy(data["z"][frame_offsets[e]:frame_offsets[e + 1]])
            z[e, :count + 1] = z_e
            z[e, count + 1:] = z_e[-1]
            joints[e, :count + 1] = torch.from_numpy(data["joints"][frame_offsets[e]:frame_offsets[e + 1]])
            actions[e, :count] = torch.from_numpy(data["actions"][action_offsets[e]:action_offsets[e + 1]])
        self.episode_ids = [str(e) for e in data["episode_ids"]]
        self.steps = torch.from_numpy(steps).to(device)
        self.core = padded_core(z).to(device)
        self.joints = joints.to(device)
        self.actions = actions.to(device)
        self.device = device

    def __len__(self) -> int:
        return len(self.steps)

    def states(self, episode: torch.Tensor, frame: torch.Tensor) -> torch.Tensor:
        """[core 144 | raw joints 8] at the given frames."""
        return torch.cat((self.core[episode, frame], self.joints[episode, frame]), dim=-1)
