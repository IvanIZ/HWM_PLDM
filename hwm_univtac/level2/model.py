"""HWM's high-level world model on top of a frozen Model A (the paper's Franka recipe).

Level 2 predicts in level 1's latent space: from the state at one waypoint and a latent macro-action it predicts the
state at the next waypoint, any number of decisions later. The macro-action is the output of an action encoder (a
transformer with a CLS token and an MLP head) on the primitive actions between the two waypoints. The predictor is
Model A's predictor family at about three times the parameters. Training is teacher forcing with an L1 loss over
N waypoints sampled from variable-length segments; a FIFO buffer of the most recent macro-actions gives the planner
its search distribution (paper, appendix B).

A state is Model A's planning state [core 144 | raw joints 8]. Model A carries the joints analytically from its
actions; a latent macro-action has no joint increments, so level 2 predicts the next waypoint's joints too (as the
released maze code predicts its proprioceptive latents at level 2).

Another level 1 with the same 144-d core sets ``proprio_dim`` and ``action_dim`` in the config (Push-T: the pusher
state, 4, and all 10 action channels).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn

from ..ensemble import EnsemblePredictor, each_member
from .latents import LatentEpisodes

CORE_DIM = 144
PROPRIO_DIM = 8
ARM_DIM = 7        # the gripper channel is constant in the demonstrations and pinned by the planner


@dataclass(frozen=True)
class Level2Config:
    macro_dim: int = 4
    waypoints: int = 3                 # N
    min_segment: int = 4               # decisions (0.33 s rounds up to 4 at 10 Hz)
    max_segment: int = 40              # decisions (4 s)
    predictor_width: int = 768
    predictor_depth: int = 4
    encoder_width: int = 128
    encoder_depth: int = 2
    encoder_heads: int = 4
    buffer_size: int = 4096
    ensemble: int = 1                  # predictors that differ only in their initial weights
    proprio_dim: int = PROPRIO_DIM     # raw proprioceptive coordinates after the core
    action_dim: int = ARM_DIM          # leading primitive-action channels the action encoder reads

    def __post_init__(self) -> None:
        if self.waypoints < 2 or self.min_segment < self.waypoints - 1 or self.max_segment < self.min_segment:
            raise ValueError("a segment must hold at least one decision per transition")


class ActionEncoder(nn.Module):
    """Primitive actions between two waypoints [B, L, action_dim] (zero-padded, ``lengths`` valid) -> macro-action [B, macro_dim]."""

    def __init__(self, config: Level2Config):
        super().__init__()
        width = config.encoder_width
        self.max_len = config.max_segment
        self.embed = nn.Linear(config.action_dim, width)
        self.cls = nn.Parameter(torch.zeros(1, 1, width))
        self.position = nn.Parameter(torch.zeros(1, self.max_len + 1, width))
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(width, config.encoder_heads, 4 * width, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, config.encoder_depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, config.macro_dim))

    def forward(self, actions: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        batch, longest, _ = actions.shape
        if longest > self.max_len or (lengths < 1).any() or (lengths > longest).any():
            raise ValueError("chunk lengths must lie in [1, padded length] and the padded length within max_segment")
        tokens = torch.cat((self.cls.expand(batch, -1, -1), self.embed(actions)), dim=1) + self.position[:, :longest + 1]
        padded = torch.arange(longest + 1, device=actions.device)[None] > lengths[:, None]      # the CLS slot is never padded
        return self.head(self.norm(self.encoder(tokens, src_key_padding_mask=padded)[:, 0]))


class Level2Predictor(nn.Module):
    def __init__(self, config: Level2Config):
        super().__init__()
        layers: list[nn.Module] = []
        width = CORE_DIM + config.proprio_dim + config.macro_dim
        for _ in range(config.predictor_depth):
            layers.extend((nn.Linear(width, config.predictor_width), nn.GELU()))
            width = config.predictor_width
        layers.append(nn.Linear(width, CORE_DIM + config.proprio_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, core: torch.Tensor, proprio_norm: torch.Tensor, macro: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.net(torch.cat((core, proprio_norm, macro), dim=-1))
        return out[..., :CORE_DIM], out[..., CORE_DIM:]


class HighLevelModel(nn.Module):
    """Action encoder, predictor, level 1's normalization constants and the macro-action buffer."""

    def __init__(self, config: Level2Config, *, action_mean, action_std, proprio_mean, proprio_std):
        super().__init__()
        self.config = config
        self.action_encoder = ActionEncoder(config)
        self.predictor = Level2Predictor(config)
        if config.ensemble > 1:
            self.predictor = EnsemblePredictor(self.predictor, config.ensemble)
        for name, value in (("action_mean", action_mean), ("action_std", action_std),
                            ("proprio_mean", proprio_mean), ("proprio_std", proprio_std)):
            self.register_buffer(name, torch.as_tensor(value, dtype=torch.float32).reshape(1, -1).clone())
        self.register_buffer("macro_buffer", torch.zeros(config.buffer_size, config.macro_dim))
        self.register_buffer("macro_count", torch.zeros((), dtype=torch.long))

    # ------------------------------------------------------------------ pieces --------------
    def encode_macro(self, raw_actions: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Raw primitive actions [B, L, A] of a chunk -> macro-action [B, macro_dim]."""
        normalized = (raw_actions - self.action_mean) / self.action_std
        mask = (torch.arange(raw_actions.shape[1], device=raw_actions.device)[None] < lengths[:, None])[..., None]
        return self.action_encoder(normalized[..., :self.config.action_dim] * mask, lengths)

    def step(self, state: torch.Tensor, macro: torch.Tensor) -> torch.Tensor:
        """State [B, 152] and macro-action [B, macro_dim] -> predicted state at the next waypoint [B, 152]."""
        core, joints = state[..., :CORE_DIM], state[..., CORE_DIM:]
        next_core, next_proprio = self.predictor(core, (joints - self.proprio_mean) / self.proprio_std, macro)
        return torch.cat((next_core, next_proprio * self.proprio_std + self.proprio_mean), dim=-1)

    def rollout(self, state: torch.Tensor, macros: torch.Tensor) -> torch.Tensor:
        """[1 or N, 152] and macro-actions [N, H, macro_dim] -> predicted waypoint states [N, H, 152] (origin excluded)."""
        state = state.expand(macros.shape[0], -1)
        predictions = []
        for macro in macros.unbind(1):
            state = self.step(state, macro)
            predictions.append(state)
        return torch.stack(predictions, dim=1)

    # ------------------------------------------------------------------ training ------------
    def sample_segments(self, data: LatentEpisodes, batch_size: int, generator: torch.Generator) -> dict[str, torch.Tensor]:
        """Variable-length segments with N waypoints: both ends plus N - 2 interior frames chosen uniformly at random."""
        cfg, device = self.config, data.device
        uniform = lambda *shape: torch.rand(*shape, device=device, generator=generator)
        episode = torch.randint(len(data), (batch_size,), device=device, generator=generator)
        steps = data.steps[episode]
        if (steps < cfg.min_segment).any():
            raise ValueError("an episode is shorter than the shortest segment")
        longest = torch.clamp(steps, max=cfg.max_segment)
        length = cfg.min_segment + (uniform(batch_size) * (longest - cfg.min_segment + 1)).long()
        start = (uniform(batch_size) * (steps - length + 1)).long()
        # N - 2 distinct interior offsets in [1, length - 1]: the smallest keys of a random permutation
        offsets = torch.arange(1, cfg.max_segment, device=device)[None].expand(batch_size, -1)
        keys = uniform(batch_size, cfg.max_segment - 1).masked_fill(offsets >= length[:, None], 2.0)
        interior = keys.argsort(dim=1)[:, :cfg.waypoints - 2].sort(dim=1).values + 1
        waypoints = torch.cat((start[:, None], start[:, None] + interior, (start + length)[:, None]), dim=1)   # [B, N]
        chunk_lengths = waypoints[:, 1:] - waypoints[:, :-1]                                                  # [B, N - 1]
        reach = torch.arange(cfg.max_segment, device=device)
        rows = (waypoints[:, :-1, None] + reach).clamp(max=data.actions.shape[1] - 1)                          # [B, N - 1, L]
        chunks = data.actions[episode[:, None, None], rows]                                                    # [B, N - 1, L, 8]
        states = data.states(episode[:, None], waypoints)                                                     # [B, N, 152]
        return {"states": states, "chunks": chunks, "chunk_lengths": chunk_lengths, "waypoints": waypoints, "episode": episode}

    def losses(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Teacher forcing: every waypoint after the first is predicted from the true previous one; L1 distance."""
        states, chunks, lengths = batch["states"], batch["chunks"], batch["chunk_lengths"]
        batch_size, transitions = lengths.shape
        macros = self.encode_macro(chunks.flatten(0, 1), lengths.flatten()).reshape(batch_size, transitions, -1)
        target = states[:, 1:]

        def terms() -> tuple[torch.Tensor, torch.Tensor]:
            predicted = self.step(states[:, :-1].flatten(0, 1), macros.flatten(0, 1)).reshape(batch_size, transitions, -1)
            return ((predicted[..., :CORE_DIM] - target[..., :CORE_DIM]).abs().mean(),
                    ((predicted[..., CORE_DIM:] - target[..., CORE_DIM:]) / self.proprio_std).abs().mean())

        if isinstance(self.predictor, EnsemblePredictor):       # the mean over the predictors, on the same macro-actions
            core, proprio = (torch.stack(part).mean() for part in zip(*[terms() for _ in each_member(self.predictor)]))
        else:
            core, proprio = terms()
        return {"loss": core + proprio, "core_l1": core, "proprio_l1": proprio, "macros": macros.detach()}

    @torch.no_grad()
    def remember(self, macros: torch.Tensor) -> None:
        """Push macro-actions [..., macro_dim] into the FIFO buffer."""
        macros = macros.reshape(-1, macros.shape[-1])[-self.config.buffer_size:]
        position = (int(self.macro_count) + torch.arange(len(macros), device=macros.device)) % self.config.buffer_size
        self.macro_buffer[position] = macros.to(self.macro_buffer.dtype)
        self.macro_count += len(macros)

    def macro_statistics(self) -> dict[str, torch.Tensor]:
        """Per-dimension mean, std and 2% / 98% quantiles of the buffered macro-actions."""
        filled = min(int(self.macro_count), self.config.buffer_size)
        if filled < 2:
            raise ValueError("the macro-action buffer is empty")
        values = self.macro_buffer[:filled]
        return {"mean": values.mean(0), "std": values.std(0), "low": values.quantile(0.02, dim=0), "high": values.quantile(0.98, dim=0)}

    def export(self) -> dict[str, Any]:
        return {"config": asdict(self.config), "state_dict": self.state_dict()}


def load_high_level(payload: dict[str, Any], device: torch.device) -> HighLevelModel:
    state = payload["state_dict"]
    model = HighLevelModel(Level2Config(**payload["config"]), action_mean=state["action_mean"], action_std=state["action_std"],
                           proprio_mean=state["proprio_mean"], proprio_std=state["proprio_std"])
    model.load_state_dict(state, strict=True)
    return model.to(device).eval().requires_grad_(False)
