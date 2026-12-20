"""Push-T planners: hwm_univtac's HWM, flat and subgoal planners over a level-1 solver for the Push-T world model.

The level-1 search is the paper's: CEM from zero mean and unit variance in normalized action units, here blocks of five
relative pusher targets, whose normalized zero is within a pixel of a hold. Samples are clipped to the training
demonstrations' action range. Costs are hwm_univtac's: the L1 distance between the final predicted core state and the
target, plus ``proprio_cost_weight`` times the L1 distance of the pusher states in units of their training std.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch

from hwm_univtac.level2.model import HighLevelModel
from hwm_univtac.planning.cem import CEMConfig, cem
from hwm_univtac.planning.planners import FlatPlanner, HWMPlanner, Level2Settings, SubgoalPlanner, core_distance, state_distance

from .level1.frozen_trunk import FrozenTrunkPushT

METHODS = ("hwm", "flat", "expert_subgoal")


@dataclass(frozen=True)
class Level1Settings:
    horizon: int
    cem: CEMConfig
    clip_to_demonstrations: bool = True
    proprio_cost_weight: float = 0.0


class Level1Solver:
    """CEM over primitive actions toward a target state (the contract of hwm_univtac's ``Level1Solver``)."""

    def __init__(self, world_model: FrozenTrunkPushT, settings: Level1Settings):
        """``world_model``: the level-1 model, or wm-dagger's loop adapter around it."""
        self.world_model, self.settings = world_model, settings
        normalization = world_model.normalization
        self.low, self.high = (world_model.normalize_actions(normalization[key]) for key in ("action_signed_min", "action_signed_max"))
        self.proprio_std = world_model.model.proprio_std[0]

    def start_episode(self, observation: Mapping[str, Any]) -> None:
        pass

    def executed(self, raw_action: torch.Tensor, proprio_before: torch.Tensor) -> None:
        pass

    @torch.no_grad()
    def solve(self, state: torch.Tensor, target: torch.Tensor, generator: torch.Generator) -> tuple[torch.Tensor, dict[str, Any]]:
        """Returns the optimized raw action sequence [horizon, 10] and diagnostics."""
        wm, cfg = self.world_model, self.settings
        distance = lambda predicted: state_distance(predicted, target, self.proprio_std, cfg.proprio_cost_weight)
        mean = torch.zeros(cfg.horizon, wm.action_dim, device=wm.device)
        low, high = (self.low, self.high) if cfg.clip_to_demonstrations else (None, None)
        plan, info = cem(lambda actions: distance(wm.rollout(state, actions)[:, -1]), mean, torch.ones_like(mean), cfg.cem, generator,
                         low=low, high=high)
        end = wm.rollout(state, plan[None])[0, -1]
        return wm.denormalize_actions(plan), {
            "level1_cost": float(distance(end)), "level1_start_distance": float(distance(state[0])),
            "level1_core_end_distance": float(core_distance(end, target)), "level1_clipped": float(info["clipped_fraction"].mean())}


def _solver(world_model: FrozenTrunkPushT, entry: Mapping[str, Any], planner: Mapping[str, Any]) -> Level1Solver:
    cem_config = CEMConfig(entry["samples"], entry["iterations"], entry["elites"], entry["std_momentum"])
    return Level1Solver(world_model, Level1Settings(entry["horizon"], cem_config, planner["clip_to_demonstrations"], planner["proprio_cost_weight"]))


def build_planner(method: str, config: Mapping[str, Any], world_model: FrozenTrunkPushT, high_level: HighLevelModel | None):
    """``hwm``: the two-level planner. ``flat``: level 1 alone with the flat control's settings. ``expert_subgoal``: the
    hierarchy's level 1 with subgoals set by the caller (``planner.subgoals``)."""
    planner, seed = config["planner"], config["planner"]["seed"]
    if method == "hwm":
        if high_level is None:
            raise ValueError("the hwm planner needs a level-2 model")
        entry = planner["level2"]
        level2 = Level2Settings(entry["horizon"], CEMConfig(entry["samples"], entry["iterations"], entry["elites"], entry["std_momentum"]),
                                planner["proprio_cost_weight"], entry["decrease_every"], entry["min_horizon"])
        return HWMPlanner(world_model, high_level, _solver(world_model, planner["level1"], planner), level2, seed)
    if method == "flat":
        return FlatPlanner(world_model, _solver(world_model, config["controls"]["flat"], planner), seed)
    if method == "expert_subgoal":
        return SubgoalPlanner(world_model, _solver(world_model, planner["level1"], planner), seed)
    raise ValueError(f"method must be one of {METHODS}")
