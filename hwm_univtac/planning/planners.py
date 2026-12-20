"""Planners over a frozen Model A (level 1) and the high-level model (level 2).

``HWMPlanner`` is the paper's top-down planner: level 2 optimizes macro-actions toward the goal latent, its first
predicted waypoint is the subgoal, level 1 optimizes primitive actions toward the subgoal; the first primitive action
is executed and both levels replan. ``FlatPlanner`` is level 1 alone aimed at the goal. ``SubgoalPlanner`` is level 1
aimed at subgoals supplied from outside (the expert's own later states, which separates level 1 from level 2, or
Graph Anchors' graph nodes, ``graph_anchors.py``).

Costs are the L1 distance between the final predicted core state and the target (mean over the 144 coordinates),
plus ``proprio_cost_weight`` times the L1 distance between the predicted and the target joints in units of their
training std (mean over the eight joints). With weight 0 the cost is the paper's latent distance alone. The goal and
every subgoal carry joints (the goal observation's, level 2's prediction, or the expert's), and DINO-WM's planning
cost, on which the paper's Push-T experiment builds, has the same proprioceptive term.
Level-1 search starts from zero mean and unit variance, as in the paper. The paper's primitive actions are
end-effector displacements, so its zero is "do not move"; ours are joint increments normalized by the demonstrations'
statistics, whose zero is the average demonstrated motion (rotate and lift at once). ``start="hold"`` therefore centers
the search on zero joint increments with unit variance in normalized units; ``start="dataset_mean"`` is the literal
normalized zero. Two task-specific additions: the gripper channel stays at its measured value and samples are clipped
to the demonstrations' action range (widened to contain the hold).

``action_space="end_effector"`` searches the same seven joint increments in task coordinates, as the paper's Franka
planner searches end-effector displacements and maps them to joints by inverse kinematics: six coordinates are the
gripper centre's displacement in its own frame and the seventh is the arm's null-space motion. Each coordinate is in
units of its std over the demonstrations and centered on a hold. Turning the key is one coordinate there and pulling
it another, and the sideways coordinates the demonstrations never use get almost no search noise, so a plan cannot
drag the key out of its slot the way independent noise on seven joints does. The world model still receives joint
increments.

``limit_action_change`` (off in the paper-literal planner) also keeps the change from one action to the next within
the range the demonstrations show (their 2% / 98% quantiles per channel, the paper's rule for the level-2 search),
starting from the action executed last (a hold at the episode's start). The world model has only seen the expert's
smooth ramps; without the limit the search asks for jumps it has no data on, for example the expert's top wrist speed
from rest.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
import torch

from ..contracts import Observation
from ..level2.model import CORE_DIM, HighLevelModel
from ..model_a.frozen import ModelAWorldModel
from .cem import CEMConfig, cem
from .kinematics import ARM, PandaKinematics

GRIPPER = 7


def core_distance(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (predicted[..., :CORE_DIM] - target[..., :CORE_DIM]).abs().mean(dim=-1)


def joint_distance(predicted: torch.Tensor, target: torch.Tensor, proprio_std: torch.Tensor) -> torch.Tensor:
    return ((predicted[..., CORE_DIM:] - target[..., CORE_DIM:]) / proprio_std).abs().mean(dim=-1)


def state_distance(predicted: torch.Tensor, target: torch.Tensor, proprio_std: torch.Tensor, weight: float) -> torch.Tensor:
    """The planning cost: latent distance plus ``weight`` times the joint distance."""
    distance = core_distance(predicted, target)
    return distance + weight * joint_distance(predicted, target, proprio_std) if weight else distance


STARTS = ("hold", "dataset_mean")
ACTION_SPACES = ("joint", "end_effector")
TASK_DIM = 7


@dataclass(frozen=True)
class Level1Settings:
    horizon: int
    cem: CEMConfig
    clip_to_demonstrations: bool = True
    start: str = "hold"
    limit_action_change: bool = False
    proprio_cost_weight: float = 0.0
    action_space: str = "joint"

    def __post_init__(self) -> None:
        if self.start not in STARTS or self.action_space not in ACTION_SPACES:
            raise ValueError(f"start must be one of {STARTS} and action_space one of {ACTION_SPACES}")
        if self.action_space == "end_effector" and self.start != "hold":
            raise ValueError("the end-effector search is centered on a hold")


@dataclass(frozen=True)
class Level2Settings:
    """``decrease_every``: the paper's horizon schedule, H_t = max(min_horizon, horizon - floor(t / decrease_every))
    at decision t; None keeps the horizon fixed."""

    horizon: int
    cem: CEMConfig
    proprio_cost_weight: float = 0.0
    decrease_every: int | None = None
    min_horizon: int = 1

    def horizon_at(self, decision: int) -> int:
        if self.decrease_every is None:
            return self.horizon
        return max(self.min_horizon, self.horizon - decision // self.decrease_every)


@dataclass(frozen=True)
class TaskCoordinates:
    """The end-effector search space: ``std``, ``low`` and ``high`` [7] of the demonstrations' joint steps in task
    coordinates (raw units), and the lowest and highest change between consecutive steps."""

    kinematics: PandaKinematics
    std: torch.Tensor
    low: torch.Tensor
    high: torch.Tensor
    change: tuple[torch.Tensor, torch.Tensor]


class Level1Solver:
    """CEM over primitive actions toward a target state."""

    def __init__(self, world_model: ModelAWorldModel, settings: Level1Settings, action_low: Sequence[float], action_high: Sequence[float],
                 action_change_limit: tuple[Sequence[float], Sequence[float]] | None = None, task: TaskCoordinates | None = None):
        """``action_change_limit``: lowest and highest raw change between consecutive joint actions per channel (for the
        limit in joint space). ``task``: the demonstrations in task coordinates (for the end-effector search)."""
        self.world_model, self.settings, self.task = world_model, settings, task
        device = world_model.device
        if settings.action_space == "end_effector" and task is None:
            raise ValueError("the end-effector search needs the demonstrations' task coordinates")
        if settings.action_space == "joint" and settings.limit_action_change and action_change_limit is None:
            raise ValueError("limit_action_change needs the demonstrations' action-change limit")
        self.hold = world_model.normalize_actions(torch.zeros(world_model.action_dim, device=device))
        self.low = torch.minimum(world_model.normalize_actions(torch.as_tensor(action_low, dtype=torch.float32, device=device)), self.hold)
        self.high = torch.maximum(world_model.normalize_actions(torch.as_tensor(action_high, dtype=torch.float32, device=device)), self.hold)
        self.change = None if action_change_limit is None else tuple(
            torch.as_tensor(bound, dtype=torch.float32, device=device) / world_model.action_std for bound in action_change_limit)
        self.proprio_std = world_model.model.proprio_std[0] if settings.proprio_cost_weight else None
        self.previous: torch.Tensor | None = None            # the joint action executed last, normalized
        self.previous_task: torch.Tensor | None = None       # the same step in task coordinates, in units of their std
        self._gripper: torch.Tensor | None = None
        self._gripper_raw = 0.0

    def start_episode(self, observation: Observation) -> None:
        raw = torch.zeros(self.world_model.action_dim, device=self.world_model.device)
        self._gripper_raw = float(np.asarray(observation["joints"])[GRIPPER])
        raw[GRIPPER] = self._gripper_raw
        self.previous = self.world_model.normalize_actions(raw)
        self._gripper = self.previous[GRIPPER]
        self.previous_task = torch.zeros(TASK_DIM, device=self.world_model.device)

    def executed(self, raw_action: torch.Tensor, joints_before: torch.Tensor) -> None:
        """Record the action just executed from ``joints_before`` [7 or 8]: the next search starts its changes from it."""
        raw_action = torch.as_tensor(raw_action, dtype=torch.float32, device=self.world_model.device)
        self.previous = self.world_model.normalize_actions(raw_action)
        if self.task is not None:
            q = joints_before[..., :ARM].double()
            self.previous_task = (self.task.kinematics.coordinates(q, q + raw_action[:ARM].double()) / self.task.std).float()

    def _distance(self, target: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
        return lambda predicted: state_distance(predicted, target, self.proprio_std, self.settings.proprio_cost_weight)

    @staticmethod
    def _rate_limited(previous: torch.Tensor, change: tuple[torch.Tensor, torch.Tensor], low: torch.Tensor | None,
                      high: torch.Tensor | None) -> Callable[[torch.Tensor], torch.Tensor]:
        slowest, fastest = change

        def project(samples: torch.Tensor) -> torch.Tensor:
            steps, last = [], previous
            for step in samples.unbind(1):
                step = torch.maximum(torch.minimum(step, last + fastest), last + slowest)
                last = step if low is None else step.clamp(low, high)
                steps.append(last)
            return torch.stack(steps, dim=1)
        return project

    @torch.no_grad()
    def solve(self, state: torch.Tensor, target: torch.Tensor, generator: torch.Generator) -> tuple[torch.Tensor, dict[str, Any]]:
        """Returns the optimized raw joint action sequence [horizon, 8] and diagnostics."""
        if self.settings.action_space == "end_effector":
            return self._solve_task(state, target, generator)
        wm, cfg = self.world_model, self.settings
        mean = torch.zeros(cfg.horizon, wm.action_dim, device=wm.device)
        if cfg.start == "hold":
            mean = mean + self.hold
        std = torch.ones_like(mean)
        mean[:, GRIPPER], std[:, GRIPPER] = self._gripper, 0.0
        low, high = (self.low.clone(), self.high.clone()) if cfg.clip_to_demonstrations else (None, None)
        if low is not None:
            low[GRIPPER] = high[GRIPPER] = self._gripper
        project = self._rate_limited(self.previous, self.change, low, high) if cfg.limit_action_change else None
        distance = self._distance(target)
        cost = lambda actions: distance(wm.rollout(state, actions)[:, -1])
        plan, info = cem(cost, mean, std, cfg.cem, generator, low=low, high=high, project=project)
        end = wm.rollout(state, plan[None])[0, -1]
        return wm.denormalize_actions(plan), self._diagnostics(distance, state, end, target, plan, info)

    def _solve_task(self, state: torch.Tensor, target: torch.Tensor, generator: torch.Generator) -> tuple[torch.Tensor, dict[str, Any]]:
        wm, cfg, task = self.world_model, self.settings, self.task
        scale = task.std.to(wm.device)
        low, high = (task.low / scale, task.high / scale) if cfg.clip_to_demonstrations else (None, None)
        low, high = (None, None) if low is None else (low.clamp(max=0.0).float(), high.clamp(min=0.0).float())
        project = None
        if cfg.limit_action_change:
            change = tuple((bound / scale).float() for bound in task.change)
            project = self._rate_limited(self.previous_task, change, low, high)
        gripper = torch.full((1, 1), self._gripper_raw, device=wm.device)

        def rollout(steps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            """Task-coordinate steps [N, H, 7] (units of std) -> predicted states [N, H, 152] and raw joint actions [N, H, 8]."""
            current = state.expand(steps.shape[0], -1)
            states, actions = [], []
            for step in steps.unbind(1):
                q = current[:, CORE_DIM:CORE_DIM + ARM].double()
                raw = step.double() * scale
                q_next = task.kinematics.step(q, raw[:, :6], raw[:, 6], iterations=2)       # two Newton steps: pose error below 0.01 mm
                action = torch.cat(((q_next - q).float(), gripper.expand(len(q), 1)), dim=-1)
                current = wm.model.predict_step(current, wm.normalize_actions(action))
                states.append(current)
                actions.append(action)
            return torch.stack(states, dim=1), torch.stack(actions, dim=1)

        distance = self._distance(target)
        mean = torch.zeros(cfg.horizon, TASK_DIM, device=wm.device)
        plan, info = cem(lambda steps: distance(rollout(steps)[0][:, -1]), mean, torch.ones_like(mean), cfg.cem, generator,
                         low=low, high=high, project=project)
        states, actions = rollout(plan[None])
        return actions[0], self._diagnostics(distance, state, states[0, -1], target, plan, info)

    @staticmethod
    def _diagnostics(distance, state, end, target, plan, info) -> dict[str, Any]:
        return {"level1_cost": float(distance(end)), "level1_start_distance": float(distance(state[0])),
                "level1_core_end_distance": float(core_distance(end, target)),
                "level1_cost_history": info["cost_history"].cpu().numpy(), "level1_clipped": float(info["clipped_fraction"].mean()),
                "level1_plan_normalized": plan.cpu().numpy(), "level1_predicted_end": end.cpu().numpy()}


class _Base:
    def __init__(self, world_model: ModelAWorldModel, level1: Level1Solver, seed: int):
        self.world_model, self.level1, self.seed = world_model, level1, seed
        self._generator: torch.Generator | None = None

    def start_episode(self, observation: Observation, *, seed: int) -> None:
        self._generator = torch.Generator(device=self.world_model.device).manual_seed(self.seed + seed)
        self.level1.start_episode(observation)

    def _state(self, history: Sequence[Observation]) -> torch.Tensor:
        if self._generator is None:
            raise RuntimeError("start the episode before planning")
        return self.world_model.encode(history)


class FlatPlanner(_Base):
    """Level 1 alone, aimed at the goal."""

    def plan(self, history: Sequence[Observation], goal: torch.Tensor) -> tuple[np.ndarray, dict[str, Any]]:
        state = self._state(history)
        actions, info = self.level1.solve(state, goal, self._generator)
        self.level1.executed(actions[0], state[0, CORE_DIM:])
        return actions[0].cpu().numpy(), {**info, "goal_distance": float(core_distance(state[0], goal))}


class SubgoalPlanner(_Base):
    """Level 1 aimed at ``subgoals(decision, state, goal)``: a target state for the current decision."""

    def __init__(self, world_model: ModelAWorldModel, level1: Level1Solver, seed: int):
        super().__init__(world_model, level1, seed)
        self.subgoals: Callable[[int, torch.Tensor, torch.Tensor], torch.Tensor] | None = None

    def plan(self, history: Sequence[Observation], goal: torch.Tensor) -> tuple[np.ndarray, dict[str, Any]]:
        state = self._state(history)
        subgoal = self.subgoals(len(history) - 1, state[0], goal)
        actions, info = self.level1.solve(state, subgoal, self._generator)
        self.level1.executed(actions[0], state[0, CORE_DIM:])
        return actions[0].cpu().numpy(), {**info, "goal_distance": float(core_distance(state[0], goal)),
                                          "subgoal_distance": float(core_distance(state[0], subgoal))}


class HWMPlanner(_Base):
    def __init__(self, world_model: ModelAWorldModel, high_level: HighLevelModel, level1: Level1Solver, level2: Level2Settings, seed: int):
        super().__init__(world_model, level1, seed)
        self.high_level, self.level2 = high_level, level2
        self.refresh_statistics()

    def refresh_statistics(self) -> None:
        """Read the level-2 search distribution from the macro-action buffer; call again after level 2 has trained."""
        stats = self.high_level.macro_statistics()
        self.macro_mean, self.macro_std, self.macro_low, self.macro_high = (stats[key].to(self.world_model.device) for key in ("mean", "std", "low", "high"))

    def macro_cost(self, state: torch.Tensor, goal: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
        """Level 2's planning cost of macro-action sequences [N, H, macro_dim] from ``state``: the last waypoint's distance to the goal."""
        distance = lambda predicted: state_distance(predicted, goal, self.high_level.proprio_std[0], self.level2.proprio_cost_weight)
        return lambda macros: distance(self.high_level.rollout(state, macros)[:, -1])

    @torch.no_grad()
    def plan_macros(self, state: torch.Tensor, goal: torch.Tensor, decision: int = 0,
                    horizon: int | None = None) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Optimized macro-actions [H, macro_dim], the predicted waypoint states [H, 152] and diagnostics
        (``level2_std``: the search's final standard deviations [H, macro_dim]). H is ``horizon``, or the schedule's
        at ``decision``."""
        horizon = self.level2.horizon_at(decision) if horizon is None else horizon
        mean, std = self.macro_mean.expand(horizon, -1), self.macro_std.expand(horizon, -1)
        cost = self.macro_cost(state, goal)
        macros, info = cem(cost, mean, std, self.level2.cem, self._generator, low=self.macro_low, high=self.macro_high)
        waypoints = self.high_level.rollout(state, macros[None])[0]
        return macros, waypoints, {"level2_cost": float(cost(macros[None])),
                                   "level2_cost_history": info["cost_history"].cpu().numpy(),
                                   "level2_clipped": float(info["clipped_fraction"].mean()), "level2_horizon": horizon,
                                   "level2_macros": macros[0].cpu().numpy(), "level2_std": info["final_std"]}

    def twin_generator(self) -> torch.Generator:
        """A generator that gives the draws this planner's next search will get; the planner's own stays untouched."""
        return self._generator.clone_state()

    def act(self, state: torch.Tensor, goal: torch.Tensor, subgoal: torch.Tensor, info2: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
        """Level 1 toward ``subgoal``: the action to execute and the decision's diagnostics (``level1_actions``: its
        whole plan [horizon, action_dim], raw)."""
        actions, info1 = self.level1.solve(state, subgoal, self._generator)
        self.level1.executed(actions[0], state[0, CORE_DIM:])
        return actions[0].cpu().numpy(), {
            **info2, **info1, "level1_actions": actions.cpu().numpy(), "goal_distance": float(core_distance(state[0], goal)),
            "subgoal_distance": float(core_distance(state[0], subgoal)), "subgoal_to_goal": float(core_distance(subgoal, goal)),
            "subgoal": subgoal.cpu().numpy()}

    def plan(self, history: Sequence[Observation], goal: torch.Tensor) -> tuple[np.ndarray, dict[str, Any]]:
        state = self._state(history)
        _, waypoints, info2 = self.plan_macros(state, goal, len(history) - 1)
        return self.act(state, goal, waypoints[0], info2)
