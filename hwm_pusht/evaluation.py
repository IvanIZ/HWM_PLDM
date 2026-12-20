"""Closed-loop evaluation glue: hwm planners behind wm-dagger's rollout stage, on tasks cut from recorded episodes."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch

from wm_dagger.replay.tasks import RecordedTasks
from wm_dagger.types import Observation, Plan

from hwm_univtac.evaluation.episode import SCALARS
from hwm_univtac.level2.latents import padded_core

from .level1.frozen_trunk import FrozenTrunkPushT


@torch.no_grad()
def episode_states(world_model: FrozenTrunkPushT, arrays: Mapping[str, Any]) -> torch.Tensor:
    """A stored image episode -> its planning states [T + 1, 148] (first-frame padded). ``world_model``: the level-1
    model, or wm-dagger's loop adapter around it."""
    frames = torch.as_tensor(np.array(arrays["vision"]), device=world_model.device)[None]
    pusher = np.concatenate((arrays["agent_pos"], arrays["agent_vel"]), axis=1).astype(np.float32)
    return torch.cat((padded_core(world_model.model.encode_frames(frames)[0]), torch.as_tensor(pusher, device=world_model.device)), dim=-1)


class StagePlanner:
    """An hwm planner as wm-dagger's ``Planner``: one raw action per plan. With ``tasks`` the planner is a
    ``SubgoalPlanner`` and its subgoal at a decision is the task recording's own state ``lookahead`` decisions later
    (the recording's last state beyond its end); the tasks must start at their recording's first row."""

    def __init__(self, planner, tasks: RecordedTasks | None = None, lookahead: int | None = None):
        self.planner, self.tasks, self.lookahead = planner, tasks, lookahead

    def start_episode(self, observation: Observation, *, seed: int) -> None:
        if self.tasks is not None:
            task = self.tasks(seed)
            if task.start != 0:
                raise ValueError("expert subgoals need tasks that start at the recording's first row")
            states = episode_states(self.planner.world_model, self.tasks.replay.arrays(task.episode_id))
            self.planner.subgoals = lambda decision, state, goal: states[min(decision + self.lookahead, len(states) - 1)]
        self.planner.start_episode(observation, seed=seed)

    def plan(self, observation_history: Sequence[Observation], goal: Any, world_model: Any, objective: Any) -> Plan:
        if world_model is not self.planner.world_model:
            raise ValueError("the planner was built on another world model")
        action, info = self.planner.plan(observation_history, goal[0])
        return Plan(actions=[action], diagnostics={key: info[key] for key in SCALARS if key in info})
