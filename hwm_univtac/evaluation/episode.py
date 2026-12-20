"""One closed-loop episode: plan, execute the first action, observe, replan."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch

from ..planning.planners import core_distance

SCALARS = ("level2_cost", "level2_horizon", "level1_cost", "level1_start_distance", "goal_distance", "subgoal_distance", "subgoal_to_goal",
           "level1_clipped", "level2_clipped")
ARRAYS = ("subgoal", "level2_macros", "level1_plan_normalized")


def run_episode(environment, planner, world_model, goal: torch.Tensor, seed: int, budget: int,
                first_observation) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run from ``first_observation`` (the environment has just been reset or restarted). Returns the episode record
    (JSON-able) and its arrays. ``goal`` is the goal state [152]."""
    started = time.perf_counter()
    history = [first_observation]
    planner.start_episode(history[0], seed=seed)
    steps, plans = [], []
    arrays: dict[str, list] = {key: [] for key in (*ARRAYS, "actions", "joints", "states")}
    arrays["joints"].append(np.asarray(history[0]["joints"], dtype=np.float32))
    plan_seconds = step_seconds = 0.0
    result = None
    while len(steps) < budget:
        tick = time.perf_counter()
        action, info = planner.plan(history, goal)
        plan_seconds += time.perf_counter() - tick
        plans.append({key: info[key] for key in SCALARS if key in info})
        for key in ARRAYS:
            if key in info:
                arrays[key].append(np.asarray(info[key]))
        arrays["states"].append(world_model.encode(history)[0].cpu().numpy())
        tick = time.perf_counter()
        result = environment.step(action)
        step_seconds += time.perf_counter() - tick
        history.append(result.observation)
        arrays["actions"].append(np.asarray(action, dtype=np.float32))
        arrays["joints"].append(np.asarray(result.observation["joints"], dtype=np.float32))
        steps.append(dict(result.metadata))
        if result.terminated or result.truncated:
            break
    final_state = world_model.encode(history)[0]
    arrays["states"].append(final_state.cpu().numpy())
    record = {
        "seed": seed, "success": bool(result.success), "decisions": len(steps),
        "reason": steps[-1].get("reason", "unknown") if (result.terminated or result.truncated) else "decision_limit",
        "terminated": bool(result.terminated), "truncated": bool(result.truncated),
        "final_goal_distance": float(core_distance(final_state, goal)), "start_goal_distance": plans[0]["goal_distance"],
        "plan_seconds": plan_seconds, "step_seconds": step_seconds,
        "wall_seconds": time.perf_counter() - started, "plans": plans, "steps": steps,
    }
    stacked = {key: np.stack(value) for key, value in arrays.items() if value}
    stacked["final_vision"] = np.asarray(history[-1]["vision"])
    return record, stacked
