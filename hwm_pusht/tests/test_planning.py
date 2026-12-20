import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from wm_dagger.adapters.environments.pusht import PushTEnvironment, PushTTaskEnvironment
from wm_dagger.config import TASK_GOAL, RolloutConfig
from wm_dagger.evaluation import Evaluator
from wm_dagger.replay.buffer import ReplayBuffer
from wm_dagger.replay.tasks import RecordedTasks
from wm_dagger.stages.rollout import PlannerRolloutStage
from wm_dagger.types import Episode, ModelBundle

from hwm_pusht.evaluation import StagePlanner, episode_states
from hwm_pusht.planning import METHODS, build_planner
from hwm_pusht.tests.test_level1 import model
from hwm_univtac.level2.model import HighLevelModel, Level2Config

BUDGET = 3
SEARCH = {"samples": 16, "iterations": 2, "elites": 4, "std_momentum": 0.5}
CONFIG = {"planner": {"level2": {"horizon": 3, "decrease_every": 2, "min_horizon": 1, **SEARCH}, "level1": {"horizon": 2, **SEARCH},
                      "clip_to_demonstrations": True, "proprio_cost_weight": 0.5, "budget": BUDGET, "seed": 0},
          "controls": {"flat": {"horizon": 3, **SEARCH}, "expert_subgoal": {"lookahead": 2}}}


def recorded_episode(environment: PushTEnvironment, steps: int) -> Episode:
    rng = np.random.default_rng(0)
    observations, actions = [environment.reset(0)], []
    for _ in range(steps):
        actions.append(rng.normal(0, 10, 10).astype(np.float32))
        observations.append(environment.step(actions[-1]).observation)
    return Episode("demo-0-p0", observations, actions, False, {})


class PlanningTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.environment = PushTEnvironment(image_hw=(32, 32), max_env_steps=5 * BUDGET)
        self.addCleanup(self.environment.close)
        self.store = ReplayBuffer(Path(self.tmp.name) / "demos")
        self.store.add([recorded_episode(self.environment, BUDGET)])
        self.tasks = RecordedTasks(self.store, ["demo-0-p0"], goal_distance=TASK_GOAL, history=3)
        self.level1 = model(ensemble=3).eval()
        self.level1.fit_normalization(self.store, ["demo-0-p0"])
        torch.manual_seed(0)
        level2 = Level2Config(min_segment=2, max_segment=3, predictor_width=32, predictor_depth=2, encoder_width=16, encoder_depth=1,
                              encoder_heads=2, buffer_size=64, ensemble=3, proprio_dim=4, action_dim=10)
        network = self.level1.network
        self.high_level = HighLevelModel(level2, action_mean=network.action_mean, action_std=network.action_std,
                                         proprio_mean=network.proprio_mean, proprio_std=network.proprio_std).eval()
        self.high_level.remember(torch.randn(32, 4))

    def test_recorded_states_match_the_planner_encoding(self):
        arrays = self.store.arrays("demo-0-p0")
        states = episode_states(self.level1, arrays)
        history = [{key: np.array(arrays[key][row]) for key in ("vision", "agent_pos", "agent_vel")} for row in range(3)]
        torch.testing.assert_close(states[2], self.level1.encode(history)[0], rtol=1e-4, atol=1e-5)

    def test_every_method_runs_a_full_task_through_the_rollout_stage(self):
        task_env = PushTTaskEnvironment(self.environment, self.tasks)
        rollout = RolloutConfig(planning_horizon=1, goal_distance=TASK_GOAL, replan_interval=1, budget=BUDGET)
        for method in METHODS:
            planner = build_planner(method, CONFIG, self.level1, self.high_level)
            expert = (self.tasks, CONFIG["controls"]["expert_subgoal"]["lookahead"]) if method == "expert_subgoal" else ()
            episodes = []
            stage = PlannerRolloutStage(task_env, StagePlanner(planner, *expert), None, task_env.goal, [0], config=rollout,
                                        decision_substeps=5, episode_sink=episodes.append)
            result = Evaluator(stage, summarize=task_env.summarize).run(ModelBundle(world_model=self.level1), episodes=1)
            self.assertEqual(result.episodes, 1)
            self.assertTrue(1 <= len(episodes[0].actions) <= BUDGET)
            self.assertEqual(np.asarray(episodes[0].actions[0]).shape, (10,))
            plans = episodes[0].metadata["planner"]
            self.assertIn("level1_cost", plans[0])
            if method == "hwm":
                self.assertEqual([plan["level2_horizon"] for plan in plans][:3], [3, 3, 2][:len(plans)])


if __name__ == "__main__":
    unittest.main()
