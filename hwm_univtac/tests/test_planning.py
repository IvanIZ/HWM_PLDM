import unittest

import numpy as np
import torch

from hwm_univtac.level2.model import HighLevelModel, Level2Config
from hwm_univtac.planning.cem import CEMConfig, cem
from hwm_univtac.planning.planners import FlatPlanner, HWMPlanner, Level1Settings, Level1Solver, Level2Settings, SubgoalPlanner, core_distance


class CEMTest(unittest.TestCase):
    def test_finds_the_minimum_and_keeps_pinned_dimensions(self):
        target = torch.tensor([[0.5, -1.0, 0.3], [1.5, 0.2, 0.3]])
        cost = lambda x: (x - target).square().sum(dim=(1, 2))
        mean, std = torch.zeros(2, 3), torch.ones(2, 3)
        mean[:, 2], std[:, 2] = 0.3, 0.0
        plan, info = cem(cost, mean, std, CEMConfig(500, 25, 20, 0.0), torch.Generator().manual_seed(0))
        torch.testing.assert_close(plan, target, atol=0.02, rtol=0)
        self.assertTrue((plan[:, 2] == 0.3).all())
        self.assertEqual(tuple(info["cost_history"].shape), (25, 3))
        self.assertLess(float(info["cost_history"][-1, 0]), float(info["cost_history"][0, 0]))

    def test_bounds_and_momentum(self):
        cost = lambda x: (x - 3.0).square().sum(dim=(1, 2))
        low, high = torch.tensor([-1.0, -1.0]), torch.tensor([1.0, 2.0])
        plan, info = cem(cost, torch.zeros(1, 2), torch.ones(1, 2), CEMConfig(300, 15, 10, 0.5), torch.Generator().manual_seed(1), low=low, high=high)
        self.assertTrue((plan <= high + 1e-6).all())
        torch.testing.assert_close(plan[0], high, atol=0.05, rtol=0)
        self.assertGreater(float(info["clipped_fraction"][-1]), 0.3)
        slow = cem(cost, torch.zeros(1, 2), torch.ones(1, 2), CEMConfig(300, 3, 10, 0.9), torch.Generator().manual_seed(1))[1]["final_std"]
        fast = cem(cost, torch.zeros(1, 2), torch.ones(1, 2), CEMConfig(300, 3, 10, 0.0), torch.Generator().manual_seed(1))[1]["final_std"]
        self.assertTrue((slow > fast).all())


class FakeLevel1:
    """State [core 144 | joints 8]; a normalized action moves the first seven core coordinates and the arm joints."""

    action_dim, device = 8, torch.device("cpu")

    def __init__(self):
        self.action_mean, self.action_std = torch.zeros(8), torch.full((8,), 0.1)

    def normalize_actions(self, raw):
        return (torch.as_tensor(raw, dtype=torch.float32) - self.action_mean) / self.action_std

    def denormalize_actions(self, normalized):
        return normalized * self.action_std + self.action_mean

    def encode(self, history):
        return torch.as_tensor(history[-1]["state"], dtype=torch.float32)[None]

    def rollout(self, state, actions):
        state = state.expand(actions.shape[0], -1)
        raw = self.denormalize_actions(actions)
        moved = torch.cumsum(raw[..., :7], dim=1)
        out = state[:, None].repeat(1, actions.shape[1], 1)
        out[..., :7] += moved
        out[..., 144:151] += moved
        return out


class PlannerTest(unittest.TestCase):
    def setUp(self):
        self.wm = FakeLevel1()
        self.solver = Level1Solver(self.wm, Level1Settings(3, CEMConfig(400, 8, 20, 0.25)), [-0.3] * 8, [0.3] * 8)
        state = np.zeros(152, dtype=np.float32)
        self.observation = {"state": state, "joints": np.full(8, 0.02, dtype=np.float32)}

    def test_flat_planner_moves_toward_the_goal(self):
        planner = FlatPlanner(self.wm, self.solver, seed=0)
        planner.start_episode(self.observation, seed=3)
        goal = torch.zeros(152)
        goal[:7] = torch.tensor([0.3, -0.2, 0.1, 0.0, 0.25, -0.3, 0.15])
        action, info = planner.plan([self.observation], goal)
        self.assertEqual(action.shape, (8,))
        self.assertAlmostEqual(float(action[7]), 0.02, places=6)                 # the gripper is pinned
        self.assertLess(info["level1_cost"], 0.25 * info["goal_distance"])
        self.assertTrue(np.all(np.sign(action[:7][np.abs(goal[:7].numpy()) > 0.05]) == np.sign(goal[:7].numpy()[np.abs(goal[:7].numpy()) > 0.05])))
        self.assertTrue(np.abs(action[:7]).max() <= 0.3 + 1e-6)

    def test_start_is_a_hold_or_the_dataset_mean(self):
        self.wm.action_mean = torch.tensor([0.05, 0, 0, 0, 0, 0, 0, 0.02])
        goal = torch.zeros(152)                                           # already at the goal: the cost is flat near no motion
        for start, expected in (("hold", 0.0), ("dataset_mean", 0.05)):
            solver = Level1Solver(self.wm, Level1Settings(1, CEMConfig(64, 1, 64, 0.0), False, start), [-0.3] * 8, [0.3] * 8)
            planner = FlatPlanner(self.wm, solver, seed=0)
            planner.start_episode(self.observation, seed=0)
            action, _ = planner.plan([self.observation], goal)
            self.assertAlmostEqual(float(action[0]), expected, delta=0.04)   # one iteration keeping every sample: the mean stays at the start
        solver = Level1Solver(self.wm, Level1Settings(1, CEMConfig(64, 1, 64, 0.0), True, "hold"), [0.01] * 8, [0.3] * 8)
        self.assertLessEqual(float(solver.low[0]), float(solver.hold[0]))    # the clip range is widened to contain the hold

    def test_action_change_limit(self):
        limit = (np.array([-0.02] * 7 + [0.0], dtype=np.float32), np.array([0.02] * 7 + [0.0], dtype=np.float32))
        solver = Level1Solver(self.wm, Level1Settings(4, CEMConfig(400, 8, 20, 0.25), True, "hold", True), [-0.3] * 8, [0.3] * 8, limit)
        planner = FlatPlanner(self.wm, solver, seed=0)
        planner.start_episode(self.observation, seed=4)
        goal = torch.zeros(152)
        goal[0] = 0.5                                                    # far: an unlimited plan would jump to the range's edge
        action, info = planner.plan([self.observation], goal)
        plan = self.wm.denormalize_actions(torch.as_tensor(info["level1_plan_normalized"])).numpy()
        steps = np.diff(np.concatenate([np.zeros((1, 7)), plan[:, :7]]), axis=0)
        self.assertLessEqual(np.abs(steps).max(), 0.02 + 1e-5)
        fastest = np.array([0.02, 0.04, 0.06, 0.08])                    # the fastest ramp the limit allows
        self.assertTrue(np.all(plan[:, 0] <= fastest + 1e-5) and np.all(plan[:, 0] >= 0.8 * fastest))
        second, _ = planner.plan([self.observation], goal)               # the next plan starts from the action just executed
        self.assertLessEqual(abs(float(second[0]) - float(action[0])), 0.02 + 1e-5)
        self.assertGreater(float(second[0]), float(action[0]))
        with self.assertRaises(ValueError):
            Level1Solver(self.wm, Level1Settings(4, CEMConfig(400, 8, 20, 0.25), True, "hold", True), [-0.3] * 8, [0.3] * 8)

    def test_proprio_cost_tracks_the_target_joints(self):
        import types
        self.wm.model = types.SimpleNamespace(proprio_std=torch.full((1, 8), 0.1))
        target = torch.zeros(152)
        target[144:151] = torch.tensor([0.05, -0.04, 0.03, 0.0, 0.02, -0.01, 0.06])      # joints only: the latent part gives no signal
        target[151] = 0.02
        settings = Level1Settings(2, CEMConfig(600, 10, 20, 0.25), True, "hold", False, 1.0)
        planner = FlatPlanner(self.wm, Level1Solver(self.wm, settings, [-0.3] * 8, [0.3] * 8), seed=0)
        planner.start_episode(self.observation, seed=7)
        _, info = planner.plan([self.observation], target)
        moved = self.wm.denormalize_actions(torch.as_tensor(info["level1_plan_normalized"]))[:, :7].sum(0)
        torch.testing.assert_close(moved[4:7], target[148:151], atol=0.01, rtol=0)   # coordinates the fake model leaves to the joints
        self.assertLess(info["level1_cost"], 0.5 * info["level1_start_distance"])
        blind = FlatPlanner(self.wm, Level1Solver(self.wm, Level1Settings(2, CEMConfig(600, 10, 20, 0.25)), [-0.3] * 8, [0.3] * 8), seed=0)
        blind.start_episode(self.observation, seed=7)
        self.assertAlmostEqual(blind.plan([self.observation], target)[1]["level1_start_distance"], 0.0)   # weight 0: the paper's cost

    def test_subgoal_planner_uses_the_supplied_subgoal(self):
        planner = SubgoalPlanner(self.wm, self.solver, seed=0)
        planner.start_episode(self.observation, seed=1)
        subgoal = torch.zeros(152)
        subgoal[0] = 0.2
        planner.subgoals = lambda decision, state, goal: subgoal
        action, info = planner.plan([self.observation], torch.ones(152))
        moved = self.wm.denormalize_actions(torch.as_tensor(info["level1_plan_normalized"]))[:, 0].sum()
        self.assertAlmostEqual(float(moved), 0.2, delta=0.03)                    # the plan as a whole reaches the subgoal
        self.assertLess(info["level1_cost"], 0.2 * info["level1_start_distance"])
        self.assertAlmostEqual(info["subgoal_distance"], 0.2 / 144, places=5)

    def test_hwm_planner_hands_level2s_first_waypoint_to_level1(self):
        torch.manual_seed(0)
        hlm = HighLevelModel(Level2Config(), action_mean=np.zeros(8), action_std=np.ones(8), proprio_mean=np.zeros(8), proprio_std=np.ones(8))
        hlm.remember(torch.randn(4096, 4))
        hlm.eval().requires_grad_(False)
        planner = HWMPlanner(self.wm, hlm, self.solver, Level2Settings(2, CEMConfig(300, 5, 20, 0.65)), seed=0)
        planner.start_episode(self.observation, seed=2)
        goal = torch.randn(152)
        action, info = planner.plan([self.observation], goal)
        state = self.wm.encode([self.observation])
        np.testing.assert_allclose(info["subgoal"], hlm.step(state, torch.as_tensor(info["level2_macros"])[None])[0].numpy(), rtol=1e-5, atol=1e-6)
        self.assertEqual(info["level2_horizon"], 2)
        self.assertLessEqual(info["level2_cost"], float(info["level2_cost_history"][0, 0]))
        stats = hlm.macro_statistics()
        self.assertTrue((torch.as_tensor(info["level2_macros"]) >= stats["low"] - 1e-5).all())
        self.assertTrue((torch.as_tensor(info["level2_macros"]) <= stats["high"] + 1e-5).all())
        shrinking = Level2Settings(8, CEMConfig(300, 5, 20, 0.65), 0.0, 5, 1)
        self.assertEqual([shrinking.horizon_at(t) for t in (0, 4, 5, 19, 20, 34, 35, 44)], [8, 8, 7, 5, 4, 2, 1, 1])
        self.assertEqual(action.shape, (8,))
        # the same episode seed reproduces the plan
        planner.start_episode(self.observation, seed=2)
        np.testing.assert_array_equal(planner.plan([self.observation], goal)[0], action)


if __name__ == "__main__":
    unittest.main()
