import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from wm_dagger.adapters.world_models.pusht_trainable import WINDOW, ObjectiveConfig, TrainablePushTWM
from wm_dagger.types import SequenceBatch

from hwm_pusht.level1.frozen_trunk import FEATURE_KEY, FrozenTrunkPushT, load_level1
from hwm_univtac.ensemble import EnsemblePredictor
from hwm_univtac.level2.model import HighLevelModel, Level2Config

MODEL_CFG = {"version": "pusht-v2", "image_hw": [32, 32], "projector_hidden_dim": 64, "predictor_hidden_width": 64,
             "predictor_depth": 2, "aux_hidden": 32}
OBJECTIVE = ObjectiveConfig(sigreg_num_proj=64, straighten_weight=0.0, lambda_pose=0.1, pose_unit_px=20.0, pose_unit_rad=0.35)
BATCH = 6


def model(ensemble: int | None = None) -> FrozenTrunkPushT:
    torch.manual_seed(0)
    return FrozenTrunkPushT({**MODEL_CFG, **({"ensemble": ensemble} if ensemble else {})}, OBJECTIVE)


def frame_windows() -> SequenceBatch:
    rng = np.random.default_rng(0)
    observations = {"vision": rng.integers(0, 256, (BATCH, WINDOW, 3, 32, 32), dtype=np.uint8),
                    "agent_pos": rng.uniform(100, 400, (BATCH, WINDOW, 2)).astype(np.float32),
                    "agent_vel": rng.normal(0, 20, (BATCH, WINDOW, 2)).astype(np.float32),
                    "state": rng.uniform(0, 6, (BATCH, WINDOW, 5)).astype(np.float32)}
    return SequenceBatch(observations, rng.normal(0, 5, (BATCH, WINDOW - 1, 10)).astype(np.float32), np.zeros(BATCH, dtype=np.int64))


def feature_windows(frozen: FrozenTrunkPushT, frames: SequenceBatch) -> SequenceBatch:
    with torch.no_grad():
        cached = frozen.network.trunk_features(torch.as_tensor(frames.observations["vision"])).numpy()
    observations = {FEATURE_KEY: cached, **{key: value for key, value in frames.observations.items() if key != "vision"}}
    return SequenceBatch(observations, frames.actions, frames.start_padding)


def seeded_loss(trainable, batch) -> torch.Tensor:
    torch.manual_seed(1)
    return trainable.loss(batch)[0]


class FrozenTrunkTest(unittest.TestCase):
    def test_cached_features_give_the_loss_of_the_frames(self):
        frozen, frames = model(), frame_windows()
        torch.manual_seed(0)
        plain = TrainablePushTWM(MODEL_CFG, OBJECTIVE)
        plain.network.load_state_dict(frozen.network.state_dict())
        torch.testing.assert_close(seeded_loss(frozen, feature_windows(frozen, frames)), seeded_loss(plain, frames), rtol=1e-5, atol=1e-6)

    def test_only_the_trunk_is_left_out_of_training(self):
        frozen = model(ensemble=3)
        trained = {id(p) for group in frozen.parameter_groups() for p in group["params"]}
        trunk = {id(p) for p in frozen.network.vision_encoder.parameters()}
        self.assertEqual(trained, {id(p) for p in frozen.network.parameters()} - trunk)
        seeded_loss(frozen, feature_windows(frozen, frame_windows())).backward()
        for member in frozen.network.predictor.members:
            self.assertTrue(all(p.grad is not None and p.grad.abs().sum() > 0 for p in member.parameters()))

    def test_ensemble_loss_is_the_mean_over_predictors_and_running_statistics_move_once(self):
        frozen = model(ensemble=3)
        batch = feature_windows(frozen, frame_windows())
        norm = next(m for m in frozen.network.projector.modules() if isinstance(m, torch.nn.BatchNorm1d))
        frozen.train()
        loss = seeded_loss(frozen, batch)
        moved = norm.running_mean.clone()
        self.assertEqual(int(norm.num_batches_tracked), 3)
        self.assertIsNone(frozen.network.predictor.member)

        reference = model(ensemble=3)
        reference.train()
        torch.manual_seed(1)
        singles = []
        for index in range(3):
            reference.network.predictor.member = index
            singles.append(TrainablePushTWM.loss(reference, batch)[0])
            if index == 0:
                once = next(m for m in reference.network.projector.modules() if isinstance(m, torch.nn.BatchNorm1d)).running_mean.clone()
        torch.testing.assert_close(loss, torch.stack(singles).mean())
        torch.testing.assert_close(moved, once)

    def test_an_export_reloads_and_plans_from_frames(self):
        frozen, frames = model(ensemble=3), frame_windows()
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            frozen.export_state(run / "wm.pt")
            (run / "config.json").write_text(json.dumps({**frozen.export_config(), "normalization": {}}))
            loaded = load_level1(run, "wm.pt", "cpu")
        self.assertIsInstance(loaded.network.predictor, EnsemblePredictor)
        history = [{key: value[0, t] for key, value in frames.observations.items()} for t in range(3)]
        state = loaded.encode(history)
        cached = torch.as_tensor(feature_windows(frozen, frames).observations[FEATURE_KEY][:1, :3])
        with torch.no_grad():
            latents = loaded.network.encode_frames(cached)[0]
        torch.testing.assert_close(state[0, :48], latents[-1], rtol=1e-5, atol=1e-6)
        self.assertEqual(loaded.rollout(state, torch.zeros(4, 2, 10)).shape, (4, 2, 148))


class Level2ShapeTest(unittest.TestCase):
    def test_the_high_level_model_takes_the_pusher_state_and_all_action_channels(self):
        config = Level2Config(min_segment=2, max_segment=6, predictor_width=32, predictor_depth=2, encoder_width=16, encoder_depth=1,
                              encoder_heads=2, buffer_size=64, proprio_dim=4, action_dim=10)
        high = HighLevelModel(config, action_mean=np.zeros(10), action_std=np.ones(10), proprio_mean=np.zeros(4), proprio_std=np.ones(4))
        macro = high.encode_macro(torch.randn(5, 6, 10), torch.tensor([1, 2, 3, 4, 6]))
        self.assertEqual(macro.shape, (5, 4))
        self.assertEqual(high.step(torch.randn(5, 148), macro).shape, (5, 148))


if __name__ == "__main__":
    unittest.main()
