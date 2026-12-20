"""Level 1 alone under wm-dagger's flat planning protocol (its scripts/plan_pusht.py): the same CEM planner, latent
objective, tasks and success rule, so a level-1 export is read on the scale of the flat Push-T models' records.

Usage (after ``source hwm_pusht/env.sh``):
    python hwm_pusht/scripts/plan_flat.py --machine hwm_pusht/configs/spark.json --config $WM_DAGGER_ROOT/configs/pusht_planning_one_plan.json \
        --level1-run <run dir> --export wm_final.pt --out <folder> [--episodes N]
``--out`` receives summary.json and <group>_records.jsonl (one line per task).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from plan_pusht import aggregate, make_planner                               # wm-dagger/scripts
from wm_dagger.adapters.datasets.pusht_replays import clean_replay_episodes
from wm_dagger.adapters.environments.pusht import PushTEnvironment, PushTTaskEnvironment
from wm_dagger.adapters.world_models._pusht_network import DECISION_SUBSTEPS
from wm_dagger.config import RolloutConfig
from wm_dagger.evaluation import Evaluator
from wm_dagger.planning.objectives import LatentObjective
from wm_dagger.replay.buffer import ReplayBuffer
from wm_dagger.replay.tasks import RecordedTasks
from wm_dagger.stages.rollout import PlannerRolloutStage
from wm_dagger.types import ModelBundle

from hwm_pusht.level1.frozen_trunk import load_level1
from hwm_univtac.common import load_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--machine", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--level1-run", required=True, type=Path)
    parser.add_argument("--export", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--episodes", type=int, help="tasks per group; all of them when omitted")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    machine, config = load_json(args.machine), load_json(args.config)
    model, model_config = load_level1(args.level1_run, args.export, args.device), load_json(args.level1_run / "config.json")
    rollout = RolloutConfig(**config["rollout"])
    planner, objective = make_planner(model, model_config, config, rollout), LatentObjective(**config["objective"])
    environment = PushTEnvironment(image_hw=tuple(model_config["model_cfg"]["image_hw"]), decision_substeps=DECISION_SUBSTEPS,
                                   max_env_steps=rollout.budget * DECISION_SUBSTEPS)
    replay = ReplayBuffer(Path(machine["episodes_root"]) / config["task"])
    args.out.mkdir(parents=True)
    summary = {}
    for group, tag in config["task_groups"].items():
        tasks = RecordedTasks(replay, clean_replay_episodes(replay, tag)[:args.episodes], goal_distance=rollout.goal_distance, history=model.history_len)
        task_env = PushTTaskEnvironment(environment, tasks)
        stage = PlannerRolloutStage(task_env, planner, objective, task_env.goal, range(len(tasks)), config=rollout,
                                    decision_substeps=DECISION_SUBSTEPS, min_plan_length=rollout.planning_horizon)
        records = Evaluator(stage, summarize=task_env.summarize).run(ModelBundle(world_model=model), episodes=len(tasks)).records
        (args.out / f"{group}_records.jsonl").write_text("".join(json.dumps(record) + "\n" for record in records))
        summary[group] = aggregate(records)
        print(json.dumps({group: summary[group]}), flush=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
