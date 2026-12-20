"""Closed-loop evaluation of a level-1 / level-2 pair on Push-T's full tasks: every noise-free replay of a tag, from its
first frame to its last, each method from the same starts. Success is wm-dagger's block-pose rule at a decision end.

Usage (after ``source hwm_pusht/env.sh``):
    python hwm_pusht/scripts/evaluate.py --machine hwm_pusht/configs/spark.json --config hwm_pusht/configs/hwm_pusht_ens5.json \
        --level1-run <run dir> --export wm_best.pt --level2 <level-2 run>/hwm_level2_best.pt --out <hwm_root>/eval/<name>
``--out`` receives config.json, summary.json and, per method, records.jsonl (one line per task) and its episode store.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from wm_dagger.adapters.datasets.pusht_replays import clean_replay_episodes
from wm_dagger.adapters.environments.pusht import PushTEnvironment, PushTTaskEnvironment
from wm_dagger.adapters.world_models._pusht_network import DECISION_SUBSTEPS
from wm_dagger.config import TASK_GOAL, RolloutConfig
from wm_dagger.evaluation import Evaluator
from wm_dagger.replay.buffer import ReplayBuffer
from wm_dagger.replay.tasks import RecordedTasks
from wm_dagger.stages.rollout import PlannerRolloutStage
from wm_dagger.types import ModelBundle

from hwm_pusht.evaluation import StagePlanner
from hwm_pusht.level1.frozen_trunk import load_level1
from hwm_pusht.planning import build_planner
from hwm_univtac.common import git_state, load_json, sha256_of
from hwm_univtac.level2.model import load_high_level


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--machine", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--level1-run", required=True, type=Path)
    parser.add_argument("--export", required=True)
    parser.add_argument("--level2", type=Path, help="level-2 payload; needed by the hwm method")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--methods", nargs="+", help="default: the config's evaluation_methods")
    parser.add_argument("--episodes", type=int, help="tasks; all of the tag's when omitted")
    parser.add_argument("--planner-seed", type=int, help="replaces the config's planner seed")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    machine, config = load_json(args.machine), load_json(args.config)
    if args.planner_seed is not None:
        config["planner"]["seed"] = args.planner_seed
    methods = args.methods or config["evaluation_methods"]
    level1 = load_level1(args.level1_run, args.export, args.device)
    high_level = None if args.level2 is None else load_high_level(torch.load(args.level2, map_location="cpu", weights_only=False), level1.device)
    budget = config["planner"]["budget"]
    rollout = RolloutConfig(planning_horizon=1, goal_distance=TASK_GOAL, replan_interval=1, budget=budget)
    images = ReplayBuffer(Path(machine["episodes_root"]) / "pusht")
    episode_ids = clean_replay_episodes(images, config["task_tag"])[:args.episodes]
    tasks = RecordedTasks(images, episode_ids, goal_distance=TASK_GOAL, history=level1.history_len)
    environment = PushTEnvironment(image_hw=tuple(level1.model_cfg["image_hw"]), decision_substeps=DECISION_SUBSTEPS,
                                   max_env_steps=budget * DECISION_SUBSTEPS)
    task_env = PushTTaskEnvironment(environment, tasks)
    args.out.mkdir(parents=True)
    (args.out / "config.json").write_text(json.dumps({
        "experiment": config, "methods": methods, "level1_run": str(args.level1_run), "export": args.export,
        "export_sha256": sha256_of(args.level1_run / args.export), "level2": None if args.level2 is None else str(args.level2),
        "level2_sha256": None if args.level2 is None else sha256_of(args.level2), "tasks": list(tasks.episode_ids),
        "hwm_repo": git_state(Path(__file__).resolve().parents[2]), "started": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))

    summary = {}
    for method in methods:
        started = time.time()
        planner = build_planner(method, config, level1, high_level)
        expert = (tasks, config["controls"]["expert_subgoal"]["lookahead"]) if method == "expert_subgoal" else ()
        store = ReplayBuffer(args.out / method)
        stage = PlannerRolloutStage(task_env, StagePlanner(planner, *expert), None, task_env.goal, range(len(tasks)), config=rollout,
                                    decision_substeps=DECISION_SUBSTEPS, episode_sink=lambda episode: store.add([episode]))
        records = Evaluator(stage, summarize=task_env.summarize).run(ModelBundle(world_model=level1), episodes=len(tasks)).records
        (args.out / f"{method}_records.jsonl").write_text("".join(json.dumps(record) + "\n" for record in records))
        column = lambda key: np.array([record[key] for record in records], dtype=np.float64)
        summary[method] = {"tasks": len(records), "solved": int(column("success").sum()),
                           "median_initial_px": float(np.median(column("initial_px"))), "median_final_px": float(np.median(column("final_px"))),
                           "median_initial_rad": float(np.median(column("initial_rad"))), "median_final_rad": float(np.median(column("final_rad"))),
                           "median_decisions": float(np.median(column("decisions"))), "seconds": round(time.time() - started, 1)}
        print(json.dumps({method: summary[method]}), flush=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
