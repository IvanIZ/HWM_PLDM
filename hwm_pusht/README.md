```text
hwm_pusht/                          # HWM on Push-T: wm-dagger's Push-T world model as level 1, hwm_univtac's level 2, CEM and ensemble
├── README.md                       # This annotated tree
├── env.sh                          # Source first: pusht conda env, PYTHONPATH (this repo + wm-dagger beside it)
├── configs/
│   ├── spark.json                  # DGX Spark paths: episode store, models, HWM outputs, pretrained trunk
│   ├── laptop.json                 # Laptop paths (clean demonstrations only, no pretrained trunk: for runs from a trained level 1)
│   ├── level1_frozen_trunk_ens5_clean.json   # Level 1: the v3 recipe, trunk frozen at ImageNet weights, 5 predictors, clean demonstrations only
│   ├── hwm_pusht_ens5.json         # Level 2 and planner with the paper's Push-T settings (5 waypoints over 5 to 14 decisions, horizon 5); flat and expert-subgoal controls
│   └── hwm_pusht_task_scale_ens5.json        # Level 2 and planner at the full task's time scale (3 waypoints over 2 to 16 decisions, horizon 8 shrinking)
├── level1/
│   └── frozen_trunk.py             # Push-T model on cached trunk features: network (frames or features), trainable adapter with the ensemble, feature store, export loader
├── planning.py                     # Level-1 CEM solver for Push-T; builds hwm_univtac's HWM, flat and subgoal planners on it
├── evaluation.py                   # hwm planners behind wm-dagger's rollout stage; a recording's planning states (expert subgoals)
├── scripts/
│   ├── make_clean_split.py         # Pin the split of noise-free replays (185 training / 21 held-out demonstrations)
│   ├── train_level1.py             # Level 1 through wm-dagger's Trainer (builds the feature store if missing)
│   ├── check_level1.py             # Block-pose read-outs and prediction loss on training, held-out clean and held-out noisy episodes
│   ├── build_latents.py            # Cache a level-1 export's latents; level 2 then trains with hwm_univtac/scripts/train_level2.py
│   └── evaluate.py                 # Closed-loop full tasks (first frame to last of each held-out demonstration), every method from the same starts
├── tools/
│   ├── launch.sh                   # Detached job in this environment (pid and log files); wait with hwm_univtac/tools/wait_run.sh
│   ├── chain_level1.sh             # Unattended: train level 1, then check its best and final exports (can first wait for another GPU job to end)
│   ├── chain_level2.sh             # Unattended, on a trained level 1: latents, then per HWM config level-2 training and closed-loop evaluation
│   └── eval_table.py               # Evaluation folders side by side: one row per method, then every task's outcome
└── tests/                          # python -m unittest discover -s hwm_pusht/tests -t .   (from the repository root)
```
