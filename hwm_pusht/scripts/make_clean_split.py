"""Pin the clean-demonstration split of the Push-T corpus: the parent split's episodes that replay a demonstration
without action noise, all five phases of each.

Usage (after ``source hwm_pusht/env.sh``):
    python hwm_pusht/scripts/make_clean_split.py --machine hwm_pusht/configs/spark.json --parent dinowm --name dinowm_clean
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from wm_dagger.replay.buffer import ReplayBuffer
from wm_dagger.replay.split import read_split, write_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--machine", required=True, type=Path)
    parser.add_argument("--task", default="pusht")
    parser.add_argument("--parent", required=True)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()

    replay = ReplayBuffer(Path(json.loads(args.machine.read_text())["episodes_root"]) / args.task)
    parent = read_split(replay, args.parent)
    meta = lambda episode_id: replay.meta(episode_id)["metadata"]
    partitions = {name: [e for e in ids if meta(e)["noise_std_px"] == 0.0] for name, ids in parent["episodes"].items()}
    split = {
        "selection": f"split {args.parent!r}, episodes with noise_std_px == 0",
        "val_fraction": None, "seed": None, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "parent_sha256": dict(parent["sha256"]),
        "groups": {name: sorted({meta(e)["group"] for e in ids}) for name, ids in partitions.items()},
        "steps": {name: int(sum(replay.steps(e) for e in ids)) for name, ids in partitions.items()},
        "episodes": partitions,
        "sha256": {name: hashlib.sha256("\n".join(ids).encode()).hexdigest() for name, ids in partitions.items()},
    }
    print(f"wrote {write_split(replay, args.name, split)}")
    print(json.dumps({name: {"episodes": len(ids), "groups": len(split["groups"][name]), "steps": split["steps"][name]}
                      for name, ids in partitions.items()}, indent=1))


if __name__ == "__main__":
    main()
