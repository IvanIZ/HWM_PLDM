"""Closed-loop results side by side: one row per method of each evaluation folder, then every task's outcome per method.

Usage: python hwm_pusht/tools/eval_table.py <evaluation folder>...
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def main() -> None:
    runs = {}
    for folder in map(Path, sys.argv[1:]):
        for path in sorted(folder.glob("*_records.jsonl")):
            runs[f"{folder.name.split('__')[-1]}/{path.name[:-len('_records.jsonl')]}"] = [json.loads(line) for line in path.read_text().splitlines()]
    width = max(map(len, runs))
    print(f"{'method':{width}}  solved  final px  final rad  min px  min rad  progress px  contact  decisions")
    for name, records in runs.items():
        column = lambda key: np.array([record[key] for record in records], dtype=np.float64)
        print(f"{name:{width}}  {int(column('success').sum()):3d}/{len(records):<3d} {np.median(column('final_px')):8.1f} {np.median(column('final_rad')):10.2f} "
              f"{np.median(column('min_px')):7.1f} {np.median(column('min_rad')):8.2f} {np.mean(column('initial_px') - column('final_px')):12.1f} "
              f"{np.median(column('contact_decisions')):8.0f} {np.median(column('decisions')):10.0f}")
    first = next(iter(runs.values()))
    print(f"\n{'task':18} start px / rad   " + "   ".join(f"{name:>{max(len(name), 14)}}" for name in runs))
    for index, task in enumerate(first):
        cells = []
        for name, records in runs.items():
            record = records[index]
            text = f"{'ok' if record['success'] else '--'} {record['final_px']:5.0f} {record['final_rad']:4.2f}"
            cells.append(f"{text:>{max(len(name), 14)}}")
        print(f"{task['task']:18} {task['initial_px']:5.0f} / {task['initial_rad']:4.2f}    " + "   ".join(cells))


if __name__ == "__main__":
    main()
