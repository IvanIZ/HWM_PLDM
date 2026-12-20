"""Wiring shared by the scripts: machine profile, level-1 exports, cache folders."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import torch

from .model_a.frozen import ModelAWorldModel


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def sha256_of(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_state(repo: str | Path) -> dict[str, Any]:
    run = lambda *args: subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}


def load_level1(run_dir: str | Path, export: str, device: str | torch.device) -> ModelAWorldModel:
    """A level-1 export of a run directory through the frozen adapter (strict state dict, buffer checks)."""
    run_dir = Path(run_dir)
    checkpoint = run_dir / export
    return ModelAWorldModel(run_dir / "config.json", checkpoint, expected_sha256=sha256_of(checkpoint), device=device)


def latents_folder(machine: dict[str, Any], run_dir: str | Path, export: str) -> Path:
    return Path(machine["hwm_root"]) / "latents" / f"{Path(run_dir).name}__{Path(export).stem}"


def level1_experiment(run_dir: str | Path) -> dict[str, Any]:
    """The experiment config (task, split, ...) a level-1 run was trained from."""
    path = Path(load_json(Path(run_dir) / "config.json")["run"]["experiment_config"])
    if not path.is_absolute():
        path = Path(__file__).resolve().parents[1] / path
    return load_json(path)
