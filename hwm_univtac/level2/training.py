"""Training of the high-level model on cached level-1 latents: AdamW, warmup then cosine, fixed validation segments."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from .latents import LatentEpisodes
from .model import CORE_DIM, HighLevelModel


@dataclass(frozen=True)
class Level2TrainConfig:
    steps: int = 20000
    batch_size: int = 768
    learning_rate: float = 3e-4
    weight_decay: float = 1e-3
    warmup_steps: int = 500
    final_lr_fraction: float = 0.1
    grad_clip: float = 1.0
    validate_every: int = 1000
    validation_segments: int = 20000
    log_every: int = 100
    seed: int = 0


def lr_factor(step: int, cfg: Level2TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return (step + 1) / cfg.warmup_steps
    progress = min(1.0, (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps))
    return cfg.final_lr_fraction + (1.0 - cfg.final_lr_fraction) * 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def validate(model: HighLevelModel, batch: dict[str, torch.Tensor]) -> dict[str, float]:
    """Losses on fixed segments, with the error of predicting no change as the scale."""
    model.eval()
    out = model.losses(batch)
    states = batch["states"]
    still = (states[:, :-1, :CORE_DIM] - states[:, 1:, :CORE_DIM]).abs().mean()
    model.train()
    return {"loss": float(out["loss"]), "core_l1": float(out["core_l1"]), "proprio_l1": float(out["proprio_l1"]),
            "core_l1_no_change": float(still), "core_l1_relative": float(out["core_l1"] / still)}


def train(model: HighLevelModel, train_data: LatentEpisodes, val_data: LatentEpisodes, cfg: Level2TrainConfig,
          run_dir: Path, *, provenance: dict[str, Any]) -> dict[str, Any]:
    """Writes ``metrics.jsonl``, ``hwm_level2_best.pt`` (lowest validation loss) and ``hwm_level2_final.pt``."""
    run_dir.mkdir(parents=True, exist_ok=True)
    device = train_data.device
    model.to(device).train()
    generator = torch.Generator(device=device).manual_seed(cfg.seed)
    val_batch = model.sample_segments(val_data, cfg.validation_segments, torch.Generator(device=device).manual_seed(cfg.seed + 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    best = {"loss": math.inf, "step": 0}
    window: list[dict[str, float]] = []
    started = time.time()

    def save(name: str, step: int, val: dict[str, float]) -> None:
        stats = {key: value.tolist() for key, value in model.macro_statistics().items()}
        torch.save({**model.export(), "step": step, "validation": val, "macro_statistics": stats,
                    "train_config": asdict(cfg), "provenance": provenance}, run_dir / name)

    with open(run_dir / "metrics.jsonl", "a") as log:
        for step in range(1, cfg.steps + 1):
            for group in optimizer.param_groups:
                group["lr"] = cfg.learning_rate * lr_factor(step - 1, cfg)
            out = model.losses(model.sample_segments(train_data, cfg.batch_size, generator))
            optimizer.zero_grad(set_to_none=True)
            out["loss"].backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            model.remember(out["macros"])
            window.append({"loss": out["loss"].item(), "core_l1": out["core_l1"].item(), "proprio_l1": out["proprio_l1"].item(),
                           "grad_norm": float(grad_norm)})
            if step % cfg.log_every == 0:
                means = {key: sum(row[key] for row in window) / len(window) for key in window[0]}
                log.write(json.dumps({"event": "train", "step": step, "seconds": time.time() - started, **means}) + "\n")
                log.flush()
                window = []
            if step % cfg.validate_every == 0 or step == cfg.steps:
                val = validate(model, val_batch)
                log.write(json.dumps({"event": "validation", "step": step, "seconds": time.time() - started, **val}) + "\n")
                log.flush()
                print(f"[level 2 step {step}] val loss {val['loss']:.4f} core {val['core_l1']:.4f} "
                      f"({val['core_l1_relative']:.3f} of no change) proprio {val['proprio_l1']:.4f}", flush=True)
                if val["loss"] < best["loss"]:
                    best = {"loss": val["loss"], "step": step}
                    save("hwm_level2_best.pt", step, val)
                if step == cfg.steps:
                    save("hwm_level2_final.pt", step, val)
    return {"best": best, "seconds": round(time.time() - started, 1)}
