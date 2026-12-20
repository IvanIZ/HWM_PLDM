"""The paper's CEM (appendix B): a factorized Gaussian over a sequence, refit to the elites each iteration with the
standard deviation smoothed by a moving average; the optimized mean is the plan."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch


@dataclass(frozen=True)
class CEMConfig:
    samples: int
    iterations: int
    elites: int
    std_momentum: float        # "Var EMA" of the paper's tables; 0 = no smoothing

    def __post_init__(self) -> None:
        if not (0 < self.elites <= self.samples and self.iterations > 0 and 0.0 <= self.std_momentum < 1.0):
            raise ValueError("invalid CEM settings")


def cem(cost: Callable[[torch.Tensor], torch.Tensor], mean: torch.Tensor, std: torch.Tensor, cfg: CEMConfig,
        generator: torch.Generator, *, low: torch.Tensor | None = None, high: torch.Tensor | None = None,
        project: Callable[[torch.Tensor], torch.Tensor] | None = None) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """``cost`` maps candidates [samples, horizon, dim] to one cost each. ``mean`` and ``std`` are [horizon, dim];
    a dimension with zero std stays at its mean. Samples are clipped to ``low``/``high`` (per dimension) when given,
    or mapped into the feasible set by ``project`` (which then owns every constraint; a convex set keeps the returned
    mean feasible). Returns the final mean and per-iteration summaries."""
    mean, std = mean.clone(), std.clone()
    history, clipped = [], []
    for _ in range(cfg.iterations):
        noise = torch.randn((cfg.samples, *mean.shape), device=mean.device, dtype=mean.dtype, generator=generator)
        raw = mean[None] + std[None] * noise
        samples = project(raw) if project is not None else raw if low is None else raw.clamp(low, high)
        clipped.append((samples != raw).float().mean())
        costs = cost(samples)
        if costs.shape != (cfg.samples,) or not torch.isfinite(costs).all():
            raise ValueError("the cost must return one finite value per candidate")
        elite_costs, indices = torch.topk(costs, cfg.elites, largest=False)
        elites = samples[indices]
        mean = elites.mean(dim=0)
        std = cfg.std_momentum * std + (1.0 - cfg.std_momentum) * elites.std(dim=0, unbiased=False)
        history.append(torch.stack((costs.mean(), costs.min(), elite_costs.mean())))
    return mean, {"cost_history": torch.stack(history), "clipped_fraction": torch.stack(clipped), "final_std": std}
