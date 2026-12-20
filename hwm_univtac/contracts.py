"""Shared containers between the simulator, the world models and the planners."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

Observation = Mapping[str, Any]


@dataclass(frozen=True)
class EnvironmentStep:
    """``observation`` holds CHW uint8 ``vision``, ``tactile_left``, ``tactile_right`` at 256x256 (the episode
    store's preprocessing), raw ``joints`` [8], ``physical_step`` and, from an environment given the store's marker
    lattice, the store's tactile labels."""

    observation: Observation
    terminated: bool
    truncated: bool
    success: bool
    metadata: Mapping[str, Any] = field(default_factory=dict)
