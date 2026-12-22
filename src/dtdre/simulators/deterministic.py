"""Deterministic synchronous one-step transmission simulator for M0."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
from numpy.typing import NDArray

from dtdre.contracts.network import Network


@dataclass(frozen=True, slots=True)
class SimulationConfig:
    threshold: float = 0.5
    steps: int = 3


@dataclass(frozen=True, slots=True)
class SimulationResult:
    seed_roi: str
    first_recruitment_time: tuple[int | None, ...]
    ever_recruited: NDArray[np.bool_]

    @property
    def recruited_count(self) -> int:
        return int(self.ever_recruited.sum())


def _config(config: SimulationConfig | Mapping[str, Any]) -> SimulationConfig:
    if isinstance(config, SimulationConfig):
        result = config
    elif isinstance(config, Mapping):
        raw_steps = config.get("steps", 3)
        if isinstance(raw_steps, bool) or not isinstance(raw_steps, (int, np.integer)):
            raise ValueError("steps must be a nonnegative integer")
        result = SimulationConfig(
            threshold=float(config.get("threshold", 0.5)),
            steps=int(raw_steps),
        )
    else:
        raise TypeError("config must be SimulationConfig or a mapping")
    if not np.isfinite(result.threshold) or result.threshold < 0:
        raise ValueError("simulation threshold must be finite and nonnegative")
    if isinstance(result.steps, bool) or not isinstance(result.steps, (int, np.integer)) or result.steps < 0:
        raise ValueError("steps must be a nonnegative integer")
    return result


def simulate(
    network: Network,
    active: NDArray[np.bool_] | list[bool],
    seed_roi: str,
    config: SimulationConfig | Mapping[str, Any],
    rng: np.random.Generator | None = None,
) -> SimulationResult:
    """Simulate a single synchronous, deterministic propagation from an original ROI ID.

    Each newly recruited node transmits once to susceptible active neighbours, then
    recovers. The RNG argument is accepted to keep the simulator interface compatible
    with later stochastic adapters; M0 intentionally does not draw random values.
    """
    del rng  # deterministic M0 has no random draws
    settings = _config(config)
    if seed_roi not in network.roi_ids:
        raise ValueError(f"seed_roi {seed_roi!r} is not present in the network")
    active_mask = np.asarray(active)
    if active_mask.shape != (network.n_nodes,):
        raise ValueError(f"active must have shape ({network.n_nodes},)")
    if active_mask.dtype != np.dtype(bool):
        raise ValueError("active must be a Boolean mask")
    active_mask = active_mask.copy()
    if not np.array_equal(np.diag(network.W), np.zeros(network.n_nodes)):
        raise ValueError("network diagonal must be zero")
    seed_index = network.roi_ids.index(seed_roi)
    times: list[int | None] = [None] * network.n_nodes
    recruited = np.zeros(network.n_nodes, dtype=np.bool_)
    if not active_mask[seed_index]:
        recruited.setflags(write=False)
        return SimulationResult(seed_roi, tuple(times), recruited)

    recruited[seed_index] = True
    times[seed_index] = 0
    frontier = np.zeros(network.n_nodes, dtype=np.bool_)
    frontier[seed_index] = True
    for time in range(1, settings.steps + 1):
        candidate = np.any(
            (network.W > 0.0)
            & (network.W >= settings.threshold)
            & frontier[:, None],
            axis=0,
        )
        newly_recruited = candidate & active_mask & ~recruited
        if not newly_recruited.any():
            break
        for index in np.flatnonzero(newly_recruited):
            times[int(index)] = time
        recruited |= newly_recruited
        frontier = newly_recruited

    recruited.setflags(write=False)
    return SimulationResult(seed_roi, tuple(times), recruited)