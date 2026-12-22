"""Paired intact/operated spread reductions using the original node denominator."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


def score_pairs(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarise matched seed simulations; return ``None`` for undefined survivor scores."""
    if not records:
        raise ValueError("records must not be empty")
    seen: set[tuple[int, str]] = set()
    intact_fractions: list[float] = []
    operated_fractions: list[float] = []
    reductions: list[float] = []
    surviving_reductions: list[float] = []
    common_denominator: int | None = None
    for row in records:
        try:
            seed = str(row["seed_roi"])
            replicate = int(row.get("replicate", 1))
            intact = int(row["intact_count"])
            operated = int(row["operated_count"])
            denominator = int(row["denominator"])
            removed_value = row["seed_removed"]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("paired row is missing valid required fields") from exc
        if not isinstance(removed_value, (bool, np.bool_)):
            raise ValueError("seed_removed must be a Boolean")
        removed = bool(removed_value)
        key = (replicate, seed)
        if key in seen:
            raise ValueError(f"duplicate paired seed/replicate row: {key}")
        seen.add(key)
        if denominator <= 0 or min(intact, operated) < 0 or max(intact, operated) > denominator:
            raise ValueError("counts must be within a positive original-node denominator")
        if common_denominator is None:
            common_denominator = denominator
        elif denominator != common_denominator:
            raise ValueError("all paired rows must retain the same original-node denominator")
        if removed and operated != 0:
            raise ValueError("a removed seed must have zero operated recruitment")
        intact_fraction = intact / denominator
        operated_fraction = operated / denominator
        reduction = intact_fraction - operated_fraction
        if "delta" in row:
            try:
                supplied_delta = float(row["delta"])
            except (TypeError, ValueError) as exc:
                raise ValueError("delta must be numeric") from exc
            if not np.isfinite(supplied_delta) or not np.isclose(
                supplied_delta, reduction, rtol=0.0, atol=1e-12
            ):
                raise ValueError("delta does not match the paired recruitment counts")
        intact_fractions.append(intact_fraction)
        operated_fractions.append(operated_fraction)
        reductions.append(reduction)
        if not removed:
            surviving_reductions.append(reduction)

    return {
        "n_paired_rows": len(records),
        "n_original_nodes_per_pair": sorted({int(row["denominator"]) for row in records}),
        "intact_mean_recruitment": float(np.mean(intact_fractions)),
        "operated_mean_recruitment": float(np.mean(operated_fractions)),
        "mean_paired_reduction": float(np.mean(reductions)),
        "surviving_seed_mean_reduction": (
            float(np.mean(surviving_reductions)) if surviving_reductions else None
        ),
        "n_surviving_seed_pairs": len(surviving_reductions),
        "n_removed_seed_pairs": len(records) - len(surviving_reductions),
    }