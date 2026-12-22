"""M0 node-removal mask generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class InterventionResult:
    W: NDArray[np.float64]
    active: NDArray[np.bool_]
    removed: NDArray[np.bool_]
    fractions: NDArray[np.float64]
    threshold: float


def intervene(
    W: NDArray[np.floating] | list[list[float]],
    fractions: NDArray[np.floating] | list[float],
    rule: Literal["threshold"] | float = "threshold",
) -> InterventionResult:
    """Remove nodes whose resected fraction meets the rule threshold (default 0.5).

    Edges incident to removed nodes are zeroed. The input matrix/fractions are never
    modified. A numeric ``rule`` supplies an explicit threshold in [0, 1].
    """
    matrix = np.array(W, dtype=np.float64, copy=True)
    mask = np.array(fractions, dtype=np.float64, copy=True)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] == 0:
        raise ValueError("W must be a non-empty square matrix")
    n = matrix.shape[0]
    if mask.shape != (n,):
        raise ValueError(f"fractions must have shape ({n},)")
    if not np.isfinite(matrix).all() or np.any(matrix < 0):
        raise ValueError("W must be finite and nonnegative")
    if not np.allclose(matrix, matrix.T, rtol=0.0, atol=1e-12):
        raise ValueError("W must be symmetric")
    if not np.allclose(np.diag(matrix), 0.0, rtol=0.0, atol=1e-12):
        raise ValueError("W diagonal must be zero")
    if not np.isfinite(mask).all() or np.any((mask < 0.0) | (mask > 1.0)):
        raise ValueError("mask fractions must be finite and within [0, 1]")
    if isinstance(rule, str):
        if rule != "threshold":
            raise ValueError(f"unsupported M0 intervention rule: {rule}")
        threshold = 0.5
    else:
        if isinstance(rule, bool):
            raise ValueError("resection threshold must be numeric, not Boolean")
        threshold = float(rule)
        if not np.isfinite(threshold) or not 0.0 < threshold <= 1.0:
            raise ValueError("resection threshold must be within (0, 1]")

    removed = mask >= threshold
    active = ~removed
    matrix[removed, :] = 0.0
    matrix[:, removed] = 0.0
    for array in (matrix, mask, active, removed):
        array.setflags(write=False)
    return InterventionResult(matrix, active, removed, mask, threshold)