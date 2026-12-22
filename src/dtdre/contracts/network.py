"""Strict network contracts used by every M0 pipeline stage."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray


FloatMatrix = NDArray[np.float64]


def roi_ids_hash(roi_ids: Sequence[str]) -> str:
    """Return a stable SHA-256 digest for an ordered ROI ID sequence."""
    payload = json.dumps(list(roi_ids), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class Node:
    roi_id: str
    matrix_index: int
    hemisphere: str
    lobe: str
    volume_mm3: float
    centroid_mm: tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class Network:
    nodes: tuple[Node, ...]
    W: FloatMatrix
    roi_hash: str

    @property
    def roi_ids(self) -> tuple[str, ...]:
        return tuple(node.roi_id for node in self.nodes)

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)


def validate(case: Network | Mapping[str, Any]) -> Network:
    """Validate node metadata, matrix ordering, and weighted adjacency; return an owned copy.

    The mapping contract contains ``nodes`` (ordered records) and ``W``. A supplied
    ``roi_hash`` is checked against the exact ordered ROI IDs. The returned matrix is
    read-only, so callers cannot accidentally mutate a validated input through this object.
    """
    if isinstance(case, Network):
        raw_nodes: Any = [
            {
                "roi_id": node.roi_id,
                "matrix_index": node.matrix_index,
                "hemisphere": node.hemisphere,
                "lobe": node.lobe,
                "volume_mm3": node.volume_mm3,
                "centroid_mm": node.centroid_mm,
            }
            for node in case.nodes
        ]
        raw_W: Any = case.W
        supplied_hash: str | None = case.roi_hash
    elif isinstance(case, Mapping):
        raw_nodes = case.get("nodes")
        raw_W = case.get("W")
        supplied_hash = case.get("roi_hash")
    else:
        raise TypeError("case must be a Network or mapping")

    if not isinstance(raw_nodes, Sequence) or isinstance(raw_nodes, (str, bytes)):
        raise ValueError("nodes must be an ordered sequence")
    if len(raw_nodes) == 0:
        raise ValueError("network must contain at least one node")

    nodes: list[Node] = []
    required = {"roi_id", "matrix_index", "hemisphere", "lobe", "volume_mm3", "centroid_mm"}
    for position, raw_node in enumerate(raw_nodes):
        if not isinstance(raw_node, Mapping):
            raise ValueError(f"nodes[{position}] must be a mapping")
        missing = required.difference(raw_node)
        if missing:
            raise ValueError(f"nodes[{position}] missing required fields: {sorted(missing)}")
        unknown = set(raw_node).difference(required)
        if unknown:
            raise ValueError(f"nodes[{position}] has unsupported fields: {sorted(unknown)}")
        roi_id = raw_node["roi_id"]
        if not isinstance(roi_id, str) or not roi_id.strip():
            raise ValueError(f"nodes[{position}].roi_id must be a non-empty string")
        matrix_index = raw_node["matrix_index"]
        if isinstance(matrix_index, bool) or not isinstance(matrix_index, (int, np.integer)):
            raise ValueError(f"nodes[{position}].matrix_index must be an integer")
        if int(matrix_index) != position:
            raise ValueError(
                f"ROI ordering mismatch: nodes[{position}] has matrix_index {matrix_index}"
            )
        hemisphere, lobe = raw_node["hemisphere"], raw_node["lobe"]
        if not isinstance(hemisphere, str) or not hemisphere.strip():
            raise ValueError(f"nodes[{position}].hemisphere must be a non-empty string")
        if not isinstance(lobe, str) or not lobe.strip():
            raise ValueError(f"nodes[{position}].lobe must be a non-empty string")
        try:
            volume = float(raw_node["volume_mm3"])
            centroid = tuple(float(v) for v in raw_node["centroid_mm"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"nodes[{position}] has non-numeric volume/centroid") from exc
        if not np.isfinite(volume) or volume <= 0:
            raise ValueError(f"nodes[{position}].volume_mm3 must be finite and positive")
        if len(centroid) != 3 or not np.isfinite(centroid).all():
            raise ValueError(f"nodes[{position}].centroid_mm must contain three finite values")
        nodes.append(
            Node(
                roi_id=roi_id,
                matrix_index=int(matrix_index),
                hemisphere=hemisphere,
                lobe=lobe,
                volume_mm3=volume,
                centroid_mm=centroid,  # type: ignore[arg-type]
            )
        )

    ids = tuple(node.roi_id for node in nodes)
    if len(set(ids)) != len(ids):
        raise ValueError("roi_id values must be unique")
    expected_hash = roi_ids_hash(ids)
    if supplied_hash is not None and supplied_hash != expected_hash:
        raise ValueError("roi_hash does not match the ordered ROI IDs")

    try:
        matrix = np.array(raw_W, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError("W must be a numeric matrix") from exc
    n = len(nodes)
    if matrix.shape != (n, n):
        raise ValueError(f"W must have shape ({n}, {n}); received {matrix.shape}")
    if not np.isfinite(matrix).all():
        raise ValueError("W must contain only finite values")
    if np.any(matrix < 0):
        raise ValueError("W must be nonnegative")
    if not np.allclose(matrix, matrix.T, rtol=0.0, atol=1e-12):
        raise ValueError("W must be symmetric")
    if not np.allclose(np.diag(matrix), 0.0, rtol=0.0, atol=1e-12):
        raise ValueError("W diagonal must be zero")
    matrix.setflags(write=False)
    return Network(nodes=tuple(nodes), W=matrix, roi_hash=expected_hash)