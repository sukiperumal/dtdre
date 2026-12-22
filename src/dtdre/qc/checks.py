"""Strict M0 configuration validation and run-level QC helpers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from dtdre.contracts.network import Network, validate


ALLOWED_CONFIG_KEYS = {
    "model", "nodes", "edges", "fractions", "threshold", "steps", "replicates", "seed"
}
FORBIDDEN_OUTCOME_KEYS = {"outcome", "outcome_label", "engel", "ilae", "seizure_outcome"}


def validate_config(config: Mapping[str, Any]) -> tuple[Network, np.ndarray]:
    """Build and validate the synthetic network and resection fractions from YAML data."""
    if not isinstance(config, Mapping):
        raise ValueError("configuration root must be a mapping")
    forbidden = FORBIDDEN_OUTCOME_KEYS.intersection(str(key).lower() for key in config)
    if forbidden:
        raise ValueError(f"outcome-related configuration keys are prohibited: {sorted(forbidden)}")
    unknown = set(config).difference(ALLOWED_CONFIG_KEYS)
    if unknown:
        raise ValueError(f"unsupported M0 configuration keys: {sorted(unknown)}")
    if config.get("model") != "deterministic_chain":
        raise ValueError("M0 model must be 'deterministic_chain'")
    nodes = config.get("nodes")
    if not isinstance(nodes, list) or not nodes:
        raise ValueError("nodes must be a non-empty list")
    ids = [node.get("roi_id") for node in nodes if isinstance(node, Mapping)]
    if len(ids) != len(nodes):
        raise ValueError("each node must be a mapping")
    if any(not isinstance(roi_id, str) or not roi_id.strip() for roi_id in ids):
        raise ValueError("each roi_id must be a non-empty string")
    if len(set(ids)) != len(ids):
        raise ValueError("roi_id values must be unique")
    index = {roi_id: i for i, roi_id in enumerate(ids)}
    matrix = np.zeros((len(nodes), len(nodes)), dtype=np.float64)
    edges = config.get("edges")
    if not isinstance(edges, list):
        raise ValueError("edges must be a list")
    seen_edges: set[tuple[int, int]] = set()
    for edge_number, edge in enumerate(edges):
        if not isinstance(edge, (list, tuple)) or len(edge) not in (2, 3):
            raise ValueError(f"edges[{edge_number}] must be [roi_a, roi_b, optional_weight]")
        left, right = edge[0], edge[1]
        if not isinstance(left, str) or not isinstance(right, str):
            raise ValueError(f"edges[{edge_number}] ROI IDs must be strings")
        if left not in index or right not in index:
            raise ValueError(f"edges[{edge_number}] references an unknown ROI")
        i, j = index[left], index[right]
        if i == j:
            raise ValueError("self-edges are prohibited")
        key = (min(i, j), max(i, j))
        if key in seen_edges:
            raise ValueError(f"duplicate undirected edge: {left}-{right}")
        seen_edges.add(key)
        try:
            weight = 1.0 if len(edge) == 2 else float(edge[2])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"edges[{edge_number}] weight must be numeric") from exc
        if not np.isfinite(weight) or weight <= 0:
            raise ValueError("edge weights must be finite and positive")
        matrix[i, j] = matrix[j, i] = weight

    network = validate({"nodes": nodes, "W": matrix})
    fractions = np.asarray(config.get("fractions"), dtype=np.float64)
    if fractions.shape != (network.n_nodes,):
        raise ValueError(f"fractions must contain one value per ROI ({network.n_nodes})")
    if not np.isfinite(fractions).all() or np.any((fractions < 0) | (fractions > 1)):
        raise ValueError("mask fractions must be finite and within [0, 1]")
    threshold = float(config.get("threshold", 0.5))
    steps = config.get("steps", 3)
    replicates = config.get("replicates", 1)
    seed = config.get("seed", 42)
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("propagation threshold must be finite and nonnegative")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
        raise ValueError("steps must be a nonnegative integer")
    if isinstance(replicates, bool) or not isinstance(replicates, int) or replicates < 1:
        raise ValueError("replicates must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if seed < 0:
        raise ValueError("seed must be nonnegative")
    return network, fractions.copy()