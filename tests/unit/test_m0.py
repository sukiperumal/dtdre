from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import yaml

from dtdre.contracts.network import validate
from dtdre.evaluation.paired import score_pairs
from dtdre.intervention.resection import intervene
from dtdre.qc.checks import validate_config
from dtdre.simulators.deterministic import SimulationConfig, simulate


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def chain_config() -> dict:
    return yaml.safe_load((ROOT / "configs" / "chain.yaml").read_text(encoding="utf-8"))


def run_chain(config: dict) -> tuple[list[int], list[int], dict]:
    network, fractions = validate_config(config)
    intervention = intervene(network.W, fractions)
    simulation_config = SimulationConfig(config["threshold"], config["steps"])
    intact_counts, operated_counts, rows = [], [], []
    for seed_index, seed in enumerate(network.roi_ids):
        intact = simulate(network, np.ones(network.n_nodes, dtype=bool), seed, simulation_config)
        operated = simulate(network, intervention.active, seed, simulation_config)
        intact_counts.append(intact.recruited_count)
        operated_counts.append(operated.recruited_count)
        rows.append(
            {
                "replicate": 1,
                "seed_roi": seed,
                "intact_count": intact.recruited_count,
                "operated_count": operated.recruited_count,
                "denominator": network.n_nodes,
                "seed_removed": not bool(intervention.active[seed_index]),
            }
        )
    return intact_counts, operated_counts, score_pairs(rows)


def test_exact_chain_oracle_derived_from_simulator(chain_config: dict) -> None:
    intact, operated, metrics = run_chain(chain_config)
    assert intact == [4, 4, 4, 4]
    assert operated == [1, 0, 2, 2]
    assert metrics["intact_mean_recruitment"] == pytest.approx(1.0, abs=1e-12)
    assert metrics["operated_mean_recruitment"] == pytest.approx(0.3125, abs=1e-12)
    assert metrics["mean_paired_reduction"] == pytest.approx(0.6875, abs=1e-12)
    assert metrics["surviving_seed_mean_reduction"] == pytest.approx(7 / 12, abs=1e-12)


def test_empty_resection_has_zero_change(chain_config: dict) -> None:
    config = deepcopy(chain_config)
    config["fractions"] = [0.0] * len(config["nodes"])
    intact, operated, metrics = run_chain(config)
    assert operated == intact
    assert metrics["mean_paired_reduction"] == pytest.approx(0.0, abs=1e-12)


def test_complete_resection_uses_original_denominator_and_no_survivor_score(chain_config: dict) -> None:
    config = deepcopy(chain_config)
    config["fractions"] = [1.0] * len(config["nodes"])
    intact, operated, metrics = run_chain(config)
    assert intact == [4, 4, 4, 4]
    assert operated == [0, 0, 0, 0]
    assert metrics["mean_paired_reduction"] == pytest.approx(1.0, abs=1e-12)
    assert metrics["surviving_seed_mean_reduction"] is None
    assert metrics["n_surviving_seed_pairs"] == 0


def test_partial_resection_threshold_is_inclusive(chain_config: dict) -> None:
    network, _ = validate_config(chain_config)
    result = intervene(network.W, [0.0, 0.5, 0.49, 0.0])
    assert result.removed.tolist() == [False, True, False, False]


def test_isolated_node_recruits_only_itself(chain_config: dict) -> None:
    config = deepcopy(chain_config)
    config["edges"] = [["A", "B", 1.0]]
    network, _ = validate_config(config)
    result = simulate(network, np.ones(4, dtype=bool), "D", SimulationConfig(0.5, 3))
    assert result.recruited_count == 1
    assert result.first_recruitment_time == (None, None, None, 0)


def test_disconnected_components_propagate_only_within_component(chain_config: dict) -> None:
    config = deepcopy(chain_config)
    config["edges"] = [["A", "B", 1.0], ["C", "D", 1.0]]
    network, _ = validate_config(config)
    result = simulate(network, np.ones(4, dtype=bool), "A", SimulationConfig(0.5, 3))
    assert result.recruited_count == 2
    assert result.first_recruitment_time == (0, 1, None, None)


@pytest.mark.parametrize(
    ("matrix", "message"),
    [
        ([[0, 1, 0], [1, 0, 0]], "shape"),
        ([[0, np.nan], [np.nan, 0]], "finite"),
        ([[0, -1], [-1, 0]], "nonnegative"),
        ([[0, 1], [0, 0]], "symmetric"),
        ([[1, 0], [0, 0]], "diagonal"),
    ],
)
def test_invalid_weighted_adjacency_is_rejected(matrix: list, message: str) -> None:
    nodes = [
        {"roi_id": "x", "matrix_index": 0, "hemisphere": "unknown", "lobe": "synthetic", "volume_mm3": 1, "centroid_mm": [0, 0, 0]},
        {"roi_id": "y", "matrix_index": 1, "hemisphere": "unknown", "lobe": "synthetic", "volume_mm3": 1, "centroid_mm": [1, 0, 0]},
    ]
    with pytest.raises(ValueError, match=message):
        validate({"nodes": nodes, "W": matrix})


def test_incorrect_roi_ordering_is_rejected(chain_config: dict) -> None:
    config = deepcopy(chain_config)
    config["nodes"][1]["matrix_index"] = 0
    with pytest.raises(ValueError, match="ordering mismatch"):
        validate_config(config)


@pytest.mark.parametrize("fractions", [[-0.01, 0, 0, 0], [0, 1.01, 0, 0], [0, np.nan, 0, 0], [0, 0]])
def test_invalid_mask_fractions_are_rejected(chain_config: dict, fractions: list) -> None:
    config = deepcopy(chain_config)
    config["fractions"] = fractions
    with pytest.raises(ValueError):
        validate_config(config)


def test_node_permutation_invariance(chain_config: dict) -> None:
    baseline = run_chain(chain_config)[2]
    order = [2, 0, 3, 1]
    config = deepcopy(chain_config)
    old_nodes = config["nodes"]
    config["nodes"] = [dict(old_nodes[i], matrix_index=new_i) for new_i, i in enumerate(order)]
    old_ids = [node["roi_id"] for node in old_nodes]
    old_fractions = dict(zip(old_ids, config["fractions"], strict=True))
    config["fractions"] = [old_fractions[node["roi_id"]] for node in config["nodes"]]
    intact_edges = config["edges"]
    config["edges"] = intact_edges
    permuted = run_chain(config)[2]
    for metric in ("intact_mean_recruitment", "operated_mean_recruitment", "mean_paired_reduction", "surviving_seed_mean_reduction"):
        assert permuted[metric] == pytest.approx(baseline[metric], abs=1e-12)


def test_inputs_are_immutable(chain_config: dict) -> None:
    network, fractions = validate_config(chain_config)
    original_W = network.W.copy()
    original_fractions = fractions.copy()
    result = intervene(network.W, fractions)
    simulate(network, result.active, "A", SimulationConfig(0.5, 3))
    assert np.array_equal(network.W, original_W)
    assert np.array_equal(fractions, original_fractions)
    assert not network.W.flags.writeable
    assert not result.W.flags.writeable


def test_deterministic_reproducibility_even_with_rng_argument(chain_config: dict) -> None:
    network, fractions = validate_config(chain_config)
    operation = intervene(network.W, fractions)
    first = simulate(network, operation.active, "A", SimulationConfig(0.5, 3), np.random.default_rng(42))
    second = simulate(network, operation.active, "A", SimulationConfig(0.5, 3), np.random.default_rng(999))
    assert first.first_recruitment_time == second.first_recruitment_time
    assert np.array_equal(first.ever_recruited, second.ever_recruited)


def test_edge_equal_to_propagation_threshold_is_included(chain_config: dict) -> None:
    config = deepcopy(chain_config)
    config["edges"] = [["A", "B", 0.5]]
    network, _ = validate_config(config)
    result = simulate(network, np.ones(4, dtype=bool), "A", SimulationConfig(0.5, 3))
    assert result.first_recruitment_time[:2] == (0, 1)


def test_outcome_label_input_is_rejected(chain_config: dict) -> None:
    config = deepcopy(chain_config)
    config["outcome_label"] = "ILEA1"
    with pytest.raises(ValueError, match="outcome-related"):
        validate_config(config)


def test_nested_outcome_fields_are_rejected(chain_config: dict) -> None:
    config = deepcopy(chain_config)
    config["nodes"][0]["outcome"] = "withheld"
    with pytest.raises(ValueError, match="unsupported fields"):
        validate_config(config)


def test_paired_score_rejects_delta_mismatch_and_changed_denominator() -> None:
    rows = [
        {"replicate": 1, "seed_roi": "A", "intact_count": 2, "operated_count": 1, "denominator": 2, "seed_removed": False, "delta": 0.5},
        {"replicate": 1, "seed_roi": "B", "intact_count": 2, "operated_count": 0, "denominator": 3, "seed_removed": False, "delta": 2 / 3},
    ]
    with pytest.raises(ValueError, match="same original-node denominator"):
        score_pairs(rows)
    rows[1]["denominator"] = 2
    rows[1]["delta"] = 0.25
    with pytest.raises(ValueError, match="delta does not match"):
        score_pairs(rows)


def test_duplicate_ids_and_roi_hash_mismatch_are_rejected(chain_config: dict) -> None:
    config = deepcopy(chain_config)
    config["nodes"][1]["roi_id"] = "A"
    with pytest.raises(ValueError, match="unique"):
        validate_config(config)
    valid, _ = validate_config(chain_config)
    with pytest.raises(ValueError, match="roi_hash"):
        validate({"nodes": chain_config["nodes"], "W": valid.W, "roi_hash": "incorrect"})