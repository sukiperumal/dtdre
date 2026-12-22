"""Publication-ready, deterministic visualisations for the four-node M0 experiment."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np

from dtdre.contracts.network import Network
from dtdre.intervention.resection import InterventionResult
from dtdre.simulators.deterministic import SimulationResult


COLORS = {
    "node": "#2A6F97",
    "recruited": "#E07A5F",
    "removed": "#B8B8B8",
    "edge": "#385A64",
    "intact": "#277DA1",
    "operated": "#F9844A",
    "reduction": "#43AA8B",
}


def _atomic_savefig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    for extension in ("png", "pdf"):
        target = out_dir / f"{stem}.{extension}"
        temporary = out_dir / f".{stem}.tmp.{extension}"
        fig.savefig(temporary, format=extension, dpi=300, bbox_inches="tight")
        temporary.replace(target)


def _draw_network(
    ax: plt.Axes,
    network: Network,
    active: np.ndarray,
    title: str,
    first_times: tuple[int | None, ...] | None = None,
) -> None:
    x = np.asarray([node.centroid_mm[0] for node in network.nodes], dtype=float)
    y = np.asarray([node.centroid_mm[1] for node in network.nodes], dtype=float)
    if np.ptp(x) == 0:
        x = np.arange(network.n_nodes, dtype=float)
    if np.ptp(y) == 0:
        y = np.zeros(network.n_nodes, dtype=float)
    for i in range(network.n_nodes):
        for j in range(i + 1, network.n_nodes):
            if network.W[i, j] > 0 and active[i] and active[j]:
                ax.plot([x[i], x[j]], [y[i], y[j]], color=COLORS["edge"], lw=2.2, zorder=1)
    colors: list[str] = []
    for index in range(network.n_nodes):
        if not active[index]:
            colors.append(COLORS["removed"])
        elif first_times is not None and first_times[index] is not None:
            colors.append(COLORS["recruited"])
        else:
            colors.append(COLORS["node"])
    ax.scatter(x, y, s=950, c=colors, edgecolor="white", linewidth=2, zorder=2)
    for i, node in enumerate(network.nodes):
        label = node.roi_id if first_times is None else f"{node.roi_id}\n{first_times[i] if first_times[i] is not None else '—'}"
        ax.text(x[i], y[i], label, ha="center", va="center", color="white", fontsize=11, weight="bold", zorder=3)
        if not active[i]:
            ax.plot([x[i] - 0.08, x[i] + 0.08], [y[i] - 0.08, y[i] + 0.08], color="#8B1E3F", lw=2.5)
            ax.plot([x[i] - 0.08, x[i] + 0.08], [y[i] + 0.08, y[i] - 0.08], color="#8B1E3F", lw=2.5)
    ax.set_title(title, fontsize=14, weight="bold", pad=12)
    ax.set_aspect("equal", adjustable="datalim")
    ax.axis("off")


def create_figures(
    out_dir: Path,
    network: Network,
    intervention: InterventionResult,
    intact_results: list[SimulationResult],
    operated_results: list[SimulationResult],
    paired_rows: list[dict[str, Any]],
    metrics: dict[str, Any],
    steps: int,
) -> list[str]:
    """Create five PNG/PDF figure pairs and return their relative paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    files: list[str] = []

    fig, ax = plt.subplots(figsize=(7.2, 2.7), constrained_layout=True)
    _draw_network(ax, network, np.ones(network.n_nodes, dtype=bool), "Original synthetic network")
    _atomic_savefig(fig, out_dir, "01_original_network")
    plt.close(fig)
    files.extend(["01_original_network.png", "01_original_network.pdf"])

    fig, ax = plt.subplots(figsize=(7.2, 2.7), constrained_layout=True)
    _draw_network(ax, network, intervention.active, "Network following virtual resection")
    fig.text(0.5, 0.02, "Grey/crossed node: removed; incident edges disabled", ha="center", fontsize=9)
    _atomic_savefig(fig, out_dir, "02_operated_network")
    plt.close(fig)
    files.extend(["02_operated_network.png", "02_operated_network.pdf"])

    n = network.n_nodes
    time_matrices = []
    for results in (intact_results, operated_results):
        times = np.full((n, n), -1, dtype=int)
        for seed_index, result in enumerate(results):
            for node_index, time in enumerate(result.first_recruitment_time):
                if time is not None:
                    times[seed_index, node_index] = time
        time_matrices.append(times)
    cmap = ListedColormap(["#F2F4F7", "#277DA1", "#43AA8B", "#F9C74F", "#F9844A"])
    norm = BoundaryNorm(np.arange(-1.5, steps + 1.5, 1), cmap.N)
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 5.3), constrained_layout=True, sharex=True)
    for ax, matrix, title in zip(axes, time_matrices, ("Intact", "Operated"), strict=True):
        shown = np.where(matrix < 0, -1, matrix)
        image = ax.imshow(shown, cmap=cmap, norm=norm, aspect="auto")
        ax.set_yticks(np.arange(n), [f"seed {roi}" for roi in network.roi_ids])
        ax.set_xticks(np.arange(n), network.roi_ids)
        ax.set_ylabel("Initiation region")
        ax.set_title(f"{title}: first-recruitment time (blank = never)", loc="left", weight="bold")
        for seed_index in range(n):
            for node_index in range(n):
                time = matrix[seed_index, node_index]
                ax.text(node_index, seed_index, "—" if time < 0 else str(time), ha="center", va="center", fontsize=9)
    fig.colorbar(image, ax=axes, ticks=np.arange(-1, steps + 1), label="First recruitment time (−1 = never)", shrink=0.85)
    _atomic_savefig(fig, out_dir, "03_stepwise_propagation")
    plt.close(fig)
    files.extend(["03_stepwise_propagation.png", "03_stepwise_propagation.pdf"])

    seeds = [row["seed_roi"] for row in paired_rows]
    x = np.arange(len(seeds))
    width = 0.36
    fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
    ax.bar(x - width / 2, [row["intact_count"] for row in paired_rows], width, label="Intact", color=COLORS["intact"])
    ax.bar(x + width / 2, [row["operated_count"] for row in paired_rows], width, label="Operated", color=COLORS["operated"])
    ax.set_xticks(x, seeds)
    ax.set_xlabel("Initiation region")
    ax.set_ylabel("Recruited regions (original denominator = N)")
    ax.set_ylim(0, network.n_nodes + 0.5)
    ax.set_title("Recruitment by initiation region", weight="bold")
    ax.legend(frameon=False, ncols=2)
    ax.spines[["top", "right"]].set_visible(False)
    _atomic_savefig(fig, out_dir, "04_recruitment_counts")
    plt.close(fig)
    files.extend(["04_recruitment_counts.png", "04_recruitment_counts.pdf"])

    reductions = [row["delta"] for row in paired_rows]
    fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
    bars = ax.bar(seeds, reductions, color=[COLORS["removed"] if row["seed_removed"] else COLORS["reduction"] for row in paired_rows])
    ax.axhline(0, color="#333333", lw=0.8)
    ax.axhline(metrics["mean_paired_reduction"], color="#7B2CBF", lw=1.8, linestyle="--", label=f"All seeds mean = {metrics['mean_paired_reduction']:.4f}")
    ax.set_ylim(min(-0.05, min(reductions, default=0) - 0.05), 1.05)
    ax.set_xlabel("Initiation region")
    ax.set_ylabel("Paired reduction in recruited fraction")
    ax.set_title("Paired change in seizure spread (synthetic proxy)", weight="bold")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    for bar, value in zip(bars, reductions, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.025, f"{value:.2f}", ha="center", va="bottom", fontsize=9)
    _atomic_savefig(fig, out_dir, "05_paired_spread_reduction")
    plt.close(fig)
    files.extend(["05_paired_spread_reduction.png", "05_paired_spread_reduction.pdf"])
    return files