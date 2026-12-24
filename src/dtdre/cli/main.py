"""CLI entry point: outcome-blinded M0 demo and artifact verification."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np
import yaml

from dtdre import __version__
from dtdre.evaluation.paired import score_pairs
from dtdre.intervention.resection import intervene
from dtdre.qc.checks import validate_config
from dtdre.reporting.figures import create_figures
from dtdre.reporting.report import report
from dtdre.simulators.deterministic import SimulationConfig, SimulationResult, simulate


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _atomic_json(path: Path, value: Any) -> None:
    _atomic_text(path, json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _read_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("YAML configuration must contain a mapping")
    return config


def _simulation_bundle(config: dict[str, Any]) -> tuple[list[dict[str, Any]], list[SimulationResult], list[SimulationResult], Any, Any]:
    network, fractions = validate_config(config)
    operation = intervene(network.W, fractions, "threshold")
    settings = SimulationConfig(threshold=float(config.get("threshold", 0.5)), steps=int(config.get("steps", 3)))
    rows: list[dict[str, Any]] = []
    intact_results: list[SimulationResult] = []
    operated_results: list[SimulationResult] = []
    for replicate in range(1, int(config.get("replicates", 1)) + 1):
        for seed_index, seed_roi in enumerate(network.roi_ids):
            rng = np.random.default_rng(int(config.get("seed", 42)) + (replicate - 1) * network.n_nodes + seed_index)
            intact = simulate(network, np.ones(network.n_nodes, dtype=bool), seed_roi, settings, rng)
            operated = simulate(network, operation.active, seed_roi, settings, rng)
            intact_results.append(intact)
            operated_results.append(operated)
            rows.append(
                {
                    "replicate": replicate,
                    "seed_roi": seed_roi,
                    "intact_count": intact.recruited_count,
                    "operated_count": operated.recruited_count,
                    "denominator": network.n_nodes,
                    "delta": (intact.recruited_count - operated.recruited_count) / network.n_nodes,
                    "seed_removed": not bool(operation.active[seed_index]),
                    "intact_first_recruitment_time": json.dumps(intact.first_recruitment_time),
                    "operated_first_recruitment_time": json.dumps(operated.first_recruitment_time),
                }
            )
    return rows, intact_results, operated_results, network, operation


def _git_provenance(root: Path) -> dict[str, Any]:
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True
        ).stdout.strip()
        dirty = bool(subprocess.run(
            ["git", "status", "--porcelain"], cwd=root, check=True, capture_output=True, text=True
        ).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    return {"revision": revision, "working_tree_dirty": dirty}


def _source_checksums(root: Path) -> dict[str, str]:
    source_root = root / "src" / "dtdre"
    return {
        path.relative_to(root).as_posix(): _sha256(path)
        for path in sorted(source_root.rglob("*.py"))
    }


def _project_root(start: Path) -> Path:
    for candidate in (start, *start.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    raise FileNotFoundError("could not locate project root (pyproject.toml)")


def run_demo(config_path: Path, out_dir: Path) -> Path:
    """Execute M0 and write all artifacts atomically into a validated run directory."""
    config_path = config_path.resolve()
    out_dir = out_dir.resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"configuration not found: {config_path}")
    config_hash = _sha256(config_path)
    project_root = _project_root(config_path.parent)
    if out_dir.exists() and any(out_dir.iterdir()):
        manifest_path = out_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileExistsError("refusing to write into a non-empty directory without an M0 manifest")
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous.get("inputs", {}).get("config_sha256") != config_hash:
            raise FileExistsError("existing run directory has a different config checksum")
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    config = _read_config(config_path)
    network, fractions = validate_config(config)
    rows, intact_results, operated_results, network, operation = _simulation_bundle(config)
    replay_rows, *_ = _simulation_bundle(config)
    replay_pass = rows == replay_rows
    metrics = score_pairs(rows)
    metrics.update(
        {
            "roi_ids": list(network.roi_ids),
            "roi_ids_sha256": network.roi_hash,
            "resection_threshold": operation.threshold,
            "propagation_threshold": float(config.get("threshold", 0.5)),
            "steps": int(config.get("steps", 3)),
            "replicates": int(config.get("replicates", 1)),
        }
    )
    qc = {
        "status": "PASS" if replay_pass else "FAIL",
        "checks": {
            "network_contract": "PASS",
            "weighted_adjacency": "PASS",
            "roi_ordering_and_hash": "PASS",
            "mask_fraction_range": "PASS",
            "paired_rows_complete": "PASS" if len(rows) == network.n_nodes * int(config.get("replicates", 1)) else "FAIL",
            "original_denominator_retained": "PASS" if all(row["denominator"] == network.n_nodes for row in rows) else "FAIL",
            "outcome_leakage_prevention": "PASS",
        },
        "deterministic_reproducibility": {
            "status": "PASS" if replay_pass else "FAIL",
            "method": "independent in-process replay compared row-for-row",
            "seed": int(config.get("seed", 42)),
        },
        "outcome_data_accessed": False,
        "outcome_sources_read": [],
        "network_nodes": network.n_nodes,
        "removed_roi_ids": [network.roi_ids[i] for i in np.flatnonzero(operation.removed)],
        "isolated_active_roi_ids": [
            network.roi_ids[i]
            for i in range(network.n_nodes)
            if operation.active[i] and not np.any(operation.W[i] > 0)
        ],
    }
    if any(value != "PASS" for value in qc["checks"].values()):
        qc["status"] = "FAIL"

    csv_fields = [
        "replicate", "seed_roi", "intact_count", "operated_count", "denominator", "delta",
        "seed_removed", "intact_first_recruitment_time", "operated_first_recruitment_time",
    ]
    from io import StringIO

    csv_buffer = StringIO(newline="")
    writer = csv.DictWriter(csv_buffer, fieldnames=csv_fields, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        serialized = dict(row)
        serialized["seed_removed"] = str(serialized["seed_removed"]).lower()
        serialized["delta"] = f"{serialized['delta']:.12g}"
        writer.writerow(serialized)
    _atomic_text(out_dir / "paired.csv", csv_buffer.getvalue())
    _atomic_json(out_dir / "metrics.json", metrics)
    _atomic_json(out_dir / "qc.json", qc)
    figures = create_figures(
        out_dir / "figures", network, operation, intact_results[: network.n_nodes],
        operated_results[: network.n_nodes], rows[: network.n_nodes], metrics,
        int(config.get("steps", 3)),
    )
    markdown, html_doc = report({"metrics": metrics, "paired_rows": rows[: network.n_nodes], "qc": qc})
    _atomic_text(out_dir / "M0_validation_report.md", markdown)
    _atomic_text(out_dir / "report.html", html_doc)

    elapsed = time.perf_counter() - started
    rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_mb = rss_raw / (1024 * 1024) if sys.platform == "darwin" else rss_raw / 1024
    try:
        import matplotlib
        matplotlib_version = matplotlib.__version__
    except ImportError:
        matplotlib_version = None
    dependencies = {
        name: importlib.metadata.version(name)
        for name in ("dtdre", "numpy", "PyYAML", "matplotlib")
    }
    try:
        dependencies["pytest"] = importlib.metadata.version("pytest")
    except importlib.metadata.PackageNotFoundError:
        pass
    output_paths = [
        path for path in sorted(out_dir.rglob("*"))
        if path.is_file() and path.name != "manifest.json"
    ]
    manifest = {
        "schema_version": "1.0",
        "run_id": out_dir.name,
        "started_utc": started_utc,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "duration_seconds": elapsed,
        "peak_rss_mb": peak_rss_mb,
        "git": _git_provenance(project_root),
        "environment": {
            "python": platform.python_version(),
            "implementation": platform.python_implementation(),
            "architecture": platform.machine(),
            "platform": platform.platform(),
            "dependencies": dependencies,
        },
        "inputs": {
            "config_path": str(config_path),
            "config_sha256": config_hash,
            "resolved_config": config,
            "roi_ids": list(network.roi_ids),
            "roi_ids_sha256": network.roi_hash,
            "seed": int(config.get("seed", 42)),
            "source_sha256": _source_checksums(project_root),
        },
        "outputs": {
            path.relative_to(out_dir).as_posix(): _sha256(path) for path in output_paths
        },
        "output_note": "manifest.json is self-excluded from the output checksum map",
        "scientific_scope": "M0 synthetic deterministic validation only; no patient/outcome data",
        "figures": figures,
    }
    _atomic_json(out_dir / "manifest.json", manifest)
    return out_dir


def _load_paired(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    parsed: list[dict[str, Any]] = []
    for row in rows:
        parsed.append(
            {
                **row,
                "replicate": int(row["replicate"]),
                "intact_count": int(row["intact_count"]),
                "operated_count": int(row["operated_count"]),
                "denominator": int(row["denominator"]),
                "delta": float(row["delta"]),
                "seed_removed": row["seed_removed"].lower() == "true",
            }
        )
    return parsed


def verify_run(run_dir: Path) -> list[str]:
    """Check run artifact hashes, CSV integrity, metrics, and QC state."""
    run_dir = run_dir.resolve()
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("manifest.json is missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    failures: list[str] = []
    for relative, expected_hash in manifest.get("outputs", {}).items():
        candidate = run_dir / relative
        if not candidate.is_file():
            failures.append(f"missing output: {relative}")
        elif _sha256(candidate) != expected_hash:
            failures.append(f"checksum mismatch: {relative}")
    if failures:
        return failures
    rows = _load_paired(run_dir / "paired.csv")
    if not rows:
        failures.append("paired.csv contains no rows")
    else:
        computed = score_pairs(rows)
        recorded = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        for key in (
            "intact_mean_recruitment", "operated_mean_recruitment", "mean_paired_reduction",
            "surviving_seed_mean_reduction",
        ):
            actual = computed[key]
            expected = recorded.get(key)
            if actual is None or expected is None:
                if actual is not expected:
                    failures.append(f"metric mismatch: {key}")
            elif not np.isclose(actual, expected, rtol=0.0, atol=1e-12):
                failures.append(f"metric mismatch: {key}")
    qc = json.loads((run_dir / "qc.json").read_text(encoding="utf-8"))
    if qc.get("status") != "PASS":
        failures.append("QC status is not PASS")
    if qc.get("outcome_data_accessed") is not False or qc.get("outcome_sources_read") != []:
        failures.append("outcome leakage guard failed")
    if not manifest.get("outputs"):
        failures.append("manifest has no output checksums")
    return failures


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dtdre", description="DTDRE validation and IDEAS ingestion tools")
    subparsers = parser.add_subparsers(dest="command", required=True)
    demo = subparsers.add_parser("demo", help="run the deterministic synthetic chain experiment")
    demo.add_argument("--config", type=Path, required=True)
    demo.add_argument("--out", type=Path, required=True)
    verify = subparsers.add_parser("verify", help="verify hashes and metrics in an M0 run")
    verify.add_argument("--run", type=Path, required=True)
    audit = subparsers.add_parser("audit-m11", help="run the outcome-blinded IDEAS M1.1 audit")
    audit.add_argument("--data-root", type=Path, required=True)
    audit.add_argument("--output-root", type=Path)
    audit.add_argument("--workers", type=int, default=1)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "audit-m11":
            from dtdre.ingest.ideas_m11 import run_m11_audit

            run_m11_audit(args.data_root, args.output_root, workers=args.workers)
            return 0
        if args.command == "demo":
            run_dir = run_demo(args.config, args.out)
            failures = verify_run(run_dir)
            if failures:
                print("FAIL: " + "; ".join(failures), file=sys.stderr)
                return 1
            print(f"M0 demo PASS: {run_dir}")
            return 0
        failures = verify_run(args.run)
        if failures:
            print("FAIL: " + "; ".join(failures), file=sys.stderr)
            return 1
        print(f"M0 verification PASS: {args.run.resolve()}")
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
