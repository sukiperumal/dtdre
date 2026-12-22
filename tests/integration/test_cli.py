from __future__ import annotations

import json
from pathlib import Path

import pytest

from dtdre.cli.main import main, verify_run


ROOT = Path(__file__).resolve().parents[2]


def test_demo_emits_complete_verifiable_run(tmp_path: Path) -> None:
    output = tmp_path / "chain-run"
    code = main(["demo", "--config", str(ROOT / "configs" / "chain.yaml"), "--out", str(output)])
    assert code == 0
    assert verify_run(output) == []
    expected = {
        "paired.csv", "metrics.json", "qc.json", "manifest.json", "report.html", "M0_validation_report.md"
    }
    assert expected.issubset({path.name for path in output.iterdir()})
    figures = list((output / "figures").glob("*.png"))
    vector_figures = list((output / "figures").glob("*.pdf"))
    assert len(figures) == len(vector_figures) == 5
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["mean_paired_reduction"] == pytest.approx(0.6875, abs=1e-12)
    qc = json.loads((output / "qc.json").read_text(encoding="utf-8"))
    assert qc["deterministic_reproducibility"]["status"] == "PASS"
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["environment"]["architecture"] == "arm64"
    assert manifest["inputs"]["roi_ids"] == ["A", "B", "C", "D"]


def test_verify_detects_tampered_output(tmp_path: Path) -> None:
    output = tmp_path / "chain-run"
    assert main(["demo", "--config", str(ROOT / "configs" / "chain.yaml"), "--out", str(output)]) == 0
    with (output / "paired.csv").open("a", encoding="utf-8") as stream:
        stream.write("tampered\n")
    assert any("checksum mismatch: paired.csv" in error for error in verify_run(output))


def test_nonempty_unmanifested_output_is_preserved_and_refused(tmp_path: Path) -> None:
    output = tmp_path / "existing"
    output.mkdir()
    marker = output / "keep.txt"
    marker.write_text("unrelated", encoding="utf-8")
    code = main(["demo", "--config", str(ROOT / "configs" / "chain.yaml"), "--out", str(output)])
    assert code == 2
    assert marker.read_text(encoding="utf-8") == "unrelated"