"""Human-readable M0 report rendering."""

from __future__ import annotations

from collections.abc import Mapping
from html import escape
from typing import Any


def report(run: Mapping[str, Any]) -> tuple[str, str]:
    """Render Markdown and self-contained-style HTML from observed run values."""
    metrics = run["metrics"]
    rows = run["paired_rows"]
    qc = run["qc"]
    table = "\n".join(
        f"| {r['seed_roi']} | {r['intact_count']} | {r['operated_count']} | {r['denominator']} | "
        f"{r['delta']:.4f} | {str(r['seed_removed']).lower()} |"
        for r in rows
    )
    surviving = metrics["surviving_seed_mean_reduction"]
    surviving_text = "undefined (no surviving seeds)" if surviving is None else f"{surviving:.4f}"
    markdown = f"""# M0 Synthetic Network and Virtual Resection Validation

**Scope:** M0 engineering validation only. The synthetic spread score is not a clinical outcome or patient-level forecast.

## Observed paired results

| Seed ROI | Intact count | Operated count | Original denominator | Paired reduction | Seed removed |
|---|---:|---:|---:|---:|---|
{table}

## Aggregate metrics

- Intact mean recruitment fraction: {metrics['intact_mean_recruitment']:.4f}
- Operated mean recruitment fraction: {metrics['operated_mean_recruitment']:.4f}
- Mean paired reduction (all original seeds): {metrics['mean_paired_reduction']:.4f}
- Mean paired reduction among surviving seeds: {surviving_text}
- Original denominator per pair: {', '.join(map(str, metrics['n_original_nodes_per_pair']))}

## Automated QC

- Overall: **{qc['status']}**
- Deterministic replay: **{qc['deterministic_reproducibility']['status']}**
- Outcome sources read: **none** (M0 configuration and execution are outcome-blind)

## Reproducibility

The resolved configuration, seed, ordered ROI hash, source/config checksums, dependency versions,
platform, run timing, peak RSS and generated artifact checksums are recorded in `manifest.json`.
Reproduce with `python -m pip install -e '.[test]'`, `python -m pytest -q`, then
`dtdre demo --config configs/chain.yaml --out runs/chain`; validate artifacts with
`dtdre verify --run runs/chain`.

## Limitations

This is a four-node deterministic graph test, not a physiological seizure model. It has no patient data,
parameter fitting, uncertainty, stochasticity, functional anatomy, outcome labels, or clinical validity.
The removed initiation region is scored as zero postoperative recruitment while the original node count
remains the denominator. The 3-step horizon and edge threshold are implementation settings, not clinical
parameters. M1 and subsequent milestones are not implemented.
"""
    figure_names = [
        "01_original_network", "02_operated_network", "03_stepwise_propagation",
        "04_recruitment_counts", "05_paired_spread_reduction",
    ]
    images = "".join(
        f'<figure><img src="figures/{name}.png" alt="{escape(name.replace("_", " "))}"><figcaption>{escape(name.replace("_", " "))}</figcaption></figure>'
        for name in figure_names
    )
    html_rows = "".join(
        "<tr>" + "".join(
            f"<td>{escape(str(value))}</td>"
            for value in (r["seed_roi"], r["intact_count"], r["operated_count"], r["denominator"], f"{r['delta']:.4f}", r["seed_removed"])
        ) + "</tr>"
        for r in rows
    )
    html_doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DTDRE M0 validation</title><style>
body{{font:16px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;max-width:1080px;margin:40px auto;padding:0 22px;color:#18212b}}
h1,h2{{color:#153b50}} .notice{{background:#fff4df;border-left:5px solid #e09f3e;padding:12px 16px}}
table{{border-collapse:collapse;width:100%;margin:1rem 0}}th,td{{padding:9px 12px;border-bottom:1px solid #dce3e8;text-align:left}}
.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px}}
.card{{background:#f3f7f8;padding:14px;border-radius:8px}} .value{{font-size:1.55rem;font-weight:700;color:#277da1}}
.figures{{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:20px}}figure{{margin:0}}img{{width:100%;height:auto;border:1px solid #dce3e8}}figcaption{{color:#52616b;font-size:.9rem}}
</style></head><body><h1>DTDRE M0: Synthetic Network and Virtual Resection Validation</h1>
<p class="notice"><strong>M0 engineering result only.</strong> The synthetic spread score is not a clinical outcome, seizure-freedom probability, or patient-level forecast.</p>
<h2>Paired results</h2><table><thead><tr><th>Seed ROI</th><th>Intact</th><th>Operated</th><th>Denominator</th><th>Reduction</th><th>Seed removed</th></tr></thead><tbody>{html_rows}</tbody></table>
<section class="metrics"><div class="card">Intact mean recruitment<div class="value">{metrics['intact_mean_recruitment']:.4f}</div></div>
<div class="card">Operated mean recruitment<div class="value">{metrics['operated_mean_recruitment']:.4f}</div></div>
<div class="card">Mean paired reduction<div class="value">{metrics['mean_paired_reduction']:.4f}</div></div>
<div class="card">Surviving-seed reduction<div class="value">{surviving_text}</div></div></section>
<h2>Visualisations</h2><section class="figures">{images}</section>
<h2>QC and reproducibility</h2><p>QC: <strong>{escape(qc['status'])}</strong>; deterministic replay: <strong>{escape(qc['deterministic_reproducibility']['status'])}</strong>. No outcome sources are read.</p>
<p>See <code>manifest.json</code> for resolved settings, checksums, software versions, platform and runtime. Re-run using the documented commands in README.</p>
<h2>Scientific limitations</h2><p>Four-node deterministic graph test; no patient inputs, fitting, stochasticity, uncertainty or clinical validity. M1–M3 are not implemented.</p>
</body></html>"""
    return markdown, html_doc