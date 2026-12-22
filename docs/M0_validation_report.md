# M0 Validation Report — Synthetic Network and Virtual Resection

**Status: PASS — M0 only.** Executed on 2026-12-22 using the four-node chain in the LLD.
This is a software acceptance result, not a seizure outcome or clinical effect estimate.

## Expected versus observed

| Measure | LLD acceptance value | Observed from execution | Status |
|---|---:|---:|---|
| Intact recruitment counts, A–D | `[4, 4, 4, 4]` | `[4, 4, 4, 4]` | PASS |
| Operated recruitment counts, A–D | `[1, 0, 2, 2]` | `[1, 0, 2, 2]` | PASS |
| Intact mean recruitment | 1.0000 | 1.0000 | PASS |
| Operated mean recruitment | 0.3125 | 0.3125 | PASS |
| Mean paired reduction | 0.6875 | 0.6875 | PASS |
| Surviving-seed reduction | $7/12$ (0.583333…) | 0.583333… | PASS |

The simulator generated the per-node first-recruitment times; the acceptance values are asserted
in automated tests and are not embedded in production scoring logic. Removed seed B has zero
operated recruitment; all pairs retain the original four-node denominator.

## Validation and run artifacts

- Automated test suite: **27 passed** (`python -m pytest -q`). Coverage includes empty, complete
  and partial resection; isolated and disconnected networks; malformed adjacency, ROI ordering
  and masks; node permutation; input immutability; deterministic replay; and outcome-leakage
  rejection.
- CLI: `dtdre demo --config configs/chain.yaml --out runs/chain` — **PASS**.
- Artifact verification: `dtdre verify --run runs/chain` — **PASS**.
- QC: network, weighted adjacency, ordered ROI hash, mask range, paired-row completeness,
  original denominator, deterministic replay and outcome-leakage checks all **PASS**.
- The run manifest recorded CPython 3.14.0, macOS arm64, package versions, seed 42, config and
  source checksums, git revision/dirty state, duration and peak RSS. The observed demo peak RSS
  was approximately 242 MiB on the Apple M4/24 GiB host.
- Five figures were generated in PNG and vector PDF formats. See the run's `figures/` directory,
  `paired.csv`, `metrics.json`, `qc.json`, `manifest.json`, `report.html` and
  `M0_validation_report.md`.

## Scientific limitations

The four-node chain is an engineering fixture with deterministic one-step transmission, a three-
step horizon and no noise or fitted parameters. It does not represent physiological seizure
generation, patient-specific network dynamics, uncertainty, onset localisation or postoperative
outcomes. Uniform seed scores describe only structural susceptibility in this synthetic graph.
The value 0.6875 is a software oracle, not seizure-freedom probability or expected clinical benefit.

## M1 readiness

The M0 software gate is satisfied. M1 is **not implemented and not yet authorized by this report**.
Before a public-data pilot, freeze the processed-release version and terms; audit the linked
T1/mask/connectome/parcel-order intersection; define overlay review and exclusion handling;
pin and validate the TVB/Epileptor2D runtime and equations; document weight normalization and
0.25/0.50/0.75 mask/fallback behavior; and preselect the five cases by sorted salted ID without
outcome inspection. Confirm SIR common-random-number indexing and convergence policy. No data
were downloaded or patient cases selected in M0.