# M1 Preflight Plan — Public Virtual Resection Feasibility

**Status: planning only.** M0 is complete. This document does not authorize or implement M1,
select cases, access outcomes, download datasets, or install TVB. Begin M1 only after scientific
review of this plan and approval of the data source and processing terms.

## Proposed M1 boundary

M1 is the LLD's five-case, outcome-blinded feasibility pilot. It is not a clinical accuracy or
prognosis study. Use only a documented processed public release; do not combine cohorts or treat
IDEAS II as independent validation of IDEAS. Keep M2 source recovery and M3 clinical evaluation
out of scope.

## Decisions carried forward from the LLD

| Topic | Proposed frozen rule | Status |
|---|---|---|
| Eligibility | Require aligned preoperative T1, reviewed cavity/resection mask, matching parcellation, usable individual connectome, and valid year-one ILAE only as an eligibility datum; do not expose outcomes to feature construction or selection. | LLD proposal; verify against release documentation before use. |
| Five-case selection | Select from the QC-passed eligible set by sorted salted hash of coded subject ID; freeze the selection before opening outcomes. Keep the salt outside Git and logs; record a non-reversible selection audit digest. | Proposed; determine approved salt custody and audit process before selection. |
| ROI/matrix order | Match ordered parcel IDs exactly; preserve the ordered ROI hash. Reject mismatches, non-finite/negative/asymmetric weights, nonzero diagonal, and invalid geometry rather than repairing silently. | M0 contract reusable; adapter mapping remains to implement. |
| Resection mask | Primary removal is fraction $\geq 0.50$; remove incident edges and node dynamics; do not re-normalise the operated graph. If positive mask overlap removes no parcel, remove the largest-overlap parcel, tie-break by ROI ID, and flag fallback. | LLD proposal; overlay review and fraction computation remain to specify. |
| Sensitivity masks | Repeat at 0.25 and 0.75; separately evaluate edge attenuation $W'_{ij}=W_{ij}(1-f_i)(1-f_j)$ with fully removed nodes disabled. Exclude fallback cases from the specified comparison and report them separately. | LLD proposal; freeze exact comparisons and outputs in config. |
| Structural simulator | Implement synchronous SIR comparator with per-edge transmission $1-e^{-\beta W_{ij}}$, $\beta=1$, $\gamma=0.25$, 64 steps, 32 replicates per seed, matched random draws and a double-replicate convergence check. | LLD defaults; common-random-number indexing and stopping rules need an explicit implementation spec. |
| Epileptor2D | Pin TVB version and equations; freeze weak/strong coupling, resting initialization, pulse, solver, $dt$, burn-in, duration, observed variable and sustained-crossing criterion on synthetic networks. Halve $dt$ for a convergence check before patient cases. | Not ready: model parameter values and acceptance tolerances need scientific review. |
| QC/failures | Record release/version/terms, checksums, exclusions, overlay decisions, network QC, runtime, and per-case failure stage/reason. Never substitute synthetic cases for failed real cases. | M0 manifests offer a base; clinical input schemas and failure ledger are absent. |
| Outcomes | Keep outcome files outside the modelling input root and process boundary. Select cases and freeze all simulation inputs before any outcome join. M1 reports feasibility/repeatability, not outcome performance. | Must be verified by access controls and an explicit leakage test before data use. |

## Required gates before coding the data adapter

1. Review the exact public release, version, license/terms, documented subject-ID links, and
   supported derived files. Save a local source manifest; do not infer file availability from
   cohort-level inventory counts.
2. Approve an eligibility/exclusion flow and a subject-selection audit procedure. Establish
   where any selection salt and coded-ID mapping may be stored; neither belongs in Git.
3. Specify coordinate-space, affine, voxel-volume, label interpolation, atlas mapping, and
   human overlay acceptance/rejection criteria. Require an audited overlay for each included
   mask and a reasoned failure record for exclusions.
4. Freeze simulator configurations using synthetic networks only. Pin TVB and test import,
   deterministic replay, CPU runtime, numerical finiteness, $dt$ convergence, and memory on the
   target Apple Silicon environment before processing cohort data.
5. Define common random draws in a stable index space (case, model, intervention, seed ROI,
   replicate, step, edge) so paired intact/operated runs share transmission and recovery draws.
   Specify RNG algorithm/version and test invariance to execution order.
6. Predeclare output schemas, summary statistics, truncation/convergence flags, matched-mask
   comparison policy, fallback exclusions, and conditions that make a simulator uninformative
   (always-silent or saturated). Keep all reported scores explicitly within-model.
7. Implement outcome-isolation checks and a frozen-input manifest. Prove, with synthetic label
   shuffling, that no outcome file or label can change the input QC, selected cases, or simulation
   outputs.

## Minimum M1 implementation sequence after approval

1. Add typed contracts/adapters for the approved release and a local-only fixture-based ingest
   audit; keep source IDs coded and paths configurable.
2. Add reviewed mask/atlas QC and network normalization as a separately versioned preprocessing
   step. Do not silently normalize each post-resection graph.
3. Add a SIR adapter, common-random-number paired runner, and synthetic acceptance tests first.
4. Add a pinned TVB Epileptor2D adapter only after its synthetic config passes the agreed
   numerical and convergence checks.
5. Add five-case, outcome-blinded execution with immutable per-case manifests, failures ledger,
   finite/reproducible score checks, and runtime reporting.
6. Only after freezing all modelling inputs may a separate evaluation command access permitted
   outcome labels for descriptive feasibility summaries. It must not tune model settings.

## Explicit non-goals

No patient-specific clinical recommendations, fitted prognosis, accuracy claims, M2 source
localisation, M3 cohort evaluation, outcome-driven tuning, or broad public-data mirroring. The
M0 synthetic score remains a software test oracle and cannot be carried forward as a clinical
effect estimate.