# DTDRE implementation specification
Low-level design v1.0   /   MRI-negative focal epilepsy   •   Research software
## 1. Start in Work Mode with one executable experiment
Build a reproducible path from a weighted network and an operation mask to a paired simulation result. First prove the arithmetic on synthetic data. In parallel, define the localisation recovery experiment. A successful structural run alone cannot identify an individual’s epileptogenic zone (EZ).
## 1.1 What the implementation must deliver
**O1 · Localisation** — Return ranked candidate regions, uncertainty and abstentions. Measure agreement with independently annotated seizure onset. The first reproducible result uses a known simulated source. See section 5.

**O2 · Prognosis** — Return the simulated change in spread for region A. Later, learn and evaluate the probability of a recorded outcome on held-out patients. Keep functional risk and seizure prognosis separate. See section 6.

**O3 · Regional profile** — One traceable row per patient, visit, region and measurement. Identify missing, conflicting and unstable evidence. Provide a readable patient summary and machine-readable quality checks. See section 2.

**O4 · Digital twin** — Save patient wiring, fitted parameter distributions, fit diagnostics and replay errors. Demonstrate what is gained by fitting ictal scalp EEG beyond using priors alone. See sections 4–5.

## 1.2 Work packages and dependencies
- M0 — Build the local package, schemas, synthetic fixtures, paired simulator and automated tests. No network access, checkpoint, GPU or patient data required.
- M1 — Add the public-data adapter and TVB model. Run five outcome-blinded cases after input checks. This tests feasibility of O2 and O3.
- M2 — Test synthetic source recovery for O1 and O4. Start after M0 without waiting for clinical data. Use realistic lead fields when available.
- M3 — Once clinical access and the endpoint definitions are in place, run the separate hospital pilot. Only then evaluate the locked models at cohort scale.
## 1.3 Responsibility boundary
The preprocessing pipeline supplies coded BIDS derivatives, coordinate transforms and quality checks. The modelling pipeline validates those inputs, runs simulations, fits parameters and evaluates results. Clinical reviewers independently establish MRI status, reference regions and outcomes.
> All numerical engineering defaults below are proposals to test and freeze. There are no measured patient results or promised accuracy targets in this specification.

# 2. Data contracts and execution
Transport   /   Coded IDs, BIDS derivatives, tabular metadata and versioned arrays
## 2.1 Proposed repository layout
Use a Python package under src/dtdre with modules contracts, ingest, qc, intervention, simulators, inference, evaluation, reporting and cli. Keep configs, tests/fixtures and tests/integration separate. Pin a tested environment and expose the dtdre command through pyproject.toml. Test TVB as an optional dependency.
## 2.2 Minimum input contracts
**cases.csv** — Unique case_id per index procedure, patient_id, site, visit, cohort, mri_status, atlas_id, space, input_version. MRI status is negative, positive, equivocal or unknown. Never infer it from an empty mask.

**nodes.csv + W.npy** — Ordered roi_id, matrix_index from 0 to N−1, hemisphere, lobe, volume_mm3 and centroid coordinates in mm. W is float64, N by N, finite, nonnegative, symmetric and zero diagonal. Save the ordered ID hash with W.

**masks.csv** — Key case_id, mask_id, roi_id. Include kind (planned, actual, alternative or synthetic), timestamp, fraction in [0,1] and source hash. Require every ROI exactly once. Unknown coverage is never zero.

**roi_profile.parquet** — Key case_id, visit, roi_id, modality, feature. Include value, unit, reference_id, abnormality_direction, coverage, qc_state and missing_reason. Add age, site and state matching to the reference manifest.

**signals and gain** — Arrays Y [channels, samples] and G [channels, N] with channel order, units, sampling rate, reference, coordinate frame and event intervals. Apply the same referencing to data and forward model. Reject inconsistent ordering.

**reference tables** — Store independently marked SEEG onset contacts and coverage, aetiology and postoperative outcomes separately. Key outcomes by case, scale, follow-up month and endpoint. Keep these files outside the fitting input root.

## 2.3 Package boundaries
Keep the forward simulator independent of outcome tables. Use separate commands for ingest, simulate, fit, freeze and evaluate. Freeze saves immutable prediction hashes. Only evaluate may join labels, after checking hashes and patient split membership. Test that shuffling withheld labels cannot change a frozen map.

## 2.4 Run contract
Write runs/RUN_ID/ with resolved config, git revision, dependency versions, input checksums, seeds, timing, peak memory, QC, tables and report. Use a new directory per run. Resume only if all hashes match. Write outputs atomically. Never commit patient data or identifying logs.
> Failure policy — Reject invalid schemas, bad coordinates and non-finite states. Record case, stage and reason in failures.csv. Abort on leakage or duplicate identity. Never substitute a synthetic case for a failed real case.

# 3. M0 — Exact synthetic acceptance test
First deliverable   /   Build this before fitting a brain model
## 3.1 Minimum API and command line
Implement validate(case), intervene(W, fractions, rule), simulate(network, active, seed_roi, config, rng), score_pairs(records) and report(run). Return original node IDs throughout. A simulation returns first recruitment time per node, with null for never, plus a Boolean ever-recruited vector.
- python -m pip install -e ".[test]"
- python -m pytest -q
- dtdre demo --config configs/chain.yaml --out runs/chain
- dtdre verify --run runs/chain
## 3.2 Fixture with a known answer
Use four equal-volume nodes A, B, C, D. Bidirectional unit edges connect A to B, B to C and C to D only. Fractions are [0,1,0,0]. Use synchronous deterministic propagation. Each newly infected node infects all susceptible active neighbours in one step and then recovers. Stop after three steps or extinction. Count the seed at time zero.
**Intact network** — For seeds A, B, C and D respectively, recruited counts must be [4,4,4,4]. Mean recruited fraction is 1.0000.

**Remove B** — Counts must be [1,0,2,2]. The original denominator remains four. Mean operated fraction is 5/16 = 0.3125. Mean paired reduction is 11/16 = 0.6875.

**Surviving seeds** — Dropping only seed B leaves paired reductions [3/4, 2/4, 2/4]. Mean reduction is 7/12. Retain the original four-node denominator.

**Negative controls** — Empty mask gives exactly zero change. Removing all nodes gives 1.0 reduction here and undefined surviving-seed analysis. Simultaneous node and mask permutation preserves the aggregate score.

## 3.3 Minimum chain.yaml settings
model = deterministic_chain, nodes = [A,B,C,D], edges = [[A,B],[B,C],[C,D]], fractions = [0,1,0,0], threshold = 0.5, steps = 3, replicates = 1, seed = 42. Encode as YAML keys. Store seed_roi, intact_count, operated_count, denominator, delta and seed_removed in each paired row.

## 3.4 Definition of done
Require paired.csv with four seed rows, metrics.json with both reductions, qc.json, manifest.json and report.html. Test exact counts, tolerance 1e−12 for means, deterministic reruns, no mutation of W, malformed inputs, isolated nodes, tie handling and no outcome reads. A failed check returns a nonzero process status.
> The value 0.6875 is a software test oracle. It is neither a seizure-freedom probability nor an expected clinical effect.

# 4. M1 — Public virtual resection
Feasibility experiment   /   Five linked cases, two models, identical interventions
## 4.1 Ingest and validate
Use IDEAS and IDEAS II via the processed release. Join on documented subject IDs, then audit the intersection of T1, cavity, matching parcellation and individual diffusion connectome. Do not assume every diffusion case has a mask. Record release versions, exclusions and terms. Select five eligible cases by sorted hashed ID with a fixed salt before inspecting outcomes.
Overlay the cavity and atlas on T1 in all planes. Check voxel size, affine, side and native-space correspondence. Require reviewed overlays. Use nearest-neighbour label interpolation. Compute each fraction as cavity intersection volume divided by parcel volume. Flag nonzero cavities with no parcel overlap as QC failures.
## 4.2 Freeze the intervention
Scale W by its intact maximum edge weight once. Reject all-zero networks. Remove nodes with fraction ≥0.50 and incident edges. If none qualify despite positive overlap, remove the largest-overlap node, break ties by ROI ID and flag fallback. Never reseed or renormalise after removal. Disable removed node dynamics as well as connections.
Repeat at 0.25 and 0.75, excluding fallback cases separately. For a fractional sensitivity use W′[i,j] = W[i,j](1−f[i])(1−f[j]). Disable fully removed nodes. Label this as edge attenuation. Repeat with template wiring and 100 random masks matched for side, lobe and volume within 10%. Record unmatched cases.
## 4.3 Implement two adapters
**SIR comparator** — Discrete synchronous spread. For each edge use probability 1−exp(−beta W[i,j]) per step. Recover infected nodes with probability gamma after transmission. Start with beta 1, gamma 0.25, 64 steps and 32 replicates per seed. Report truncation and check convergence at double the replicates.

**TVB Epileptor2D** — Use the pinned TVB implementation. On synthetic networks compare weak and strong coupling, resting initialisation and a single-node pulse. Save equations version, parameter vector, solver, dt, burn-in, pulse, duration, observed variable and sustained crossing rule. Verify by halving dt. Block patient runs until this config is frozen.

## 4.4 Controls against misleading results
Check whether larger cavities alone explain score changes. Plot reduction against removed volume and edge strength. Compare with matched random masks. If simulated spread is always zero or always saturates before intervention, mark the configuration uninformative. Never tune on outcomes.

## 4.5 Output and pass criteria
Save paired fractions for every case, model, mask, seed and replicate, using common random draws indexed by node and time. Average intact minus operated over all seeds and replicates. Report surviving seeds separately. Require five of five cases with finite, reproducible scores and accepted overlays. Target ≤24 hours per case. Report failures before expanding.

# 5. M2 — Localisation and twin recovery
Primary scientific question   /   Can non-invasive signals identify a plausible source?
## 5.1 Generate data with known sources
Simulate single sources, two distant sources, deep or weakly observed sources and no-signal controls. Proposed development grid uses 10 maps per condition and three noise levels (−5, 0, 10 dB for signal cases). Repeat with independent maps and random seeds for testing. Save true labels outside the inference directory.
Project simulated activity X through G as Y = GX + noise. Begin with a synthetic gain matrix for plumbing. Repeat using realistic patient geometry before drawing a physiological conclusion. Perturb the test gain matrix or simulator so that inversion is not rewarded for knowing the exact generator.
## 5.2 Fit nested models on the same patients
**L0 · Simple fusion** — Orient abnormality ranks in a common direction. Average ranks over available, quality-passed modalities with explicit coverage. Compare scalp-only and added MEG/PET variants on the same subset.

**L1 · Priors alone** — Use interictal maps to centre regional excitability priors. Keep global dynamics fixed. Generate predictive intervals without fitting ictal data. Record priors, atlas and input hashes.

**L2 · Fitted twin** — Use a reduced Epileptor forward model and update only recoverable parameters from ictal scalp EEG. Prototype a Gaussian likelihood on normalised channel envelopes with baseline noise estimates. Freeze preprocessing, priors and solver after synthetic recovery.

## 5.3 Quantify uncertainty before unblinding
Rank regions by posterior mean excitability. Report top-three membership frequency, posterior intervals and contraction (1 minus posterior variance divided by prior variance). Select abstention thresholds on development simulations only. Require recovery above a shuffled ranking on independent focal cases and report false localisation on no-signal controls. If recovery fails, retain L1 and mark the fit unresolved.
For HMC require R-hat below 1.01 and no divergences. Hold out entire seizures for onset error in seconds, recruitment rank correlation and channel-envelope error. Mark replay unavailable for single-seizure cases. Test sensitivity to atlas and prior changes.
## 5.4 Required evidence
Write ranked_rois.csv, posterior draws, recovery_by_condition.csv, replay_metrics.csv and a map showing uncertainty and coverage. Compare L2 with L1 and L0. HUP intracranial recordings and optional UBM features form a separate invasive experiment and cannot establish non-invasive performance.

# 6. M3 — Results and decision rules
Clinical evaluation   /   Use only authorised, independently adjudicated records
## 6.1 Localisation and prognosis
**O1 · Reference** — Freeze the full ranking before revealing SEEG or surgery. Among MRI-negative cases with interpretable SEEG, count a hit if any top-three region contains a marked onset contact. Count abstentions as misses. Report unsampled predictions as unverified, plus top-one, distance in mm and coverage-aware random comparisons.

**O1 · Hospital pilot** — In five eligible cases compare L2 and L1 peak-to-nearest-onset distance using a common coordinate space. Four of five closer, ties counted as failures, is a feasibility signal only. Report each distance and all exclusions.

**O2 · Seizure outcome** — Public positive class is year-one ILAE 1 versus 2–6. Hospital positive class is 12-month Engel I versus II–IV. Keep 24 months separate. Do not pool scales. Keep the actual cavity separate from the frozen plan. Alternative masks have no observed outcome.

**O2 · Other outcomes** — Report planned coverage, volume outside plan and change in simulated spread. With paired tests, report naming and memory change and persistent deficits separately. Without such labels, report anatomical overlap only. Aetiology requires independent diagnostic evidence.

## 6.2 Does modelling add value?
Compare ridge logistic regression on presurgical history, operation geometry and structural disconnection against the same reference plus one simulation score at a time. Add MEG/PET overlap where available. Match cases across models. Keep all visits per person together. Use five outer and three inner folds when viable. Fit transformations and tuning within training folds. Stop if both classes cannot be retained.
Write predictions.csv with patient, fold, endpoint, model, probability and observed label. Report reference minus augmented Brier score, AUROC, calibration and paired top-three hit-rate differences. Bootstrap patients 1,000 times with refitting and grouped duplicate IDs. Report 95% intervals and invalid draws. An interval spanning zero leaves improvement unresolved. Negative findings are valid results.
## 6.3 What to give Codex first
Implement M0 from this file in the existing repository. Inspect existing code and preserve unrelated work. Run the tests and demo. Return the changed files, commands, actual counts, both reductions, reproducibility check and failures. Do not download patient data or claim clinical accuracy. List remaining M1 configuration decisions.
> Basis — DTDRE Clinical Pipeline, sections 0–7. Implementation references and data entry points follow.

[IDEAS](https://openneuro.org/datasets/ds005602) · [IDEAS II](https://github.com/OpenNeuroDatasets/ds007401) · [Processed data](https://www.cnnp-lab.com/ideas-data) · [TVB models](https://docs.thevirtualbrain.org/api/tvb.simulator.models.html) · [BVEP](https://github.com/ins-amu/BVEP)
