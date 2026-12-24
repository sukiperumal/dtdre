# DTDRE — Digital Twins for Drug-Resistant Epilepsy

Research software for reproducible, outcome-blinded structural network experiments.
The current implementation includes **M0** synthetic validation and **M1.1** outcome-blinded IDEAS I/II dataset auditing. Patient simulation and prognosis modelling remain outside the implemented scope.

## Environment and installation

Tested on Apple M4 (arm64, 24 GiB RAM) with Python 3.14.0. The dependency versions are pinned
in `pyproject.toml`; `.venv/` is isolated and must not be committed.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install pip==26.3.1
python -m pip install -e '.[test,audit]'
```

## Reproduce the M0 acceptance experiment

```bash
python -m pytest -q
dtdre demo --config configs/chain.yaml --out runs/chain
dtdre verify --run runs/chain
```

The demo writes paired CSV data, machine-readable metrics/QC/manifest, HTML and Markdown
reports, and five PNG/PDF figure pairs. Re-running into an existing run directory is allowed
only when its recorded config checksum matches. Use `--out` with a new run path to preserve
previous results. No clinical/public datasets, credentials, or network access are required.

## M0 scientific scope

The four-node chain is an engineering oracle, not a physiological model. Each newly recruited
active node transmits once to susceptible active neighbours; propagation is synchronous,
deterministic, and limited to the configured horizon. The operated analysis retains the original
node denominator and treats a removed initiation region as zero postoperative recruitment.
See [docs/DTDRE_LLD.md](docs/DTDRE_LLD.md) and the generated run report for the exact contract.

Do not use the synthetic spread score as a seizure-freedom probability, clinical effect estimate,
or patient-specific recommendation. M1.2, M2 and M3 are outside the current implementation.

## Run the M1.1 IDEAS audit

```bash
dtdre audit-m11 --data-root ~/Documents/dtdre-data --workers 6
```

The command uses the local downloaded release and writes the full audit to `derived/M1.1/` under the external data root. It verifies archive and extracted-member integrity, audits every connectivity matrix, checks named ROI correspondence, preserves original resection values under two conditional unit interpretations, and reconciles participant availability while keeping clinical endpoint classes blinded. All 13 tables/reports and 10 PNG/PDF figure pairs are verified at completion.

The findings report records the scientific gates independently from successful audit execution. Additional T1/atlas derivatives, unit confirmation and independently reviewed anatomical alignment are required before selecting pilot cases.
