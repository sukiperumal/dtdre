# M0 reproducibility

## Tested environment

- macOS on Apple M4 (`arm64`, 24 GiB physical RAM); the active interpreter reported CPython 3.14.0.
- The run manifest records exact package versions, OS/architecture, git revision and dirty state,
  resolved configuration, ordered ROI hash, config/source checksums, UTC timing, peak RSS and
  output checksums.
- M0 uses NumPy, PyYAML, Matplotlib and pytest only; no deep-learning, GPU or clinical-data
  dependencies are installed.

The software manifest records portable architecture/platform information and measured process
peak RSS. The executed demo used approximately 242 MiB peak RSS.

## Isolated environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install pip==26.3.1
python -m pip install -e . --no-deps
python -m pip install -r requirements.lock.txt
```

For standard installation without the checked-in full transitive lock, use
`python -m pip install -e '.[test]'`; direct dependencies are exactly pinned in `pyproject.toml`.
The lock file captures the tested package resolution. Recreate the environment when changing
Python minor version or operating system, then re-run the full tests and demo before claiming
that platform as tested.

## Validation and run

```bash
python -m pytest -q
dtdre demo --config configs/chain.yaml --out runs/chain
dtdre verify --run runs/chain
```

The deterministic M0 experiment does not need network access after dependencies are installed.
Each run keeps original ROI IDs and denominator, saves all results under a unique run directory,
and refuses to overwrite a non-empty unmanifested directory or a run made from different config
bytes. `manifest.json` hashes all other run artifacts; the manifest is self-excluded.

## Data boundary

No clinical or public cohort data are read. Outcome-labelled inputs are not accepted by the M0
configuration. Never put patient data, credentials, or identifying logs under `runs/` or commit
generated runs. The local synthetic run is ignored by Git by default; copy selected derived
validation documentation into `docs/` only after review.