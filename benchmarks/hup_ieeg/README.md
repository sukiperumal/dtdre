# Published epilepsy models on the HUP intracranial EEG dataset

Head-to-head on OpenNeuro ds004100 v1.1.3 (58 patients, 6,419 usable contacts, 213 seizures).
The plan is in `PROTOCOL.md` and was committed (be736e0) before scores were joined with labels.
Results are in `results/`: `localisation.csv`, `localisation_paired.csv`, `outcome.csv`.

## Whose code

| Method | Code used here | Released code |
|---|---|---|
| Epileptogenicity index (`ei_open`) | Third-party: github.com/allucas/IEEG_EI | same |
| HFO, RMS detector (`hfo_open`) | Third-party: github.com/mne-tools/mne-hfo, package defaults | same |
| Neural fragility (`fragility_open`) | Third-party: github.com/Jiefei-Wang/EZFragility, one seizure per patient | same |
| `ei`, `hfo_rate`, `fragility_ictal`, `fragility_inter` | Own version from the paper | see rows above |
| Normative band power (`bandpower_z`, `bandpower_z_bipolar`) | Own version, normative map from this cohort only | github.com/jbernabei/iEEG_atlas (MATLAB; needs Pennsieve and MNI atlas data) |
| Spike rate, source-sink, bistable, theta, 60 to 100 Hz rise | Own version from the paper | None confirmed yet |
| `rank_mean_ictal`, `rank_mean_inter`, `learned_inter` | Our combinations, not published models | n/a |

## Changes after the first look at results

- `bandpower_z` scored below chance, so a bipolar version closer to the paper was added. It did too.
- `ei_open`, `hfo_open` and `fragility_open` were added when released code was asked for.
- A missing line meant `node_strength` was first left out of the combined interictal models. It was restored as planned.

## Rerun

    pip install numpy scipy pandas scikit-learn mne mne-hfo pytest
    python -m pytest test_features.py
    python features.py FEAT META sub-HUP060 ...            # META = BIDS sidecars of ds004100; EDFs are streamed
    python network_models.py FEAT SIM sub-HUP060 ...
    python bipolar_bandpower.py FEAT META BIP sub-HUP060 ...
    python opensource.py EXT FEAT META OPEN sub-HUP060 ... # EXT = folder with the third-party clones
    Rscript ezfragility.R EXT/Ezfragility OPEN/*_0.bin
    python evaluate.py FEAT SIM BIP OPEN participants.tsv results

Patients missing from some rows: HUP158 has no interictal clip, HUP165 no seizure clip, HUP132 no marked
contacts. EZFragility stopped with a singular matrix on HUP117. HFO rows need at least 400 Hz sampling.
