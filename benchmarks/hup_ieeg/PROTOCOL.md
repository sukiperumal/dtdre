# Protocol: head-to-head of published epilepsy models on HUP iEEG (ds004100)

Written before any score was compared with a seizure onset label or an outcome.

**Question.** On the same patients, which published method best (1) ranks the
clinician-marked seizure onset contacts, and (2) separates seizure-free from
not seizure-free patients given the contacts that were treated?

**Data.** OpenNeuro ds004100 v1.1.3 (CC0): 58 patients, Engel outcome, 30 with
non-lesional MRI. All interictal clips (first 300 s, up to 2 per patient) and all
seizures. Contacts marked `bad` are dropped, as are flat contacts and contacts
whose amplitude is >10x or <0.1x the patient median. Common average reference.

**Methods.** Direction is fixed from the publication (higher = more epileptogenic).

| Key | Method | Input |
|---|---|---|
| spike_rate | Envelope spike detector, Janca 2015 threshold | interictal |
| hfo_rate | RMS detector, Staba 2002, 80 Hz to 240 Hz or 0.45 fs | interictal |
| bandpower_z | Max absolute z of relative power in 5 bands against a normative map (Taylor 2022, Bernabei 2022, Owen 2023). Normative contacts: outside onset and treated tissue, seizure-free patients, tested patient left out | interictal |
| node_strength | Mean positive correlation network, 1 to 70 Hz (Sinha 2017) | interictal |
| source_sink | Source-sink index (Gunnarsdottir 2022) | interictal |
| fragility_inter | Neural fragility (Li 2021) on interictal data | interictal |
| bistable | Escape time of bistable network model (Sinha 2017); short = epileptogenic | interictal |
| theta | Theta model, time in seizure state (Goodfellow 2016, Lopes 2017) | interictal |
| fragility_ictal | Neural fragility, 10 s before onset to first 5% of seizure (Li 2021) | ictal |
| ei | Epileptogenicity index (Bartolomei 2008) | ictal |
| hf_rise | Log rise in 60 to 100 Hz power, first 10 s against baseline | ictal |

**Controls.** Random ranking (AUROC 0.5); the clinical variables alone for outcome.

**Endpoint 1, localisation.** Per-patient AUROC for onset contacts, averaged over
patients; share of patients with an onset contact in the top 3, against the
share expected by chance. Reported for all patients and MRI-negative patients.
Secondary reference: treated contacts in seizure-free patients.

**Endpoint 2, outcome (Engel I against II to IV).** For contact scores: the AUROC
of treated over spared contacts (D_RS, Taylor 2022/Bernabei 2022), expected
higher in seizure-free patients. For bistable and theta: benefit of removing the
treated contacts beyond random removals of the same size, expected higher in
seizure-free patients. Patient-level AUROC.

**Statistics.** 95% intervals from 2,000 patient bootstraps; paired bootstraps
for differences between methods. Nothing is tuned on labels. Simulation settings
are set on intact networks only.

**Known limits.** Onset labels came from clinicians reading the same seizures, so
ictal methods have an advantage. The recordings are invasive: this says
nothing direct about non-invasive localisation. These are re-implementations
from the published descriptions, not the authors' code.
