# MELD Graph on the open Bonn scans (OpenNeuro ds004199)

Stage 1 (`.github/workflows/meld-bonn.yml`) segments one person per job with the authors' unchanged
Docker image (`meldproject/meld_graph:v2.2.7`, FastSurfer mode) and keeps the surface features.
Pushing a change to `subjects.txt` on this branch starts a run for the people listed there.

Needs two repository secrets, each holding the full text of a personal licence file:
`FREESURFER_LICENSE` and `MELD_LICENSE`. Never commit the files themselves.

Harmonisation, prediction and scoring happen in a second stage, once all features exist.
