# sub-00161 was predicted from its first, failed segmentation. Predict it from the rerun, then print both group results.
IMAGE=meldproject/meld_graph:v2.2.7; s=sub-00161
sudo rm -rf /usr/share/dotnet /usr/local/lib/android /opt/ghc /opt/hostedtoolcache/CodeQL; bash tools/meld/swap.sh
pip install -q nibabel scipy numpy; docker pull -q $IMAGE
curl -sfL --retry 3 -o data.zip https://github.com/MELDProject/meld_graph/releases/download/meld_graph_data/meld_graph_data.zip
curl -sf -o p.tsv https://s3.amazonaws.com/openneuro.org/ds004199/participants.tsv; cut -f1 tools/meld/scans.tsv > expected.txt
gh run download 52152913703 -n meld_$s -D art
mkdir lic masks; printf '%s\n' "$FS" > lic/license.txt; printf '%s\n' "$ML" > lic/meld_license.txt
one() { # run code
  sudo rm -rf data; mkdir data; unzip -q data.zip -d data; rm -f data/list_subjects.txt data/demographics_file.csv
  gh run download $1 -n combat -D combat_$2
  cp combat_$2/*.csv combat_$2/*.txt data/; cp -r combat_$2/MELD_* data/output/preprocessed_surf_data/; cp -r art/fs_outputs/$s data/output/fs_outputs/
  docker run --rm --memory 13g --memory-swap -1 -v "$PWD/data:/data" -v "$PWD/lic:/lic:ro" -e FS_LICENSE=/lic/license.txt -e MELD_LICENSE=/lic/meld_license.txt $IMAGE \
    python scripts/new_patient_pipeline/run_script_prediction.py -harmo_code $2 -id $s -demos demographics_$2.csv --no_report 2>&1 | grep -E "STEP|ERROR"
  sudo chown -R "$USER" data
  mkdir -p s_$2; python tools/meld/score.py data/output/predictions_reports masks s_$2/scores_$s.csv $s
}
one 52179977507 HTRIOTIM; one 52180010463 noHarmo; rm -r lic
for x in "52179977507 HTRIOTIM" "52180010463 noHarmo"; do set -- $x
  for i in $(seq 60); do [ "$(gh api repos/$GITHUB_REPOSITORY/actions/runs/$1 --jq .status)" = completed ] && break; sleep 60; done
  gh run download $1 -p 'scores_*' -D s_$2/all
  echo "RESULT $2"; python tools/meld/summarise.py p.tsv expected.txt $(find s_$2 -name 'scores_sub*.csv')
  python - $(find s_$2 -name 'scores_sub*.csv') <<'P'
import csv, sys
people = {r["participant_id"]: r for r in csv.DictReader(open("p.tsv", encoding="utf-8-sig"), delimiter="\t")}
rows = [r for f in sys.argv[1:] for r in csv.DictReader(open(f))]
pat = [r for r in rows if people[r["sub"]]["group"] == "fcd"]
print("rows", len(rows), "people", len({r["sub"] for r in rows}), "| patients without a mask:", sum(r["has_mask"] == "0" for r in pat),
      "| controls with a mask:", sum(r["has_mask"] == "1" for r in rows if r not in pat),
      "| patients with no cluster:", sum(r["clusters"] == "0" for r in pat),
      "| patients with a cluster beyond 20 mm:", sum(int(r["clusters_beyond_20mm"]) > 0 for r in pat))
P
done
