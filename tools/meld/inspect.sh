# sub-00048's lesion mask has a different scan name from the others (acq-32ch10), so it was not found and the patient
# counted as missed. Score that patient again with the mask. Controls are unchanged (sub-00161 is scored in the previous run).
pip install -q nibabel scipy numpy; s=sub-00048; mkdir masks
curl -sf -o p.tsv https://s3.amazonaws.com/openneuro.org/ds004199/participants.tsv; cut -f1 tools/meld/scans.tsv > expected.txt
curl -sf -o masks/${s}_acq-32ch10_FLAIR_roi.nii.gz https://s3.amazonaws.com/openneuro.org/ds004199/$s/anat/${s}_acq-32ch10_FLAIR_roi.nii.gz
for x in "52179977507 HARMO" "52180010463 noHarmo"; do set -- $x
  gh run download $1 -p 'scores_*' -D s_$2
  d=$(find s_$2 -type d -path "*$s/predictions" | head -1); mkdir -p r_$2/$s; cp -r $d r_$2/$s/predictions
  old=$(find s_$2 -name scores_$s.csv); echo "RESULT $2"; cat $old
  python tools/meld/score.py r_$2 masks $old $s; cat $old
  python tools/meld/summarise.py p.tsv expected.txt $(find s_$2 -name 'scores_sub*.csv')
  python - $(find s_$2 -name 'scores_sub*.csv') <<'P'
import csv, sys
people = {r["participant_id"]: r for r in csv.DictReader(open("p.tsv", encoding="utf-8-sig"), delimiter="\t")}
pat = [r for f in sys.argv[1:] for r in csv.DictReader(open(f)) if people[r["sub"]]["group"] == "fcd"]
print("PATIENTS", len(pat), "without mask", sum(r["has_mask"] == "0" for r in pat), "no cluster", sum(r["clusters"] == "0" for r in pat),
      "with a cluster beyond 20 mm", sum(int(r["clusters_beyond_20mm"]) > 0 for r in pat))
P
done
