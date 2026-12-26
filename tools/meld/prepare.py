"""Merge the one-person feature files from stage 1 and write the ID lists and demographics MELD Graph expects.

usage: prepare.py PARTS DATA participants.tsv scans.tsv {harmo|noharmo}
PARTS holds one folder per person; DATA is the MELD data folder. The software keys features by
harmonisation code and group, but stage 1 stores everyone as noHarmo/patient, so both are rewritten here.
"""
import csv
import glob
import os
import sys

import h5py

parts, data, tsv, scans, mode = sys.argv[1:6]
people = {r["participant_id"]: r for r in csv.DictReader(open(tsv, encoding="utf-8-sig"), delimiter="\t")}
t1 = {line.split("\t")[0]: line.split("\t")[1] for line in open(scans)}
rows = {}
for path in sorted(glob.glob(f"{parts}/**/noHarmo_patient_featurematrix.hdf5", recursive=True)):
    with h5py.File(path, "r") as src:
        for sub in src["noHarmo/XT/patient"]:
            # iso08 scans come from the TrioTim, sag111 scans from the Trio; 7 controls had sag111 on the TrioTim
            old = "sag111" in t1[sub] and people[sub]["group"] == "fcd"
            code = "noHarmo" if mode == "noharmo" else ("HTRIO" if old else "HTRIOTIM")
            group = "patient" if people[sub]["group"] == "fcd" else "control"
            out = f"{data}/output/preprocessed_surf_data/MELD_{code}/{code}_{group}_featurematrix.hdf5"
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with h5py.File(out, "a") as dst:
                src.copy(f"noHarmo/XT/patient/{sub}", dst.require_group(f"{code}/XT/{group}"), name=sub)
            # ages are published in five-year bands (1 = 1-5 years), so use the middle of the band
            age = 5 * int(people[sub]["age_scan"]) - 2
            sex = {"F": "female", "M": "male"}[people[sub]["sex"]]
            rows.setdefault(code, []).append([sub, code, group, age, sex, "XT"])
if not rows:
    sys.exit("no feature files found")
for code, table in rows.items():
    with open(f"{data}/demographics_{code}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ID", "Harmo code", "Group", "Age at preoperative", "Sex", "Scanner"])
        w.writerows(table)
    with open(f"{data}/list_{code}.txt", "w") as f:
        f.write("".join(r[0] + "\n" for r in table))
    print(code, len(table), "people,", sum(r[2] == "patient" for r in table), "patients")
