"""Group results only. usage: summarise.py participants.tsv expected_ids.txt SCORES.csv..."""
import csv
import math
import pathlib
import sys

people = {r["participant_id"]: r for r in csv.DictReader(open(sys.argv[1], encoding="utf-8-sig"), delimiter="\t")}
# patients scanned with the sag111 sequence were on the older Trio, the rest on the TrioTim
scans = pathlib.Path(__file__).with_name("scans.tsv").read_text().splitlines()
older = {line.split("\t")[0] for line in scans if "sag111" in line.split("\t")[1]}
expected = open(sys.argv[2]).read().split()
got = {r["sub"]: r for f in sys.argv[3:] for r in csv.DictReader(open(f))}


def wilson(k, n):
    if not n:
        return "n/a"
    z, p = 1.96, k / n
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    lo, hi = (mid - half) / (1 + z * z / n), (mid + half) / (1 + z * z / n)
    return f"{k}/{n} = {100 * k / n:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"


def near(r):
    return r["nearest_mm"] != "" and float(r["nearest_mm"]) <= 20


ids = [s for s in expected if s in got]
print("scored", len(ids), "of", len(expected), "| failed:", len(expected) - len(ids))
pat = [s for s in ids if people[s]["group"] == "fcd"]
con = [s for s in ids if people[s]["group"] == "hc"]
groups = {
    "all patients": pat,
    "histology confirmed": [s for s in pat if people[s]["histopathology"] in ("IIa", "IIb")],
    "histology confirmed and Engel IA at one year": [
        s for s in pat if people[s]["histopathology"] in ("IIa", "IIb") and people[s]["1year_outcome"] == "IA"],
    "MRI read as normal": [s for s in pat if people[s]["mri_diagnosis"] == "none"],
    "scanned on the older Trio": [s for s in pat if s in older],
    "scanned on the TrioTim": [s for s in pat if s not in older],
}
for name, g in groups.items():
    print(f"{name}: within 20 mm {wilson(sum(near(got[s]) for s in g), len(g))};",
          f"overlap {wilson(sum(got[s]['overlap'] == '1' for s in g), len(g))}")
missing = sum(people[s]["group"] == "fcd" for s in expected) - len(pat)
print("failed patients counted as missed:", wilson(sum(near(got[s]) for s in pat), len(pat) + missing))
print("controls with no cluster:", wilson(sum(got[s]["clusters"] == "0" for s in con), len(con)))
for name, g in (("patients", pat), ("controls", con)):
    if g:
        n = sorted(int(got[s]["clusters"]) for s in g)
        print(f"clusters per person, {name}: median {n[len(n) // 2]}, mean {sum(n) / len(n):.2f}")
