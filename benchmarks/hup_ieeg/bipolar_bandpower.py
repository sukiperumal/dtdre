"""Sensitivity analysis added after the first look at results: relative band power in a bipolar
montage (as in Bernabei 2022), because the common average version scored below chance.
Usage: bipolar_bandpower.py FEAT_DIR META_DIR OUT_DIR SUBJECT..."""
import sys, os, re, glob
import numpy as np
from features import load, relpower, bp

feat, meta, out = sys.argv[1:4]
for s in sys.argv[4:]:
    if os.path.exists(f"{out}/{s}.npz"): continue
    d = np.load(f"{feat}/{s}.npz"); names = [str(n) for n in d["names"]]
    files = [f for f in sorted(glob.glob(f"{meta}/{s}/ses-presurgery/ieeg/*channels.tsv")) if "task-interictal" in f][:2]
    if not files: continue
    lab = [re.search(r"([A-Za-z]+)\s*0*(\d+)(?!.*\d)", n) for n in names]
    pos = {(m[1], int(m[2])): i for i, m in enumerate(lab) if m}
    pairs = np.array([(i, pos[(p, k + 1)]) for (p, k), i in pos.items() if (p, k + 1) in pos])
    P = []
    for f in files:
        x, sf, _ = load("ds004100/" + os.path.relpath(f, meta).replace("channels.tsv", "ieeg.edf"), 0, 300, names)
        P.append(relpower(bp(x[pairs[:, 0]] - x[pairs[:, 1]], .5, 80, sf), sf))
    xyz = (d["xyz"][pairs[:, 0]] + d["xyz"][pairs[:, 1]]) / 2
    np.savez(f"{out}/{s}.npz", pairs=pairs, bp=np.mean(P, 0), xyz=xyz); print(s, len(names), len(pairs), flush=True)
