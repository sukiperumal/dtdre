"""Compare MELD Graph clusters with the expert lesion masks, one CSV row per person.

usage: score.py REPORTS MASKS OUT.csv SUBJECT...
REPORTS/<sub>/predictions/vol_native/{lh,rh}.prediction.nii.gz come from the software; MASKS/<sub>*_roi.nii.gz
are the expert masks. Both carry scanner coordinates, so they are compared in millimetres.
Detected (as in the paper): a cluster overlaps the mask or lies within 20 mm of it.
"""
import csv
import glob
import sys

import nibabel as nb
import numpy as np
from scipy.spatial import cKDTree

reports, masks, out = sys.argv[1:4]


def points(index, affine):
    return nb.affines.apply_affine(affine, np.argwhere(index))


rows = []
for sub in sys.argv[4:]:
    clusters = []
    for hemi in ("lh", "rh"):
        img = nb.load(f"{reports}/{sub}/predictions/vol_native/{hemi}.prediction.nii.gz")
        lab = np.squeeze(np.asarray(img.dataobj)).round().astype(int)
        # the software marks the most salient part of cluster k as 100 * k, so fold it back into the cluster
        lab = np.where(lab >= 100, lab // 100, lab)
        clusters += [(hemi, points(lab == k, img.affine)) for k in np.unique(lab[lab > 0])]
    found = glob.glob(f"{masks}/{sub}*_roi.nii.gz")
    distances, overlap = [], False
    if found:
        roi = nb.load(found[0])
        m = np.squeeze(np.asarray(roi.dataobj)) > 0.5
        lesion = cKDTree(points(m, roi.affine))
        inverse = np.linalg.inv(roi.affine)
        for _, p in clusters:
            distances.append(lesion.query(p)[0].min())
            v = np.rint(nb.affines.apply_affine(inverse, p)).astype(int)
            v = v[((v >= 0) & (v < m.shape)).all(1)]
            overlap |= bool(m[tuple(v.T)].any())
    rows.append([sub, len(clusters), int(bool(found)), int(overlap), f"{min(distances):.1f}" if distances else "",
                 sum(d > 20 for d in distances)])
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["sub", "clusters", "has_mask", "overlap", "nearest_mm", "clusters_beyond_20mm"])
    w.writerows(rows)
