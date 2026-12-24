"""Join frozen contact scores with onset labels and outcomes. Usage: evaluate.py FEAT SIM BIPOLAR OPENSOURCE participants.tsv OUT"""
import sys, glob, os, json, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import rankdata, hypergeom
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

feat, sim, bip, opn, ptsv, out = sys.argv[1:7]; os.makedirs(out, exist_ok=True)
INTER = ["spike_rate", "hfo_rate", "bandpower_z", "node_strength", "source_sink", "fragility_inter", "bistable", "theta"]
ICTAL = ["fragility_ictal", "ei", "hf_rise"]; B = 2000
# Added after the first look at results: bipolar montage, and released third-party code.
EXTRA = ["bandpower_z_bipolar", "hfo_open", "ei_open", "fragility_open"]
P = pd.read_csv(ptsv, sep="\t"); P.participant_id = P.participant_id.str.strip(); P = P.set_index("participant_id")


def auc(score, y):
    y = np.asarray(y, bool); ok = np.isfinite(score); score, y = np.asarray(score)[ok], y[ok]
    n1, n0 = y.sum(), (~y).sum()
    return np.nan if min(n1, n0) == 0 else (rankdata(score)[y].sum() - n1 * (n1 + 1) / 2) / n1 / n0


D = {}
for f in sorted(glob.glob(f"{feat}/*.npz")):
    s = os.path.basename(f)[:-4]; d = dict(np.load(f)); g = f"{sim}/{s}.npz"
    if os.path.exists(g): d.update(np.load(g))
    b = f"{bip}/{s}.npz"
    if os.path.exists(b): b = np.load(b); d.update(bp2=b["bp"], xyz2=b["xyz"], pairs=b["pairs"])
    q = f"{opn}/{s}.npz"
    if os.path.exists(q): d.update(np.load(q))
    q = f"{opn}/{s}_0.frag"
    if os.path.exists(q): d["fragility_open"] = np.loadtxt(q)
    if "net" in d: d["node_strength"] = d["net"].sum(1)
    D[s] = d
ids = list(D); Pt = P.loc[ids]; good = (Pt.outcome == "S").to_numpy()
neg = (Pt.lesion_status == "NON-LESIONAL").to_numpy()

# Normative band power map, tested patient left out; contacts mirrored to one hemisphere.
fold = lambda x: np.abs(x * [1, 0, 0]) + x * [0, 1, 1]
def abnormality(bp, xyz, lab):
    """Max absolute z over bands for every site, against healthy-looking sites within 15 mm."""
    ref = {}
    for s, d in D.items():
        if bp in d and Pt.outcome[s] == "S":
            k = ~lab(d) & np.isfinite(d[xyz]).all(1); ref[s] = (fold(d[xyz][k]), d[bp][k])
    for s, d in D.items():
        if bp not in d: continue
        X = np.vstack([v[0] for t, v in ref.items() if t != s]); V = np.vstack([v[1] for t, v in ref.items() if t != s])
        x = fold(d[xyz]); z = np.full(len(x), np.nan)
        for i in np.where(np.isfinite(x).all(1))[0]:
            r = np.linalg.norm(X - x[i], axis=1); k = r < 15
            if k.sum() < 30: k = np.argsort(r)[:30]
            z[i] = np.abs((d[bp][i] - V[k].mean(0)) / V[k].std(0)).max()
        yield d, z
inv = lambda d: d["soz"] | d["res"]
for d, z in abnormality("bp", "xyz", inv): d["bandpower_z"] = z
for d, z in list(abnormality("bp2", "xyz2", lambda d: inv(d)[d["pairs"]].any(1))):
    v = [z[(d["pairs"] == i).any(1)] for i in range(len(d["soz"]))]
    d["bandpower_z_bipolar"] = np.array([np.nanmean(q) if np.isfinite(q).any() else np.nan for q in v])

# Combined models. Rank average is untrained. The logistic model learns onset contacts, patient left out.
rk = lambda v: pd.Series(v).rank(pct=True).fillna(.5).to_numpy()
BASE = [m for m in INTER if m not in ("theta",)]
def mat(d, ms): return np.stack([rk(d[m]) if m in d else np.full(len(d["soz"]), .5) for m in ms], 1)
for name, ms in [("rank_mean_inter", BASE), ("rank_mean_ictal", ICTAL)]:
    for d in D.values():
        if any(m in d for m in ms): d[name] = mat(d, ms).mean(1)
M = {s: mat(d, BASE) for s, d in D.items() if "bp" in d}
for s in M:
    tr = [t for t in M if t != s and D[t]["soz"].any()]
    X = np.vstack([M[t] for t in tr]); y = np.concatenate([D[t]["soz"] for t in tr])
    w = np.concatenate([np.where(D[t]["soz"], .5 / D[t]["soz"].sum(), .5 / (~D[t]["soz"]).sum()) for t in tr])
    D[s]["learned_inter"] = LogisticRegression(C=1.0).fit(X, y, sample_weight=w * len(y) / w.sum()).decision_function(M[s])
MODELS = INTER + ["rank_mean_inter", "learned_inter"] + ICTAL + ["rank_mean_ictal"] + EXTRA

rng = np.random.default_rng(0); boots = rng.integers(0, len(ids), (B, len(ids)))
def ci(v, mask):
    v = np.where(mask, v, np.nan); b = np.nanmean(v[boots], 1); return [np.nanmean(v), *np.nanpercentile(b, [2.5, 97.5])]

loc, rows, Asoz, Drs = [], [], {}, {}
for m in MODELS:
    a, t3, ch, tr, dr = (np.full(len(ids), np.nan) for _ in range(5))
    for i, s in enumerate(ids):
        d = D[s]
        if m not in d: continue
        v, so, re = d[m].astype(float), d["soz"], d["res"]; a[i] = auc(v, so); dr[i] = auc(v, re)
        ok = np.isfinite(v)
        if so.any() and np.isfinite(a[i]):
            top = np.argsort(-np.where(ok, v, -np.inf), kind="stable")[:3]; t3[i] = so[top].any()
            ch[i] = 1 - hypergeom.pmf(0, ok.sum(), so[ok].sum(), 3)
    Asoz[m], Drs[m] = a, dr
    for g, k in [("all", np.ones(len(ids), bool)), ("mri_negative", neg), ("mri_positive", (Pt.lesion_status == "LESIONAL").to_numpy()), ("mri_negative_seizure_free", neg & good)]:
        r = ci(a, k); t = ci(t3, k)
        loc.append(dict(model=m, group=g, n=int((np.isfinite(a) & k).sum()), auroc=r[0], lo=r[1], hi=r[2],
                        top3=t[0], top3_lo=t[1], top3_hi=t[2], top3_chance=np.nanmean(np.where(k, ch, np.nan))))
    r = ci(dr, good); loc.append(dict(model=m, group="treated_tissue_in_seizure_free", n=int((np.isfinite(dr) & good).sum()), auroc=r[0], lo=r[1], hi=r[2]))
loc = pd.DataFrame(loc); loc.to_csv(f"{out}/localisation.csv", index=False)

# Paired differences between the best interictal model and each other one is descriptive.
pair = []
for g, k in [("all", np.ones(len(ids), bool)), ("mri_negative", neg)]:
    L = loc[(loc.group == g) & ~loc.model.isin(["theta"])]
    for fam in (INTER, ICTAL):
        best = L[L.model.isin(fam)].sort_values("auroc").model.iloc[-1]
        for m in MODELS:
            if m != best: r = ci(Asoz[best] - Asoz[m], k); pair.append(dict(group=g, best=best, other=m, diff=r[0], lo=r[1], hi=r[2]))
pd.DataFrame(pair).to_csv(f"{out}/localisation_paired.csv", index=False)

# Outcome
S = {f"drs_{m}": Drs[m] for m in MODELS}
get = lambda k: np.array([D[s][k] if k in D[s] else np.nan for s in ids], object)
S["bistable_removal"] = np.array([np.nan if "esc" not in D[s] else D[s]["esc"][0] - D[s]["esc"][1:].mean() for s in ids])
S["theta_removal"] = np.array([np.nan if "bni" not in D[s] else D[s]["bni"][1:].mean() - D[s]["bni"][0] for s in ids])
S["share_of_onset_treated"] = np.array([(d["soz"] & d["res"]).sum() / d["soz"].sum() if d["soz"].any() else np.nan for d in D.values()])
S["n_treated_contacts"] = np.array([d["res"].sum() for d in D.values()], float)
XC = np.stack([Pt.lesion_status == "LESIONAL", Pt.therapy == "RESECTION", Pt.target.isin(["TEMPORAL", "MTL"]), Pt.implant == "SEEG",
               np.log1p(Pt.age - Pt.age_onset)], 1).astype(float)
def loo(X):
    # Repeated stratified 5-fold averaged over repeats: leave-one-out predictions are biased against AUROC.
    from sklearn.model_selection import RepeatedStratifiedKFold
    p = np.zeros(len(X))
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=50, random_state=0)
    for tr, te in cv.split(X, good):
        p[te] += make_pipeline(StandardScaler(), LogisticRegression(C=.1)).fit(X[tr], good[tr]).decision_function(X[te])
    return p
S["clinical_model_cv"] = loo(XC)
S["lesion_on_mri"] = XC[:, 0]
def oci(v, k):
    f = lambda ix: auc(v[ix], good[ix]); ix = np.where(k)[0]; b = [f(rng.choice(ix, len(ix))) for _ in range(B)]
    return [f(ix), *np.nanpercentile(b, [2.5, 97.5])]
o = []
for k, v in S.items():
    for g, msk in [("all", np.ones(len(ids), bool)), ("mri_negative", neg)]:
        if k == "lesion_on_mri" and g != "all": continue
        r = oci(v, msk); q = msk & np.isfinite(v)
        o.append(dict(score=k, group=g, n=int(q.sum()), n_free=int((q & good).sum()), auroc=r[0], lo=r[1], hi=r[2]))
pd.DataFrame(o).to_csv(f"{out}/outcome.csv", index=False)

pp = pd.DataFrame({f"auroc_onset_{m}": v for m, v in Asoz.items()} | S, index=ids)
pp.insert(0, "outcome", Pt.outcome); pp.insert(1, "lesion_status", Pt.lesion_status); pp.to_csv(f"{out}/per_patient.csv")
json.dump(dict(patients=len(ids), contacts=int(sum(len(d["soz"]) for d in D.values())), seizures=int(sum(d["nsz"] for d in D.values())),
               seizure_free=int(good.sum()), mri_negative=int(neg.sum()), mri_negative_free=int((neg & good).sum())), open(f"{out}/summary.json", "w"), indent=1)
pd.set_option("display.width", 200)
print(open(f"{out}/summary.json").read()); print(loc.round(3).to_string()); print(pd.DataFrame(o).round(3).to_string()); print(pd.DataFrame(pair).round(3).to_string())
