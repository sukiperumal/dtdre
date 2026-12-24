"""Released third-party implementations on the same clips. Their code is read from a local clone, not copied here.
  EI:  github.com/allucas/IEEG_EI (compute_ei_index)
  HFO: github.com/mne-tools/mne-hfo (RMSDetector, package defaults, 80 Hz to 240 Hz or 0.45 fs)
  Fragility: github.com/Jiefei-Wang/EZFragility, run by ezfragility.R on the windows written here.
Usage: opensource.py EXT_DIR FEAT_DIR META_DIR OUT_DIR SUBJECT..."""
import ast, sys, os, glob, io, time, contextlib, warnings
import numpy as np, pandas as pd
from scipy import signal
from scipy.signal import convolve2d
warnings.filterwarnings("ignore")
from features import load, clean, rank
from mne_hfo import RMSDetector
from sklearn.utils import check_array
# mne-hfo calls a method that recent scikit-learn removed; this restores it without changing the detector.
RMSDetector._validate_data = lambda self, X, dtype=None: check_array(X, dtype=dtype)

ext, feat, meta, out = sys.argv[1:5]
tree = ast.parse(open(f"{ext}/IEEG_EI/ei_main_gui.py").read())
want = {"compute_hfer", "determine_threshold_onset", "compute_ei_index", "get_ei_from_data"}
NS = dict(np=np, signal=signal, convolve2d=convolve2d)
exec(compile(ast.Module([n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in want], []), "ei", "exec"), NS)

for s in sys.argv[5:]:
    if os.path.exists(f"{out}/{s}.npz"): continue
    t0 = time.time(); names = [str(n) for n in np.load(f"{feat}/{s}.npz")["names"]]
    d = f"{meta}/{s}/ses-presurgery/ieeg/"; R = {}; E = []; k = 0
    key = lambda f: "ds004100/" + os.path.relpath(f, meta).replace("channels.tsv", "ieeg.edf")
    for f in sorted(glob.glob(d + "*task-ictal*channels.tsv")):
        ev = pd.read_csv(f.replace("channels.tsv", "events.tsv"), sep="\t", encoding="utf-8-sig")
        on = ev.onset[ev.trial_type.str.contains("onset")]; off = ev.onset[ev.trial_type.str.contains("offset")]
        if not len(on): continue
        on = float(on.iloc[0]); dur = float(off.iloc[0]) - on if len(off) else 60.
        x, sf, st = load(key(f), on - 70, on + 35, names); pre = on - st
        if pre < 30 or x.shape[1] / sf - pre < 11: continue
        x = clean(x, sf); i = lambda t: int((pre + t) * sf)
        with contextlib.redirect_stdout(io.StringIO()):
            e = NS["get_ei_from_data"](x.T, sf, (max(0, i(-60)), i(-10)), (i(-10), min(x.shape[1], i(30))))
        E.append(rank(np.nan_to_num(e)))
        if k < 2:
            w = x[:, i(-10):i(max(.05 * dur, .5))].astype("<f8")
            with open(f"{out}/{s}_{k}.bin", "wb") as h: np.array([*w.shape, sf], "<f8").tofile(h); w.T.tofile(h)
            k += 1
    if E: R["ei_open"] = np.mean(E, 0)
    f = [f for f in sorted(glob.glob(d + "*task-interictal*channels.tsv"))][:1]
    if f:
        x, sf, _ = load(key(f[0]), 0, 300, names)
        if sf >= 400:
            x = clean(x, sf); det = RMSDetector(sfreq=sf, filter_band=(80, min(240, .45 * sf)), n_jobs=1)
            with contextlib.redirect_stdout(io.StringIO()):
                import mne
                raw = mne.io.RawArray(x * 1e-6, mne.create_info([str(j) for j in range(len(x))], sf, "seeg"), verbose=False)
                det.fit(raw)
            n = pd.Series([c for a in det.chs_hfos_.ch_names for c in a]).value_counts()
            R["hfo_open"] = np.array([n.get(str(j), 0) for j in range(len(x))], float)
    np.savez(f"{out}/{s}.npz", **R); print(s, len(names), {a: round(float(np.max(b)), 2) for a, b in R.items()}, round(time.time() - t0), "s", flush=True)
