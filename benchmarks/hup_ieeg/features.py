"""Per-patient contact scores from ds004100. Usage: features.py OUT_DIR META_DIR SUBJECT..."""
import os, sys, glob, re, json, tempfile, urllib.request, time, warnings
import numpy as np, pandas as pd, mne
from scipy import signal
warnings.filterwarnings("ignore"); mne.set_log_level("ERROR")
S3 = "https://s3.amazonaws.com/openneuro.org/"
BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 80)]


def load(key, tmin, tmax, good):
    with tempfile.NamedTemporaryFile(suffix=".edf") as f:
        urllib.request.urlretrieve(S3 + key, f.name)
        raw = mne.io.read_raw_edf(f.name, preload=False)
        tmax = min(tmax, raw.times[-1]); tmin = max(0, tmin)
        idx = [raw.ch_names.index(c) for c in good]
        sf = raw.info["sfreq"]
        x = raw.get_data(picks=idx, start=int(tmin * sf), stop=int(tmax * sf)) * 1e6
    if sf > 600:
        q = int(round(sf / 512)); x = signal.decimate(x, q, ftype="fir", axis=1); sf /= q
    return np.nan_to_num(x), sf, tmin


def bp(x, lo, hi, sf):
    hi = min(hi, 0.48 * sf)
    return signal.sosfiltfilt(signal.butter(4, [lo, hi], "band", fs=sf, output="sos"), x, axis=1)


def clean(x, sf):
    for f in (60, 120, 180, 240):
        if f < 0.47 * sf:
            b, a = signal.iirnotch(f, f / 2, sf); x = signal.filtfilt(b, a, x, axis=1)
    return bp(x - np.median(x, 0), 0.5, 1e9, sf)


def spikes(x, sf):
    e = np.abs(signal.hilbert(bp(x, 10, 60, sf), axis=1)) + 1e-9
    w = int(5 * sf); n = 0
    out = np.zeros(len(x))
    for s in range(0, e.shape[1] - w + 1, w):
        seg = e[:, s:s + w]; l = np.log(seg); m, sd = l.mean(1), l.std(1)
        th = 3.65 * (np.exp(m - sd ** 2) + np.exp(m))
        for c in range(len(x)):
            out[c] += len(signal.find_peaks(seg[c], height=th[c], distance=int(.12 * sf))[0])
        n += 1
    return out / (n * 5 / 60)


def hfo(x, sf):
    y = bp(x, 80, min(240, .45 * sf), sf); k = max(2, int(round(.003 * sf)))
    r = np.sqrt(signal.lfilter(np.ones(k) / k, 1, y ** 2, axis=1))
    out = np.zeros(len(x))
    for c in range(len(x)):
        on = np.r_[0, r[c] > r[c].mean() + 5 * r[c].std(), 0].astype(int)
        d = np.diff(on); a, b = np.where(d == 1)[0], np.where(d == -1)[0]
        pk = np.abs(y[c]); th = pk.mean() + 3 * pk.std()
        last = -1e9
        for s, t in zip(a, b):
            if t - s < .006 * sf or s - last < .01 * sf: continue
            s0, t0 = max(0, s - int(.01 * sf)), t + int(.01 * sf)
            if len(signal.find_peaks(pk[s0:t0], height=th)[0]) >= 6: out[c] += 1; last = t
    return out / (x.shape[1] / sf / 60)


def relpower(x, sf):
    f, p = signal.welch(x, sf, "hamming", int(2 * sf), int(sf), axis=1)
    b = np.stack([p[:, (f >= l) & (f < h)].sum(1) for l, h in BANDS], 1)
    return b / b.sum(1, keepdims=True)


def corrnet(x, sf):
    y = bp(x, 1, 70, sf); w = int(sf); C = 0; n = 0
    for s in range(0, y.shape[1] - w + 1, w // 2):
        C = C + np.nan_to_num(np.corrcoef(y[:, s:s + w])); n += 1
    C = np.clip(C / n, 0, None); np.fill_diagonal(C, 0); return C


def var1(w, reg=1e-4):
    a, b = w[:, :-1], w[:, 1:]
    G = a @ a.T
    return np.linalg.solve(G + reg * np.eye(len(G)), a @ b.T).T


def fragility(A, r=1.5, nang=24):
    """Smallest 2-norm column perturbation putting an eigenvalue on |z| = r."""
    n = len(A); mu, V = np.linalg.eig(A); Vi = np.linalg.inv(V); best = np.full(n, np.inf)
    for t in np.linspace(0, np.pi, nang):
        R = (V / (mu - r * np.exp(1j * t))) @ Vi
        a, b = R.imag, R.real                      # want R_i. g = -1
        aa, bb, ab = (a * a).sum(1), (b * b).sum(1), (a * b).sum(1)
        det = aa * bb - ab ** 2
        with np.errstate(all="ignore"):
            v = np.where(aa > 1e-10 * bb, aa / det, 1 / bb)
        v = np.where(np.isfinite(v) & (v > 0), v, np.inf)
        best = np.minimum(best, np.sqrt(v))
    return best


def fragmap(x, sf, step):
    w = int(.25 * sf); out = []
    for s in range(0, x.shape[1] - w + 1, int(step * sf)):
        g = fragility(var1(x[:, s:s + w]))
        if np.isfinite(g).all(): out.append((g.max() - g) / g.max())
    return np.mean(out, 0)


def source_sink(x, sf):
    w = int(.5 * sf)
    A = np.mean([var1(x[:, s:s + w]) for s in range(0, x.shape[1] - w + 1, w)], 0)
    A = np.abs(A); np.fill_diagonal(A, 0); n = len(A)
    rr = (A.sum(1).argsort().argsort() + 1) / n; cr = (A.sum(0).argsort().argsort() + 1) / n
    sink = np.sqrt(2) - np.hypot(rr - 1, cr - 1 / n); src = np.sqrt(2) - np.hypot(rr - 1 / n, cr - 1)
    m = lambda v: v / v.max()
    return m(sink) * m(A @ src) * m(A @ sink)


def ei(x, sf, t0):
    """x starts t0 seconds before the marked onset. Bartolomei 2008, tau = 1 s, H = 5 s."""
    w, st = int(sf), int(.25 * sf)
    f, t, P = signal.spectrogram(x, sf, "hann", w, w - st, axis=1)
    g = lambda l, h: P[:, (f >= l) & (f < h)].sum(1)
    er = (g(12.4, 97)) / (g(3.5, 12.4) + 1e-12); t = t - t0
    base = er[:, (t < -10)].mean(1, keepdims=True); er = er / base
    k = (t >= -5) & (t <= 30); er, t = er[:, k], t[k]
    det = np.full(len(x), np.nan)
    for c in range(len(x)):
        e = er[c]; m = np.cumsum(e) / np.arange(1, len(e) + 1)
        U = np.cumsum(e - m - .5); mn = np.minimum.accumulate(U)
        h = np.where(U - mn > 5)[0]
        if len(h): det[c] = t[np.argmin(U[:h[0] + 1])]
    if np.isnan(det).all(): return np.zeros(len(x))
    n0 = np.nanmin(det); out = np.zeros(len(x))
    for c in np.where(~np.isnan(det))[0]:
        k = (t >= det[c]) & (t < det[c] + 5); out[c] = er[c, k].sum() / (det[c] - n0 + 1)
    return out / out.max()


def hf_rise(x, sf, t0):
    y = bp(x, 60, 100, sf) ** 2; t = np.arange(x.shape[1]) / sf - t0
    return np.log(y[:, (t >= 0) & (t < 10)].mean(1)) - np.log(y[:, (t < -10)].mean(1))


def rank(v): return pd.Series(v).rank().to_numpy() / len(v)


def subject(s, meta, out):
    t0 = time.time(); d = f"{meta}/{s}/ses-presurgery/ieeg/"
    ch = {f: pd.read_csv(f, sep="\t") for f in sorted(glob.glob(d + "*channels.tsv"))}
    if not ch: return
    good = None
    for c in ch.values():
        g = set(c.name[(c.status == "good") & c.type.isin(["ECOG", "SEEG"])]); good = g if good is None else good & g
    first = next(iter(ch.values())); good = [c for c in first.name if c in good]
    inter = [f for f in ch if "task-interictal" in f][:2]; ict = [f for f in ch if "task-ictal" in f]
    key = lambda f: "ds004100/" + os.path.relpath(f, meta).replace("channels.tsv", "ieeg.edf")
    clips = [load(key(f), 0, 300, good)[:2] for f in inter]
    if not clips:  # one patient has seizures only: judge contact quality on the first seizure clip
        clips_q = [load(key(ict[0]), 0, 60, good)[:2]]
    amp = np.median([x.std(1) for x, _ in clips or clips_q], 0); med = np.median(amp[amp > 0])
    keep = (amp > .1 * med) & (amp < 10 * med)
    good = [c for c, k in zip(good, keep) if k]; F = {}; acc = {}
    def add(k, v): acc.setdefault(k, []).append(np.asarray(v))
    for x, sf in clips:
        x = clean(x[keep], sf)
        add("spike_rate", spikes(x, sf)); add("bp", relpower(x, sf)); add("net", corrnet(x, sf))
        if sf >= 400: add("hfo_rate", hfo(x, sf))
        add("source_sink", source_sink(x, sf)); add("fragility_inter", fragmap(x, sf, 1.0))
    nsz = 0
    for f in ict:
        ev = pd.read_csv(f.replace("channels.tsv", "events.tsv"), sep="\t", encoding="utf-8-sig")
        on = ev.onset[ev.trial_type.str.contains("onset")]; off = ev.onset[ev.trial_type.str.contains("offset")]
        if not len(on): continue
        on = float(on.iloc[0]); dur = float(off.iloc[0]) - on if len(off) else 60.
        x, sf, st = load(key(f), on - 120, on + max(35, min(dur, 120)), good)
        pre = on - st
        if pre < 30 or x.shape[1] / sf - pre < 11 or (x.std(1) == 0).any(): continue
        x = clean(x, sf); a = int((pre - 10) * sf); b = int((pre + max(.05 * dur, .5)) * sf)
        add("fragility_ictal", rank(fragmap(x[:, a:b], sf, .125)))
        add("ei", rank(ei(x, sf, pre))); add("hf_rise", rank(hf_rise(x, sf, pre))); nsz += 1
    F = {k: np.mean(v, 0) for k, v in acc.items()}
    lab = first.set_index("name").loc[good].status_description.fillna("")
    el = pd.read_csv(glob.glob(d + "*electrodes.tsv")[0], sep="\t", encoding="utf-8-sig").drop_duplicates("name").set_index("name")
    xyz = el.reindex(good)[["x", "y", "z"]].astype(float).to_numpy()
    np.savez(f"{out}/{s}.npz", names=np.array(good), soz=lab.str.contains("soz").to_numpy(),
             res=lab.str.contains("resect").to_numpy(), xyz=xyz, nsz=nsz, ninter=len(inter), **F)
    print(s, len(good), "contacts", nsz, "seizures", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    out, meta = sys.argv[1:3]
    for s in sys.argv[3:]:
        if os.path.exists(f"{out}/{s}.npz"): continue
        try: subject(s, meta, out)
        except Exception as e: print("FAILED", s, type(e).__name__, e, flush=True)
