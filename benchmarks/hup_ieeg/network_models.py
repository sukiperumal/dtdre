"""Virtual removal of treated contacts in two published network models.
Usage: network_models.py FEAT_DIR OUT_DIR SUBJECT...
Settings are fixed on the intact network only (no labels, no outcomes)."""
import os, sys, time
import numpy as np

NRAND = 20


def bistable(C, beta, seed=0, reps=100, T=4000, dt=.05, nu=.2, om=20., sd=.1):
    """Sinha 2017. dz = [(nu-1+i om) z + 2 z|z|^2 - z|z|^4 + beta C z] dt + noise.
    Returns mean escape time per node (censored at the horizon T*dt)."""
    rng = np.random.default_rng(seed); n = len(C); C = C.astype(np.float32) * beta
    # In the frame rotating at om the rotation cancels: isotropic noise and linear coupling are unchanged.
    x = np.zeros((n, reps), np.float32); y = x.copy(); esc = np.full((n, reps), T * dt, np.float32)
    thr = 1 - np.sqrt(nu); s = np.float32(sd * np.sqrt(dt)); done = np.zeros((n, reps), bool)
    for t in range(T):
        r2 = x * x + y * y; g = nu - 1 + 2 * r2 - r2 * r2
        cx, cy = C @ x, C @ y
        x = x + dt * (g * x + cx) + s * rng.standard_normal((n, reps), np.float32)
        y = y + dt * (g * y + cy) + s * rng.standard_normal((n, reps), np.float32)
        new = ~done & (r2 > thr); esc[new] = t * dt; done |= new
        if done.all(): break
    return esc.mean(1)


def theta(C, K, seed=0, reps=24, T=8000, dt=.02, I0=-1.2, sd=.6):
    """Goodfellow 2016 / Lopes 2017 theta model. Fraction of time each node is spiking."""
    rng = np.random.default_rng(seed); n = len(C); C = C.astype(np.float32) * (K / n)
    ths = -np.arccos((1 + I0) / (1 - I0)); th = np.full((n, reps), ths, np.float32)
    act = np.zeros(n); rec = np.zeros((n, reps)); s = sd / np.sqrt(dt)
    for t in range(T):
        I = I0 + s * rng.standard_normal((n, reps), np.float32) + C @ (1 - np.cos(th - ths))
        c = np.cos(th); th = th + dt * ((1 - c) + (1 + c) * I)
        th = (th + np.pi) % (2 * np.pi) - np.pi
        rec[(1 - np.cos(th - ths)) > 1] = 1.0 / dt       # in seizure state until 1 time unit after last spike
        if t >= T // 5: act += (rec > 0).mean(1)
        rec -= 1
    return act / (T - T // 5)


def bisect(f, target, lo, hi, it=9):
    for _ in range(it):
        m = np.sqrt(lo * hi); lo, hi = (m, hi) if f(m) < target else (lo, m)
    return np.sqrt(lo * hi)


def main(feat, out, s):
    t0 = time.time(); d = np.load(f"{feat}/{s}.npz")
    if "net" not in d: return print(s, "no interictal clip")
    C = d["net"]; res = d["res"]; n = len(C)
    # Global settings: half the horizon to escape; half the time in seizure state.
    top = np.linalg.eigvalsh(C)[-1]
    beta = bisect(lambda b: -bistable(C, b, reps=24).mean(), -60., .01 / top, 1.5 / top)
    K = bisect(lambda k: theta(C, k, reps=8, T=4000).mean(), .5, .1, 2000.)
    r = dict(beta=beta, K=K, bistable=-bistable(C, beta), theta=theta(C, K))
    k = int(res.sum())
    if 0 < k < n - 2:
        rng = np.random.default_rng(1)
        # Random removals come from untreated contacts, as in Sinha 2017, when there are enough.
        pool = np.where(~res)[0] if (~res).sum() >= k else np.arange(n)
        sets = [np.where(res)[0]] + [rng.choice(pool, k, replace=False) for _ in range(NRAND)]
        e, b = [], []
        for rm in sets:
            kp = np.setdiff1d(np.arange(n), rm); S = C[np.ix_(kp, kp)]
            e.append(bistable(S, beta, reps=48).mean())
            b.append(theta(S, K * len(kp) / n, reps=8, T=4000).sum() / n)
        r.update(esc=np.array(e), bni=np.array(b), esc0=-r["bistable"].mean(), bni0=r["theta"].mean())
    np.savez(f"{out}/{s}.npz", **r); print(s, n, round(beta * top, 3), round(K, 1), -r["bistable"].mean().round(1), r["theta"].mean().round(2), round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    for s in sys.argv[3:]:
        if not os.path.exists(f"{sys.argv[2]}/{s}.npz"): main(sys.argv[1], sys.argv[2], s)
