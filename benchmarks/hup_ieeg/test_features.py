"""Known-answer checks for the re-implemented measures."""
import numpy as np
from features import fragility, spikes, hfo, ei, hf_rise, var1


def test_fragility_perturbation_is_minimal_and_reaches_radius():
    rng = np.random.default_rng(0); A = rng.normal(size=(5, 5)) * .2
    got = fragility(A, nang=721)
    # brute force: minimum-norm g with row_i((A-zI)^-1) g = -1 for z on the circle
    want = np.full(5, np.inf)
    for t in np.linspace(0, np.pi, 721):
        z = 1.5 * np.exp(1j * t); R = np.linalg.inv(A - z * np.eye(5))
        for i in range(5):
            B = R[i:i+1].real if abs(R[i].imag).max() < 1e-9 else np.stack([R[i].real, R[i].imag])
            g = np.linalg.lstsq(B, np.array([-1., 0])[:len(B)], rcond=None)[0]
            want[i] = min(want[i], np.linalg.norm(g))
            D = np.zeros((5, 5)); D[:, i] = g
            assert abs(np.linalg.eigvals(A + D) - z).min() < 1e-6
    np.testing.assert_allclose(got, want, rtol=1e-6)


def test_var_recovers_matrix():
    rng = np.random.default_rng(1); A = np.array([[.8, .3], [0, .5]]); x = np.zeros((2, 5000))
    for t in range(4999): x[:, t+1] = A @ x[:, t] + rng.normal(size=2)
    np.testing.assert_allclose(var1(x), A, atol=.05)


def pink(rng, n, m):
    f = np.fft.rfftfreq(m); f[0] = f[1]
    return np.fft.irfft(np.fft.rfft(rng.normal(size=(n, m))) / f ** .5, m)


def test_detectors_and_ictal_scores_find_the_planted_channel():
    sf = 512; rng = np.random.default_rng(2); x = pink(rng, 4, 60 * sf); x /= x.std()
    for k in range(20): x[1, k*3*sf+100:k*3*sf+126] += 15 * np.hanning(26)
    assert spikes(x, sf).argmax() == 1
    t = np.arange(26) / sf
    y = pink(rng, 4, 60 * sf); y /= y.std()
    for k in range(20): y[2, k*3*sf+100:k*3*sf+126] += 6 * np.sin(2*np.pi*150*t)
    assert hfo(y, sf).argmax() == 2
    z = pink(rng, 4, 100 * sf); z /= z.std(); tt = np.arange(40 * sf) / sf
    z[3, 60*sf:] += 2 * np.sin(2*np.pi*70*tt); z[0, 70*sf:] += 2 * np.sin(2*np.pi*70*tt[:30*sf])
    assert ei(z, sf, 60).argmax() == 3 and hf_rise(z, sf, 60).argmax() == 3
