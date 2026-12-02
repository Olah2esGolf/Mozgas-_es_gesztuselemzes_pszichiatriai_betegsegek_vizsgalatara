"""A zajbecslők ellenőrzése szintetikus jeleken (ismert σ), és egy füstteszt valódi felvételen."""
import numpy as np
import pytest

from mozgas import io, noise
from mozgas.cleaning import iter_clean
from mozgas.config import RANDOM_SEED

from _pelda import B, needs

FPS, T, SIGMA = 30.0, 6000, 3.0


def _signal(noise_part):
    # lassú (0,1 Hz, 20 mm) mozgás + zaj; (T, 1, 3) [mm]; a sebesség < 2 cm/s, tehát kvázi-statikus
    t = np.arange(T) / FPS
    slow = 20 * np.sin(2 * np.pi * 0.1 * t)[:, None, None] * np.array([1.0, 0.5, 0.2])
    return slow + noise_part


def _ar1(rng, rho, shape):
    e = rng.standard_normal(shape) * SIGMA * np.sqrt(1 - rho ** 2)
    x = np.zeros(shape)
    x[0] = rng.standard_normal(shape[1:]) * SIGMA
    for i in range(1, shape[0]):
        x[i] = rho * x[i - 1] + e[i]
    return x


def _estimate(x):
    rng = np.random.default_rng(RANDOM_SEED)
    segs = [(0, len(x))]
    xs = noise.smooth_segments(x, segs, FPS)
    m = noise.quasi_static_mask(xs, segs, FPS)
    rms, _ = noise.masked_rms(x - xs, m, 1)
    null = noise.white_null(x.shape, segs, {0: m}, FPS, rng)[0]
    acf = noise.residual_acf(x - xs, m)
    sig_q, _ = noise.diff2_sigma_masked(x, m)
    return {"mask": m, "diff2": noise.diff2_sigma(x, segs)[0], "kvazistat": rms / null[0],
            "acf": acf, "acf_null": null[1], "korr": noise.corrected_diff2(sig_q, acf, null[1]),
            "psd": noise.psd_to_sigma(noise.welch_floor(x, segs, FPS)[0], FPS)}


@pytest.fixture(scope="module")
def white():
    return _estimate(_signal(np.random.default_rng(1).standard_normal((T, 1, 3)) * SIGMA))


@pytest.fixture(scope="module")
def ar1():
    return _estimate(_signal(_ar1(np.random.default_rng(2), 0.6, (T, 1, 3))))


def test_white_noise_estimators(white):
    assert white["mask"].mean() > 0.9                                   # a lassú mozgás kvázi-statikus
    for key in ("diff2", "kvazistat", "korr", "psd"):
        np.testing.assert_allclose(white[key], SIGMA, rtol=0.05, err_msg=key)


def test_white_noise_acf_matches_null(white):
    np.testing.assert_allclose(white["acf"], white["acf_null"], atol=0.04)


def test_correlated_noise(ar1):
    # AR(1), ρ = 0,6: a fehér zajt feltételező Δ² erősen alábecsül, a korrigált visszaadja a σ-t
    assert np.all(ar1["diff2"] < 0.7 * SIGMA)
    assert np.all(ar1["acf"][..., 0] - ar1["acf_null"][..., 0] > 0.4)
    np.testing.assert_allclose(ar1["korr"], SIGMA, rtol=0.12)


def test_differences_do_not_cross_gaps():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((600, 1, 3)) * SIGMA
    ok = np.ones(600, dtype=bool)
    ok[290:310] = False
    y = x.copy()
    y[290:310] += 1000                                                  # ugrás a kiesésben
    segs = noise.ok_segments(ok)
    np.testing.assert_allclose(noise.diff2_sigma(x, segs)[0], noise.diff2_sigma(y, segs)[0])


def test_sideness():
    kp = np.zeros((2, 70, 3))
    kp[:, 5] = [[0.2, 0, 0], [0, 0, 0.2]]                               # bal váll: szemből, ill. profilból
    np.testing.assert_allclose(noise.body_sideness(kp), [0, 1])


@needs(f"{B}_3")
def test_recording_smoke():
    rec = next(iter_clean([f"{B}_3"]))
    rows, acf_rows = noise.recording_noise(rec)
    import pandas as pd
    df = pd.DataFrame(rows)
    q = df[(df.modszer == "kvazistat") & (df.adat == "nyers3d") & (df.izulet == "nose")]
    assert q["ertek"].notna().all() and q["ertek"].between(0.3, 10).all()
    assert len(acf_rows) == len(noise.BODY_NAMES) * 3 * len(noise.LAGS)
    assert len(noise.window_rows(rec)) > 0
