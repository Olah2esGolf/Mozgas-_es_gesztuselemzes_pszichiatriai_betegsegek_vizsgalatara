"""A simítók és az új config-mezők tesztjei."""
import json

import numpy as np
import pytest

from mozgas import smoothing
from mozgas.config import CleanConfig
from mozgas.skeleton import BODY

FPS = 30.0
T = np.arange(3000) / FPS


def _gain(y, x):
    return np.std(y[300:-300]) / np.std(x[300:-300])


def _sine(f):
    return (0.005 * np.sin(2 * np.pi * f * T))[:, None, None] * np.ones((1, 2, 3))


@pytest.mark.parametrize("method, params", [
    ("butter", {"CUTOFF_HZ": 6.0}), ("savgol", {"SG_WINDOW": 9, "SG_ORDER": 2}), ("median", {"MEDIAN_WIN": 5}),
    ("oneeuro", {"ONEEURO_MIN_CUTOFF": 3.0, "ONEEURO_BETA": 10.0}), ("kalman", {"KALMAN_Q": 1.0})])
def test_smoothers_pass_slow_and_damp_fast(method, params):
    cfg = CleanConfig(SMOOTH_METHOD=method, **params)
    joints = BODY[:2]
    slow = smoothing.smooth_points(_sine(0.5), method, cfg, FPS, joints)
    noise = np.random.default_rng(0).standard_normal((len(T), 2, 3)) * 0.003
    out_noise = smoothing.smooth_points(noise, method, cfg, FPS, joints)
    assert _gain(slow, _sine(0.5)) > 0.95                      # a lassú mozgás megmarad
    assert np.std(out_noise) < 0.8 * np.std(noise)            # a fehér zaj csökken


def test_kalman_frequency_response():
    x = _sine(12.0)[:, :1, :1]
    assert _gain(smoothing.kalman_rts(x, FPS, 1.0, 0.002 ** 2), x) < 0.4
    assert _gain(smoothing.kalman_rts(x, FPS, 1000.0, 0.002 ** 2), x) > 0.95
    const = np.full((200, 1), 0.3)
    np.testing.assert_allclose(smoothing.kalman_rts(const, FPS, 10.0, 0.002 ** 2), const, atol=1e-9)


def test_none_is_identity_and_unknown_raises():
    x = _sine(4.0)
    np.testing.assert_array_equal(smoothing.smooth_points(x, "none", CleanConfig(), FPS, BODY[:2]), x)
    with pytest.raises(ValueError):
        smoothing.smooth_points(x, "valami", CleanConfig(), FPS, BODY[:2])


def test_method_of_keeps_old_cutoff_rule():
    assert smoothing.method_of(CleanConfig()) == "none"
    assert smoothing.method_of(CleanConfig(CUTOFF_HZ=6.0)) == "butter"
    assert smoothing.method_of(CleanConfig(SMOOTH_METHOD="kalman")) == "kalman"


def test_config_json_comments(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"_indoklas": "megjegyzés", "HAMPEL_WIN": 11}), encoding="utf-8")
    assert CleanConfig.from_json(p) == CleanConfig(HAMPEL_WIN=11)


def test_measurement_sigma_by_group():
    from mozgas.skeleton import KP
    s = smoothing.measurement_sigma_m([KP["left_wrist"], KP["nose"]])
    np.testing.assert_allclose(s * 1000, [smoothing.NOISE_MM["csukló"], smoothing.NOISE_MM["fej"]])
