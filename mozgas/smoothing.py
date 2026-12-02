"""Simítók a tisztítási lánc 4. lépéséhez: a maszk és az interpoláció után, a fix csonthossz előtt.

Mind (T, J, 3) adatra [m], időben (0. tengely) simít:
- butter:  4. rendű Butterworth, filtfilt (fáziskésés nélkül), CUTOFF_HZ
- savgol:  Savitzky–Golay, SG_WINDOW / SG_ORDER
- median:  futó medián, MEDIAN_WIN
- oneeuro: One Euro filter (Casiez és mtsai, 2012); ok-okozati (csak a múltat használja), ezért késik
- kalman:  Kalman-szűrő + RTS-simító, állandó sebességű modell; a mérési zaj a mért zajszintje
"""
import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, filtfilt, savgol_filter

from .skeleton import JOINT_GROUP, KP_NAMES

METHODS = ("none", "butter", "savgol", "median", "oneeuro", "kalman")

# a mért zajszintje (nyers kp3d, kvázi-statikus, medián a felvételeken; outputs/noise/noise_summary.csv,
# ízületcsoport -> (x, y, z) [mm]; a Kalman-simító mérési zaja
NOISE_MM = {
    "fej": (2.10, 2.28, 3.85), "törzs": (1.46, 1.17, 2.56), "könyök": (1.88, 1.91, 2.99),
    "csukló": (1.66, 2.08, 1.91), "térd": (2.25, 1.68, 3.67), "boka": (1.88, 3.67, 4.81),
    "lábfej": (2.08, 3.29, 4.88),
}


def lowpass(x, cutoff_hz, fps):
    # 4. rendű Butterworth, filtfilt: előre és hátra is lefut, így nincs fáziskésés
    b, a = butter(4, cutoff_hz / (fps / 2))
    return filtfilt(b, a, x, axis=0)


def measurement_sigma_m(joints):
    # a pontok (70-es indexek) mérési zaja tengelyenként [m], (J, 3)
    return np.array([NOISE_MM[JOINT_GROUP[KP_NAMES[j]]] for j in joints]) / 1000


def one_euro(x, fps, min_cutoff=1.0, beta=10.0, d_cutoff=1.0):
    """One Euro filter koordinátánként: a vágási frekvencia a (simított) sebességgel nő, így nyugalomban
    erősen simít, gyors mozgásnál kevésbé késik. Ok-okozati szűrő."""
    x = np.asarray(x, dtype=float)
    te = 1.0 / fps

    def alpha(fc):
        tau = 1.0 / (2 * np.pi * fc)
        return 1.0 / (1.0 + tau / te)

    out = np.empty_like(x)
    out[0] = x_hat = x[0]
    dx_hat = np.zeros_like(x[0])
    a_d = alpha(d_cutoff)
    for t in range(1, len(x)):
        dx = (x[t] - x_hat) * fps
        dx_hat = a_d * dx + (1 - a_d) * dx_hat
        a = alpha(min_cutoff + beta * np.abs(dx_hat))
        x_hat = a * x[t] + (1 - a) * x_hat
        out[t] = x_hat
    return out


def kalman_rts(x, fps, q, r):
    """Kalman-szűrő + Rauch–Tung–Striebel simító, állandó sebességű modell, koordinátánként.

    x: (T, ...) mérések [m]; q: a gyorsulás fehérzaj-sűrűsége [m²/s³]; r: mérési variancia [m²],
    x.shape[1:] alakú (vagy skalár). Állapot: (pozíció, sebesség).
    """
    x = np.asarray(x, dtype=float)
    T, shape = len(x), x.shape[1:]
    z = x.reshape(T, -1)
    r = np.broadcast_to(np.asarray(r, dtype=float), shape).reshape(-1)
    dt = 1.0 / fps
    q11, q12, q22 = q * dt ** 3 / 3, q * dt ** 2 / 2, q * dt
    n = z.shape[1]
    # szűrt és előrejelzett állapotok és kovarianciák (P szimmetrikus 2x2: p11, p12, p22)
    xf, vf = np.empty((T, n)), np.empty((T, n))
    xp, vp = np.empty((T, n)), np.empty((T, n))
    Pf, Pp = np.empty((T, 3, n)), np.empty((T, 3, n))
    pos, vel = z[0].copy(), np.zeros(n)
    p11, p12, p22 = r.copy(), np.zeros(n), np.ones(n)
    for t in range(T):
        if t > 0:   # előrejelzés: F = [[1, dt], [0, 1]]
            pos, vel = pos + dt * vel, vel
            p11, p12, p22 = p11 + 2 * dt * p12 + dt * dt * p22 + q11, p12 + dt * p22 + q12, p22 + q22
        xp[t], vp[t], Pp[t] = pos, vel, (p11, p12, p22)
        s = p11 + r
        k1, k2 = p11 / s, p12 / s
        innov = z[t] - pos
        pos, vel = pos + k1 * innov, vel + k2 * innov
        p11, p12, p22 = (1 - k1) * p11, (1 - k1) * p12, p22 - k2 * p12
        xf[t], vf[t], Pf[t] = pos, vel, (p11, p12, p22)
    # RTS visszafelé: C = Pf F' Pp(t+1)^-1
    xs, vs = xf.copy(), vf.copy()
    for t in range(T - 2, -1, -1):
        f11, f12, f22 = Pf[t]
        a11, a12, a21, a22 = f11 + dt * f12, f12, f12 + dt * f22, f22     # Pf F'  (F' = [[1, 0], [dt, 1]])
        b11, b12, b22 = Pp[t + 1]
        det = b11 * b22 - b12 * b12
        i11, i12, i22 = b22 / det, -b12 / det, b11 / det
        c11, c12 = a11 * i11 + a12 * i12, a11 * i12 + a12 * i22
        c21, c22 = a21 * i11 + a22 * i12, a21 * i12 + a22 * i22
        dp, dv = xs[t + 1] - xp[t + 1], vs[t + 1] - vp[t + 1]
        xs[t] = xf[t] + c11 * dp + c12 * dv
        vs[t] = vf[t] + c21 * dp + c22 * dv
    return xs.reshape(x.shape)


def smooth_points(x, method, cfg, fps, joints):
    """(T, J, 3) pontok simítása a megadott módszerrel; joints: a pontok 70-es indexei (a Kalman zajához)."""
    if method in (None, "none"):
        return np.array(x, copy=True)
    if method == "butter":
        return lowpass(x, cfg.CUTOFF_HZ, fps)
    if method == "savgol":
        return savgol_filter(x, cfg.SG_WINDOW, cfg.SG_ORDER, axis=0, mode="interp")
    if method == "median":
        return median_filter(x, size=(cfg.MEDIAN_WIN,) + (1,) * (np.ndim(x) - 1), mode="nearest")
    if method == "oneeuro":
        return one_euro(x, fps, cfg.ONEEURO_MIN_CUTOFF, cfg.ONEEURO_BETA, cfg.ONEEURO_D_CUTOFF)
    if method == "kalman":
        r = (measurement_sigma_m(joints) * cfg.KALMAN_R_SCALE) ** 2
        return kalman_rts(x, fps, cfg.KALMAN_Q, r)
    raise ValueError(f"ismeretlen simítási módszer: {method!r}; ismert: {', '.join(METHODS)}")


def method_of(cfg):
    # a config simítási módszere (SMOOTH_METHOD = None esetén a régi CUTOFF_HZ-szabály)
    if cfg.SMOOTH_METHOD is not None:
        return cfg.SMOOTH_METHOD
    return "butter" if cfg.CUTOFF_HZ is not None else "none"
