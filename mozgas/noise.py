"""A SAM 3D Body becslési zajának számszerűsítése ízületenként és tengelyenként.

Minden számítás a medencéhez (csípőközéphez) viszonyított koordinátákon, a BODY pontokon, mm-ben,
és csak a frame_ok szakaszokon belül fut (különbség, simítás, ablak nem lép át kiesést).

Módszerek (a noise_floor.csv 'modszer' oszlopa):
- diff2:            σ ≈ 1,4826 · MAD(Δ²x) / √6 a teljes felvételen; fehér zajt feltételez, a valódi gyors
                    mozgás (gyorsulás) felfelé torzítja
- diff2_kvazistat:  ugyanez csak a kvázi-statikus képkockákon
- diff2_korr:       a diff2_kvazistat korrigálva a zaj autokorrelációjával: Var(Δ²) = σ²(6 − 8ρ₁ + 2ρ₂)
- kvazistat:        RMS(x − 1 Hz-en simított x) a kvázi-statikus szakaszokon, osztva a fehér zaj ugyanígy
                    mért RMS-ével (a simítás a fehér zaj ~3%-át is elviszi); _1cm / _4cm: más sebességküszöb
- kvazistat_robusztus: ugyanez MAD-dal (a vastag szélű zaj "magja", a kiugrók nélkül)
- psd_4_14:         Welch-PSD átlaga a 4–14 Hz-es sávban [mm²/Hz], a teljes frame_ok adaton
- psd_szigma_ekv:   az ugyanekkora PSD-jű fehér zaj szórása: √(PSD · fps / 2) [mm]
- psd_4_14_kvazistat, psd_szigma_ekv_kvazistat: ugyanez csak a nyugalmi (kvázi-statikus) szakaszokon;
                    ez a remegéscsúcsok referenciája, mert a teljes adat padlóját a mozgás felhúzza

Kvázi-statikus: a pont 1 Hz-en simított 3D-s sebessége < 2 cm/s legalább 2 s-ig (indoklás:
A 2D-s pontok (keypoints_2d) a 3D-s pontok visszavetítései, nem független mérés.
"""
import zlib

import numpy as np
import pandas as pd
from scipy.signal import welch

from . import io
from .cleaning import iter_clean, lowpass, runs
from .config import DEFAULT, RANDOM_SEED
from .skeleton import BODY, GROUP_ORDER, HIP_MID, JOINT_GROUP, KP, KP_NAMES, with_root  # noqa: F401

AXES = ("x", "y", "z")
AXES_2D = ("kep_x", "kep_y")
V_THR = 0.02          # [m/s] kvázi-statikus sebességküszöb (a simított jelen)
SENS_THR = (0.01, 0.04)
MIN_STATIC_S = 2.0    # [s] legrövidebb kvázi-statikus szakasz
F_SMOOTH = 1.0        # [Hz] a kvázi-statikus kereséshez és a reziduálishoz használt simítás
TRIM_S = 0.5          # [s] a frame_ok szakaszok széléről levágva (filtfilt peremhatás)
MIN_TOTAL_S = 4.0     # [s] ennél kevesebb kvázi-statikus adat esetén NaN
WINDOW_S = 4.0        # [s] időablak a függésvizsgálathoz
BAND = (4.0, 14.0)    # [Hz] spektrális zajpadló sávja
MIN_WELCH = 64        # [frame] a Welch-becsléshez használt legrövidebb szakasz
LAGS = (1, 2, 3, 4, 5)

BODY_NAMES = [KP_NAMES[i] for i in BODY]


# ------------------------------------------------------------------ alapok
def pelvis_relative(kp):
    # (T, 70, 3) [m] -> (T, len(BODY), 3) [mm], a csípőközéphez viszonyítva
    x = with_root(np.asarray(kp, dtype=float))
    return 1000 * (x[:, BODY] - x[:, [HIP_MID]])


def pelvis_relative_2d(kp2d):
    # (T, 70, 2) [px] -> (T, len(BODY), 2) [px], a két csípő 2D-s közepéhez viszonyítva
    k = np.asarray(kp2d, dtype=float)
    return k[:, BODY] - k[:, [KP["left_hip"], KP["right_hip"]]].mean(axis=1, keepdims=True)


def ok_segments(ok, min_len=3):
    return [(a, b) for a, b in runs(np.asarray(ok, dtype=bool)) if b - a >= min_len]


def robust_std(d, axis=0):
    med = np.median(d, axis=axis, keepdims=True)
    return 1.4826 * np.median(np.abs(d - med), axis=axis)


def body_sideness(kp):
    # 0 = szemből (a vállvonal merőleges az optikai tengelyre), 1 = profilból
    s = kp[:, KP["left_shoulder"]] - kp[:, KP["right_shoulder"]]
    return np.abs(s[:, 2]) / np.hypot(s[:, 0], s[:, 2])


# ------------------------------------------------------------------ a) differencia-alapú becslés
def _diff2(x, segs):
    parts = [np.diff(x[a:b], 2, axis=0) for a, b in segs if b - a >= 3]
    return np.concatenate(parts) if parts else np.empty((0,) + x.shape[1:])


def diff2_sigma(x, segs, min_n=20):
    # x: (T, J, D); a Δ² nem lép át szakaszhatárt
    d = _diff2(x, segs)
    if len(d) < min_n:
        return np.full(x.shape[1:], np.nan), len(d)
    return robust_std(d) / np.sqrt(6), len(d)


def diff2_sigma_masked(x, mask, min_n=20):
    # pontonként más-más szakaszokon (mask: (T, J)); visszaad (J, D) σ és (J,) darabszám
    J, D = x.shape[1:]
    sig, n = np.full((J, D), np.nan), np.zeros(J, dtype=int)
    for j in range(J):
        d = _diff2(x[:, j], runs(mask[:, j]))
        n[j] = len(d)
        if len(d) >= min_n:
            sig[j] = robust_std(d) / np.sqrt(6)
    return sig, n


# ------------------------------------------------------------------ b) kvázi-statikus szakaszok
def smooth_segments(x, segs, fps, f_hz=F_SMOOTH):
    # szakaszonként simít (Butterworth, filtfilt); a túl rövid szakasz NaN marad
    out = np.full(x.shape, np.nan)
    for a, b in segs:
        if b - a > 15:                    # filtfilt padlen = 15 (4. rendű szűrő)
            out[a:b] = lowpass(x[a:b], f_hz, fps)
    return out


def quasi_static_mask(xs, segs, fps, v_thr=V_THR, min_s=MIN_STATIC_S, trim_s=TRIM_S):
    """(T, J) maszk: a simított pont 3D-s sebessége < v_thr [m/s] legalább min_s ideig.

    xs: simított, medencéhez viszonyított pontok [mm]. A frame_ok szakaszok széléből trim_s-et levágunk.
    """
    T, J = xs.shape[:2]
    mask = np.zeros((T, J), dtype=bool)
    trim, min_len = int(round(trim_s * fps)), int(round(min_s * fps))
    for a, b in segs:
        if b - a - 2 * trim < min_len or np.isnan(xs[a:b]).any():
            continue
        v = np.linalg.norm(np.gradient(xs[a:b], axis=0), axis=-1) * fps     # [mm/s]
        v = v[trim:b - a - trim]
        for j in range(J):
            for s, e in runs(v[:, j] < 1000 * v_thr):
                if e - s >= min_len:
                    mask[a + trim + s:a + trim + e, j] = True
    return mask


def masked_rms(r, mask, min_n):
    # r: (T, J, D) reziduális; pontonként a maszkolt képkockák RMS-e
    n = mask.sum(axis=0)
    ss = np.where(mask[..., None], np.nan_to_num(r) ** 2, 0).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        rms = np.sqrt(ss / n[:, None])
    rms[n < min_n] = np.nan
    return rms, n


def residual_acf(r, mask, lags=LAGS, min_n=1):
    # a reziduális autokorrelációja; szakaszonként középre igazítva, a szakaszokon összesítve
    J, D = r.shape[1:]
    num, den = np.zeros((J, D, len(lags))), np.zeros((J, D))
    for j in range(J):
        for s, e in runs(mask[:, j]):
            seg = r[s:e, j] - r[s:e, j].mean(axis=0)
            den[j] += (seg ** 2).sum(axis=0)
            for k, lag in enumerate(lags):
                if e - s > lag:
                    num[j, :, k] += (seg[:-lag] * seg[lag:]).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        acf = num / den[..., None]
    acf[mask.sum(axis=0) < min_n] = np.nan
    return acf


def white_null(shape, segs, masks, fps, rng):
    """Egységnyi fehér zaj ugyanazon a láncon: simítás -> reziduális -> RMS és ACF a maszkokon.

    Ebből látszik, mennyit visz el a simítás a fehér zajból (RMS < 1), és mekkora autokorrelációt
    okoz maga a simítás (nullreferencia). masks: {kulcs: (T, J) maszk}.
    """
    e = rng.standard_normal(shape)
    r = e - smooth_segments(e, segs, fps)
    out = {}
    for key, m in masks.items():
        rms, _ = masked_rms(r, m, 1)
        out[key] = (rms, residual_acf(r, m))
    return out


def corrected_diff2(sig_d2, acf, acf_null):
    # σ² = Var(Δ²) / (6 − 8ρ₁ + 2ρ₂), a simítás okozta ACF-et levonva; sig_d2 = robust_std(Δ²)/√6
    rho = acf - acf_null
    den = 6 - 8 * rho[..., 0] + 2 * rho[..., 1]
    with np.errstate(invalid="ignore"):
        return np.where(den > 0.5, sig_d2 * np.sqrt(6 / np.where(den > 0.5, den, 1)), np.nan)


# ------------------------------------------------------------------ spektrális padló
def welch_floor(x, segs, fps, band=BAND, min_len=MIN_WELCH):
    # a sáv átlagos PSD-je szakaszonként (Welch, mint a viz.plot_spectrum), szakaszhosszal súlyozva
    acc, wsum = np.zeros(x.shape[1:]), 0
    for a, b in segs:
        L = b - a
        if L < min_len:
            continue
        f, p = welch(x[a:b], fs=fps, nperseg=min(256, L), axis=0, detrend="linear")
        m = (f >= band[0]) & (f <= band[1])
        acc += L * p[m].mean(axis=0)
        wsum += L
    return (acc / wsum if wsum else np.full(x.shape[1:], np.nan)), wsum


def welch_floor_masked(x, mask, fps, band=BAND, nperseg=64):
    # mint a welch_floor, de pontonként a saját (kvázi-statikus) szakaszain; nperseg = 64 (felbontás ~0,5 Hz)
    J, D = x.shape[1:]
    out, n = np.full((J, D), np.nan), np.zeros(J, dtype=int)
    for j in range(J):
        acc, wsum = np.zeros(D), 0
        for s, e in runs(mask[:, j]):
            if e - s < nperseg:
                continue
            f, p = welch(x[s:e, j], fs=fps, nperseg=nperseg, axis=0, detrend="linear")
            m = (f >= band[0]) & (f <= band[1])
            acc += (e - s) * p[m].mean(axis=0)
            wsum += e - s
        if wsum:
            out[j], n[j] = acc / wsum, wsum
    return out, n


def masked_robust(r, mask, min_n):
    # a reziduális robusztus szórása (MAD) pontonként; a vastag szélű eloszlás "magja"
    J, D = r.shape[1:]
    out, n = np.full((J, D), np.nan), mask.sum(axis=0)
    for j in range(J):
        if n[j] >= min_n:
            out[j] = robust_std(r[mask[:, j], j])
    return out, n


def psd_to_sigma(psd, fps):
    # egyoldalas PSD-jű fehér zaj szórása: PSD = 2σ²/fps
    return np.sqrt(psd * fps / 2)


# ------------------------------------------------------------------ egy felvétel
def _meta(rec):
    subject, task, _ = io.parse_name(rec["name"])
    return {"felvetel": rec["name"], "alany": subject, "csoport": io.group_of(rec["name"]), "feladat": task}


def _long(meta, values, n, axes, adat, modszer, egyseg):
    n = np.broadcast_to(np.asarray(n), (len(BODY_NAMES),))
    return [{**meta, "izulet": name, "izulet_csoport": JOINT_GROUP[name], "tengely": ax, "adat": adat,
             "modszer": modszer, "ertek": float(values[j, d]), "egyseg": egyseg, "n_kepkocka": int(n[j])}
            for j, name in enumerate(BODY_NAMES) for d, ax in enumerate(axes)]


def recording_noise(rec, v_thr=V_THR, sens_thr=SENS_THR):
    """Egy tisztított felvétel (iter_clean kimenete) zajbecslései.

    Visszaad: (floor_rows, acf_rows) – hosszú formátumú sorok listái.
    """
    fps, meta = rec["fps"], _meta(rec)
    rng = np.random.default_rng([RANDOM_SEED, zlib.crc32(rec["name"].encode())])
    segs = ok_segments(rec["frame_ok"])
    min_n = int(round(MIN_TOTAL_S * fps))
    x = pelvis_relative(rec["kp3d"])
    xs = smooth_segments(x, segs, fps)
    r = x - xs
    masks = {thr: quasi_static_mask(xs, segs, fps, thr) for thr in (v_thr, *sens_thr)}
    null = white_null(x.shape, segs, masks, fps, rng)
    rows, acf_rows = [], []

    # a) teljes felvétel
    sig, n = diff2_sigma(x, segs)
    rows += _long(meta, sig, n, AXES, "nyers3d", "diff2", "mm")

    # b) kvázi-statikus szakaszok, a fő küszöbbel és az érzékenységvizsgálat küszöbeivel
    for thr, m in masks.items():
        rms, n = masked_rms(r, m, min_n)
        name = "kvazistat" if thr == v_thr else f"kvazistat_{100 * thr:g}cm"
        rows += _long(meta, rms / null[thr][0], n, AXES, "nyers3d", name, "mm")
    m = masks[v_thr]
    rob, n = masked_robust(r, m, min_n)
    rows += _long(meta, rob / null[v_thr][0], n, AXES, "nyers3d", "kvazistat_robusztus", "mm")
    acf, acf_null = residual_acf(r, m, min_n=min_n), null[v_thr][1]
    sig_q, n_q = diff2_sigma_masked(x, m)
    sig_q[m.sum(axis=0) < min_n] = np.nan
    rows += _long(meta, sig_q, n_q, AXES, "nyers3d", "diff2_kvazistat", "mm")
    rows += _long(meta, corrected_diff2(sig_q, acf, acf_null), n_q, AXES, "nyers3d", "diff2_korr", "mm")
    for j, name in enumerate(BODY_NAMES):
        for d, ax in enumerate(AXES):
            for k, lag in enumerate(LAGS):
                acf_rows.append({**meta, "izulet": name, "izulet_csoport": JOINT_GROUP[name], "tengely": ax,
                                 "lag": lag, "acf": acf[j, d, k], "acf_null": acf_null[j, d, k],
                                 "n_kepkocka": int(m[:, j].sum())})

    # 3. 2D: pixelben becsülve, mm-re váltva a pont kamerától mért mélységével (z / f)
    x2 = pelvis_relative_2d(rec["kp2d"])
    r2 = x2 - smooth_segments(x2, segs, fps)
    z_mm = 1000 * (rec["kp3d"][:, BODY, 2] + rec["cam_t_clean"][:, None, 2])     # (T, J)
    mm_per_px = z_mm / rec["focal"][:, None]
    ok = np.zeros(len(x), dtype=bool)
    for a, b in segs:
        ok[a:b] = True
    sig2, n2 = diff2_sigma(x2, segs)
    rows += _long(meta, sig2 * np.median(mm_per_px[ok], axis=0)[:, None], n2, AXES_2D, "kep2d", "diff2", "mm")
    rms2, nq2 = masked_rms(r2, m, min_n)
    scale_q = np.array([np.median(mm_per_px[m[:, j], j]) if m[:, j].any() else np.nan for j in range(len(BODY))])
    rows += _long(meta, rms2 / null[v_thr][0][:, :2] * scale_q[:, None], nq2, AXES_2D, "kep2d", "kvazistat", "mm")
    rows += _long(meta, np.broadcast_to(np.median(mm_per_px[ok], axis=0)[:, None], (len(BODY), 2)), int(ok.sum()),
                  AXES_2D, "kep2d", "mm_per_px", "mm/px")

    # 5. spektrális padló: tisztított (a remegéselemzés alapja) és nyers
    #    a teljes frame_ok adaton és a nyugalmi, kvázi-statikus szakaszokon
    for adat, k in (("tisztitott3d", pelvis_relative(rec["kp3d_clean"])), ("nyers3d", x)):
        psd, nw = welch_floor(k, segs, fps)
        rows += _long(meta, psd, nw, AXES, adat, "psd_4_14", "mm²/Hz")
        rows += _long(meta, psd_to_sigma(psd, fps), nw, AXES, adat, "psd_szigma_ekv", "mm")
        psd_q, nq = welch_floor_masked(k, m, fps)
        psd_q[nq < min_n] = np.nan
        rows += _long(meta, psd_q, nq, AXES, adat, "psd_4_14_kvazistat", "mm²/Hz")
        rows += _long(meta, psd_to_sigma(psd_q, fps), nq, AXES, adat, "psd_szigma_ekv_kvazistat", "mm")
    return rows, acf_rows


def window_rows(rec, window_s=WINDOW_S):
    """4 s-os, nem átfedő ablakok a frame_ok szakaszokon: Δ²-σ pontonként és tengelyenként,
    magyarázó változókkal (kamera-távolság, oldalnézet, mozgásszint)."""
    fps, meta = rec["fps"], _meta(rec)
    segs = ok_segments(rec["frame_ok"])
    x = pelvis_relative(rec["kp3d"])
    xs = smooth_segments(x, segs, fps)
    side = body_sideness(rec["kp3d"])
    W = int(round(window_s * fps))
    rows = []
    for a, b in segs:
        if b - a < W or b - a <= 15:
            continue
        speed = np.linalg.norm(np.gradient(xs[a:b], axis=0), axis=-1) * fps     # [mm/s]
        for s in range(a, b - W + 1, W):
            w = slice(s, s + W)
            sig = robust_std(np.diff(x[w], 2, axis=0)) / np.sqrt(6)
            motion = np.median(speed[s - a:s - a + W], axis=0) / 10               # [cm/s]
            base = {**meta, "ablak_kezdet_s": round(s / fps, 2),
                    "kamera_z_m": float(rec["cam_t_clean"][w, 2].mean()),
                    "oldalnezet": float(np.median(side[w]))}
            for j, name in enumerate(BODY_NAMES):
                for d, ax in enumerate(AXES):
                    rows.append({**base, "izulet": name, "izulet_csoport": JOINT_GROUP[name], "tengely": ax,
                                 "mozgas_cm_s": float(motion[j]), "mozgas_log": float(np.log(motion[j])),
                                 "sigma_mm": float(sig[j, d])})
    return rows


def noise_tables(names=None, data_dir=io.DATA_DIR, cfg=DEFAULT, fps_info=None, on_record=None):
    """Az összes felvétel zajtáblái (egyenként betöltve): {"floor", "acf", "windows"} DataFrame-ek."""
    names = names or io.list_recordings(data_dir)
    floor, acf, win = [], [], []
    for rec in iter_clean(names, data_dir, cfg, fps_info):
        f_rows, a_rows = recording_noise(rec)
        floor += f_rows
        acf += a_rows
        win += window_rows(rec)
        if on_record is not None:
            on_record(rec)
        del rec
    return {"floor": pd.DataFrame(floor), "acf": pd.DataFrame(acf), "windows": pd.DataFrame(win)}


# ------------------------------------------------------------------ diagnosztika (az eltérések okai)
def rest_diagnostics(rec, bands=((1, 2), (2, 4), (4, 8), (8, 15))):
    """Pontonként a kvázi-statikus reziduális jellemzői: RMS, robusztus σ, kurtózis, a tisztítás által
    jelölt pontok aránya és a PSD sávonként (x+y+z, mm²/Hz; Welch, nperseg = 64)."""
    fps, segs = rec["fps"], ok_segments(rec["frame_ok"])
    x = pelvis_relative(rec["kp3d"])
    xs = smooth_segments(x, segs, fps)
    r, m = x - xs, quasi_static_mask(xs, segs, fps)
    flagged = rec["mask"]["bad"][:, BODY]
    rows = []
    for j, name in enumerate(BODY_NAMES):
        mj = m[:, j]
        if mj.sum() < MIN_TOTAL_S * fps:
            continue
        rr = r[mj, j] - r[mj, j].mean(axis=0)
        row = {"felvetel": rec["name"], "izulet": name, "izulet_csoport": JOINT_GROUP[name],
               "rms": float(np.sqrt((rr ** 2).mean())), "robusztus": float(robust_std(rr).mean()),
               "kurtozis": float(((rr ** 4).mean(axis=0) / rr.var(axis=0) ** 2).mean()),
               "jelolt_arany": float(flagged[mj, j].mean())}
        acc, w = 0, 0
        for s, e in runs(mj):
            if e - s >= 64:
                f, p = welch(x[s:e, j], fs=fps, nperseg=64, axis=0, detrend="linear")
                acc, w = acc + (e - s) * p.sum(axis=1), w + e - s
        if w:
            for lo, hi in bands:
                row[f"psd_{lo}_{hi}Hz"] = float((acc / w)[(f >= lo) & (f < hi)].mean())
        rows.append(row)
    return rows


def scale_jitter_share(rec, joints=("nose", "left_knee", "left_wrist")):
    """A 2D-s (képsík) y-zaj mekkora része magyarázható a cam_t mélységzajából adódó méretarány-ingadozással.

    Jóslat: a csípőközéphez viszonyított képpont eltolódása ≈ −y_px · ΔZ / Z. Visszaad: pontonként
    korreláció², a cam_t z reziduális RMS-e [mm] és a felhasznált (kvázi-statikus) képkockák száma.
    """
    fps, segs = rec["fps"], ok_segments(rec["frame_ok"])
    x = pelvis_relative(rec["kp3d"])
    m = quasi_static_mask(smooth_segments(x, segs, fps), segs, fps)
    x2 = pelvis_relative_2d(rec["kp2d"])
    r2 = x2 - smooth_segments(x2, segs, fps)
    cz = np.asarray(rec["cam_t"][:, 2], dtype=float)[:, None, None]
    rcz = (cz - smooth_segments(cz, segs, fps))[:, 0, 0]
    rows = []
    for name in joints:
        j = BODY_NAMES.index(name)
        mj = m[:, j]
        if mj.sum() < MIN_TOTAL_S * fps:
            continue
        pred = -x2[mj, j, 1] * rcz[mj] / cz[mj, 0, 0]
        c = np.corrcoef(r2[mj, j, 1], pred)[0, 1]
        rows.append({"felvetel": rec["name"], "izulet": name, "magyarazott_hanyad": float(c ** 2),
                     "cam_z_rezidualis_mm": float(1000 * np.sqrt((rcz[mj] ** 2).mean())), "n_kepkocka": int(mj.sum())})
    return rows


# ------------------------------------------------------------------ összesítés és regresszió
def summary_table(floor, methods=("kvazistat", "kvazistat_robusztus", "diff2", "diff2_korr"),
                  psd_methods=("psd_szigma_ekv_kvazistat", "psd_szigma_ekv")):
    """Ízületcsoport × tengely: a módszerek mediánja a felvételeken és ízületeken [mm].

    A nyers 3D módszerek mellett a tisztított adat spektrális padlója (σ-egyenértékben) is szerepel.
    """
    sel = (floor["adat"].eq("nyers3d") & floor["modszer"].isin(methods)) | \
          (floor["adat"].eq("tisztitott3d") & floor["modszer"].isin(psd_methods))
    t = floor[sel].pivot_table(index="izulet_csoport", columns=["modszer", "tengely"], values="ertek", aggfunc="median")
    order = [m for m in (*methods, *psd_methods) if m in t.columns.get_level_values(0)]
    return t.reindex(index=[g for g in GROUP_ORDER if g in t.index], columns=order, level=0)


def compare_2d_3d(floor, method="kvazistat"):
    # ízületcsoportonként a 3D x, y, z és a 2D képsík x, y zaja [mm], medián
    sel = floor["modszer"].eq(method) & floor["adat"].isin(["nyers3d", "kep2d"])
    t = floor[sel].pivot_table(index="izulet_csoport", columns="tengely", values="ertek", aggfunc="median")
    t = t.reindex(index=[g for g in GROUP_ORDER if g in t.index], columns=[*AXES, *AXES_2D])
    t["z / mean(x,y)"] = t["z"] / t[["x", "y"]].mean(axis=1)
    t["2D / 3D (x,y)"] = t[list(AXES_2D)].mean(axis=1) / t[["x", "y"]].mean(axis=1)
    return t


def recording_level(windows):
    # felvétel × ízület × tengely: a 4 s-os ablakok mediánjai (a regresszió felvétel-szintű változata)
    keys = ["felvetel", "alany", "csoport", "feladat", "izulet", "izulet_csoport", "tengely"]
    return windows.groupby(keys, as_index=False).agg(sigma_mm=("sigma_mm", "median"),
                                                     kamera_z_m=("kamera_z_m", "mean"),
                                                     oldalnezet=("oldalnezet", "median"),
                                                     mozgas_cm_s=("mozgas_cm_s", "median"))


REFERENCE = {"izulet_csoport": "törzs", "tengely": "x", "feladat": "1", "csoport": "kontroll"}


def log_regression(df, y="sigma_mm", categorical=("izulet_csoport", "tengely"), numeric=(), reference=None):
    """Leíró OLS: log(σ) ~ kategóriák (dummy, referenciaszinttel) + folytonos változók.

    Csak együtthatók és százalékos hatások (exp(b) − 1); p-érték nincs, mert az ablakok nem
    függetlenek, és egy pár van (a csoport = alany). Visszaad: (együtthatók, R², n).
    """
    reference = {**REFERENCE, **(reference or {})}
    d = df.dropna(subset=[y, *numeric])
    d = d[d[y] > 0]
    cols, names = [np.ones(len(d))], ["konstans"]
    for c in categorical:
        levels = sorted(d[c].astype(str).unique())
        ref = reference.get(c, levels[0])
        for lev in levels:
            if lev != ref:
                cols.append((d[c].astype(str) == lev).to_numpy(float))
                names.append(f"{c}={lev} (ref: {ref})")
    for c in numeric:
        cols.append(d[c].to_numpy(float))
        names.append(c)
    X, yv = np.column_stack(cols), np.log(d[y].to_numpy(float))
    beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
    resid = yv - X @ beta
    r2 = 1 - resid.var() / yv.var()
    coef = pd.DataFrame({"tag": names, "egyutthato": beta, "hatas_pct": 100 * (np.exp(beta) - 1)})
    return coef, float(r2), len(d)


def regression_within(windows):
    """Ablak-szint, felvétel fix hatással: a kamera-távolság, az oldalnézet és a mozgásszint hatása
    felvételen BELÜL (így az alany, a feladat és a kamerabeállítás nem keveredik bele).
    mozgas_log: a mozgás kétszereződése 2^b-szeres σ-t jelent. A felvételek tengelye nincs a táblában."""
    coef, r2, n = log_regression(windows, categorical=("felvetel", "izulet_csoport", "tengely"),
                                 numeric=("kamera_z_m", "oldalnezet", "mozgas_log"))
    return coef[~coef["tag"].str.startswith("felvetel=")].reset_index(drop=True), r2, n


def regression_between(windows):
    """Felvétel-szint (ablakmediánok): ízületcsoport, tengely, feladat, csoport. Folytonos változó
    nincs benne, mert 11 felvételnél a kamera-távolság egybeesik a feladattal (sitting = közeli kamera).
    Kevés alanynál a csoport egybeeshet az alannyal."""
    return log_regression(recording_level(windows), categorical=("izulet_csoport", "tengely", "feladat", "csoport"))


def min_detectable_amplitude(psd, fps, nperseg=256, snr=3.0):
    """A legkisebb szinuszos (remegés)amplitúdó [mm], amelynek Welch-csúcsa snr-szer a zajpadló fölé emelkedik.

    Egy A amplitúdójú szinusz teljesítménye A²/2, ez Hann-ablaknál ENBW = 1,5 · fps / nperseg széles
    sávra jut, így a csúcs PSD-je ≈ A² / (2 · ENBW). Feltétel: A² / (2 · ENBW) = snr · PSD_padló.
    """
    enbw = 1.5 * fps / nperseg
    return np.sqrt(2 * snr * psd * enbw)
