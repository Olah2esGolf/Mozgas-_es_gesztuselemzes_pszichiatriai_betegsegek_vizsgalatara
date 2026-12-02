"""A becslő ellenőrzése: ugyanúgy működik-e a SAM 3D Body a kontroll és a beteg alanyokon?

Ha a becslő hibái csoportonként eltérnek, egy későbbi modell a becslő sajátosságait tanulhatja meg a
valódi mozgásjellemzők helyett. Két rész:

1. Leíró elemzés:
   - 2 s-os ablakok: hibamutatók (gyanús pontok okonként, test-összemenés, zaj) és körülmények
     (mozgásmennyiség, kamera-távolság, a test tájolása, feladat);
   - sávokra bontott táblázat és illesztett (hasonló körülmények közötti) különbség párcsoportonként;
   - technikai tényezők felvételenként és alanyonként (felbontás, FPS, fókusz, távolság, testméret).
2. A statisztikai eszközök (qc_statistics; legalább MIN_PAIRS teljes párcsoporttól):
   - páros összevetés feladatonként: páros Wilcoxon, Cliff-féle delta párcsoportonkénti bootstrap
     intervallummal (alanyszint; a 2 + 2-es párcsoportban a csoport átlaga);
   - kevert modell: QC-mutató ~ csoport + mozgás + távolság + tájolás + feladat + felbontás + (1 | alany)
     (REML), minden feladat együtt és feladatonként, valamint felvétel-szintű sorokon;
   - "csak-minőség" osztályozó: logisztikus regresszió kizárólag QC-mutatókból, leave-one-pair-group-out
     keresztvalidációval és párcsoporton belüli címkecserés permutációs teszttel; minden feladat együtt és
     feladatonként, nyers és a körülményekre illesztett mutatókkal;
   - illesztett (cellás) összevetés feladatonként, a párcsoportok különbségein páros Wilcoxon-próbával.
   Ezek MIN_PAIRS-nál kevesebb párral ValueError-t adnak, mert egy párnál a csoport = alany.

Minden hibamutató a NYERS becslésen (a tisztítás maszkjából) számolódik, a teljes felvételen, a hosszú
kiesésekkel együtt; a körülmények a minden gyanús pontján interpolált, 1 Hz-en simított vázból.
"""
import itertools
import math
import os
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

from . import io
from .cleaning import interpolate_gaps, iter_clean, runs
from .config import DEFAULT, RANDOM_SEED
from .noise import (F_SMOOTH, ok_segments, pelvis_relative, quasi_static_mask, robust_std, smooth_segments,
                    white_null)
from .skeleton import BODY, HIP_MID, KP, TREE_NAMES, with_root
from .smoothing import lowpass

WINDOW_S = 2.0          # [s] ablakhossz
MIN_STATIC_IN_WIN_S = 1.0   # [s] a nyugalmi zajhoz ennyi kvázi-statikus képkocka kell pontonként az ablakban
MIN_NOISE_JOINTS = 5    # ennyi pont kell az ablak zajának mediánjához
MIN_DIFF2 = 20          # ennyi Δ²-minta kell pontonként a Δ²-zajhoz

# sávhatárok a körülményekhez (a körülmények eloszlásából választva, a hibamutatók megnézése előtt)
MOZGAS_SAVOK = (0, 3, 6, 12, 24, np.inf)            # [cm/s] átlagos ízületsebesség (1 Hz-en simítva)
KAMERA_SAVOK = (0, 2.5, 3.5, 4.75, 5.35, np.inf)    # [m] cam_t z
TAJOLAS_SAVOK = (0, 30, 60, 120, 180.01)            # [°] |elfordulás|: 0 = szemből, 90 = profil, 180 = háttal
TAJOLAS_NEVEK = ("szemből", "ferde", "profil", "hátulról")
MIN_CELL = 3            # illesztett összevetés: cellánként alanyonként legalább ennyi ablak

MIN_PAIRS = 6           # a páros próbákhoz: 6 párnál a kétoldali egzakt Wilcoxon legkisebb p-je 2/2⁶ ≈ 0,031
N_BOOT = 2000           # bootstrap-ismétlések (Cliff-féle delta)
N_PERM = 1000           # permutációk (csak-minőség osztályozó)
N_JOBS = max(1, min(8, (os.cpu_count() or 2) - 1))   # a permutációs teszt párhuzamos szálai a scriptekben

# hibamutatók (ablakonként); a riportban kiemeltek
ERROR_METRICS = {
    "megbizhatatlan_arany": "megbízhatatlan képkocka (hosszú kiesés)",
    "gyanus_arany": "gyanús pont (bármely ok, öröklődéssel)",
    "gyanus_csonthossz_arany": "gyanús pont: csonthossz",
    "gyanus_hampel_arany": "gyanús pont: Hampel",
    "osszement_frame_arany": "összement képkocka",
    "osszemenes_pct": "test-összemenés mediánja [%]",
    "zaj_diff2_xy_mm": "zaj, Δ² (x/y) [mm]",
    "zaj_diff2_z_mm": "zaj, Δ² (z) [mm]",
    "zaj_kvazistat_xy_mm": "nyugalmi zaj (x/y) [mm]",
    "zaj_kvazistat_z_mm": "nyugalmi zaj (z) [mm]",
}
CONDITIONS = {
    "mozgas_cm_s": "mozgásmennyiség [cm/s]",
    "kamera_z_m": "kamera-távolság (cam_t z) [m]",
    "tajolas_fok": "tájolás |elfordulás| [°]",
}
BANDS = {"mozgas_cm_s": ("mozgas_sav", MOZGAS_SAVOK, None),
         "kamera_z_m": ("kamera_sav", KAMERA_SAVOK, None),
         "tajolas_fok": ("tajolas_sav", TAJOLAS_SAVOK, TAJOLAS_NEVEK)}
QC_FEATURES = ["megbizhatatlan_arany", "gyanus_csonthossz_arany", "gyanus_hampel_arany", "osszement_frame_arany",
               "interpolalt_arany", "zaj_diff2_xy_mm", "zaj_diff2_z_mm"]
# a páros próba, a kevert modell és a cellás illesztés mutatói: az osztályozóé + az összesített gyanús arány és a
# nyugalmi zaj (ez utóbbi a mozgásos feladatokban gyakran hiányzik)
STAT_METRICS = ["megbizhatatlan_arany", "gyanus_arany", "gyanus_csonthossz_arany", "gyanus_hampel_arany",
                "osszement_frame_arany", "interpolalt_arany", "zaj_diff2_xy_mm", "zaj_diff2_z_mm",
                "zaj_kvazistat_xy_mm", "zaj_kvazistat_z_mm"]
# kevert modell: QC ~ csoport + mozgás + távolság + tájolás + feladat + felbontás + (1 | alany)
MODEL_NUMERIC = ("mozgas_log", "kamera_z_m")
MODEL_CATEGORICAL = ("tajolas_sav", "feladat", "kep_meret")
MODEL_REFERENCE = {"csoport": "kontroll", "tajolas_sav": "szemből", "kep_meret": "1920x1080"}
# felvétel-szintű sorokon (érzékenység, osztályozó illesztése): a tájolás a felvétel mediánja, számként
RECORDING_NUMERIC = ("mozgas_log", "kamera_z_m", "tajolas_fok")
RECORDING_CATEGORICAL = ("feladat", "kep_meret")
COND_CELLS = ("mozgas_sav", "kamera_sav", "tajolas_sav")
MIN_NONZERO_SUBJECTS = 3    # arány-mutató kevert modellje csak akkor, ha csoportonként ennyi alanynál nem nulla

# a referencia-csonthosszakból (alanyonként; bal–jobb már átlagolva)
REF_BONES = {"torzs_cm": ["hip_mid–neck"], "nyak_orr_cm": ["neck–nose"],
             "felkar_cm": ["left_shoulder–left_elbow"], "alkar_cm": ["left_elbow–left_wrist"],
             "comb_cm": ["left_hip–left_knee"], "labszar_cm": ["left_knee–left_ankle"],
             "vallszelesseg_cm": ["neck–left_shoulder", "neck–right_shoulder"],
             "csiposzelesseg_cm": ["hip_mid–left_hip", "hip_mid–right_hip"]}


# ------------------------------------------------------------------ geometria
def body_yaw_deg(kp):
    """A törzs elfordulása a kamerához képest [°]: 0 = szemből, ±90 = profil, ±180 = háttal.

    A test bal felé mutató vektora (váll- és csípővonal összege) × a felfelé mutató (csípőközép → nyak)
    vektor = a test előre néző iránya. Kamera-tengelyekben (x jobbra, y le, z előre) a kamera felé
    néző test előre iránya −z.
    """
    x = with_root(np.asarray(kp, dtype=float))
    left = (x[:, KP["left_shoulder"]] - x[:, KP["right_shoulder"]]) + (x[:, KP["left_hip"]] - x[:, KP["right_hip"]])
    up = x[:, KP["neck"]] - x[:, HIP_MID]
    f = np.cross(left, up)
    return np.degrees(np.arctan2(f[:, 0], -f[:, 2]))


def body_height_px(kp2d):
    # a test látszó magassága a képen [px]: a test- és lábfejpontok (0–20) függőleges kiterjedése
    y = np.asarray(kp2d, dtype=float)[:, :21, 1]
    return np.nanmax(y, axis=1) - np.nanmin(y, axis=1)


def condition_series(rec):
    """Képkockánkénti körülmények a minden gyanús pontján interpolált, 1 Hz-en simított vázból.

    A hosszú kieséseket is lineárisan pótoljuk, hogy a hibás képkockák ne növeljék a mozgást; ott a
    mozgás tehát alulbecsült. Visszaad: mozgás [cm/s] (a testpontok átlagos sebessége a csípőközéphez
    képest), helyváltoztatás [cm/s] (cam_t), elfordulás [°], fordulási sebesség [°/s].
    """
    fps = rec["fps"]
    full = interpolate_gaps(np.asarray(rec["kp3d"], dtype=float), rec["mask"]["bad"])
    if len(full) > 15:
        full = lowpass(full, F_SMOOTH, fps)
    rel = pelvis_relative(full)                                                   # [mm]
    motion = np.linalg.norm(np.gradient(rel, axis=0), axis=-1).mean(axis=1) * fps / 10
    cam = np.asarray(rec["cam_t_clean"], dtype=float)
    travel = np.linalg.norm(np.gradient(cam, axis=0), axis=-1) * fps * 100
    yaw = body_yaw_deg(full)
    turn = np.abs(np.gradient(np.unwrap(np.radians(yaw)))) * fps
    return {"motion": motion, "travel": travel, "yaw": yaw, "turn": np.degrees(turn)}


# ------------------------------------------------------------------ ablakonkénti mutatók
def _window_noise(x, r, ok, static, null, w, fps):
    """Egy ablak zaja a zajbecslés módszereivel (mozgas.noise), a nyers, medencéhez viszonyított pontokon [mm].

    - Δ²: 1,4826 · MAD(Δ²x) / √6, csak az ablak frame_ok szakaszain belül (felső becslés mozgás közben);
    - kvázi-statikus: az 1 Hz-es simítás reziduálisának RMS-e a nyugalmi képkockákon, osztva a fehér zaj
      ugyanígy mért RMS-ével; csak ha a pontnak legalább MIN_STATIC_IN_WIN_S nyugalmi ideje van az ablakban.
    Pontonként számol, majd a pontok mediánja; x/y: a két tengely átlaga.
    """
    out = dict.fromkeys(["zaj_diff2_xy_mm", "zaj_diff2_z_mm", "zaj_kvazistat_xy_mm", "zaj_kvazistat_z_mm"], np.nan)
    parts = [np.diff(x[w][a:b], 2, axis=0) for a, b in runs(ok[w]) if b - a >= 3]
    d = np.concatenate(parts) if parts else np.empty((0,) + x.shape[1:])
    if len(d) >= MIN_DIFF2:
        sig = robust_std(d) / np.sqrt(6)                                             # (J, 3)
        out["zaj_diff2_xy_mm"] = float(np.median(sig[:, :2].mean(axis=1)))
        out["zaj_diff2_z_mm"] = float(np.median(sig[:, 2]))
    m = static[w]
    use = m.sum(axis=0) >= MIN_STATIC_IN_WIN_S * fps
    if use.sum() >= MIN_NOISE_JOINTS:
        rw = r[w][:, use]
        rms = np.sqrt(np.nanmean(np.where(m[:, use, None], rw, np.nan) ** 2, axis=0)) / null[use]
        out["zaj_kvazistat_xy_mm"] = float(np.median(rms[:, :2].mean(axis=1)))
        out["zaj_kvazistat_z_mm"] = float(np.median(rms[:, 2]))
    return out


def recording_windows(rec, window_s=WINDOW_S, pair_id=""):
    """Egy tisztított felvétel (iter_clean kimenete) nem átfedő, teljes ablakai; soronként egy ablak."""
    name, fps, M = rec["name"], rec["fps"], rec["mask"]
    subject, task, _ = io.parse_name(name)
    T = len(rec["kp3d"])
    W = int(round(window_s * fps))
    ok = np.asarray(rec["frame_ok"], dtype=bool)

    # zaj: ugyanaz a lánc, mint a mozgas.noise.recording_noise-ban
    segs = ok_segments(ok)
    x = pelvis_relative(rec["kp3d"])
    xs = smooth_segments(x, segs, fps)
    r = x - xs
    static = quasi_static_mask(xs, segs, fps)
    rng = np.random.default_rng([RANDOM_SEED, zlib.crc32(name.encode())])
    null = white_null(x.shape, segs, {"m": static}, fps, rng)["m"][0]
    null = np.where(np.isfinite(null) & (null > 0), null, 1.0)

    cond = condition_series(rec)
    height = body_height_px(rec["kp2d"])
    img_w, img_h = rec["img_size"]
    bad, ln, ham = (M[k][:, BODY] for k in ("bad", "len", "hampel"))
    short, long_ = M["short"][:, BODY], M["long"][:, BODY]
    rows = []
    for k in range(T // W):
        w = slice(k * W, (k + 1) * W)
        cz = rec["cam_t_clean"][w, 2]
        row = {
            "par": pair_id, "alany": subject, "csoport": io.group_of(name), "feladat": task, "felvetel": name,
            "ablak": k, "ablak_kezdet_s": round(k * W / fps, 2), "kepkockak": W,
            # hibamutatók
            "megbizhatatlan_arany": float(1 - ok[w].mean()),
            "gyanus_arany": float(bad[w].mean()),
            "gyanus_csonthossz_arany": float(ln[w].mean()),
            "gyanus_hampel_arany": float(ham[w].mean()),
            "osszement_frame_arany": float(M["frame"][w].mean()),
            "osszemenes_pct": float(100 * np.median(M["shrink"][w])),
            "interpolalt_arany": float(short[w].mean()),
            "hosszu_kieses_arany": float(long_[w].mean()),
            **_window_noise(x, r, ok, static, null, w, fps),
            "nyugalmi_arany": float(static[w].mean()),
            # körülmények
            "mozgas_cm_s": float(cond["motion"][w].mean()),
            "helyvaltoztatas_cm_s": float(cond["travel"][w].mean()),
            "kamera_z_m": float(np.median(cz)),
            "tajolas_fok": float(np.median(np.abs(cond["yaw"][w]))),
            "elfordulas_fok": float(np.median(cond["yaw"][w])),
            "fordulas_fok_s": float(np.median(cond["turn"][w])),
            "latszo_magassag_px": float(np.nanmedian(height[w])),
            "latszo_magassag_arany": float(np.nanmedian(height[w]) / img_h),
            "kep_meret": f"{img_w}x{img_h}",
        }
        row["mozgas_log"] = float(np.log(max(row["mozgas_cm_s"], 0.1)))
        rows.append(row)
    return rows


def technical_row(rec, pair_id=""):
    """Egy felvétel technikai tényezői: felbontás, FPS, fókusztávolság, kamera-távolság, látszó méret,
    és az alany referencia-csonthosszai (a T-pose referenciából, bal–jobb átlag)."""
    name, fps = rec["name"], rec["fps"]
    subject, task, _ = io.parse_name(name)
    img_w, img_h = rec["img_size"]
    focal = float(np.median(rec["focal"]))
    z = np.asarray(rec["cam_t_clean"][:, 2], dtype=float)
    ok = np.asarray(rec["frame_ok"], dtype=bool)
    height = body_height_px(rec["kp2d"])
    cond = condition_series(rec)
    ref, info = rec["bone_ref"], rec.get("ref_info", {})
    row = {
        "par": pair_id, "felvetel": name, "alany": subject, "csoport": io.group_of(name), "feladat": task,
        "hossz_s": round(len(z) / fps, 2), "kep_szelesseg_px": img_w, "kep_magassag_px": img_h,
        "fps": fps, "fps_forras": rec.get("fps_source", ""),
        "fokusz_px": focal, "fokusz_per_kepatlo": focal / np.hypot(img_w, img_h),
        "kamera_z_median_m": float(np.median(z)), "kamera_z_p10_m": float(np.percentile(z, 10)),
        "kamera_z_p90_m": float(np.percentile(z, 90)),
        "latszo_magassag_px": float(np.nanmedian(height)),
        "latszo_magassag_arany": float(np.nanmedian(height) / img_h),
        # 1 képpont mérete a test távolságában (z / f) – a becslő tényleges térbeli felbontása
        "mm_per_px": float(1000 * np.median(z) / focal),
        "tajolas_median_fok": float(np.median(np.abs(cond["yaw"]))),
        "mozgas_median_cm_s": float(np.median(cond["motion"])),
        "megbizhato_arany": float(ok.mean()),
        "ref_felvetel": info.get("recording", ""), "ref_tpose_frame_db": info.get("tpose_frames", np.nan),
        "ref_teljes_median": info.get("fallback", np.nan),
    }
    for col, bones in REF_BONES.items():
        row[col] = 100 * float(sum(ref[TREE_NAMES.index(b)] for b in bones))
    # boka → térd → csípő → csípőközép → nyak → orr: a testmagasság közelítése (fej teteje és talp nélkül)
    row["boka_orr_lanc_cm"] = row["labszar_cm"] + row["comb_cm"] + row["torzs_cm"] + row["nyak_orr_cm"]
    return row


def analyze_recordings(names=None, data_dir=io.DATA_DIR, cfg=DEFAULT, fps_info=None, pairs=None,
                       window_s=WINDOW_S, on_record=None, refs=None):
    """Felvételenként betölt és tisztít (egyszerre egy felvétel), visszaad: {"ablakok", "technikai"}.
    refs: kész alanyonkénti referencia (cleaning.subject_references); None: itt számolódik."""
    names = names or io.list_recordings(data_dir)
    pair_of = io.pair_of_subject(pairs) if pairs else {}
    win, tech = [], []
    for rec in iter_clean(names, data_dir, cfg, fps_info, refs):
        pid = pair_of.get(io.subject_of(rec["name"]), "")
        win += recording_windows(rec, window_s, pid)
        tech.append(technical_row(rec, pid))
        if on_record is not None:
            on_record(rec)
        del rec
    return {"ablakok": add_bands(pd.DataFrame(win)), "technikai": pd.DataFrame(tech)}


def technical_subject(tech):
    """Alanyonként: felbontás(ok), FPS, fókusz, távolság, látszó méret és a referencia-csonthosszak."""
    def uniq(s):
        return ", ".join(str(v) for v in pd.unique(s))

    tech = tech.assign(kep_meret=tech["kep_szelesseg_px"].astype(str) + "x" + tech["kep_magassag_px"].astype(str))
    agg = {"par": ("par", "first"), "csoport": ("csoport", "first"), "felvetelek": ("felvetel", "size"),
           "osszhossz_s": ("hossz_s", "sum"), "kep_meret": ("kep_meret", uniq), "fps": ("fps", uniq),
           "fps_forras": ("fps_forras", uniq), "fokusz_px": ("fokusz_px", uniq),
           "kamera_z_median_m": ("kamera_z_median_m", "median"),
           "latszo_magassag_px": ("latszo_magassag_px", "median"), "mm_per_px": ("mm_per_px", "median"),
           "ref_felvetel": ("ref_felvetel", "first"), "ref_tpose_frame_db": ("ref_tpose_frame_db", "first")}
    agg.update({c: (c, "first") for c in [*REF_BONES, "boka_orr_lanc_cm"]})
    return tech.groupby("alany").agg(**agg)


# ------------------------------------------------------------------ sávok és illesztett összevetés
def add_bands(df):
    """Sávváltozók a körülményekhez (rendezett kategóriák): mozgas_sav, kamera_sav, tajolas_sav."""
    df = df.copy()
    for col, (band, edges, labels) in BANDS.items():
        if col not in df:
            continue
        if labels is None:
            labels = [_band_label(a, b) for a, b in zip(edges[:-1], edges[1:])]
        df[band] = pd.cut(df[col], list(edges), labels=list(labels), right=False)
    return df


def _band_label(a, b):
    fmt = lambda v: f"{v:g}".replace(".", ",")          # noqa: E731
    return f"≥ {fmt(a)}" if np.isinf(b) else f"{fmt(a)}–{fmt(b)}"


def band_table(df, band, metrics=tuple(ERROR_METRICS), subject_col="alany"):
    """Sávonként és alanyonként: ablakszám és a hibamutatók átlaga (hosszú formátum)."""
    g = df.groupby([band, subject_col], observed=True)
    out = g[list(metrics)].mean()
    out.insert(0, "n_ablak", g.size())
    out.insert(1, "csoport", g["csoport"].first())
    return out.reset_index().rename(columns={band: "sav"}).assign(korulmeny=band)


def _cell_means(d, metric, cells, min_n, subject_col):
    # cellánként a csoport értéke: a cellában legalább min_n ablakkal szereplő alanyok átlagainak átlaga
    # (minden alany azonos súllyal); "size": ezeknek az alanyoknak az ablakszáma
    s = d.groupby([*cells, subject_col], observed=True)[metric].agg(["mean", "size"])
    s = s[s["size"] >= min_n]
    return s.groupby(level=list(cells), observed=True).agg(mean=("mean", "mean"), size=("size", "sum"))


def matched_difference(df, metrics=tuple(ERROR_METRICS), cells=COND_CELLS, min_n=MIN_CELL, pair_col="par",
                       subject_col="alany"):
    """Párcsoportonként a beteg − kontroll különbség nyersen és hasonló körülmények között (cellákra illesztve).

    Cella = a megadott sávok (és pl. a feladat) kombinációja. Egy csoport cellaértéke a cellában legalább
    min_n ablakkal szereplő alanyai átlagának átlaga (a 2 + 2-es párcsoportban minden alany azonos súllyal;
    1 + 1-nél ez egyszerűen az alany átlaga). Közös a cella, ha mindkét csoportból van ilyen alany. Az
    illesztett különbség a közös cellák különbségeinek a felhasznált ablakok számával súlyozott átlaga.
    A közös cellákba eső ablakok aránya megmutatja, mennyire más körülmények között készültek a felvételek.
    """
    cells = list(cells)
    rows = []
    for pid, d in df.groupby(pair_col):
        for m in metrics:
            dm = d.dropna(subset=[m])
            c, b = dm[dm["csoport"] == "kontroll"], dm[dm["csoport"] == "beteg"]
            if c.empty or b.empty:
                continue
            gc, gb = (_cell_means(x, m, cells, min_n, subject_col) for x in (c, b))
            j = gc.join(gb, lsuffix="_k", rsuffix="_b", how="inner")
            w = j["size_k"] + j["size_b"]
            raw_k, raw_b = (x.groupby(subject_col)[m].mean().mean() for x in (c, b))
            row = {"par": pid, "mutato": m, "cellak": " × ".join(cells),
                   "kontroll_alanyok": c[subject_col].nunique(), "beteg_alanyok": b[subject_col].nunique(),
                   "kontroll_nyers": raw_k, "beteg_nyers": raw_b, "kulonbseg_nyers": raw_b - raw_k,
                   "kozos_cellak": len(j), "kontroll_kozos_arany": j["size_k"].sum() / len(c),
                   "beteg_kozos_arany": j["size_b"].sum() / len(b)}
            if len(j):
                row.update({"kontroll_illesztett": np.average(j["mean_k"], weights=w),
                            "beteg_illesztett": np.average(j["mean_b"], weights=w),
                            "kulonbseg_illesztett": np.average(j["mean_b"] - j["mean_k"], weights=w),
                            # a cellák közti különbségek egyirányúsága: hány közös cellában nagyobb a beteg értéke
                            "cellak_beteg_nagyobb": int((j["mean_b"] > j["mean_k"]).sum())})
            rows.append(row)
    return pd.DataFrame(rows)


def common_support(df, cells=COND_CELLS, min_n=MIN_CELL, pair_col="par", subject_col="alany"):
    """Ablakonként: közös cellába esik-e (a matched_difference szabálya: az ablak alanyának legalább min_n
    ablaka van a cellában, és a párcsoport másik csoportjából is van ilyen alany ugyanott)."""
    key = [pair_col, *cells]
    n = df.groupby([*key, "csoport", subject_col], observed=True).size().rename("n").reset_index()
    ok = n[n["n"] >= min_n]
    groups = ok.groupby(key, observed=True)["csoport"].nunique()
    common = {tuple(map(str, k)) for k in groups.index[groups == 2]}
    ok_subject = {tuple(map(str, k)) for k in ok[[*key, subject_col]].itertuples(index=False, name=None)}
    keys = df[[*key, subject_col]].astype(str).itertuples(index=False, name=None)
    return pd.Series([k[:-1] in common and k in ok_subject for k in keys], index=df.index, name="kozos_cella")


MATCH_VARIANTS = {
    "feladat": ("feladat",),
    "mozgás": ("mozgas_sav",),
    "mozgás × távolság × tájolás": ("mozgas_sav", "kamera_sav", "tajolas_sav"),
    "mozgás × távolság × tájolás × feladat": ("mozgas_sav", "kamera_sav", "tajolas_sav", "feladat"),
}


def matched_variants(df, metrics=tuple(ERROR_METRICS), variants=MATCH_VARIANTS, min_n=MIN_CELL):
    # a matched_difference több cellafelosztással, egy táblában ('illesztes' oszlop)
    out = [matched_difference(df, metrics, cells, min_n).assign(illesztes=name) for name, cells in variants.items()]
    out = pd.concat(out, ignore_index=True)
    return out[["par", "illesztes", *[c for c in out.columns if c not in ("par", "illesztes")]]]


def task_table(df, metrics=tuple(ERROR_METRICS), pair_col="par"):
    """Feladatonként a pár két alanyának ablakátlagai és a körülmények mediánjai egymás mellett."""
    agg = {m: (m, "mean") for m in metrics}
    agg.update({f"{c}_median": (c, "median") for c in CONDITIONS})
    t = df.groupby([pair_col, "feladat", "csoport", "alany"]).agg(n_ablak=("ablak", "size"), **agg)
    return t.reset_index()


def report_tables(windows, tech):
    """Az outputs/bias/ táblái: {fájlnév-tő: DataFrame}."""
    bands = pd.concat([band_table(windows, b) for b, _, _ in BANDS.values()], ignore_index=True)
    cells = pd.concat([matched_cells(windows, m).assign(mutato=m)
                       for m in ("gyanus_arany", "megbizhatatlan_arany", "zaj_diff2_xy_mm", "zaj_diff2_z_mm")],
                      ignore_index=True)
    support = (windows.assign(kozos_cella=common_support(windows))
               .groupby(["par", "alany", "csoport", "feladat", "felvetel"], as_index=False)
               .agg(n_ablak=("ablak", "size"), kozos_cella_arany=("kozos_cella", "mean")))
    return {"ablakok": windows, "technikai_felvetel": tech, "technikai_alany": technical_subject(tech).reset_index(),
            "kozos_tamasz": support,
            "savok": bands[["korulmeny", "sav", *[c for c in bands.columns if c not in ("korulmeny", "sav")]]],
            "feladatok": task_table(windows), "illesztett_kulonbseg": matched_variants(windows),
            "illesztett_cellak": cells}


CURVE_METRICS = (["megbizhatatlan_arany", "gyanus_csonthossz_arany", "gyanus_hampel_arany", "osszement_frame_arany"],
                 ["zaj_diff2_xy_mm", "zaj_diff2_z_mm", "zaj_kvazistat_xy_mm", "zaj_kvazistat_z_mm"])
MAX_HUE_SUBJECTS = 10   # ennél több alanynál az ábrák csoportonként színeznek (különben olvashatatlanok)


def write_report(tables, out_dir, figures=True):
    """A report_tables táblái CSV-be, az ábrák az out_dir/abrak/ alá. Az illesztett különbség ábrája páronként
    készül (több párnál a fájlnév végén a pár). Visszaad: a mentett fájlok listája."""
    from . import viz
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for key, df in tables.items():
        df.to_csv(out_dir / f"{key}.csv", index=False, encoding="utf-8")
        paths.append(out_dir / f"{key}.csv")
    if figures:
        fig_dir = out_dir / "abrak"
        w = tables["ablakok"]
        hue = "alany" if w["alany"].nunique() <= MAX_HUE_SUBJECTS else "csoport"
        viz.plot_bias_curves(w, CURVE_METRICS[0], hue=hue, name="hibaarany_korulmenyek", fig_dir=fig_dir, show=False)
        viz.plot_bias_curves(w, CURVE_METRICS[1], hue=hue, name="zaj_korulmenyek", fig_dir=fig_dir, show=False)
        # sok alanynál a körülmények csoportbontás nélkül: a mozgásmennyiség csoportonként már mozgásjellemző-összevetés
        viz.plot_bias_conditions(w, hue=None if hue == "csoport" else hue, fig_dir=fig_dir, show=False)
        m = tables["illesztett_kulonbseg"]
        pairs = list(dict.fromkeys(m["par"]))
        for pid in pairs:
            viz.plot_matched(m, pair=pid, name="illesztett_kulonbseg" + (f"_{pid}" if len(pairs) > 1 else ""),
                             fig_dir=fig_dir, show=False)
        viz.plot_technical(tables["technikai_felvetel"], fig_dir=fig_dir, show=False)
        paths += sorted(fig_dir.glob("*.png"))
    return paths


def matched_cells(df, metric, cells=("mozgas_sav", "kamera_sav", "tajolas_sav"), min_n=MIN_CELL, pair_col="par"):
    # a közös cellák részletesen (cellánként a két alany átlaga és ablakszáma) egy mutatóra
    cells = list(cells)
    out = []
    for pid, d in df.dropna(subset=[metric]).groupby(pair_col):
        t = d.pivot_table(index=cells, columns="csoport", values=metric, aggfunc=["mean", "size"], observed=True)
        t.columns = [f"{grp}_{'atlag' if s == 'mean' else 'n'}" for s, grp in t.columns]
        need = ["kontroll_n", "beteg_n"]
        if not set(need) <= set(t.columns):
            continue
        t = t[(t["kontroll_n"] >= min_n) & (t["beteg_n"] >= min_n)]
        out.append(t.assign(par=pid, kulonbseg=t["beteg_atlag"] - t["kontroll_atlag"]).reset_index())
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


# ------------------------------------------------------------------ páros összevetés
def check_pairs(df, min_pairs=MIN_PAIRS, pair_col="par", subject_col="alany", group_col="csoport"):
    """A teljes párcsoportok listája: amelyekben legalább egy kontroll és egy beteg alany van.

    Egy párcsoportban nem kell pontosan 1 + 1 alany (lehet 2 + 2 is); az egycsoportos párcsoport (csak kontroll) a
    páros eszközökből kimarad.
    Egy alany csak egy párcsoportban és egy csoportban szerepelhet. Kevés teljes párcsoportnál ValueError
    (egy-két párnál a csoport = alany, a próba értelmetlen).
    """
    d = df.dropna(subset=[pair_col])
    d = d[d[pair_col].astype(str) != ""]
    multi = d.groupby(subject_col)[[pair_col, group_col]].nunique()
    bad = multi[(multi > 1).any(axis=1)]
    if len(bad):
        raise ValueError(f"több párcsoportban vagy csoportban is szereplő alany: {list(bad.index)}")
    per = d.groupby([pair_col, group_col])[subject_col].nunique().unstack(fill_value=0)
    complete = per[(per.get("kontroll", 0) >= 1) & (per.get("beteg", 0) >= 1)]
    if len(complete) < min_pairs:
        raise ValueError(f"{len(complete)} teljes pár(csoport) van, a próbához legalább {min_pairs} kell (MIN_PAIRS); "
                         "egy párnál a csoport egybeesik az alannyal, ezért csak leíró összevetés lehetséges")
    return list(complete.index)


def subject_agg(metric):
    # alanyszintű összesítés: az arányoknál átlag (az egyforma hosszú ablakokon = az alany teljes aránya; a medián
    # a sok 0-s ablak miatt szinte mindig 0 volna), a zajnál medián (robusztus a mozgásos ablakokra)
    return "mean" if metric.endswith("_arany") else "median"


def subject_level(df, metrics, by=(), agg=None, pair_col="par", subject_col="alany", group_col="csoport"):
    """Ablak- vagy felvétel-szintű sorokból alanyszintű értékek (a statisztikai egység az alany/pár).
    agg=None: mutatónként subject_agg (arány: átlag, zaj: medián); különben minden mutatóra ez."""
    keys = [pair_col, subject_col, group_col, *by]
    return df.groupby(keys, as_index=False).agg({m: agg or subject_agg(m) for m in metrics})


def cliffs_delta(x, y):
    """Cliff-féle delta: P(x > y) − P(x < y), x és y összes párosítására (−1 … 1)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    s = np.sign(x[:, None] - y[None, :])
    return float(s.mean())


def paired_comparison(subj, metrics, by=None, n_boot=N_BOOT, seed=RANDOM_SEED, min_pairs=MIN_PAIRS,
                      pair_col="par", group_col="csoport", within="mean", alternative="two-sided"):
    """Mutatónként (és by szerint rétegezve) a beteg − kontroll páros összevetése.

    subj: alanyszintű tábla (subject_level). Párcsoportonként egy kontroll- és egy betegérték: ha egy
    csoportból több alany van a párcsoportban, azok átlaga (within; két alanynál ez a
    mediánnal azonos); az egycsoportos párcsoport kimarad. Páros Wilcoxon
    előjeles rangpróba a páronkénti különbségen (≤ 50 párnál, nulla különbség és kötés nélkül egzakt; a scipy
    alapértelmezése), Cliff-féle delta a beteg és a kontroll értékek között, percentilis bootstrap
    intervallummal, amelyben a PÁROKAT mintavételezzük visszatevéssel (a párosítás megmarad).
    alternative: "two-sided" (alap), "greater" (H1: a betegnél nagyobb) vagy "less"; lehet szótár is
    {mutató: irány}. A Cliff-féle delta intervalluma mindig kétoldali.
    """
    rng = np.random.default_rng(seed)
    strata = [((), subj)] if by is None else list(subj.groupby(by))
    rows = []
    for key, d in strata:
        for m in metrics:
            w = d.pivot_table(index=pair_col, columns=group_col, values=m, aggfunc=within).dropna()
            if len(w) < min_pairs:
                raise ValueError(f"{m}{' ' + str(key) if by else ''}: {len(w)} teljes pár, legalább {min_pairs} kell")
            k, b = w["kontroll"].to_numpy(), w["beteg"].to_numpy()
            diff = b - k
            alt = alternative.get(m, "two-sided") if isinstance(alternative, dict) else alternative
            res = stats.wilcoxon(b, k, alternative=alt) if np.any(diff != 0) else None
            delta = cliffs_delta(b, k)
            idx = rng.integers(0, len(w), size=(n_boot, len(w)))
            boot = np.array([cliffs_delta(b[i], k[i]) for i in idx])
            row = {} if by is None else dict(zip([by] if isinstance(by, str) else by, np.atleast_1d(key)))
            row.update({"mutato": m, "n_par": len(w), "kontroll_median": np.median(k), "beteg_median": np.median(b),
                        "kulonbseg_median": np.median(diff), "beteg_nagyobb_par": int((diff > 0).sum()),
                        "alternativa": alt, "wilcoxon_W": np.nan if res is None else float(res.statistic),
                        "wilcoxon_p": 1.0 if res is None else float(res.pvalue),
                        "cliff_delta": delta, "cliff_also": float(np.percentile(boot, 2.5)),
                        "cliff_felso": float(np.percentile(boot, 97.5))})
            rows.append(row)
    return pd.DataFrame(rows)


def paired_by_stratum(subj, metrics, by, n_boot=N_BOOT, min_pairs=MIN_PAIRS):
    """paired_comparison rétegenként és mutatónként külön; ahol kevés a teljes pár (vagy a réteg egyik
    csoportja hiányzik), nem áll le, hanem a 'kihagyva' táblába írja az okot. Visszaad: (eredmény, kihagyva)."""
    rows, skipped = [], []
    for key, d in subj.groupby(by):
        for m in metrics:
            if d[m].notna().sum() == 0:
                continue                                     # a mutató ennél a rétegnél nem értelmes
            try:
                r = paired_comparison(d, [m], n_boot=n_boot, min_pairs=min_pairs)
            except (ValueError, KeyError) as e:
                msg = str(e) if isinstance(e, ValueError) else f"hiányzó csoport: {e}"
                skipped.append({by: key, "mutato": m, "ok": msg})
                continue
            rows.append(r.assign(**{by: key}))
    res = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=[by, "mutato"])
    return res, pd.DataFrame(skipped, columns=[by, "mutato", "ok"])


def bh_qvalues(p):
    """Benjamini–Hochberg q-értékek (a NaN p-k NaN-ok maradnak)."""
    p = np.asarray(p, dtype=float)
    q = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    n = ok.sum()
    if n:
        order = np.argsort(p[ok])
        ranked = p[ok][order] * n / np.arange(1, n + 1)
        ranked = np.minimum.accumulate(ranked[::-1])[::-1]
        vals = np.empty(n)
        vals[order] = np.minimum(ranked, 1.0)
        q[ok] = vals
    return q


# ------------------------------------------------------------------ kevert modell
def _design(df, numeric, categorical, group_col, reference):
    cols, names = [np.ones(len(df))], ["konstans"]
    ref_group = reference.get(group_col, "kontroll")
    for lev in sorted(df[group_col].astype(str).unique()):
        if lev != ref_group:
            cols.append((df[group_col].astype(str) == lev).to_numpy(float))
            names.append(f"{group_col}={lev} (ref: {ref_group})")
    for c in numeric:
        cols.append(df[c].to_numpy(float))
        names.append(c)
    for c in categorical:
        levels = sorted(df[c].astype(str).unique())
        ref = str(reference.get(c, levels[0]))
        if ref not in levels:                       # a referenciaszint ebben a részadatban nincs: a leggyakoribb
            ref = df[c].astype(str).value_counts().idxmax()
        for lev in levels:
            if lev != ref:
                cols.append((df[c].astype(str) == lev).to_numpy(float))
                names.append(f"{c}={lev} (ref: {ref})")
    return np.column_stack(cols), names


def transform_outcome(y, transform=None, eps=1e-3):
    # None: változatlan; "log": log(y); "logit": logit(y), a 0 és 1 közelében eps-re vágva (arányokhoz)
    y = np.asarray(y, dtype=float)
    if transform is None:
        return y
    if transform == "log":
        return np.log(y)
    if transform == "logit":
        p = np.clip(y, eps, 1 - eps)
        return np.log(p / (1 - p))
    raise ValueError(f"ismeretlen transzformáció: {transform!r}")


def _reml_parts(log_gamma, X, y, gid, n_g):
    # véletlen tengelymetszetes modell: V = σ²(I + γ·J) csoportonként; a profilozott REML-hez szükséges tagok
    gamma = np.exp(log_gamma)
    c = gamma / (1 + n_g * gamma)                                   # (G,)
    Sx = np.zeros((len(n_g), X.shape[1]))
    np.add.at(Sx, gid, X)
    Sy = np.bincount(gid, weights=y, minlength=len(n_g))
    XtHX = X.T @ X - (Sx * c[:, None]).T @ Sx
    XtHy = X.T @ y - (Sx * c[:, None]).T @ Sy
    beta = np.linalg.solve(XtHX, XtHy)
    r = y - X @ beta
    Sr = np.bincount(gid, weights=r, minlength=len(n_g))
    rHr = r @ r - (c * Sr ** 2).sum()
    N, p = X.shape
    sigma2 = rHr / (N - p)
    _, logdet = np.linalg.slogdet(XtHX)
    ll = -0.5 * ((N - p) * np.log(sigma2) + np.log1p(n_g * gamma).sum() + logdet + (N - p))
    return ll, beta, sigma2, XtHX, gamma


def mixed_model(df, outcome, numeric=("mozgas_log", "kamera_z_m"), categorical=("tajolas_sav", "feladat"),
                group_col="csoport", subject_col="alany", transform=None, reference=None,
                min_subjects=2 * MIN_PAIRS):
    """Lineáris kevert modell (REML): outcome ~ csoport + numeric + categorical + (1 | alany).

    Az alany véletlen tengelymetszete veszi fel, hogy egy alany ablakai/felvételei nem függetlenek.
    A szabadságfok "between-within" szerinti: az alanyon belül állandó tagokra (konstans, csoport)
    G − (ilyen tagok száma), a többire N − G − (többi tag száma). Az ablakok időbeli autokorrelációját a
    modell nem kezeli; a csoporthatás bizonytalanságát a G alanyszám határozza meg.
    Visszaad: {"egyutthatok", "sigma2", "tau2", "icc", "n", "n_alany", "reml_ll"}.
    """
    reference = {"csoport": "kontroll", "tajolas_sav": "szemből", **(reference or {})}
    d = df.dropna(subset=[outcome, *numeric, *categorical, subject_col])
    y = transform_outcome(d[outcome], transform)
    keep = np.isfinite(y)
    d, y = d[keep], y[keep]
    subjects, gid = np.unique(d[subject_col].astype(str), return_inverse=True)
    G = len(subjects)
    if G < min_subjects:
        raise ValueError(f"{G} alany van, a kevert modellhez legalább {min_subjects} kell")
    X, names = _design(d, numeric, categorical, group_col, reference)
    if np.linalg.matrix_rank(X) < X.shape[1]:
        raise ValueError("a tervmátrix nem teljes rangú (pl. egy kategória csak egy szinttel, vagy egybeeső változók)")
    n_g = np.bincount(gid).astype(float)

    res = optimize.minimize_scalar(lambda lg: -_reml_parts(lg, X, y, gid, n_g)[0], bounds=(-15, 8), method="bounded")
    ll, beta, sigma2, XtHX, gamma = _reml_parts(res.x, X, y, gid, n_g)
    if gamma < 1e-6:                    # a határon (τ² ≈ 0) a modell OLS-sé válik
        gamma = 0.0
        ll, beta, sigma2, XtHX, _ = _reml_parts(-np.inf, X, y, gid, n_g)
    cov = sigma2 * np.linalg.inv(XtHX)
    se = np.sqrt(np.diag(cov))

    # between-within szabadságfok
    between = np.array([np.allclose(np.bincount(gid, weights=X[:, k] ** 2) / n_g,
                                    (np.bincount(gid, weights=X[:, k]) / n_g) ** 2) for k in range(X.shape[1])])
    df_b, df_w = G - between.sum(), len(y) - G - (~between).sum()
    dof = np.where(between, df_b, df_w).astype(float)
    tval = beta / se
    with np.errstate(invalid="ignore"):
        p = np.where(dof > 0, 2 * stats.t.sf(np.abs(tval), np.maximum(dof, 1)), np.nan)
        q = np.where(dof > 0, stats.t.ppf(0.975, np.maximum(dof, 1)), np.nan)
    coef = pd.DataFrame({"tag": names, "szint": np.where(between, "alany", "ablak"), "becsles": beta, "se": se,
                         "df": dof, "ci_also": beta - q * se, "ci_felso": beta + q * se, "t": tval, "p": p})
    tau2 = gamma * sigma2
    return {"egyutthatok": coef, "sigma2": float(sigma2), "tau2": float(tau2), "icc": float(tau2 / (tau2 + sigma2)),
            "n": int(len(y)), "n_alany": G, "reml_ll": float(ll), "kimenet": outcome, "transzformacio": transform}


def metric_transform(metric):
    # arány: logit, zaj (mm): log
    return "logit" if metric.endswith("_arany") else "log"


def group_effect_models(df, metrics=tuple(STAT_METRICS), numeric=MODEL_NUMERIC, categorical=MODEL_CATEGORICAL,
                        by=None, reference=None, min_subjects=2 * MIN_PAIRS):
    """mixed_model mutatónként (és by szerint rétegenként): QC ~ csoport + numeric + categorical + (1 | alany).

    Arányok logit, zaj log skálán (metric_transform). A rétegben egyszintű (vagy hiányzó) kategória kimarad
    a modellből, az egycsoportos réteg (pl. sitting) is. Arány-mutatónál, ha valamelyik csoportban
    MIN_NONZERO_SUBJECTS-nél kevesebb alanynál nem nulla az érték, a modell nem fut (a 'hiba' oszlop írja):
    ott a logit-skálájú kimenet szinte állandó, és a modell elfajult (pl. 1. feladat, összement képkocka).
    Visszaad: (a csoporthatás sorai, az összes együttható). 'csoport_szorzo' = exp(becslés): zajnál arány
    (beteg / kontroll), aránynál esélyhányados. q_bh: Benjamini–Hochberg a tábla összes p-jén.
    """
    reference = {**MODEL_REFERENCE, **(reference or {})}
    strata = [("összes", df)] if by is None else list(df.groupby(by))
    rows, coefs = [], []
    for key, d in strata:
        if d["csoport"].nunique() < 2:
            continue
        cat = tuple(c for c in categorical if c in d and d[c].dropna().nunique() > 1)
        # ha a felbontás a feladattal egybeesik (feladatonként egyféle felbontás; pl. a főpróbában csak a sitting
        # 1920×1080), a két tag együtt nem becsülhető: a felbontás kimarad
        if {"kep_meret", "feladat"} <= set(cat) and (d.groupby("feladat")["kep_meret"].nunique() <= 1).all():
            cat = tuple(c for c in cat if c != "kep_meret")
        num = tuple(c for c in numeric if c in d)
        for m in metrics:
            tr = metric_transform(m)
            base = {"reteg": key, "mutato": m, "transzformacio": tr, "kovariansok": ", ".join((*num, *cat))}
            if tr == "logit":
                nz = d.loc[d[m] > 0].groupby("csoport")["alany"].nunique()
                nk, nb = int(nz.get("kontroll", 0)), int(nz.get("beteg", 0))
                if min(nk, nb) < MIN_NONZERO_SUBJECTS:
                    rows.append({**base, "hiba": f"kevés alanynál nem nulla (kontroll {nk}, beteg {nb}; csoportonként "
                                                 f"legalább {MIN_NONZERO_SUBJECTS} kell)"})
                    continue
            try:
                res = mixed_model(d, m, numeric=num, categorical=cat, transform=tr, reference=reference,
                                  min_subjects=min_subjects)
            except ValueError as e:
                rows.append({**base, "hiba": str(e)})
                continue
            c = res["egyutthatok"]
            g = c[c["tag"].str.startswith("csoport=")].iloc[0]
            rows.append({**base, "n": res["n"], "n_alany": res["n_alany"], "icc": res["icc"],
                         **{f"csoport_{k}": g[k] for k in ("becsles", "se", "df", "ci_also", "ci_felso", "p")},
                         "csoport_szorzo": float(np.exp(g["becsles"])), "hiba": ""})
            coefs.append(c.assign(reteg=key, mutato=m))
    t = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["reteg", "mutato", "transzformacio", "kovariansok",
                                                              "hiba"])
    if "csoport_p" in t:
        t["q_bh"] = bh_qvalues(t["csoport_p"])
    return t, (pd.concat(coefs, ignore_index=True) if coefs else pd.DataFrame())


def recording_level(windows, metrics=tuple(STAT_METRICS)):
    """Felvétel-szintű sorok az ablakokból: a QC-mutatók subject_agg szerint (arány: átlag, zaj: medián),
    a körülmények: a log-mozgás átlaga, a távolság és a tájolás mediánja, valamint a felbontás."""
    keys = ["par", "alany", "csoport", "feladat", "felvetel"]
    how = {m: subject_agg(m) for m in metrics}
    how.update({c: f for c, f in (("mozgas_log", "mean"), ("kamera_z_m", "median"), ("tajolas_fok", "median"),
                                  ("kep_meret", "first")) if c in windows})
    return windows.groupby(keys, as_index=False).agg(how)


def residualize(df, features, numeric=RECORDING_NUMERIC, categorical=RECORDING_CATEGORICAL):
    """A QC-mutatók a körülményekre illesztve: mutatónként (arány: logit, zaj: log) a körülményekre vett
    legkisebb négyzetes illesztés reziduálisa, CSOPORTCÍMKE NÉLKÜL. Így az osztályozó azt nézi, marad-e
    minőségi különbség, ha a mozgás, a távolság, a tájolás, a feladat és a felbontás hatását levesszük.
    Címkét nem használ, ezért a permutációs teszt érvényes marad. Az egyszintű kategória kimarad."""
    d = df.copy()
    Z = [np.ones(len(d))] + [d[c].to_numpy(float) for c in numeric if c in d]
    for c in categorical:
        if c in d and d[c].nunique() > 1:
            Z += [(d[c].astype(str) == lev).to_numpy(float) for lev in sorted(d[c].astype(str).unique())[1:]]
    Z = np.column_stack(Z)
    for f in features:
        y = transform_outcome(d[f], metric_transform(f))
        ok = np.isfinite(y) & np.isfinite(Z).all(axis=1)
        r = np.full(len(d), np.nan)
        if ok.sum() > Z.shape[1]:
            beta = np.linalg.lstsq(Z[ok], y[ok], rcond=None)[0]
            r[ok] = y[ok] - Z[ok] @ beta
        d[f] = r
    return d


# ------------------------------------------------------------------ "csak-minőség" osztályozó
def _classifier(C):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=C, max_iter=1000))


def lopo_splits(pair):
    """Leave-one-pair-out felosztás: páronként (pár, tanító maszk, teszt maszk); a teszt a pár összes sora,
    a tanító minden más pár sora."""
    pair = np.asarray(pair)
    for pid in np.unique(pair):
        test = pair == pid
        yield pid, ~test, test


def lopo_split_table(pair, subject):
    """A LOPO-felosztás ellenőrizhető leírása: foldonként a teszt pár és alanyai, a tanító párok és alanyok
    száma, és a tanító–teszt átfedés párokban és alanyokban (mindkettőnek üresnek kell lennie)."""
    pair, subject = np.asarray(pair).astype(str), np.asarray(subject).astype(str)
    rows = []
    for pid, train, test in lopo_splits(pair):
        tr_p, te_p = set(pair[train]), set(pair[test])
        tr_s, te_s = set(subject[train]), set(subject[test])
        rows.append({"teszt_par": pid, "teszt_alanyok": ", ".join(sorted(te_s)), "n_teszt_sor": int(test.sum()),
                     "n_tanito_sor": int(train.sum()), "tanito_parok_db": len(tr_p), "tanito_alanyok_db": len(tr_s),
                     "atfedes_par": ", ".join(sorted(tr_p & te_p)), "atfedes_alany": ", ".join(sorted(tr_s & te_s))})
    return pd.DataFrame(rows)


def _lopo_scores(X, y, pair, subject, C):
    # leave-one-pair-out: minden párra a többi páron tanítunk; alanyonként a sorok előrejelzett valószínűségének átlaga
    scores = {}
    for pid, train, test in lopo_splits(pair):
        model = _classifier(C).fit(X[train], y[train])
        prob = model.predict_proba(X[test])[:, 1]
        for s in np.unique(subject[test]):
            scores[s] = float(prob[subject[test] == s].mean())
    return scores


def _subject_auc(scores, label_of):
    from sklearn.metrics import roc_auc_score
    s = sorted(scores)
    return float(roc_auc_score([label_of[k] for k in s], [scores[k] for k in s]))


def _null_aucs(X, pair, subject, members, draws, C):
    # a permutációs null egy szelete: kiosztásonként (párcsoportonként a "betegek" halmaza) a teljes LOPO-AUC
    out = []
    for draw in draws:
        labels = {s: int(s in sick) for subs, sick in zip(members, draw) for s in subs}
        yy = np.array([labels[s] for s in subject])
        out.append(_subject_auc(_lopo_scores(X, yy, pair, subject, C), labels))
    return out


def quality_classifier(df, features=tuple(QC_FEATURES), n_perm=N_PERM, C=1.0, seed=RANDOM_SEED,
                       min_pairs=MIN_PAIRS, pair_col="par", subject_col="alany", group_col="csoport", n_jobs=1):
    """Megkülönböztethető-e a két csoport KIZÁRÓLAG a becslés minőségéből?

    Logisztikus regresszió (medián-pótlás, standardizálás) a QC-mutatókon; a sorok lehetnek ablakok,
    felvételek vagy alany × feladat összesítések. Leave-one-pair-out keresztvalidáció (egység: a teljes
    párcsoport, check_pairs): a kihagyott párcsoport alanyai az előrejelzett valószínűségek átlagát kapják.
    Mérőszámok alanyszinten: AUC, kiegyensúlyozott pontosság (0,5-ös küszöb) és a párcsoporton belüli
    (beteg, kontroll) alanypárok aránya, ahol a beteg kapja a nagyobb valószínűséget.
    Permutációs teszt: a csoportcímkéket párcsoporton belül keverjük (a csoportlétszám marad; 1 + 1-nél a két
    alany 1/2 eséllyel cserél), és a teljes keresztvalidációt megismételjük; ha a lehetséges kiosztások
    száma ≤ n_perm, mindet végigszámoljuk (egzakt).
    p = a nullhipotézis szerinti AUC-k aránya, amelyek ≥ a megfigyeltnél (a megfigyelt is a null része).
    n_jobs: a permutációk párhuzamos folyamatai (joblib); a kiosztások előre rögzítettek, így az eredmény nem
    függ tőle.
    """
    pairs = check_pairs(df, min_pairs, pair_col, subject_col, group_col)
    d = df[df[pair_col].isin(pairs)].reset_index(drop=True)
    X = d[list(features)].to_numpy(float)
    pair, subject = d[pair_col].astype(str).to_numpy(), d[subject_col].astype(str).to_numpy()
    y = (d[group_col] == "beteg").to_numpy(int)
    label_of = dict(zip(subject, y))
    members = [sorted(d.loc[d[pair_col] == p, subject_col].astype(str).unique()) for p in pairs]

    def evaluate(labels):
        yy = np.array([labels[s] for s in subject])
        sc = _lopo_scores(X, yy, pair, subject, C)
        return sc, _subject_auc(sc, labels)

    scores, auc = evaluate(label_of)
    pair_ok = [scores[b] > scores[k] for subs in members for b in subs if label_of[b] == 1
               for k in subs if label_of[k] == 0]
    pred = {s: int(v >= 0.5) for s, v in scores.items()}
    sens = np.mean([pred[s] for s in scores if label_of[s] == 1])
    spec = np.mean([1 - pred[s] for s in scores if label_of[s] == 0])

    # permutációs null: párcsoporton belüli címkekeverés; párcsoportonként a lehetséges "ki a beteg" kiosztások
    options = [[set(c) for c in itertools.combinations(subs, sum(label_of[s] for s in subs))] for subs in members]
    n_pairs = len(members)
    if math.prod(len(o) for o in options) <= n_perm:
        draws = list(itertools.product(*options))
        exact = True
    else:
        u = np.random.default_rng(seed).random((n_perm, n_pairs))
        draws = [[o[int(v * len(o))] for o, v in zip(options, row)] for row in u]
        exact = False
    if n_jobs == 1:
        null = _null_aucs(X, pair, subject, members, draws, C)
    else:
        from joblib import Parallel, delayed, effective_n_jobs
        chunks = np.array_split(np.arange(len(draws)), min(len(draws), 4 * effective_n_jobs(n_jobs)))
        parts = Parallel(n_jobs=n_jobs)(delayed(_null_aucs)(X, pair, subject, members, [draws[i] for i in idx], C)
                                        for idx in chunks)
        null = [a for part in parts for a in part]
    null = np.array(null)
    p = float(np.mean(null >= auc - 1e-12)) if exact else float((1 + np.sum(null >= auc - 1e-12)) / (1 + len(null)))

    full = _classifier(C).fit(X, y)
    coef = pd.DataFrame({"mutato": list(features), "egyutthato_std": full[-1].coef_[0]})
    return {"auc": auc, "kiegyensulyozott_pontossag": float((sens + spec) / 2),
            "paros_helyes_arany": float(np.mean(pair_ok)), "perm_p": p, "perm_egzakt": exact, "null_auc": null,
            "alany_pontszam": pd.Series(scores, name="p_beteg").rename_axis(subject_col).reset_index(),
            "egyutthatok": coef, "n_par": n_pairs, "n_sor": len(d), "felosztas": lopo_split_table(pair, subject)}


def compared_tasks(df, by="feladat"):
    # azok a feladatok, amelyekben mindkét csoport szerepel (a sitting csak egy kontrollnál van)
    n = df.groupby(by)["csoport"].nunique()
    return sorted(n.index[n == 2], key=io.natural_key)


def classifier_runs(rec, features=tuple(QC_FEATURES), n_perm=N_PERM, n_jobs=1, seed=RANDOM_SEED, by="feladat"):
    """A csak-minőség osztályozó felvétel-szintű sorokon (recording_level): minden összevethető feladat együtt
    (az alany pontszáma a felvételei valószínűségének átlaga) és feladatonként; mindegyik a nyers és a
    körülményekre illesztett (residualize) QC-mutatókkal. Kevés teljes párcsoportnál a sor 'hiba' oszlopa írja
    az okot. Visszaad: {"osztalyozo", "osztalyozo_alanyok", "osztalyozo_egyutthatok", "osztalyozo_null",
    "lopo_felosztas"} (a felosztás a nyers, minden feladatos futásé)."""
    tasks = compared_tasks(rec, by)
    rec = rec[rec[by].isin(tasks)]
    strata = [("összes", rec)] + [(t, rec[rec[by] == t]) for t in tasks]
    group_of = rec.drop_duplicates("alany").set_index("alany")["csoport"]
    rows, subj, coefs, nulls, split = [], [], [], [], None
    for key, d in strata:
        for variant, data in (("nyers", d), ("illesztett", residualize(d, features))):
            base = {"reteg": key, "valtozat": variant}
            try:
                r = quality_classifier(data, features, n_perm=n_perm, seed=seed, n_jobs=n_jobs)
            except ValueError as e:
                rows.append({**base, "hiba": str(e)})
                continue
            rows.append({**base, "n_sor": r["n_sor"], "n_par": r["n_par"], "n_alany": len(r["alany_pontszam"]),
                         "auc": r["auc"], "kiegyensulyozott_pontossag": r["kiegyensulyozott_pontossag"],
                         "paros_helyes_arany": r["paros_helyes_arany"], "perm_p": r["perm_p"],
                         "perm_egzakt": r["perm_egzakt"], "n_perm": len(r["null_auc"]),
                         "null_auc_median": float(np.median(r["null_auc"])),
                         "null_auc_p95": float(np.percentile(r["null_auc"], 95)), "hiba": ""})
            s = r["alany_pontszam"]
            subj.append(s.assign(csoport=s["alany"].map(group_of), **base))
            coefs.append(r["egyutthatok"].assign(**base))
            nulls.append(pd.DataFrame({**base, "null_auc": r["null_auc"]}))
            if key == "összes" and variant == "nyers":
                split = r["felosztas"]
    cat = lambda x: pd.concat(x, ignore_index=True) if x else pd.DataFrame()   # noqa: E731
    return {"osztalyozo": pd.DataFrame(rows), "osztalyozo_alanyok": cat(subj), "osztalyozo_egyutthatok": cat(coefs),
            "osztalyozo_null": cat(nulls), "lopo_felosztas": split if split is not None else pd.DataFrame()}


def matched_by_task(df, metrics=tuple(STAT_METRICS), cells=COND_CELLS, min_n=MIN_CELL, by="feladat"):
    """A cellás illesztés (matched_difference) rétegenként (feladatonként), és minden feladat együtt, ahol a
    feladat is cella-dimenzió (by = 'összes')."""
    out = [matched_difference(d, metrics, cells, min_n).assign(**{by: key}) for key, d in df.groupby(by)]
    out.append(matched_difference(df, metrics, (*cells, by), min_n).assign(**{by: "összes"}))
    out = pd.concat([o for o in out if len(o)], ignore_index=True)
    return out[[by, *[c for c in out.columns if c != by]]]


def _wilcoxon_p(diff, min_pairs=MIN_PAIRS):
    diff = np.asarray(diff, dtype=float)
    diff = diff[np.isfinite(diff)]
    if len(diff) < min_pairs:
        return np.nan
    return float(stats.wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0


def matched_summary(matched, min_pairs=MIN_PAIRS, by="feladat"):
    """Az illesztett különbségek párcsoportok közötti összegzése rétegenként és mutatónként.

    A párcsoport az egység: a közös cellás párcsoportok száma, a különbség mediánja, hány párcsoportban
    nagyobb a betegé, és páros Wilcoxon-próba a párcsoportok különbségein (legalább min_pairs párcsoportnál).
    Összevetésként ugyanez a nyers (nem illesztett) különbségre is. q_bh: Benjamini–Hochberg külön a
    feladatonkénti rétegeken és külön az 'összes' rétegen."""
    rows = []
    for (key, m), d in matched.groupby([by, "mutato"], sort=False):
        dd = d.dropna(subset=["kulonbseg_illesztett"]) if "kulonbseg_illesztett" in d else d.iloc[:0]
        rows.append({by: key, "mutato": m, "n_par": len(d), "n_par_kozos": len(dd),
                     "kulonbseg_nyers_median": d["kulonbseg_nyers"].median(),
                     "nyers_beteg_nagyobb": int((d["kulonbseg_nyers"] > 0).sum()),
                     "nyers_wilcoxon_p": _wilcoxon_p(d["kulonbseg_nyers"], min_pairs),
                     "kulonbseg_illesztett_median": dd["kulonbseg_illesztett"].median() if len(dd) else np.nan,
                     "illesztett_beteg_nagyobb": int((dd["kulonbseg_illesztett"] > 0).sum()) if len(dd) else 0,
                     "illesztett_wilcoxon_p": _wilcoxon_p(dd["kulonbseg_illesztett"], min_pairs) if len(dd) else np.nan,
                     "kontroll_kozos_arany_median": d["kontroll_kozos_arany"].median(),
                     "beteg_kozos_arany_median": d["beteg_kozos_arany"].median()})
    t = pd.DataFrame(rows)
    for col in ("nyers", "illesztett"):
        t[f"{col}_q_bh"] = np.nan
        for fam in (t[by] != "összes", t[by] == "összes"):
            t.loc[fam, f"{col}_q_bh"] = bh_qvalues(t.loc[fam, f"{col}_wilcoxon_p"])
    return t


def qc_statistics(windows, metrics=tuple(STAT_METRICS), n_boot=N_BOOT, n_perm=N_PERM, n_jobs=1, mark=None):
    """A becslő-ellenőrzés teljes elemzése a QC-mutatókon (legalább MIN_PAIRS teljes párcsoporttól).

    - paros_qc: páros Wilcoxon és Cliff-féle delta feladatonként, alanyszinten (subject_level); a 2 + 2-es
      párcsoportban a csoport átlaga, az egycsoportos párcsoport kimarad; q_bh az összes feladat × mutatón;
    - kevert_modell_qc (+ _egyutthatok): az ablakokon, minden feladat együtt; _feladatonkent: rétegenként;
      _felvetel: felvétel-szintű sorokon (érzékenység: az ablakok nulla-túlsúlyos arányai nélkül);
    - illesztett_feladatonkent / illesztett_osszesito: a cellás illesztés párcsoportonként és összegezve;
    - osztalyozo (+ _alanyok, _egyutthatok, _null), lopo_felosztas: classifier_runs.
    Visszaad: {táblanév: DataFrame}.
    """
    mark = mark or (lambda label: None)
    metrics = [m for m in metrics if m in windows]
    tasks = compared_tasks(windows)
    out = {}
    subj = subject_level(windows[windows["feladat"].isin(tasks)], metrics, by=("feladat",))
    out["paros_qc"], out["paros_qc_kihagyva"] = paired_by_stratum(subj, metrics, "feladat", n_boot)
    if len(out["paros_qc"]):
        out["paros_qc"]["q_bh"] = bh_qvalues(out["paros_qc"]["wilcoxon_p"])
    mark("(páros próba)")
    out["kevert_modell_qc"], out["kevert_modell_qc_egyutthatok"] = group_effect_models(windows, metrics)
    out["kevert_modell_qc_feladatonkent"], _ = group_effect_models(windows[windows["feladat"].isin(tasks)], metrics,
                                                                   by="feladat")
    rec = recording_level(windows, metrics)
    out["kevert_modell_qc_felvetel"], _ = group_effect_models(rec, metrics, RECORDING_NUMERIC, RECORDING_CATEGORICAL)
    mark("(kevert modell)")
    out["illesztett_feladatonkent"] = matched_by_task(windows, metrics)
    out["illesztett_osszesito"] = matched_summary(out["illesztett_feladatonkent"])
    mark("(illesztett összevetés)")
    out.update(classifier_runs(rec, [f for f in QC_FEATURES if f in rec], n_perm, n_jobs))
    mark("(osztályozó)")
    return out


def write_statistics(stat, out_dir, figures=True):
    """A qc_statistics táblái CSV-be, az ábrák az out_dir/abrak/ alá. Visszaad: a mentett fájlok listája."""
    from . import viz
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for key, df in stat.items():
        df.to_csv(out_dir / f"{key}.csv", index=False, encoding="utf-8")
        paths.append(out_dir / f"{key}.csv")
    if figures:
        fig_dir = out_dir / "abrak"
        if len(stat["paros_qc"]):
            viz.plot_qc_paired(stat["paros_qc"], fig_dir=fig_dir, show=False)
            paths.append(fig_dir / "paros_qc.png")
        models = pd.concat([stat["kevert_modell_qc"], stat["kevert_modell_qc_feladatonkent"]], ignore_index=True)
        if "csoport_p" in models:
            models["q_bh"] = models["q_bh"].astype(float)
            viz.plot_qc_models(models, fig_dir=fig_dir, show=False)
            paths.append(fig_dir / "kevert_modell_qc.png")
        clf, null = stat["osztalyozo"], stat["osztalyozo_null"]
        for variant in ("nyers", "illesztett"):
            r = clf[(clf["reteg"] == "összes") & (clf["valtozat"] == variant)]
            if len(r) and r["hiba"].iloc[0] == "":
                r = r.iloc[0]
                res = {"auc": r["auc"], "perm_p": r["perm_p"], "perm_egzakt": r["perm_egzakt"], "n_par": r["n_par"],
                       "null_auc": null.loc[(null["reteg"] == "összes") & (null["valtozat"] == variant), "null_auc"]}
                viz.plot_classifier_null(res, name=f"osztalyozo_null_{variant}", fig_dir=fig_dir, show=False)
                paths.append(fig_dir / f"osztalyozo_null_{variant}.png")
    return paths


# ------------------------------------------------------------------ szintetikus, kitalált párok
def _expit(x):
    return 1 / (1 + np.exp(-x))


def synthetic_pairs(n_pairs=20, tasks=("1", "2", "3", "4", "5"), windows=30, group_effect=0.0, motion_shift=0.0,
                    tau=0.3, seed=RANDOM_SEED):
    """Kitalált, ablak-szintű tábla a valódi 'ablakok' oszlopaival, ismert csoporthatással (tesztekhez).

    Lineáris prediktor (logit skálán): −3 + 0,6·log(mozgás) + 0,3·(távolság − 4) + 0,01·tájolás + feladat
    + alany véletlen hatása (σ = tau) + group_effect·beteg + ablakzaj (σ = 0,3).
    motion_shift: a betegek log-mozgásának eltolása, a csoport tehát a körülményekben is különbözhet
    (zavaró tényező; az illesztett összevetésnek ezt ki kell szűrnie).
    A zaj: exp(0,5 + 0,4·log(mozgás) + 0,05·(távolság − 4) + 0,5·alany + 0,5·group_effect·beteg + N(0; 0,2)) [mm].
    """
    rng = np.random.default_rng(seed)
    task_eff = dict(zip(tasks, rng.normal(0, 0.5, len(tasks))))
    task_dist = dict(zip(tasks, rng.uniform(2.5, 6.0, len(tasks))))
    task_motion = dict(zip(tasks, rng.uniform(1.0, 2.5, len(tasks))))
    task_turn = dict(zip(tasks, rng.uniform(10, 70, len(tasks))))
    rows = []
    for i in range(n_pairs):
        pid = f"S{i + 1:02d}"
        for grp, prefix in (("kontroll", "C"), ("beteg", "DEP")):
            subject = f"{prefix}9{i + 1:02d}"
            sick = grp == "beteg"
            u = rng.normal(0, tau)
            for task in tasks:
                lm = rng.normal(task_motion[task] + motion_shift * sick, 0.5, windows)
                motion = np.exp(lm)
                dist = task_dist[task] + rng.normal(0, 0.25) + rng.normal(0, 0.15, windows)
                orient = np.clip(np.abs(rng.normal(0, task_turn[task], windows)), 0, 180)
                eta = (-3 + 0.6 * lm + 0.3 * (dist - 4) + 0.01 * orient + task_eff[task] + u
                       + group_effect * sick + rng.normal(0, 0.3, windows))
                noise_xy = np.exp(0.5 + 0.4 * lm + 0.05 * (dist - 4) + 0.5 * u + 0.5 * group_effect * sick
                                  + rng.normal(0, 0.2, windows))
                for k in range(windows):
                    rows.append({
                        "par": pid, "alany": subject, "csoport": grp, "feladat": task, "felvetel": f"{subject}_{task}",
                        "ablak": k, "ablak_kezdet_s": 2.0 * k,
                        "megbizhatatlan_arany": _expit(eta[k] - 0.5), "gyanus_arany": _expit(eta[k]),
                        "gyanus_csonthossz_arany": _expit(eta[k] - 0.7), "gyanus_hampel_arany": _expit(eta[k] - 1.2),
                        "osszement_frame_arany": _expit(eta[k] - 2.0), "osszemenes_pct": 5 * eta[k],
                        "interpolalt_arany": _expit(eta[k] - 1.0),
                        "zaj_diff2_xy_mm": noise_xy[k], "zaj_diff2_z_mm": 1.7 * noise_xy[k],
                        "zaj_kvazistat_xy_mm": noise_xy[k] / np.sqrt(motion[k]), "zaj_kvazistat_z_mm":
                            1.7 * noise_xy[k] / np.sqrt(motion[k]),
                        "mozgas_cm_s": motion[k], "mozgas_log": lm[k], "kamera_z_m": dist[k], "tajolas_fok": orient[k],
                    })
    return add_bands(pd.DataFrame(rows))
