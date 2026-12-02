"""Az új adatok átvétele: alany × feladat mátrix, feladat-ellenőrzés, technikai egyensúly, futásidő-becslés.

A teljes tisztítás előtt, a NYERS becslésen (scripts/intake_check.py -> outputs/intake/, ábrák:
outputs/figures/intake/). Semmit nem zárunk ki, csak listázunk.

Feladat-ellenőrzés: egyszerű, automatikus próbák, hogy a felvétel tartalma megfelel-e
a feladatnak (FELADAT_PROBAK).
- Pálya: a cam_t a tisztítási lánc cam_t-ágával (Hampel -> interpoláció -> 2 Hz Butterworth); a vízszintes
  (x–z) pálya fő iránya PCA-ból. Kiterjedés: p95 − p5. Irányváltás: a fő irányú vetület szélsőértékei
  RETURN_HYST_M hiszterézissel (cikcakk-számlálás). z-arány: a vízszintes variancia z-irányú része.
- Testmozgás: a 30 testpont a csípőközéphez képest, 5 képkockás mediánszűrő (az egy-két képkockás ugrások
  ellen) és 2 Hz Butterworth után; a pontok átlagos sebessége képkockánként, ennek mediánja és p90-e.
- 1. feladat: T-pose képkockák (skeleton.tpose_mask, mint a csonthossz-referenciánál) és a karemelés
  (felkar a függőlegeshez; 0° = lelógó kar, 90° = vízszintes) tartománya, p95 − p5, a két kar közül a nagyobb.
"""
import time

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from scipy.stats import mannwhitneyu

from . import io
from .bias import body_yaw_deg
from .cleaning import clean_cam_t
from .config import DEFAULT, DEFAULT_FPS
from .skeleton import BODY, HIP_MID, KP, MIN_TPOSE_FRAMES, angle_deg, tpose_mask, with_root
from .smoothing import lowpass

TASK_ORDER = ["1", "2", "3", "4", "5", "sitting"]
MEDIAN_WIN = 5            # [képkocka] mediánszűrő a testpontokon, az ugrások ellen
BODY_CUTOFF_HZ = 2.0      # [Hz] a testmozgás simítása
YAW_CUTOFF_HZ = 1.0       # [Hz] a törzs-elfordulás simítása (sin/cos)
RETURN_HYST_M = 0.5       # [m] irányváltás: ennyit kell visszafelé haladnia a fő irányban

# a próbák küszöbei
MIN_TRAVEL_M = 1.0        # 2., 4. feladat: legalább ennyi kiterjedés (p95 − p5)
MIN_RETURNS = 1           # 2. feladat: legalább egy irányváltás
MIN_TURN_DEG = 120.0      # 2. feladat: a törzs legalább ennyit fordul (forduló)
MIN_Z_SHARE = 0.6         # 4. feladat: a vízszintes variancia legalább ennyi része z irányú (~39°-on belül)
MAX_STILL_TRAVEL_M = MIN_TRAVEL_M  # 3., 5. feladat: a kiterjedés a helyváltoztatás küszöbe alatt (a mélységzaj
                                   # álló helyzetben ~5 m-en 0,3–0,55 m; az első, 0,5 m-es küszöb ezt jelezte volna)
MAX_STILL_MOTION = 10.0   # [cm/s] 3., 5. feladat: a testmozgás mediánja (az első, 5 cm/s-os küszöb alatt a
                          # ~5 m-es kamerán a nyugodt állás zaja is 3,4–9,6 cm/s)
MIN_ARM_RANGE_DEG = 45.0  # 1. feladat: a karemelés tartománya legalább ennyi

FELADAT_PROBAK = {
    "1": [("tpose_db", ">=", MIN_TPOSE_FRAMES, "T-pose képkockák"),
          ("karemeles_tartomany_fok", ">=", MIN_ARM_RANGE_DEG, "karmozgás (karemelés tartománya)")],
    "2": [("kiterjedes_fo_m", ">=", MIN_TRAVEL_M, "helyváltoztatás (fő irányú kiterjedés)"),
          ("iranyvaltas_db", ">=", MIN_RETURNS, "irányváltás a pályán"),
          ("torzs_fordulas_fok", ">=", MIN_TURN_DEG, "forduló (a törzs elfordulása)")],
    "3": [("kiterjedes_fo_m", "<", MAX_STILL_TRAVEL_M, "nincs helyváltoztatás"),
          ("mozgas_median_cm_s", "<", MAX_STILL_MOTION, "kevés testmozgás")],
    "4": [("kiterjedes_z_m", ">=", MIN_TRAVEL_M, "helyváltoztatás a mélység (z) irányában"),
          ("z_arany", ">=", MIN_Z_SHARE, "főleg a kamera irányában")],
    "5": [("kiterjedes_fo_m", "<", MAX_STILL_TRAVEL_M, "nincs helyváltoztatás"),
          ("mozgas_median_cm_s", "<", MAX_STILL_MOTION, "kevés testmozgás")],
}


# ------------------------------------------------------------------ alany × feladat
def subject_task_matrix(inv, pairs):
    """Alanyonként a feladatok: 1 = megvan, 0 = hiányzik (a pairs.csv minden alanya, párcsoport szerint
    rendezve), és ugyanez a felvételhosszal [s]. Visszaad: (megvan, hossz)."""
    known = inv[inv["nevminta_ok"].astype(bool)]
    tasks = TASK_ORDER + sorted(set(known["feladat"]) - set(TASK_ORDER), key=io.natural_key)
    rows = []
    for g in io.pair_groups(pairs):
        for grp in ("kontroll", "beteg"):
            rows += [{"pair_group": g["pair_group"], "alany": s, "csoport": grp} for s in g[grp]]
    base = pd.DataFrame(rows)
    dur = known.pivot_table(index="alany", columns="feladat", values="hossz_s", aggfunc="first")
    dur = dur.reindex(index=base["alany"], columns=tasks)
    have = dur.notna().astype(int)
    meta = base.set_index("alany")
    out_have = pd.concat([meta, have], axis=1)
    out_have["feladatok_db"] = have.sum(axis=1)
    out_dur = pd.concat([meta, dur], axis=1)
    return out_have.reset_index(), out_dur.reset_index()


# ------------------------------------------------------------------ feladat-ellenőrzés
def _turning_points(s, h):
    # cikcakk: a szélsőértékek indexei, ahol a jel legalább h-t fordult vissza
    pts, trend = [], 0
    lo = hi = s[0]
    i_lo = i_hi = 0
    ext, i_ext = s[0], 0
    for i, v in enumerate(s):
        if trend == 0:
            if v > hi:
                hi, i_hi = v, i
            if v < lo:
                lo, i_lo = v, i
            if hi - lo >= h:
                trend = 1 if i_hi > i_lo else -1
                ext, i_ext = (hi, i_hi) if trend == 1 else (lo, i_lo)
        elif trend == 1:
            if v > ext:
                ext, i_ext = v, i
            elif ext - v >= h:
                pts.append(i_ext)
                trend, ext, i_ext = -1, v, i
        else:
            if v < ext:
                ext, i_ext = v, i
            elif v - ext >= h:
                pts.append(i_ext)
                trend, ext, i_ext = 1, v, i
    return pts


def _extent(x):
    return float(np.percentile(x, 95) - np.percentile(x, 5))


def _arm_elevation(kp):
    # a felkar (váll -> könyök) szöge a lefelé mutató függőlegeshez [°], (T, 2): bal, jobb
    down = np.array([0.0, 1.0, 0.0])
    return np.stack([angle_deg(kp[:, KP[f"{s}_elbow"]] - kp[:, KP[f"{s}_shoulder"]], down)
                     for s in ("left", "right")], axis=1)


def recording_series(name, data_dir=io.DATA_DIR, fps=None):
    """A feladat-ellenőrzés idősorai egy felvételre (nyers becslésből): idő, simított cam_t, a vízszintes
    pálya fő irányú vetülete, a testpontok sebessége (T, 30) [cm/s], törzs-elfordulás, karemelés."""
    fps = fps or io.recording_fps(name, data_dir)
    rec = io.load(name, fps, data_dir)
    kp, t = rec["kp3d"].astype(float), rec["t"]
    cam, _ = clean_cam_t(rec["cam_t"].astype(float), fps, missing=rec["missing"])
    h = cam[:, [0, 2]] - cam[:, [0, 2]].mean(axis=0)
    w, v = np.linalg.eigh(np.cov(h.T))
    main = h @ v[:, -1]                                    # a vízszintes pálya fő iránya
    x = with_root(kp)
    rel = x[:, BODY] - x[:, [HIP_MID]]
    rel = lowpass(median_filter(rel, size=(MEDIAN_WIN, 1, 1), mode="nearest"), BODY_CUTOFF_HZ, fps)
    speed = 100 * np.linalg.norm(np.gradient(rel, axis=0), axis=-1) * fps
    yaw = np.radians(body_yaw_deg(kp))
    yaw_s = np.unwrap(np.arctan2(lowpass(np.sin(yaw), YAW_CUTOFF_HZ, fps), lowpass(np.cos(yaw), YAW_CUTOFF_HZ, fps)))
    return {"name": name, "fps": fps, "t": t, "cam": cam, "main": main, "z_share": float(np.var(h[:, 1]) / max(w.sum(), 1e-12)),
            "speed": speed, "yaw_deg": np.degrees(yaw_s), "arm_deg": _arm_elevation(kp),
            "tpose": tpose_mask(kp, fps, DEFAULT)}


def task_metrics(s):
    """A próbák mérőszámai egy felvétel idősoraiból (recording_series)."""
    motion = s["speed"].mean(axis=1)
    return {"kiterjedes_fo_m": _extent(s["main"]), "kiterjedes_x_m": _extent(s["cam"][:, 0]),
            "kiterjedes_z_m": _extent(s["cam"][:, 2]), "z_arany": s["z_share"],
            "iranyvaltas_db": len(_turning_points(s["main"], RETURN_HYST_M)),
            "kamera_z_median_m": float(np.median(s["cam"][:, 2])),
            "mozgas_median_cm_s": float(np.median(motion)), "mozgas_p90_cm_s": float(np.percentile(motion, 90)),
            "torzs_fordulas_fok": _extent(s["yaw_deg"]),
            "tajolas_median_fok": float(np.median(np.abs((s["yaw_deg"] + 180) % 360 - 180))),
            "karemeles_tartomany_fok": float(max(_extent(s["arm_deg"][:, 0]), _extent(s["arm_deg"][:, 1]))),
            "tpose_db": int(s["tpose"].sum())}


def evaluate_task(task, m):
    """A feladat próbái: [(próba, mérőszám, érték, feltétel, teljesül)]; ismeretlen feladatnál üres."""
    ops = {">=": np.greater_equal, "<": np.less}
    return [(label, col, m[col], f"{op} {thr:g}", bool(ops[op](m[col], thr)))
            for col, op, thr, label in FELADAT_PROBAK.get(task, [])]


def task_check_table(inv, data_dir=io.DATA_DIR, on_record=None):
    """Felvételenként a mérőszámok és a próbák eredménye. on_record(series, row): pl. ábra a fennakadtakról."""
    rows = []
    for r in inv[inv["nevminta_ok"].astype(bool)].itertuples():
        name = r.fajlnev[:-4]
        s = recording_series(name, data_dir, float(r.fps))
        m = task_metrics(s)
        checks = evaluate_task(r.feladat, m)
        failed = [f"{label} ({col} = {val:.3g}, várt {cond})" for label, col, val, cond, ok in checks if not ok]
        row = {"felvetel": name, "pair_group": r.pair_group, "alany": r.alany, "csoport": r.csoport,
               "feladat": r.feladat, "hossz_s": r.hossz_s, **m, "probak_db": len(checks),
               "megfelel": not failed if checks else np.nan, "elteres": "; ".join(failed)}
        rows.append(row)
        if on_record is not None:
            on_record(s, row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ technikai egyensúly
def technical_balance(inv, checks=None):
    """Feladatonként és összesen, kontroll kontra beteg: felvételek és alanyok száma, felbontás, fókusz,
    felvételhossz (és ha van, kamera-távolság). Felvétel = alany egy feladatban (egy felvétel / alany / feladat)."""
    d = inv[inv["nevminta_ok"].astype(bool)].copy()
    if checks is not None:
        d = d.merge(checks[["felvetel", "kamera_z_median_m"]].assign(fajlnev=lambda x: x["felvetel"] + ".npz"),
                    on="fajlnev", how="left")
    rows = []
    for task, g in [("összes", d)] + [(t, d[d["feladat"] == t]) for t in TASK_ORDER if (d["feladat"] == t).any()]:
        for grp in ("kontroll", "beteg"):
            x = g[g["csoport"] == grp]
            row = {"feladat": task, "csoport": grp, "felvetelek": len(x), "alanyok": x["alany"].nunique()}
            for res in sorted(d["kepmeret"].unique()):
                row[f"db_{res}"] = int((x["kepmeret"] == res).sum())
            row["arany_1920x1080"] = (x["kepmeret"] == "1920x1080").mean() if len(x) else np.nan
            row["fokusz_median_px"] = x["fokusz_median_px"].median()
            row["fokusz_min_px"], row["fokusz_max_px"] = x["fokusz_median_px"].min(), x["fokusz_median_px"].max()
            for q, k in ((50, "median"), (25, "p25"), (75, "p75")):
                row[f"hossz_{k}_s"] = x["hossz_s"].quantile(q / 100) if len(x) else np.nan
            row["hossz_min_s"], row["hossz_max_s"] = x["hossz_s"].min(), x["hossz_s"].max()
            if "kamera_z_median_m" in x:
                row["kamera_z_median_m"] = x["kamera_z_median_m"].median()
            rows.append(row)
    return pd.DataFrame(rows)


# a jelzés küszöbei
MAX_RES_SHARE_DIFF = 0.2      # a 1920x1080-as arány különbsége a két csoport között
DURATION_RATIO = (0.8, 1.25)  # a medián felvételhossz aránya (beteg / kontroll)
DURATION_P = 0.05             # ... vagy a Mann–Whitney-próba szerint eltér (alanyszinten)
MAX_DIST_DIFF_M = 0.5         # a medián kamera-távolság különbsége
SHORT_FRACTION = 0.5          # feltűnően rövid: a feladat medián hosszának felénél rövidebb felvétel


def short_recordings(checks, fraction=SHORT_FRACTION):
    # a feladat medián hosszának fraction-szörösénél rövidebb felvételek (csonka felvétel gyanúja)
    med = checks.groupby("feladat")["hossz_s"].transform("median")
    out = checks.assign(feladat_median_s=med)
    return out.loc[out["hossz_s"] < fraction * med, ["felvetel", "pair_group", "csoport", "feladat", "hossz_s",
                                                      "feladat_median_s"]]


def technical_flags(inv, balance):
    """A csoportok közti technikai eltérések jelzése feladatonként: felbontás-arány, felvételhossz (a medián
    aránya, vagy a Mann–Whitney-próba alanyszinten: alanyonként egy felvétel feladatonként), kamera-távolság."""
    d = inv[inv["nevminta_ok"].astype(bool)]
    b = balance.set_index(["feladat", "csoport"])
    rows = []
    for task in balance["feladat"].unique():
        k, p = b.loc[(task, "kontroll")], b.loc[(task, "beteg")]
        if not (k["felvetelek"] and p["felvetelek"]):
            continue
        x = d if task == "összes" else d[d["feladat"] == task]
        diff = p["arany_1920x1080"] - k["arany_1920x1080"]
        rows.append({"feladat": task, "mutato": "felbontás: 1920x1080 aránya", "kontroll": k["arany_1920x1080"],
                     "beteg": p["arany_1920x1080"], "kulonbseg": diff, "arany": np.nan, "mannwhitney_p": np.nan,
                     "jelzes": abs(diff) >= MAX_RES_SHARE_DIFF})
        if task != "összes":
            hk, hb = (x.loc[x["csoport"] == c].groupby("alany")["hossz_s"].median() for c in ("kontroll", "beteg"))
            ratio = p["hossz_median_s"] / k["hossz_median_s"]
            pval = mannwhitneyu(hb, hk).pvalue if len(hk) > 1 and len(hb) > 1 else np.nan
            rows.append({"feladat": task, "mutato": "felvételhossz mediánja [s]", "kontroll": k["hossz_median_s"],
                         "beteg": p["hossz_median_s"], "kulonbseg": p["hossz_median_s"] - k["hossz_median_s"],
                         "arany": ratio, "mannwhitney_p": pval,
                         "jelzes": not (DURATION_RATIO[0] <= ratio <= DURATION_RATIO[1]) or bool(pval < DURATION_P)})
        if "kamera_z_median_m" in b.columns:
            dd = p["kamera_z_median_m"] - k["kamera_z_median_m"]
            rows.append({"feladat": task, "mutato": "kamera-távolság mediánja [m]", "kontroll": k["kamera_z_median_m"],
                         "beteg": p["kamera_z_median_m"], "kulonbseg": dd, "arany": np.nan, "mannwhitney_p": np.nan,
                         "jelzes": abs(dd) >= MAX_DIST_DIFF_M})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ futásidő-becslés
def time_cleaning(names, configs, data_dir=io.DATA_DIR, out_dir=None):
    """A tisztítás ideje néhány felvételen, mindkét ágon: az alany csonthossz-referenciája (az alany összes
    felvételéből), felvételenként és áganként a tisztítás és (ha out_dir) a mentés. Visszaad: táblák
    (felvételenként, alanyonként), a csúcs-RSS-sel."""
    import psutil
    from .cleaning import clean_recording, save_clean, subject_reference
    proc = psutil.Process()
    peak = proc.memory_info().rss
    ref_rows, rec_rows = [], []
    first = next(iter(configs.values()))
    for subj in sorted({io.subject_of(n) for n in names}):
        own = [n for n in io.list_recordings(data_dir) if io.subject_of(n) == subj]
        t0 = time.perf_counter()
        ref, info = subject_reference(subj, data_dir, cfg=first)
        ref_rows.append({"alany": subj, "felvetelek": len(own),
                         "kepkockak": int(sum(len(io.load_kp3d(n, data_dir)) for n in own)),
                         "ido_s": time.perf_counter() - t0, "referencia": info["recording"]})
        for n in [n for n in names if io.subject_of(n) == subj]:
            fps, source = io.recording_fps_info(n, data_dir)
            for branch, cfg in configs.items():
                t0 = time.perf_counter()
                rec = clean_recording(io.load(n, fps, data_dir), ref, fps, cfg)
                t_clean = time.perf_counter() - t0
                t_save = np.nan
                if out_dir is not None:
                    t0 = time.perf_counter()
                    save_clean(rec, out_dir / branch, fps, cfg, ref_info=info, fps_source=source)
                    t_save = time.perf_counter() - t0
                peak = max(peak, proc.memory_info().rss)
                rec_rows.append({"felvetel": n, "ag": branch, "kepkockak": len(rec["t"]), "tisztitas_s": t_clean,
                                 "mentes_s": t_save})
                del rec
    return pd.DataFrame(rec_rows), pd.DataFrame(ref_rows), peak / 1e6


def estimate_cleaning(inv, rec_times, ref_times, n_branches=2):
    """A teljes tisztítás becsült ideje a mért képkockánkénti költségből (felvételenként és áganként
    tisztítás + mentés; alanyonként a referencia az alany összes képkockájára vetítve). Visszaad: (tábla, szöveg)."""
    frames = inv.loc[inv["nevminta_ok"].astype(bool), "kepkockak"].astype(float).sum()
    per_branch = rec_times.groupby("ag")[["tisztitas_s", "mentes_s", "kepkockak"]].sum()
    per_branch["ms_per_kepkocka"] = 1000 * (per_branch["tisztitas_s"] + per_branch["mentes_s"].fillna(0)) \
        / per_branch["kepkockak"]
    ref_ms = 1000 * ref_times["ido_s"].sum() / ref_times["kepkockak"].sum()
    rows = [{"resz": f"tisztítás + mentés, {b} ág", "ms_per_kepkocka": r.ms_per_kepkocka,
             "becsles_s": r.ms_per_kepkocka * frames / 1000} for b, r in per_branch.iterrows()]
    rows.append({"resz": "alanyonkénti csonthossz-referencia (egyszer, a két ág közös)", "ms_per_kepkocka": ref_ms,
                 "becsles_s": ref_ms * frames / 1000})
    t = pd.DataFrame(rows)
    one = t["becsles_s"].iloc[-1] + t["becsles_s"].iloc[:-1].mean()
    both = t["becsles_s"].sum()
    text = (f"{int(frames)} képkocka ({frames / DEFAULT_FPS / 60:.0f} perc videó); egy ág (scripts/clean_all.py): "
            f"~{one / 60:.1f} perc, mindkét ág (a run_all tisztítás-lépése): ~{both / 60:.1f} perc, egy szálon")
    return t, text
