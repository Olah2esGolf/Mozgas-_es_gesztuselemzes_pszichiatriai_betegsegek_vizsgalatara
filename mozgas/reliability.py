"""A mozgásjellemzők megbízhatósága: stabilitás, tisztítás- és QC-érzékenység, rangsor.

A csoportcímkét itt nem használjuk: a megbízhatóság a jellemző tulajdonsága, nem a csoportkülönbségé.
Minden jellemző × ízületcsoport párra:
1. Stabilitás: a jellemző ablakokon (csak frame_ok); egyutas ICC(1) a felvételekre (példaadat), illetve
   a teljes adaton feladatonként az alanyokra, az ablakokat ismételt mérésként kezelve (stability_by_task).
2. Tisztítás-érzékenység: ugyanaz a jellemző a teljes felvételen nyers, finom és kinematikai adatból,
   ugyanazon a frame_ok-n; a változás a felvételek közötti szóráshoz mérve (feladatonként is).
3. QC-érzékenység: ablakonként Spearman-korreláció a QC-mutatókkal (megbízható képkockák aránya, Δ²-zaj,
   kamera-távolság, tájolás), felvételen belül (a felvétel mediánját mindkettőből levonva), hogy a feladatok
   és a felvételek közti különbség ne keveredjen bele (feladatonként is).
4. Rangsor és javasolt lista előre rögzített küszöbökkel (THRESHOLDS); a teljes adaton a NaN-arány is
   (NAN_MAX).
"""
import numpy as np
import pandas as pd
from scipy import stats

from . import io
from .bias import body_yaw_deg
from .cleaning import iter_clean, runs
from .config import CleanConfig
from .features import BRANCH_CONFIGS, FEATURES, FELADATOK, feature_catalog, recording_features, task_set
from .noise import pelvis_relative, robust_std

WINDOW_S = 15.0          # [s] ablakhossz (a kért 10–20 s közepe; a Welch-ablak 8,6 s, így egy ablakban elfér)
MIN_WINDOW_USED_S = 10.0  # [s] ennyi felhasznált (frame_ok, levágás utáni) adat kell egy ablakban
PAD_S = 2.0              # [s] az ablak két oldalán megtartott adat a jellemzők saját simításaihoz (nem számít bele)
MIN_WINDOWS = 2          # a stabilitáshoz felvételenként legalább ennyi ablak
MIN_RECORDINGS = 3       # az ICC-hez legalább ennyi felvétel (kevesebbnél a jellemző a példaadaton nem értékelhető)
QC_COLS = {"megbizhato_arany": "megbízható képkockák aránya", "zaj_d2_mm": "Δ²-zaj [mm]",
           "kamera_z_m": "kamera-távolság [m]", "tajolas_fok": "tájolás |elfordulás| [°]"}
QC_SCORE_COLS = ("megbizhato_arany", "kamera_z_m", "tajolas_fok")   # a Δ²-zaj a mozgással is nő 
MIN_QC_WINDOWS = 4       # felvételenként ennyi ablak kell a QC-korrelációhoz
# küszöbök a rangsorhoz
THRESHOLDS = {"icc": 0.5, "tisztitas": 0.5, "qc": 0.3}
VERSIONS = ("nyers", "finom", "kinematikai")
KEY = ["jellemzo", "izuletcsoport"]
# a teljes adat, feladatonként
SPLIT_HALF_TASKS = ("1", "2")   # rövid feladatok (5–26 s): az ablak a felvétel két fele (félidős ismétlés)
RHYTHM_HALF_TASKS = ("4",)      # itt a ritmus és a koordináció a feleken (15 s-ban csak ~5 lépés van), a többi 15 s
RHYTHM_GROUPS = ("ritmus", "koordinacio")
HALF_ID = 100                   # a fél-ablakok azonosítója (ablak = HALF_ID + 0 / 1), ha mellettük 15 s-os is van
MIN_HALF_USED_FRAC = 0.5        # a felek felhasznált adata legalább ekkora része a félnek
MIN_SUBJECTS = 10               # az alanyok közti ICC-hez legalább ennyi alany, alanyonként >= MIN_WINDOWS ablakkal
MIN_QC_RECORDINGS = 5           # a QC-érzékenységhez legalább ennyi felvétel >= MIN_QC_WINDOWS ablakkal
NAN_MAX = 0.2                   # ennél nagyobb NaN-arány a feladat felvételein: "sok NaN"
ARM_MEAN = "két kar átlaga"
ARM_MEAN_FEATURES = ("sebesseg_median", "sebesseg_p90")   # karjellemzők: a két kar átlaga is
NO_LABEL_COLS = ("csoport", "par")                      # a megbízhatósági táblákból kimaradnak


# ------------------------------------------------------------------ ablakok
def window_ranges(T, fps, window_s=WINDOW_S):
    # nem átfedő ablakok [a, b) képkockában; az utolsó rövidebb is (a felhasznált adat dönt róla)
    W = int(round(window_s * fps))
    return [(a, min(a + W, T)) for a in range(0, T, W)]


def window_rec(rec, a, b, fps, pad_s=PAD_S):
    """Az ablak [a, b) adatai pad_s-nyi környezettel; a frame_ok a környezetben hamis, így a jellemzők
    csak az ablakból számolódnak, de a saját simításaik (pl. a cam_t 1 Hz-es szűrése) nem az ablak szélén
    kezdődnek."""
    p = int(round(pad_s * fps))
    lo, hi = max(a - p, 0), min(b + p, len(rec["frame_ok"]))
    ok = np.zeros(hi - lo, dtype=bool)
    ok[a - lo:b - lo] = rec["frame_ok"][a:b]
    return {"name": rec["name"], "fps": fps, "kp3d_clean": rec["kp3d_clean"][lo:hi],
            "cam_t_clean": rec["cam_t_clean"][lo:hi], "frame_ok": ok}


def window_qc(rec, a, b):
    """Az ablak QC-mutatói: megbízható képkockák aránya; Δ²-zaj (1,4826 · MAD(Δ²) / √6 a nyers, medencéhez
    viszonyított testpontokon, az ablak frame_ok szakaszain; a pontok és tengelyek mediánja) [mm];
    kamera-távolság (a tisztított cam_t z mediánja) [m]; tájolás (a törzs |elfordulása| mediánja) [°]."""
    ok = np.asarray(rec["frame_ok"][a:b], dtype=bool)
    x = pelvis_relative(rec["kp3d"][a:b])
    parts = [np.diff(x[s:e], 2, axis=0) for s, e in runs(ok) if e - s >= 3]
    d = np.concatenate(parts) if parts else np.empty((0,) + x.shape[1:])
    return {"megbizhato_arany": float(ok.mean()),
            "zaj_d2_mm": float(np.median(robust_std(d) / np.sqrt(6))) if len(d) >= 20 else np.nan,
            "kamera_z_m": float(np.median(rec["cam_t_clean"][a:b, 2])),
            "tajolas_fok": float(np.median(np.abs(body_yaw_deg(rec["kp3d_clean"][a:b]))))}


def task_windows(task, T, fps, window_s=WINDOW_S, min_used_s=MIN_WINDOW_USED_S):
    """Egy felvétel ablaktervei: [(ablakok, szükséges felhasznált adat [s], jellemzőcsoport-szűrő, azonosító-
    eltolás)]. A szűrő None: minden jellemző; "ritmus": csak a RHYTHM_GROUPS; "nem_ritmus": a többi.
    - Rövid feladat (SPLIT_HALF_TASKS: 1., 2.): a felvétel két fele, legalább MIN_HALF_USED_FRAC felhasznált
      adattal (félidős ismétlés).
    - RHYTHM_HALF_TASKS (4.): a ritmus- és koordinációs jellemzők a két félen (egy 15 s-os ablakban csak ~5 lépés
      van, kevesebb a MIN_STEPS-nél), a többi jellemző 15 s-os ablakokon.
    - A többi: window_s hosszú, nem átfedő ablakok, legalább min_used_s-mal."""
    h = T // 2
    halves = ([(0, h), (h, T)], MIN_HALF_USED_FRAC * h / fps)
    if task in SPLIT_HALF_TASKS:
        return [(*halves, None, 0)]
    standard = (window_ranges(T, fps, window_s), min_used_s)
    if task in RHYTHM_HALF_TASKS:
        return [(*standard, "nem_ritmus", 0), (*halves, "ritmus", HALF_ID)]
    return [(*standard, None, 0)]


def window_features(names=None, data_dir=io.DATA_DIR, fps_info=None, configs=None, window_s=WINDOW_S,
                    min_used_s=MIN_WINDOW_USED_S, per_task=False, refs=None, registry=None):
    """A jellemzők ablakonként (a saját águkon) és az ablakok QC-mutatói.

    per_task=False: minden felvételen window_s hosszú ablakok; True: a feladat szerinti ablakok
    (task_windows). Csak azok az ablakok maradnak, ahol a felhasznált adat eléri a szükséges mennyiséget.
    A csoport- és párcímke (NO_LABEL_COLS) nem kerül a táblába.
    Visszaad: (jellemzők hosszú táblája 'ablak' oszloppal, QC-tábla felvétel × ablak).
    """
    names = names or io.list_recordings(data_dir)
    configs = configs or {b: CleanConfig.from_json(p) for b, p in BRANCH_CONFIGS.items()}
    rows, qc_rows = [], []
    for branch, cfg in configs.items():
        for rec in iter_clean(names, data_dir, cfg, fps_info, refs):
            task = io.task_of(rec["name"])
            if task not in FELADATOK:
                continue
            fps, T = rec["fps"], len(rec["frame_ok"])
            plans = task_windows(task, T, fps, window_s, min_used_s) if per_task else \
                [(window_ranges(T, fps, window_s), min_used_s, None, 0)]
            for ranges, need, only, offset in plans:
                for k, (a, b) in enumerate(ranges):
                    r, ctx = recording_features(window_rec(rec, a, b, fps), cfg, branch, registry=registry)
                    if ctx.seconds < need:
                        continue
                    if only is not None:
                        r = [row for row in r if (row["jellemzocsoport"] in RHYTHM_GROUPS) == (only == "ritmus")]
                    rows += [{**{c: v for c, v in row.items() if c not in NO_LABEL_COLS}, "ablak": offset + k,
                              "ablak_kezdet_s": round(a / fps, 2)} for row in r]
                    if branch == "kinematikai":
                        qc_rows.append({"felvetel": rec["name"], "ablak": offset + k, "felhasznalt_s": ctx.seconds,
                                        **window_qc(rec, a, b)})
            del rec
    return pd.DataFrame(rows), pd.DataFrame(qc_rows)


# ------------------------------------------------------------------ 1. stabilitás
def icc_oneway(values, groups):
    """Egyutas, véletlen hatású ICC(1) kiegyensúlyozatlan csoportméretekkel (ANOVA-becslés):
    (MSB − MSW) / (MSB + (n0 − 1) · MSW), n0 = (N − Σnᵢ² / N) / (k − 1).
    Visszaad: (ICC, felvételek közötti szórás, felvételen belüli szórás); a szórások a varianciakomponensekből."""
    v, g = np.asarray(values, dtype=float), np.asarray(groups)
    keep = np.isfinite(v)
    v, g = v[keep], g[keep]
    labels, gid = np.unique(g, return_inverse=True)
    k, N = len(labels), len(v)
    if k < 2 or N <= k:
        return np.nan, np.nan, np.nan
    n = np.bincount(gid)
    means = np.bincount(gid, weights=v) / n
    grand = v.mean()
    msb = np.sum(n * (means - grand) ** 2) / (k - 1)
    msw = np.sum((v - means[gid]) ** 2) / (N - k)
    n0 = (N - np.sum(n ** 2) / N) / (k - 1)
    var_b = max((msb - msw) / n0, 0.0)
    denom = msb + (n0 - 1) * msw
    icc = (msb - msw) / denom if denom > 0 else np.nan
    return float(icc), float(np.sqrt(var_b)), float(np.sqrt(msw))


def stability_table(win, min_windows=MIN_WINDOWS):
    """Jellemző × ízületcsoport: ICC(1) a felvételekre, a felvételek közötti és belüli szórás, az ablakok
    CV-jének mediánja (szórás / |átlag| felvételenként; NaN, ha az átlag a szórásnál kisebb, pl. 0 körüli
    szögeknél), a felhasznált felvételek és ablakok száma, és a NaN-ablakok aránya (pl. nincs remegéscsúcs).
    Csak a legalább min_windows ablakos felvételek. Az ICC ülő felvétel nélkül is (icc_sitting_nelkul),
    mert az egyetlen, hosszú ülő felvétel adja az ablakok felét, és a felvételek közti különbséget felnagyítja."""
    rows = []
    for key, d0 in win.groupby(KEY):
        d = d0.dropna(subset=["ertek"])
        counts = d.groupby("felvetel").size()
        d = d[d["felvetel"].isin(counts.index[counts >= min_windows])]
        icc, sd_b, sd_w = icc_oneway(d["ertek"], d["felvetel"])
        stand = d[d["feladat"] != "sitting"]
        g = d.groupby("felvetel")["ertek"].agg(["mean", "std"])
        cv = (g["std"] / g["mean"].abs()).where(g["mean"].abs() > g["std"])
        rows.append({**dict(zip(KEY, key)), "icc": icc,
                     "icc_sitting_nelkul": icc_oneway(stand["ertek"], stand["felvetel"])[0],
                     "n_felvetel_sitting_nelkul": stand["felvetel"].nunique(),
                     "szoras_felvetelek_kozott": sd_b, "szoras_felvetelen_belul": sd_w,
                     "cv_ablakok_median": float(cv.median()) if cv.notna().any() else np.nan,
                     "n_felvetel": d["felvetel"].nunique(), "n_ablak": len(d),
                     "nan_arany": float(d0["ertek"].isna().mean())})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 2. tisztítás-érzékenység
def cleaning_versions(names=None, data_dir=io.DATA_DIR, fps_info=None, configs=None, refs=None, registry=None):
    """Minden jellemző (a saját águktól függetlenül) a teljes felvételen három adatváltozaton, ugyanazon a
    frame_ok-n (a finom ág maszkja; a két ágé azonos): nyers (tisztítatlan kp3d és cam_t), finom, kinematikai.
    A nyers változat zajküszöbe és zajpadlója simítás nélküli adatra vonatkozik. Csoport- és párcímke nélkül."""
    names = [n for n in (names or io.list_recordings(data_dir)) if io.task_of(n) in FELADATOK]
    configs = configs or {b: CleanConfig.from_json(p) for b, p in BRANCH_CONFIGS.items()}
    raw_cfg = CleanConfig(SMOOTH_METHOD="none", FIX_BONE_LENGTHS=False)
    rows = []
    for branch, cfg in configs.items():
        for rec in iter_clean(names, data_dir, cfg, fps_info, refs):
            rows += recording_features(rec, cfg, branch, only_branch=False, registry=registry)[0]
            if branch == "finom":
                raw = {**rec, "kp3d_clean": rec["kp3d"], "cam_t_clean": rec["cam_t"]}
                rows += recording_features(raw, raw_cfg, "nyers", only_branch=False, registry=registry)[0]
            del rec
    return pd.DataFrame(rows).drop(columns=list(NO_LABEL_COLS), errors="ignore")


def add_arm_mean(df, keys, features=ARM_MEAN_FEATURES):
    """A két kar átlaga (ARM_MEAN) a megadott jellemzőkre, soronként a keys szerint (pl. felvétel × ablak × ág);
    csak ha mindkét kar értéke megvan, különben NaN."""
    arms = df[df["jellemzo"].isin(features) & df["izuletcsoport"].isin(["bal kar", "jobb kar"])]
    if arms.empty:
        return df
    keys = [k for k in keys if k in df and k != "izuletcsoport"]
    g = (arms.groupby(keys, dropna=False)["ertek"]
         .agg(lambda s: s.mean() if s.notna().sum() == 2 else np.nan).reset_index())
    return pd.concat([df, g.assign(izuletcsoport=ARM_MEAN)], ignore_index=True)


def cleaning_sensitivity(versions, by=(), registry=None):
    """Jellemző × ízületcsoport: a saját ág értékéhez képest mennyit változik a jellemző a másik ágon és a
    nyers adaton. Mérték: a felvételenkénti |Δ| mediánja a saját ág felvételek közötti szórásához mérve
    (Δ / SD), és relatívan (|Δ| / |saját érték|).
    A pontszám (tisztitas_pont):
    - kinematikai ágú jellemzőnél a nagyobbik a nyers és a finom változat közül (a kiugrók kezelése és a
      simítás választása);
    - finom ágú (spektrális) jellemzőnél csak a nyers változat, mert a kinematikai ág 6 Hz-es szűrője a
      3 Hz fölötti sávokat definíció szerint levágja, az összevetés ott nem a jellemző
      robusztusságát mérné.
    by: további rétegek (pl. ("feladat",)); ekkor a szórás a réteg felvételei között."""
    own = {f.name: f.branch for f in (FEATURES if registry is None else registry)}
    keys = [*by, *KEY]
    v = versions.pivot_table(index=["felvetel", *keys], columns="ag", values="ertek", aggfunc="first").reset_index()
    rows = []
    for key, d in v.groupby(keys):
        ref_branch = own[key[len(by)]]
        other = "finom" if ref_branch == "kinematikai" else "kinematikai"
        ref = d[ref_branch]
        sd = ref.std()
        row = dict(zip(keys, key))
        for alt, label in ((other, "masik_ag"), ("nyers", "nyers")):
            delta = (d[alt] - ref).abs() if alt in d else pd.Series(np.nan, index=d.index)
            ok = delta.notna()
            row[f"valtozas_{label}_sd"] = float((delta[ok] / sd).median()) if ok.any() and sd > 0 else np.nan
            rel = (delta / ref.abs()).replace([np.inf], np.nan)
            row[f"valtozas_{label}_rel"] = float(rel[ok].median()) if ok.any() else np.nan
        alts = [row["valtozas_nyers_sd"]] + ([row["valtozas_masik_ag_sd"]] if ref_branch == "kinematikai" else [])
        row["tisztitas_pont"] = float(np.nanmax(alts)) if np.isfinite(alts).any() else np.nan
        row.update({"sajat_ag": ref_branch, "n_felvetel_tisztitas": int(ref.notna().sum())})
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 3. QC-érzékenység
def qc_sensitivity(win, qc, min_windows=MIN_QC_WINDOWS, by=()):
    """Jellemző × ízületcsoport: felvételen belüli Spearman-korreláció az ablakok jellemzőértéke és a QC-
    mutatók között. Mindkét változóból a felvétel mediánját levonjuk, és a legalább min_windows ablakos
    felvételek ablakait összevonjuk. A 'qc' pontszám a max |ρ| a megbízható arányra, a távolságra és a
    tájolásra (QC_SCORE_COLS); a Δ²-zaj korrelációját külön közöljük, mert a Δ²-zaj a mozgással is nő.
    by: további rétegek (pl. ("feladat",))."""
    d = win.merge(qc, on=["felvetel", "ablak"], how="inner", suffixes=("", "_qc")).dropna(subset=["ertek"])
    keys = [*by, *KEY]
    rows = []
    for key, g in d.groupby(keys):
        counts = g.groupby("felvetel").size()
        g = g[g["felvetel"].isin(counts.index[counts >= min_windows])]
        row = {**dict(zip(keys, key)), "n_ablak_qc": len(g), "n_felvetel_qc": g["felvetel"].nunique()}
        if len(g) >= 2 * min_windows:
            y = g["ertek"] - g.groupby("felvetel")["ertek"].transform("median")
            for c in QC_COLS:
                x = g[c] - g.groupby("felvetel")[c].transform("median")
                ok = x.notna() & y.notna()
                row[f"rho_{c}"] = (float(stats.spearmanr(x[ok], y[ok]).statistic)
                                   if ok.sum() >= 2 * min_windows and x[ok].nunique() > 1 and y[ok].nunique() > 1
                                   else np.nan)
        rhos = [abs(row.get(f"rho_{c}", np.nan)) for c in QC_SCORE_COLS]
        row["qc_max_abs_rho"] = float(np.nanmax(rhos)) if np.isfinite(rhos).any() else np.nan
        row["qc_legerosebb"] = QC_SCORE_COLS[int(np.nanargmax(rhos))] if np.isfinite(rhos).any() else ""
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ a teljes adat, feladatonként
def stability_by_task(win, min_windows=MIN_WINDOWS):
    """Feladat × jellemző × ízületcsoport: egyutas ICC(1) az ALANYOKRA, az ablakokat ismételt mérésként kezelve
    (egy feladaton belül alanyonként egy felvétel van, így az alany = a felvétel). Csak a legalább min_windows
    nem NaN ablakos alanyok; az alanyok közötti és az alanyon belüli szórás; az ablakok NaN-aránya."""
    rows = []
    for key, d0 in win.groupby(["feladat", *KEY]):
        d = d0.dropna(subset=["ertek"])
        counts = d.groupby("alany").size()
        d = d[d["alany"].isin(counts.index[counts >= min_windows])]
        icc, sd_b, sd_w = icc_oneway(d["ertek"], d["alany"])
        rows.append({**dict(zip(["feladat", *KEY], key)), "icc": icc, "szoras_alanyok_kozott": sd_b,
                     "szoras_alanyon_belul": sd_w, "n_alany": d["alany"].nunique(), "n_ablak": len(d),
                     "nan_arany_ablak": float(d0["ertek"].isna().mean())})
    return pd.DataFrame(rows)


def nan_by_task(feat, nan_max=NAN_MAX):
    """Feladat × jellemző × ízületcsoport a teljes felvételeken: a NaN-értékek aránya, a küszöbnél kevesebb
    adatból számolt értékek aránya ('keves_adat'), a leggyakoribb NaN-ok (a zárójeles részletek nélkül) és
    'sok_nan', ha a NaN-arány nan_max fölött van."""
    rows = []
    for key, d in feat.groupby(["feladat", *KEY]):
        nan = d["ertek"].isna()
        why = (d.loc[nan, "nan_ok"].astype(str).str.split(" \\(").str[0].value_counts()
               if "nan_ok" in d else pd.Series(dtype=int))
        rows.append({**dict(zip(["feladat", *KEY], key)), "n_felvetel_teljes": len(d), "nan_arany": float(nan.mean()),
                     "keves_adat_arany": float(d["keves_adat"].astype(bool).mean()) if "keves_adat" in d else np.nan,
                     "nan_fo_ok": why.index[0] if len(why) else "", "sok_nan": bool(nan.mean() > nan_max)})
    return pd.DataFrame(rows)


def ranking_by_task(stab, clean, qcs, nans, thresholds=THRESHOLDS, registry=None):
    """Feladat × jellemző × ízületcsoport soronként a stabilitás (alanyok közti ICC), a tisztítás- és a
    QC-érzékenység, a NaN-arány, és hogy melyik előre rögzített feltételen megy át.

    A feltétel NaN ('nem értékelhető'), ha kevés az adat: ICC és tisztítás < MIN_SUBJECTS alany/felvétel, QC <
    MIN_QC_RECORDINGS felvétel. 'atmegy': stabil ÉS tisztításra robusztus (mindkettő kiértékelve), a QC nem bukik
    (ha nem értékelhető, megjegyzéssel), és nincs sok NaN. 'statusz': szövegesen, a bukott feltételekkel."""
    key = ["feladat", *KEY]
    cat = feature_catalog(registry).set_index("jellemzo")
    t = stab.merge(clean, on=key, how="outer").merge(qcs, on=key, how="outer").merge(nans, on=key, how="outer")
    for c in ("jellemzocsoport", "mertekegyseg", "ag"):
        t[c] = t["jellemzo"].map(cat[c])

    def check(value, ok, enough):
        return np.where(~enough | value.isna(), np.nan, ok.astype(float))

    t["stabil"] = check(t["icc"], t["icc"] >= thresholds["icc"], t["n_alany"].fillna(0) >= MIN_SUBJECTS)
    t["tisztitas_robusztus"] = check(t["tisztitas_pont"], t["tisztitas_pont"] <= thresholds["tisztitas"],
                                     t["n_felvetel_tisztitas"].fillna(0) >= MIN_SUBJECTS)
    t["qc_robusztus"] = check(t["qc_max_abs_rho"], t["qc_max_abs_rho"] <= thresholds["qc"],
                              t["n_felvetel_qc"].fillna(0) >= MIN_QC_RECORDINGS)
    t["sok_nan"] = t["sok_nan"].fillna(False).astype(bool)
    t["atmegy"] = (t["stabil"] == 1) & (t["tisztitas_robusztus"] == 1) & (t["qc_robusztus"] != 0) & ~t["sok_nan"]

    def status(r):
        bad = [txt for ok, txt in ((r.stabil, f"ICC < {thresholds['icc']:g}".replace(".", ",")),
                                   (r.tisztitas_robusztus, "tisztításra érzékeny"), (r.qc_robusztus, "QC-érzékeny"))
               if ok == 0]
        if r.sok_nan:
            bad.append(f"sok NaN ({r.nan_arany:.0%})")
        missing = [txt for ok, txt in ((r.stabil, "ICC"), (r.tisztitas_robusztus, "tisztítás"), (r.qc_robusztus, "QC"))
                   if pd.isna(ok)]
        if r.atmegy:
            return "átmegy" + (f" ({', '.join(missing)} nem értékelhető)" if missing else "")
        return "; ".join(bad + ([f"{', '.join(missing)} nem értékelhető"] if missing else [])) or "nem értékelhető"

    t["statusz"] = [status(r) for r in t.itertuples()]
    cols = [*key, "jellemzocsoport", "mertekegyseg", "ag", "icc", "szoras_alanyok_kozott", "szoras_alanyon_belul",
            "n_alany", "n_ablak", "nan_arany_ablak", "tisztitas_pont", "valtozas_masik_ag_sd", "valtozas_nyers_sd",
            "n_felvetel_tisztitas", *[f"rho_{c}" for c in QC_COLS], "qc_max_abs_rho", "qc_legerosebb", "n_felvetel_qc",
            "n_felvetel_teljes", "nan_arany", "keves_adat_arany", "nan_fo_ok", "sok_nan", "stabil",
            "tisztitas_robusztus", "qc_robusztus", "atmegy", "statusz"]
    order = {g: i for i, g in enumerate(["mozgasmennyiseg", "mikromozgas", "simasag", "ritmus", "koordinacio",
                                         "testtartas", "fej", "szimmetria", "globalis"])}
    return (t.reindex(columns=cols)
            .sort_values(["jellemzocsoport", "jellemzo", "izuletcsoport", "feladat"],
                         key=lambda s: s.map(order) if s.name == "jellemzocsoport" else s)
            .reset_index(drop=True))


# ------------------------------------------------------------------ 4. rangsor
def ranking(stab, clean, qcs, thresholds=THRESHOLDS, min_recordings=MIN_RECORDINGS):
    """Jellemző × ízületcsoport soronként: stabilitás, tisztítás- és QC-érzékenység, feladatok, és hogy
    melyik előre rögzített feltételen megy át (stabil, tisztitas_robusztus, qc_robusztus). Ha egy mutató a
    példaadaton nem becsülhető (kevés felvétel vagy ablak), a feltétel NaN ('nem értékelhető'), nem bukás."""
    cat = feature_catalog().set_index("jellemzo")
    t = stab.merge(clean, on=KEY, how="outer").merge(qcs, on=KEY, how="outer")
    t["jellemzocsoport"] = t["jellemzo"].map(cat["jellemzocsoport"])
    t["mertekegyseg"] = t["jellemzo"].map(cat["mertekegyseg"])
    t["feladatok"] = t["jellemzo"].map(cat["feladatok"])
    t["ag"] = t["jellemzo"].map(cat["ag"])

    def check(value, ok, enough):
        return np.where(~enough | value.isna(), np.nan, ok.astype(float))

    # stabilitás: a kisebbik ICC (minden felvétel / ülés nélkül), ha ülés nélkül is van elég felvétel
    no_sit = t["icc_sitting_nelkul"].where(t["n_felvetel_sitting_nelkul"].fillna(0) >= min_recordings)
    t["icc_min"] = np.fmin(t["icc"], no_sit.fillna(np.inf)).replace(np.inf, np.nan)
    t["stabil"] = check(t["icc_min"], t["icc_min"] >= thresholds["icc"], t["n_felvetel"].fillna(0) >= min_recordings)
    t["tisztitas_robusztus"] = check(t["tisztitas_pont"], t["tisztitas_pont"] <= thresholds["tisztitas"],
                                     t["n_felvetel_tisztitas"].fillna(0) >= min_recordings)
    t["qc_robusztus"] = check(t["qc_max_abs_rho"], t["qc_max_abs_rho"] <= thresholds["qc"],
                              t["n_felvetel_qc"].fillna(0) >= 2)
    crit = t[["stabil", "tisztitas_robusztus", "qc_robusztus"]]
    t["ertekelt_feltetelek"] = crit.notna().sum(axis=1)
    t["teljesult_feltetelek"] = (crit == 1).sum(axis=1)
    t["minden_ertekelt_teljesult"] = (t["ertekelt_feltetelek"] > 0) & \
        (t["teljesult_feltetelek"] == t["ertekelt_feltetelek"])
    # összesített pontszám a rangsorhoz (csak a sorrendhez; a döntést a feltételek hozzák)
    t["pontszam"] = (t["icc_min"].clip(-1, 1) - t["tisztitas_pont"].clip(0, 2) / 2 - t["qc_max_abs_rho"].fillna(0))
    cols = ["jellemzo", "izuletcsoport", "jellemzocsoport", "mertekegyseg", "ag", "feladatok",
            "icc", "icc_sitting_nelkul", "icc_min", "cv_ablakok_median", "szoras_felvetelek_kozott",
            "szoras_felvetelen_belul", "n_felvetel", "n_felvetel_sitting_nelkul", "n_ablak", "nan_arany",
            "tisztitas_pont", "valtozas_masik_ag_sd", "valtozas_masik_ag_rel", "valtozas_nyers_sd",
            "valtozas_nyers_rel", "sajat_ag", "n_felvetel_tisztitas", *[f"rho_{c}" for c in QC_COLS],
            "qc_max_abs_rho", "qc_legerosebb", "n_ablak_qc", "n_felvetel_qc", "stabil", "tisztitas_robusztus",
            "qc_robusztus", "ertekelt_feltetelek", "teljesult_feltetelek", "minden_ertekelt_teljesult", "pontszam"]
    order = {g: i for i, g in enumerate(["mozgasmennyiseg", "mikromozgas", "simasag", "testtartas", "fej",
                                         "szimmetria", "globalis"])}
    t = t.reindex(columns=cols)
    return t.sort_values(["jellemzocsoport", "jellemzo", "izuletcsoport"],
                         key=lambda s: s.map(order) if s.name == "jellemzocsoport" else s).reset_index(drop=True)


# fogalmilag ismétlődő jellemzők: a jel/zaj arány a teljesítmény konstansszorosa (a zajpadló ízületcsoportonként
# rögzített), az út/s az átlagsebesség, az aszimmetria-arány és -index ugyanabból számolódik
REDUNDANT = {"mikro_jel_zaj_arany": "mikro_teljesitmeny", "ut_per_s": "sebesseg_median",
             "szimmetria_arany": "szimmetria_index"}


def shortlist(rank, max_total=20, max_per_group=6, max_parts=2):
    """Automatikus jelöltlista: azok a jellemző × ízületcsoport párok, amelyek mindhárom feltételt kiértékelve
    teljesítik; a fogalmilag ismétlődő jellemzők (REDUNDANT) nélkül; jellemzőnként legfeljebb max_parts
    ízületcsoport, jellemzőcsoportonként legfeljebb max_per_group sor, a pontszám sorrendjében.
    A végleges javaslat (JAVASOLT) ebből indoklással szűkített lista."""
    t = rank[(rank["ertekelt_feltetelek"] == 3) & rank["minden_ertekelt_teljesult"]].copy()
    t = t[~t["jellemzo"].map(lambda n: any(n.startswith(r) for r in REDUNDANT))]
    t = t.sort_values("pontszam", ascending=False)
    t = t.groupby("jellemzo", group_keys=False).head(max_parts)
    t = t.groupby("jellemzocsoport", group_keys=False).head(max_per_group)
    return t.sort_values("pontszam", ascending=False).head(max_total).reset_index(drop=True)


# A javasolt rövid lista: az automatikus jelöltekből
# (shortlist) szűkítve. Minden elem: (jellemző, ízületcsoport, indok).
JAVASOLT = [
    ("torzs_elore_fok", "törzs", "előrehajló testtartás (depresszióban leírt jel); stabil, a tisztításra és a "
                                 "QC-re érzéketlen; azonos kamerabeállítás kell (a függőleges a kamera −y tengelye)"),
    ("torzs_elore_szoras_fok", "törzs", "a törzs előre–hátra billegésének mértéke; stabil és robusztus"),
    ("torzs_oldal_szoras_fok", "törzs", "a törzs oldalirányú billegése; a legstabilabb változékonysági mutató"),
    ("torzsdoles_szoras_fok", "törzs", "a teljes törzsdőlés változékonysága; stabil és robusztus"),
    ("vall_aszimmetria_cm", "törzs", "tartós vállmagasság-különbség; a legstabilabb jellemző, tisztításra "
                                     "érzéketlen"),
    ("vall_aszimmetria_szoras_cm", "törzs", "a vállak relatív mozgása; stabil és robusztus"),
    ("fej_elore_szoras_fok", "fej", "a fej bólintásszerű mozgásának mértéke; a fejdoles_szoras_fok-kal "
                                    "fogalmilag átfed, ezért csak ez marad"),
    ("fejforgas_szoras_fok", "fej", "a fej forgása a törzshöz képest (tekintet- és figyelemváltás); stabil, "
                                    "a fejforgás abszolút szöge viszont nem"),
    ("aktiv_arany", "törzs", "a zajküszöb fölötti mozgás aránya: pszichomotoros meglassultság; a zajküszöb "
                             "miatt kevésbé zajdominált, mint a nyers sebesség"),
    ("sebesseg_p90", "fej", "a gyorsabb fejmozdulatok jellemző sebessége; stabil és robusztus"),
    ("sebesseg_median", "bal kar", "a karmozgás mennyisége; a jobb kar a kamera-távolságra érzékenyebb "
                                   "(ρ = 0,38), ezért a két kar átlagát is érdemes vizsgálni"),
    ("sebesseg_p90", "jobb kar", "a gyorsabb karmozdulatok sebessége; a bal kar ülés nélkül nem stabil, ezért "
                                 "a két kar átlagát is meg kell vizsgálni"),
]
# feltételes jelöltek: a példaadaton nem értékelhetők, vagy csak kiigazítással használhatók
FELTETELES = [
    ("globalis_sebesseg_median", "egész test", "járássebesség (a depresszió egyik legismertebb mozgásjele); "
                                               "tisztításra érzéketlen, de a stabilitás és a QC a példaadaton nem "
                                               "becsülhető (a járásfelvételek 15 s-nál rövidebbek)"),
    ("ldlj", "bal kar", "a karmozgás simasága; tisztításra robusztus, a stabilitás 2 felvételből nem becsülhető; "
                        "a SPARC a simítástól erősen függ (Δ/SD 0,6–1,8), ezért helyette az LDLJ"),
    ("ldlj", "jobb kar", "a jobb kar simasága; mint a bal karnál: tisztításra robusztus, a stabilitás még "
                         "nem becsülhető"),
    ("mikro_teljesitmeny_6_12Hz", "fej", "stabil és robusztus, de a 6–12 Hz-es sáv részben a felvétel zaját "
                                         "méri (a valódi zaj a modell 0,2–10-szerese); csak a zajszinttel "
                                         "vagy a kamerahelyzettel kiigazítva"),
    ("fej_elore_fok", "fej", "lehajtott fej (klinikailag releváns), de a példaadaton nem stabil "
                             "(ICC 0,40 ülés nélkül); hosszabb, egységes felvételeken újra kell értékelni"),
    ("fej_torzshoz_sebesseg_median", "fej", "a fej törzshöz viszonyított mozgása; robusztus, de ülés nélkül "
                                            "nem stabil (ICC 0,42); a mozgásszegénység fő fejmutatója lehet"),
]


# A végleges lista a teljes adat alapján.
# Minden elem: (jellemző, ízületcsoport, elsődleges feladat, célterület, státusz, indok).
# Státusz: "javasolt" = az elsődleges feladatban minden kiértékelt feltételen átmegy; "feltételes" = a
# teljes adaton nem megy át (az ok az indokban).
VEGLEGES_JAVASLAT = [
    ("torzs_elore_fok", "törzs", "3", "testtartás",
     "javasolt", "előrehajló testtartás; nyugodt állásban a legstabilabb (az 1. és a 2. feladatban is átmegy)"),
    ("torzs_oldal_fok", "törzs", "3", "testtartás",
     "javasolt", "oldalra dőlés; a rövid listában a távolsággal korrelált, a teljes adaton nyugodt állásban nem"),
    ("vall_aszimmetria_cm", "törzs", "3", "testtartás",
     "javasolt", "tartós vállmagasság-különbség; stabil, tisztításra és QC-re érzéketlen"),
    ("fej_elore_fok", "fej", "3", "testtartás",
     "javasolt", "lehajtott fej (a rövid listában feltételes); a teljes adaton az 1., 2., 3. és 5. feladatban is átmegy"),
    ("fejforgas_abs_median_fok", "fej", "3", "testtartás",
     "javasolt", "a fej tartós elfordulása a törzshöz képest; a QC-korreláció (tájolás) a küszöb közelében"),
    ("torzs_oldal_szoras_fok", "törzs", "2", "koordináció",
     "javasolt", "a törzs oldalirányú billegése járás közben (a rövid listában a legstabilabb változékonysági mutató); "
                 "a QC a 2. feladatban nem értékelhető"),
    ("vall_aszimmetria_szoras_cm", "törzs", "2", "koordináció",
     "javasolt", "a vállak relatív mozgása járás közben; a QC a 2. feladatban nem értékelhető"),
    ("globalis_sebesseg_p90", "egész test", "2", "sebesség",
     "javasolt", "járássebesség (a gyorsabb szakaszok); a medián nem stabil (ICC 0,44), a p90 igen; a QC a 2. "
                 "feladatban nem értékelhető"),
    ("ldlj", "bal láb", "2", "simaság",
     "javasolt", "a lábmozgás simasága járás közben; a karoké nem stabil"),
    ("ldlj", "jobb láb", "2", "simaság",
     "javasolt", "mint a bal lábnál; a tisztítás-érzékenység épp a küszöbön (0,50)"),
    ("kadencia", "láb", "2", "ritmikusság",
     "feltételes", "a lépésfrekvencia hihető (medián ~97 lépés/perc), de a felvételek 26%-án kevés a lépés, és a "
                   "félidős ICC csak 7 alanyon becsülhető (0,54)"),
    ("lepes_szabalyossag", "láb", "2", "ritmikusság",
     "feltételes", "a kettős lépés szabályossága hihető (medián 0,76), de a felvételek 51%-án NaN (rövid "
                   "járásszakaszok); az ICC nem becsülhető"),
    ("kar_lab_fazis_csatolas", "kar–láb", "2", "koordináció",
     "feltételes", "az ellentétes kar–láb fázis a várt közelében (medián eltérés 28°), de a felvételek 44%-án NaN, "
                   "és a karlendítés becslése oldalnézetben bizonytalan"),
]


def final_list_markdown(rank):
    """A végleges jellemzőlista javaslata Markdownban (outputs/features/vegleges_jellemzok.md) a feladatonkénti
    rangsorból (ranking_by_task) és a VEGLEGES_JAVASLAT listából. Csoportcímkét nem használ."""
    r = rank.assign(feladat=rank["feladat"].astype(str)).set_index(["jellemzo", "izuletcsoport", "feladat"])

    def num(v, d=2, pct=False):
        if pd.isna(v):
            return "–"
        return (f"{100 * v:.0f}%" if pct else f"{v:.{d}f}").replace(".", ",")

    def passing_tasks(j, p):
        d = rank[(rank["jellemzo"] == j) & (rank["izuletcsoport"] == p) & rank["atmegy"]]
        return ", ".join(sorted(d["feladat"].astype(str))) or "–"

    def row(j, p, task, area, reason):
        x = r.loc[(j, p, task)]
        return (f"| `{j}` | {p} | {area} | {task}. | {num(x['icc'])} ({int(x['n_alany'])}) | "
                f"{num(x['tisztitas_pont'])} | {num(x['qc_max_abs_rho'])} | {num(x['nan_arany'], pct=True)} | "
                f"{passing_tasks(j, p)} | {reason} |")

    head = ("| jellemző | ízületcsoport | célterület | elsődleges feladat | ICC (alany) | tisztítás Δ/SD | "
            "QC max \\|ρ\\| | NaN | átmegy a feladatokban | indok |\n|---|---|---|---|---|---|---|---|---|---|")
    jav = [e for e in VEGLEGES_JAVASLAT if e[4] == "javasolt"]
    felt = [e for e in VEGLEGES_JAVASLAT if e[4] == "feltételes"]
    lines = ["# Végleges jellemzőlista", "",
             "*Teljes adat, csoportcímke nélkül · részletek: "
             "`outputs/features/megbizhatosag_feladatonkent.csv`, `abrak/megbizhatosag_feladatonkent.png`*", "",
             "**Módszer.** A megbízhatósági feltételek, a teljes adaton, feladatonként:",
             "- **stabilitás:** az alanyok közti ICC(1) ≥ 0,5, az ablakokat ismételt mérésként kezelve. Ablakok: a 3., "
             "4. és 5. feladatban 15 s; az 1. és a 2. feladatban, valamint a 4. feladat ritmus- és koordinációs "
             "jellemzőinél a felvétel két fele. Legalább 10 alany kell, alanyonként legalább 2 ablakkal;",
             "- **tisztítás:** |Δ| ≤ 0,5 · a feladat felvételei közti szórás (nyers, finom, kinematikai adat);",
             "- **QC:** felvételen belül |ρ| ≤ 0,3 a megbízható aránnyal, a távolsággal és a tájolással. Legalább 5 "
             "felvétel kell, felvételenként legalább 4 ablakkal; az 1. és a 2. feladatban ezért nem értékelhető;",
             f"- **sok NaN:** a feladat felvételeinek több mint {NAN_MAX:.0%}-án NaN.",
             "",
             "Az elsődleges feladat az, amelyben a jellemző értelmes és átmegy; az 5. feladat nem lehet elsődleges, "
             "mert a QC-javaslat szerint csak feltáró. A sitting egyetlen felvétel, nem értékelhető.",
             "", "## Röviden", "",
             f"- **{len(jav)} javasolt jellemző:**",
             "  - testtartás a nyugodt állásban (3. feladat);",
             "  - a törzs billegése és a vállak mozgása járás közben (2. feladat);",
             "  - járássebesség (sebesség) és a lábak simasága (LDLJ) járás közben (2. feladat).",
             f"- **{len(felt)} feltételes** ritmus- és koordinációs jellemző. A "
             "teljes adaton nem mennek át, mert a 2. feladat járásszakaszai rövidek: a felvételek 26–51%-án NaN.",
             "- **Egyetlen új ritmus- és koordinációs jellemző sem megy át:**",
             "  - az 1. feladatban nincs ismétlődő karmozdulat, így a karritmus minden felvételen NaN;",
             "  - a két kar korrelációja az 1. feladatban plafonon van (medián 0,96), így nem különíti el az alanyokat;",
             "  - a fej–törzs fordulási késés szinte mindig 0: a becslő a fejet és a törzset valószínűleg együtt "
             "forgatja;",
             "  - a karlendítés két karjának korrelációja a várt −1 helyett ~0 (2. feladat), illetve +0,5 "
             "(4. feladat): a karlendítést a becslő oldalnézetben és mélységirányban nem követi megbízhatóan;",
             "  - a 4. feladatban a lépések szabálytalanok (lépegetés megállásokkal), az ICC alacsony.",
             "- **A rövid lista 12 jellemzőjéből 4 marad** (a törzs előre dőlése és oldalirányú billegése, a "
             "vállaszimmetria és annak szórása); a fej előre dőlése a feltételesek közül kerül be. A sebesség- és "
             "aktivitásjellemzők "
             "feladatonként tisztításra érzékenyek: a nyugalmi sebesség zajdominált, és a simítás "
             "választásától függ. A változékonysági szögek egy feladaton belül nem stabilak.",
             "- **Javaslat a felvételi protokollhoz** (ha a ritmikusság és a koordináció cél marad):",
             "  - hosszabb, egyenes, fordulás nélküli járás (pl. 2 × 10 m), hogy felvételenként legalább 15–20 "
             "lépés legyen;",
             "  - ütemes, ismétlődő karmozdulat (pl. 10 vállemelés);",
             "  - külön fordulási feladat;",
             "  - szemből vagy félprofilból készülő járásfelvétel, hogy a karlendítés látsszon.",
             "", f"## Javasolt ({len(jav)} jellemző)", "", head]
    lines += [row(j, p, t, a, why) for j, p, t, a, _, why in jav]
    lines += ["", f"## Feltételes ({len(felt)} jellemző: a célterülethez kell, de nem megy át)", "", head]
    lines += [row(j, p, t, a, why) for j, p, t, a, _, why in felt]

    lines += ["", "## A rövid lista újraértékelése", "",
              "| jellemző | ízületcsoport | rövid lista | átmegy a feladatokban | döntés |", "|---|---|---|---|---|"]
    chosen = {(j, p) for j, p, *_ in VEGLEGES_JAVASLAT}
    for lista, items in (("javasolt", JAVASOLT), ("feltételes", FELTETELES)):
        for j, p, _ in items:
            tasks = passing_tasks(j, p)
            if (j, p) in chosen:
                verdict = "marad"
            elif tasks in ("–", "5"):
                verdict = "kimarad" + (" (csak az 5., feltáró feladatban megy át)" if tasks == "5" else "")
            else:
                verdict = f"kimarad (átmegy: {tasks}, de a választott jellemzővel átfed)"
            lines.append(f"| `{j}` | {p} | {lista} | {tasks} | {verdict} |")
    for j in ARM_MEAN_FEATURES:
        lines.append(f"| `{j}` | {ARM_MEAN} | külön vizsgálandó | {passing_tasks(j, ARM_MEAN)} | kimarad |")

    new = rank[rank["jellemzocsoport"].isin(RHYTHM_GROUPS)]
    lines += ["", "## Ritmus és koordináció (új jellemzők)", "",
              "| jellemző | feladat | ICC (alany) | tisztítás Δ/SD | NaN | státusz |", "|---|---|---|---|---|---|"]
    for x in new.itertuples():
        lines.append(f"| `{x.jellemzo}` ({x.izuletcsoport}) | {x.feladat}. | {num(x.icc, 3)} ({int(x.n_alany)}) | "
                     f"{num(x.tisztitas_pont)} | {num(x.nan_arany, pct=True)} | {x.statusz} |")
    many = rank[rank["sok_nan"]].assign(feladat=lambda d: d["feladat"].astype(str))
    lines += ["", f"## Sok NaN (a feladat felvételeinek több mint {NAN_MAX:.0%}-án)", "",
              "Jellemzőnként és feladatonként összevonva (az ízületcsoportok száma, a NaN-arány tartománya, a "
              "leggyakoribb ok).", ""]
    for (j, task), d in sorted(many.groupby(["jellemzo", "feladat"]), key=lambda kv: -kv[1]["nan_arany"].max()):
        lo, hi = num(d["nan_arany"].min(), pct=True), num(d["nan_arany"].max(), pct=True)
        where = "ülő felvétel" if task == "sitting" else f"{task}. feladat"
        lines.append(f"- `{j}`, {where}: {lo if lo == hi else f'{lo}–{hi}'} ({len(d)} ízületcsoport) – "
                     f"{d['nan_fo_ok'].mode().iloc[0]}")
    return "\n".join(lines) + "\n"


def task_applicability():
    # jellemzőnként a feladatok, ahol értelmes (a FELADATOK leírása szerint)
    return {f.name: sorted(task_set(f.tasks)) for f in FEATURES}
