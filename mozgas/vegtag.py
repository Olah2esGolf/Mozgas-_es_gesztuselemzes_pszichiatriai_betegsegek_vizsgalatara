"""Végtagjellemzők ízületi szögekből: forgatás-ellenőrzés, megbízhatóság, csoport-összevetés, gépi tanulás.

Feltáró elemzési blokk; kimenet: outputs/vegtag/.

A jellemzők (features.VEGTAG_FEATURES) két testszegmens egymáshoz viszonyított szögéből vagy a medencéhez viszonyított
mozgás nagyságából készülnek, ezért a kamera dőlése és a nézőpont (a koordináta-rendszer állandó forgatása) nem hat
rájuk. Lépések (scripts/vegtag_elemzes.py):
1. jellemzok: a jellemzők a teljes felvételeken (kinematikai ág, frame_ok) → features.csv, jellemzok_leirasa.csv;
2. forgatas: ellenőrzés kóddal (rotation_check): véletlen, néhány fokos állandó forgatás után a jellemzők 1%-on
   belül változatlanok;
3. megbizhatosag: CSOPORTCÍMKE NÉLKÜL, a megbízhatósági feltételekkel, feladatonként (reliability);
   ebből a lista (LISTA);
4. csoport: az elsődleges elemzés módszere az új családon (páros Wilcoxon a párcsoportokon, Cliff-féle δ, BH);
5. ml: az elsődleges gépi tanulás két bemenettel, a csak-minőség modellhez mérve.
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import bias, io
from . import features as F
from . import reliability as R
from .cleaning import clean_recording, iter_clean
from .config import RANDOM_SEED, CleanConfig
from .kamera import rotate_rec

JELOLES = "feltáró"
REGISTRY = F.VEGTAG_FEATURES
ROT_N = 3               # ennyi véletlen forgatás felvételenként
ROT_MAX_DEG = 10.0      # [°] a forgatás szöge 2° és ennyi között, véletlen tengely körül
ROT_TOL = 0.01          # megengedett relatív eltérés (1%)
WIN_KEYS = ["felvetel", "alany", "feladat", "ablak", "ablak_kezdet_s", "jellemzo", "jellemzocsoport", "mertekegyseg",
            "ag"]
REC_KEYS = ["felvetel", "alany", "feladat", "jellemzo", "jellemzocsoport", "mertekegyseg", "ag"]


def kin_config():
    return CleanConfig.from_json(F.BRANCH_CONFIGS["kinematikai"])


# ------------------------------------------------------------------ 1. jellemzők
def feature_table(names=None, data_dir=io.DATA_DIR, fps_info=None, pairs=None, refs=None):
    """A végtagjellemzők a teljes felvételeken (kinematikai ág, csak frame_ok); tidy tábla, mint a features.csv.
    Visszaad: (DataFrame, figyelmeztetések)."""
    return F.feature_table(names, data_dir, fps_info, pairs, {"kinematikai": kin_config()}, refs=refs,
                           registry=REGISTRY)


# ------------------------------------------------------------------ 2. forgatás-ellenőrzés
def random_rotation(rng, max_deg=ROT_MAX_DEG, min_deg=2.0):
    """Véletlen forgatás (3 × 3): egyenletes eloszlású tengely körül min_deg és max_deg közötti szöggel."""
    axis = rng.standard_normal(3)
    axis /= np.linalg.norm(axis)
    a = np.radians(rng.uniform(min_deg, max_deg))
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def rotate(rec, Rm):
    """A tisztított felvétel a forgatott koordináta-rendszerben (kp3d_clean és cam_t_clean; kamera.rotate_rec)."""
    return rotate_rec(rec, Rm)


def _values(rec, cfg, registry):
    return pd.DataFrame(F.recording_features(rec, cfg, "kinematikai", registry=registry)[0])


def rotation_long(pairs_iter, cfg, registry=None):
    """Hosszú tábla az (alap, [forgatott változatok]) felvételpárokból: felvétel × jellemző × ízületcsoport ×
    forgatás, az alap és a forgatott értékkel."""
    registry = REGISTRY if registry is None else registry
    parts = []
    for base_rec, rotated in pairs_iter:
        b = _values(base_rec, cfg, registry)
        for k, r in enumerate(rotated):
            v = _values(r, cfg, registry)
            parts.append(b[["felvetel", "feladat", "jellemzo", "izuletcsoport"]].assign(
                forgatas=k, alap=b["ertek"].to_numpy(), forgatott=v["ertek"].to_numpy()))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def rotation_summary(long, tol=ROT_TOL):
    """Jellemző × ízületcsoport: a legnagyobb relatív eltérés a forgatás után, és hogy a tűrésen (1%) belül van-e.
    Relatív eltérés: |forgatott − alap| / max(|alap|, a jellemző jellemző nagysága), ahol a jellemző nagyság az |alap|
    mediánja a felvételeken (a 0 körüli értékeknél, pl. késleltetés, a puszta |alap| nevező félrevezető volna).
    nan_valtozas: hány esetben lett NaN-ból érték vagy fordítva (ennek 0-nak kell lennie)."""
    rows = []
    for key, d in long.groupby(["jellemzo", "izuletcsoport"], sort=False):
        both = d["alap"].notna() & d["forgatott"].notna()
        typical = float(d.loc[both, "alap"].abs().median()) if both.any() else np.nan
        diff = (d.loc[both, "forgatott"] - d.loc[both, "alap"]).abs()
        rel = diff / np.maximum(d.loc[both, "alap"].abs(), max(typical, 1e-12)) if both.any() else pd.Series(dtype=float)
        flips = int((d["alap"].isna() != d["forgatott"].isna()).sum())
        mx = float(rel.max()) if len(rel) else np.nan
        rows.append({"jellemzo": key[0], "izuletcsoport": key[1], "n_ertek": int(both.sum()),
                     "jellemzo_nagysag": typical, "max_abs_elteres": float(diff.max()) if len(diff) else np.nan,
                     "max_rel_elteres": mx, "median_rel_elteres": float(rel.median()) if len(rel) else np.nan,
                     "tures_felett_arany": float((rel > tol).mean()) if len(rel) else np.nan,
                     "nan_valtozas": flips, "rendben": bool(flips == 0 and (not len(rel) or mx <= tol))})
    return pd.DataFrame(rows)


def rotation_check(recs, cfg=None, n_rot=ROT_N, max_deg=ROT_MAX_DEG, seed=RANDOM_SEED, registry=None, tol=ROT_TOL):
    """Ellenőrzés kóddal: a TISZTÍTOTT felvétel (kp3d_clean, cam_t_clean) állandó, véletlen forgatása után a
    jellemzők a tűrésen belül változatlanok-e. recs: tisztított felvételek (iter_clean) iterálható sorozata.
    Visszaad: jellemző × ízületcsoport összesítő (rotation_summary)."""
    cfg = cfg or kin_config()
    rng = np.random.default_rng(seed)
    pairs = ((rec, [rotate(rec, random_rotation(rng, max_deg)) for _ in range(n_rot)]) for rec in recs)
    return rotation_summary(rotation_long(pairs, cfg, registry), tol)


def rotation_check_raw(names, data_dir=io.DATA_DIR, fps_info=None, refs=None, cfg=None, n_rot=1,
                       max_deg=ROT_MAX_DEG, seed=RANDOM_SEED, tol=ROT_TOL):
    """Szigorúbb, leíró változat: a NYERS becslést (kp3d, cam_t) forgatjuk, és a teljes tisztítás újra lefut. A
    tisztítás maszkja (a Hampel-szűrő tengelyenkénti futó mediánja) nem pontosan forgatásinvariáns, ezért itt a
    megbízhatónak jelölt képkockák halmaza is megváltozhat; az eltérés ezt is tartalmazza.
    Visszaad: (összesítő, a frame_ok eltérése felvételenként)."""
    cfg = cfg or kin_config()
    fps_info = fps_info or (lambda n: io.recording_fps_info(n, data_dir))
    rng = np.random.default_rng(seed)
    mask_rows = []

    def pairs():
        for n in names:
            fps = fps_info(n)[0]
            ref = refs[io.subject_of(n)][0]
            base = clean_recording(io.load(n, fps, data_dir), ref, fps, cfg)
            rotated = []
            for k in range(n_rot):
                Rm = random_rotation(rng, max_deg)
                raw = io.load(n, fps, data_dir)
                raw["kp3d"] = (np.asarray(raw["kp3d"], float) @ Rm.T).astype(raw["kp3d"].dtype)
                raw["cam_t"] = (np.asarray(raw["cam_t"], float) @ Rm.T).astype(raw["cam_t"].dtype)
                r = clean_recording(raw, ref, fps, cfg)
                mask_rows.append({"felvetel": n, "forgatas": k, "frame_ok_alap": float(base["frame_ok"].mean()),
                                  "frame_ok_elter_arany": float((r["frame_ok"] != base["frame_ok"]).mean())})
                rotated.append(r)
            yield base, rotated

    long = rotation_long(pairs(), cfg)
    return rotation_summary(long, tol), pd.DataFrame(mask_rows)


# ------------------------------------------------------------------ 3. megbízhatóság (csoportcímke nélkül)
def reliability_inputs(names, data_dir=io.DATA_DIR, fps_info=None, refs=None):
    """A megbízhatóság bemenetei a megbízhatósági vizsgálat módszerével (reliability), a végtagjellemzőkre:
    a jellemzők a feladat szerinti ablakokon (kinematikai ág) az ablakok QC-mutatóival, és a teljes felvételen
    nyers, finom és kinematikai adatból. Csoport- és párcímke nélkül. Visszaad: (ablakok, QC-ablakok, változatok)."""
    win, qcw = R.window_features(names, data_dir, fps_info, {"kinematikai": kin_config()}, per_task=True, refs=refs,
                                 registry=REGISTRY)
    versions = R.cleaning_versions(names, data_dir, fps_info, refs=refs, registry=REGISTRY)
    return win, qcw, versions


def reliability_ranking(win, qcw, versions, feat):
    """Feladat × jellemző × ízületcsoport: alanyok közti ICC, tisztítás- és QC-érzékenység, NaN-arány és a
    megbízhatósági feltételek (reliability.THRESHOLDS, NAN_MAX). feat: a teljes felvételek jellemzői; a csoport- és
    a párcímkét itt eldobjuk."""
    feat = feat.drop(columns=list(R.NO_LABEL_COLS), errors="ignore").copy()
    feat["nan_ok"] = feat["nan_ok"].fillna("")
    feat["keves_adat"] = feat["keves_adat"].fillna(False)
    stab = R.stability_by_task(win)
    clean = R.cleaning_sensitivity(versions, by=("feladat",), registry=REGISTRY)
    qcs = R.qc_sensitivity(win, qcw, by=("feladat",))
    nans = R.nan_by_task(feat)
    return R.ranking_by_task(stab, clean, qcs, nans, registry=REGISTRY)


LIST_TASKS = ("1", "2", "3", "4")      # az 5. feladat és a sitting csak feltáró (terv K4), nem lehet a listán


def candidates(rank):
    """A lista jelöltjei a feladatonkénti rangsorból: az 1–4. feladat sorai, oldalanként nem bontva (az oldal
    nélküli ízület a két oldal átlaga; a páros jellemzők: láb, kar–láb). Így egy ízület egy jelölt, a bal és a
    jobb oldal külön nem szaporítja a próbákat. Csoportcímkét nem használ."""
    side = rank["izuletcsoport"].str.startswith(("bal ", "jobb "))
    t = rank[rank["feladat"].astype(str).isin(LIST_TASKS) & ~side]
    return t.sort_values(["jellemzocsoport", "jellemzo", "izuletcsoport", "feladat"]).reset_index(drop=True)


# ------------------------------------------------------------------ a lista
# FELTÉTELES lista (mint a másodlagos család): dimenziónként azok a jellemzők, amelyek a csoportcímke nélküli
# megbízhatósági táblában (megbizhatosag_feladatonkent.csv) a legközelebb vannak az átmenéshez. Az eredményük
# legfeljebb „névleges” (hipotézis) lehet, q < 0,05 mellett is.
# A választás szabályai (címke nélkül): a 3. feladat kimarad (nyugodt állásban a végtagmozgás becslési zaj);
# a felvételek több mint felén NaN-t adó sor kimarad (ezért a ritmus és a fázisjellemzők a fordulókkal
# együtt számolt változatból jönnek); jellemzőnként és ízületenként egy feladat; a medián és a p90 közül egy.
# Minden elem: (jellemző, ízületcsoport, feladat, dimenzió, a szakirodalom alapján várt irány (csak leíró), indok).
LISTA = [
    ("szogsebesseg_p90", "váll", "1", "sebesség", "kisebb",
     "a karemelés szögsebessége; a legközelebb az átmenéshez (ICC 0,72; tisztítás 0,59)"),
    ("vegpont_sebesseg_p90", "csukló", "2", "sebesség", "kisebb",
     "a csukló sebessége járás közben (karlendítés); ICC 0,62, de tisztításra érzékeny (1,80)"),
    ("szogsebesseg_median", "térd", "2", "sebesség", "kisebb",
     "a térd szögsebessége járás közben (a járássebesség ízületi megfelelője); ICC 0,38, tisztítás 0,60"),
    ("vegpont_gyorsulas_p90", "csukló", "2", "simaság", "",
     "a csukló gyorsulása járás közben; ICC 0,52, de tisztításra erősen érzékeny (2,99)"),
    ("szog_ldlj", "csípő", "2", "simaság", "",
     "a csípőszög LDLJ-je járás közben; mindkét feltétel a küszöb közelében (ICC 0,49; tisztítás 0,64)"),
    ("szog_ldlj", "térd", "2", "simaság", "",
     "a térdszög LDLJ-je járás közben (a terv LDLJ-je is a lábaké); ICC 0,27, tisztítás 0,79, NaN 10%"),
    ("terd_kadencia", "láb" + F.VT_TURNS, "2", "ritmikusság", "kisebb",
     "kadencia a térdszögből; fordulókkal együtt (egyenes szakaszokon 62% NaN); NaN 31%, az ICC nem becsülhető"),
    ("terd_lepesido_cv", "láb" + F.VT_TURNS, "2", "ritmikusság", "nagyobb",
     "lépésidő-változékonyság; fordulókkal együtt (egyenes szakaszokon 72% NaN); NaN 28%, az ICC nem becsülhető"),
    ("terd_szabalyossag", "láb" + F.VT_TURNS, "2", "ritmikusság", "kisebb",
     "a kettős lépés szabályossága; fordulókkal együtt; NaN 31%, az ICC nem becsülhető"),
    ("terd_fazis_elteres_fok", "láb" + F.VT_TURNS, "2", "koordináció", "",
     "a két térd eltérése az ellenfázistól; fordulókkal együtt; NaN 26%, ICC 0,71 csak 8 alanyon"),
    ("terd_fazis_csatolas", "láb" + F.VT_TURNS, "2", "koordináció", "",
     "a két térd fáziscsatolása; fordulókkal együtt; NaN 26%, ICC 0,49 csak 8 alanyon"),
    ("vall_terd_fazis_csatolas", "kar–láb" + F.VT_TURNS, "2", "koordináció", "",
     "az ellentétes váll–térd pár fáziscsatolása; fordulókkal együtt; NaN 26%, ICC 0,44 csak 8 alanyon"),
    ("tartomany_aszimmetria", "csípő", "2", "koordináció", "",
     "a bal–jobb mozgástartomány szimmetriája; a négy ízület közül a csípőé a legjobb, de az ICC ≈ 0 (0,10)"),
    ("mozgastartomany_fok", "váll", "2", "mozgástartomány", "kisebb",
     "a karlendítés tartománya járás közben; tisztításra robusztus (0,17), de ICC 0,25"),
    ("mozgastartomany_fok", "térd", "2", "mozgástartomány", "kisebb",
     "a térd mozgástartománya járás közben (a lépéshosszal függ össze); tisztításra robusztus (0,06), ICC 0,13"),
]
CSALAD = "végtag, feltételes"
_BELSO_CSALAD = "másodlagos"       # az osszevetes modul így kezeli a feltételes családot (K7, kategóriák, külön BH)
DIMENZIOK = ("sebesség", "simaság", "ritmikusság", "koordináció", "mozgástartomány")
GROUP_DIM = {"sebesseg": "sebesség", "simasag": "simaság", "ritmus": "ritmikusság", "koordinacio": "koordináció",
             "mozgastartomany": "mozgástartomány"}


def list_plan(lista=None):
    """A lista az osszevetes modul terv-formátumában (mint osszevetes.plan_features): minden próba kétoldali, egy
    család (BH: m = a lista hossza). A 'csalad' belső értéke a terv másodlagos családjáé, hogy a terv függvényei
    ugyanúgy kezeljék (K7 NaN-szabály, legfeljebb „névleges” kategória)."""
    from . import osszevetes as O
    rows = [{"mutato": f"{j} | {p}", "jellemzo": j, "izuletcsoport": p, "feladat": str(t), "celterulet": area,
             "csalad": _BELSO_CSALAD, "irany": "two-sided", "proba": O.ALT_TEXT["two-sided"], "leiro_irany": exp,
             "indok": why} for j, p, t, area, exp, why in (LISTA if lista is None else lista)]
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 4. csoport-összevetés a terv módszerével
def qc_dependence(rec, plan):
    """Mennyire függ a jellemző a QC- és technikai mutatóktól: alanyszinten (csoportbontás nélkül, minden alany)
    Spearman-ρ a megbízható aránnyal, a kamera-távolsággal és a tájolással, valamint a felhasznált másodpercekkel."""
    rows = []
    for p in plan.itertuples():
        d = rec[(rec["mutato"] == p.mutato) & rec["ertek"].notna()]
        row = {"mutato": p.mutato, "feladat": p.feladat, "celterulet": p.celterulet, "n": len(d)}
        for c in ("megbizhato_arany", "kamera_z_m", "tajolas_fok", "felhasznalt_s"):
            ok = d[c].notna() if c in d else pd.Series(False, index=d.index)
            good = ok.sum() >= 8 and d.loc[ok, c].nunique() > 1
            r = stats.spearmanr(d.loc[ok, c], d.loc[ok, "ertek"]) if good else None
            row[f"rho_{c}"], row[f"p_{c}"] = (float(r.statistic), float(r.pvalue)) if r is not None else (np.nan, np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def run_statistics(feat, tech, qc_table, branch_feat=None, n_boot=None, min_pairs=None, exploratory=True, log=print):
    """A terv statisztikája (osszevetes) az új családon: K1/K3 a K6 egyensúly-szabállyal, páros Wilcoxon a
    párcsoportokon, Cliff-féle δ bootstrappal, BH a listán (m = a lista hossza, a nem értékelhető p = 1-gyel), a K7
    NaN-szabály, É1 (kevert modell a technikai és minőségi kovariánsokkal), É2–É4, É5 (finom ág), É6 (egy párcsoport
    kihagyása); a lista többi jellemzője és ízülete feltáróként (korrekció nélkül). Visszaad: táblák szótára."""
    from . import osszevetes as O
    n_boot = O.N_BOOT if n_boot is None else n_boot
    min_pairs = O.MIN_PAIRS if min_pairs is None else min_pairs
    plan = list_plan()
    rec = O.recording_table(feat, tech, qc_table, plan)
    bal = O.balance_table(rec)
    dec = O.rule_decisions(bal, plan)
    valid = O.validity_table(rec, dec, plan)
    for b in bal[~bal["elsodleges_alkalmazza"]].itertuples():
        log(f"  K6: {b.lepes} ({b.feladat}. feladat{', ' + b.mutato if b.mutato else ''}) nem alkalmazva: kontroll "
            f"{b.kontroll_kizart}/{b.kontroll_n}, beteg {b.beteg_kizart}/{b.beteg_n}")
    primary = O.select_values(rec, dec, "elsodleges")
    prim = O.paired_tests(primary, plan, n_boot, min_pairs)
    mm = O.mixed_models(primary, plan, min_pairs)
    sens = O.sensitivity(rec, dec, plan, n_boot, min_pairs)
    res = O.results_table(prim, mm, sens, valid, plan)
    e5 = None
    if branch_feat is not None:
        rb = O.branch_recording_table(branch_feat, feat, tech, qc_table, plan)
        e5 = O.branch_sensitivity(rb, dec, plan, prim, n_boot, min_pairs)
    jack_long, jack = O.jackknife(primary, plan, prim, min_pairs)
    res = O.extend_results(res, e5, jack)
    res["kategoria"] = [f"{k} (q < 0,05)" if k == "névleges" and q < O.ALPHA else k
                        for k, q in zip(res["kategoria"], res["q_bh"])]
    qcd = qc_dependence(rec, plan)
    res = res.merge(qcd[["mutato", "rho_megbizhato_arany", "rho_kamera_z_m", "rho_tajolas_fok"]], on="mutato")
    tables = {"lista": plan, "egyensuly": bal, "ervenyesseg": valid, "kiugro_ertekek": O.outliers(rec),
              "leiro_parok": O.pair_values(primary, plan), "paros_proba": prim, "kevert_modell": mm,
              "erzekenyseg": sens, "stabilitas": jack, "stabilitas_kihagyasonkent": jack_long, "eredmenyek": res,
              "qc_fugges": qcd, "alany_ertekek": primary}
    if e5 is not None:
        tables["erzekenyseg_ag"] = e5
    if exploratory:
        tables["feltaro"], tables["feltaro_kihagyva"] = O.exploratory_tests(feat, qc_table, plan, n_boot, min_pairs)
        if len(tables["feltaro"]):
            grp = {f.name: GROUP_DIM[f.group] for f in REGISTRY}
            tables["feltaro"].insert(0, "celterulet", tables["feltaro"]["jellemzo"].map(grp))
    for t in tables.values():
        if "csalad" in t:
            t["csalad"] = t["csalad"].replace(_BELSO_CSALAD, CSALAD)
    tables["dimenziok"] = dimension_table(tables)
    return tables


def dimension_table(tables, alpha=0.05):
    """Dimenziónként (sebesség, simaság, ritmikusság, koordináció, mozgástartomány): a lista jellemzőinek száma, hány
    névleges (p < 0,05), hány q < 0,05, hány szelekcióval terhelt vagy nem értékelhető, a |δ| mediánja és a
    legnagyobb |δ|; a feltáró próbákból: hány próba, hány névleges, ebből hányban kisebb a beteg értéke."""
    res, ex = tables["eredmenyek"], tables.get("feltaro", pd.DataFrame())
    rows = []
    for dim in DIMENZIOK:
        d = res[res["celterulet"] == dim]
        ok = d[d["hiba"] == ""]
        row = {"dimenzio": dim, "lista_n": len(d), "lista_ertekelheto": len(ok),
               "lista_nevleges_p": int((ok["p"] < alpha).sum()), "lista_q_alatt": int((ok["q_bh"] < alpha).sum()),
               "lista_szelekcio_k7": int(d["szelekcio_k7"].sum()),
               "lista_abs_delta_median": float(ok["cliff_delta"].abs().median()) if len(ok) else np.nan,
               "lista_abs_delta_max": float(ok["cliff_delta"].abs().max()) if len(ok) else np.nan,
               "lista_e1_p_alatt": int((ok["e1_p"] < alpha).sum())}
        if len(ex):
            e = ex[ex["celterulet"] == dim]
            nom = e[e["wilcoxon_p"] < alpha]
            row.update({"feltaro_n": len(e), "feltaro_nevleges": len(nom),
                        "feltaro_varhato_veletlenul": alpha * len(e),
                        "feltaro_nevleges_beteg_kisebb": int((nom["kulonbseg_median"] < 0).sum())})
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 5. gépi tanulás a terv beállításaival
ML_MODELS = ("logreg", "svm", "rf")       # elsődleges: L2 logisztikus regresszió; támogató: lineáris SVM, random forest
ML_INPUTS = {"a": "(a) csak az új (végtag-) jellemzők",
             "b": "(b) az új jellemzők + a terv jellemzői a 4 kameragyanús testtartás-jellemző nélkül"}


def _null_cached(X, y, groups, model, n_perm, n_jobs, cache_dir, seed=RANDOM_SEED):
    """A permutációs null-eloszlás (ml.permutation_null), fájlba mentve: a kulcs a bemenet, a címkék, a párcsoportok,
    a modell, a mag és a permutációszám lenyomata, így megszakított futás ugyanazzal a paranccsal folytatható."""
    from . import ml
    labels, exact = ml.permutation_labels(y, groups, n_perm, seed)
    path = None
    if cache_dir is not None:
        h = hashlib.sha1()
        for part in (np.nan_to_num(np.ascontiguousarray(X, float), nan=-9.87e300).tobytes(), np.asarray(y).tobytes(),
                     "|".join(map(str, groups)).encode(), f"{model}|{seed}|{n_perm}|{ml.CACHE_VERSION}".encode()):
            h.update(part)
        path = Path(cache_dir) / f"null_{model}_{h.hexdigest()[:16]}.npy"
        if path.exists():
            return np.load(path), exact, True
    null = ml.permutation_null(X, labels, groups, model, seed, None, n_jobs)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, null)
    return null, exact, False


def ml_inputs(feat, plan_feat, tech, qc_table):
    """A két bemenet alanyszinten, a statisztikával azonos kizárásokkal (K1/K3 a K6 szerint):
    (a) a lista jellemzői; (b) ezek és a terv 10 elsődleges jellemzője a 4 kameragyanús (ml.CAMERA_SUSPECT) nélkül.
    Visszaad: (alanyok, y, párcsoportok, {kulcs: (X, oszlopnevek, a bemenet feladatai)})."""
    from . import ml
    from . import osszevetes as O
    plan = list_plan()
    rec = O.recording_table(feat, tech, qc_table, plan)
    vals = O.select_values(rec, O.rule_decisions(O.balance_table(rec), plan), "elsodleges")
    subjects = ml.subject_frame(rec)
    Xa, names_a = ml.movement_matrix(vals, subjects, plan, (_BELSO_CSALAD,))
    tplan = O.plan_features()
    trec = O.recording_table(plan_feat, tech, qc_table, tplan)
    tvals = O.select_values(trec, O.rule_decisions(O.balance_table(trec), tplan), "elsodleges")
    Xt, names_t = ml.movement_matrix(tvals, subjects, tplan, ("elsődleges",))
    keep = [i for i, n in enumerate(names_t) if n not in ml.CAMERA_SUSPECT]
    ttask = tplan.set_index("mutato")["feladat"]
    names_b = names_a + [f"terv: {names_t[i]} @{ttask[names_t[i]]}" for i in keep]
    tasks_a = tuple(sorted(plan["feladat"].unique(), key=io.natural_key))
    tasks_b = tuple(sorted(set(tasks_a) | {ttask[names_t[i]] for i in keep}, key=io.natural_key))
    y = (subjects["csoport"] == "beteg").to_numpy(int)
    return subjects, y, subjects["par"].astype(str).to_numpy(), {"a": (Xa, names_a, tasks_a),
                                                                "b": (np.hstack([Xa, Xt[:, keep]]), names_b, tasks_b)}


def run_ml(feat, plan_feat, tech, qc_table, windows, n_perm=None, n_boot=None, n_jobs=1, models=ML_MODELS,
           perm_models=None, cache_dir=None, min_pairs=None, log=print):
    """A terv gépi tanulása (ml: beágyazott leave-one-pair-group-out, belső 4 részes rácskeresés, a pótlás és a
    standardizálás a tanító foldon, párcsoporton belüli permutáció, párcsoport-bootstrap) a két bemenettel, mindkettő
    a csak-minőség modellhez mérve (a bemenet feladatainak QC-mutatói, nyersen és a körülményekre illesztve; a mérce
    a nagyobb AUC-jú; ΔAUC páros bootstrappal). perm_models: mely mozgásmodellekre fut permutáció (alap: mind); a
    csak-minőség modelleknél csak a logisztikus regresszióra, mint a tervben. Visszaad: táblák szótára."""
    from . import ml
    n_perm = ml.N_PERM if n_perm is None else n_perm
    n_boot = ml.N_BOOT if n_boot is None else n_boot
    perm_models = tuple(models) if perm_models is None else tuple(perm_models)
    subjects, y, groups, inputs = ml_inputs(feat, plan_feat, tech, qc_table)
    bias.check_pairs(subjects, bias.MIN_PAIRS if min_pairs is None else min_pairs)
    split = ml.split_check(groups, subjects["alany"], y)
    rows, subj_rows, nulls, hyper, imp, leak, comp, results = [], [], [], [], [], [], [], {}

    def analyze(key, bemenet, valtozat, model, X, names, do_perm):
        t0 = time.perf_counter()
        res = ml.analyze(X, y, groups, model, n_perm=0, n_boot=n_boot, keep=names is not None)
        cached = False
        if do_perm and n_perm:
            res["null"], res["perm_egzakt"], cached = _null_cached(X, y, groups, model, n_perm, n_jobs, cache_dir)
            res["perm_p"] = ml.perm_p(res["null"], res["auc"], res["perm_egzakt"])
        res["ido_s"] = time.perf_counter() - t0
        results[(key, valtozat, model)] = res
        base = {"elemzes": key, "bemenet": bemenet, "valtozat": valtozat, "modell": model}
        rows.append({"elemzes": key, **ml._result_row(res, model, bemenet, valtozat, X.shape[1], do_perm and n_perm,
                                                       subjects)})
        subj_rows.append(subjects.assign(**base, pontszam=res["scores"]))
        if len(res["null"]):
            nulls.append(pd.DataFrame({**base, "null_auc": res["null"]}))
        hyper.extend({**base, **c} for c in res["chosen"])
        if names is not None:
            imp.extend({**base, **r} for r in ml.importance(res["fitted"], X, y, names, model, res["auc"]))
        log(f"  ML {key}: {bemenet}, {valtozat}, {ml.MODELS[model]['nev']}: AUC {res['auc']:.2f}"
            + (f", perm. p = {res['perm_p']:.3g}{' (gyorsítótárból)' if cached else ''}" if do_perm and n_perm else "")
            + f" ({res['ido_s']:.0f} s)")
        return res

    for key, (X, names, tasks) in inputs.items():
        leak.append(ml.leakage_check(X, y, groups, "logreg").assign(elemzes=key))
        for m in models:
            analyze(key, "mozgás", "fő", m, X, names, m in perm_models)
        for variant in ("nyers", "illesztett"):
            Xq, _ = ml.qc_matrix(windows, subjects, variant, tasks)
            for m in models:
                analyze(key, "csak-minőség", variant, m, Xq, None, m == "logreg")
        for m in models:
            main = results[(key, "fő", m)]
            v, best = max(((v, results[(key, v, m)]) for v in ("nyers", "illesztett")), key=lambda x: x[1]["auc"])
            thr = ml.THRESHOLD.get(m, 0.5)
            boot = ml.bootstrap_metrics(y, [main["scores"], best["scores"]], groups, [thr, thr], n_boot)
            lo, hi = np.percentile(boot[:, 0, 0] - boot[:, 1, 0], [2.5, 97.5])
            comp.append({"elemzes": key, "bemenet": ML_INPUTS[key], "feladatok": ", ".join(tasks), "modell": m,
                         "modell_nev": ml.MODELS[m]["nev"], "szerep": ml.MODELS[m]["szerep"],
                         "n_bemenet": X.shape[1], "auc_mozgas": main["auc"], "auc_also": main["auc_also"],
                         "auc_felso": main["auc_felso"], "kiegyensulyozott_pontossag": main["kiegyensulyozott_pontossag"],
                         "erzekenyseg": main["erzekenyseg"], "specificitas": main["specificitas"],
                         "paros_helyes_arany": main["paros_helyes_arany"], "perm_p": main["perm_p"],
                         "null_auc_p95": float(np.percentile(main["null"], 95)) if len(main["null"]) else np.nan,
                         "auc_minoseg": best["auc"], "minoseg_valtozat": v, "minoseg_perm_p": best["perm_p"],
                         "delta_auc": main["auc"] - best["auc"], "delta_also": float(lo), "delta_felso": float(hi),
                         "kategoria": ml.ml_category(main["perm_p"], float(lo)) if len(main["null"])
                         else "nincs permutáció"})
    cat = lambda x: pd.concat(x, ignore_index=True) if x else pd.DataFrame()   # noqa: E731
    Xall = pd.DataFrame({n: inputs["b"][0][:, i] for i, n in enumerate(inputs["b"][1])})
    missing = pd.DataFrame([{"bemenet": n, "kontroll_hianyzik": int(Xall.loc[y == 0, n].isna().sum()),
                             "beteg_hianyzik": int(Xall.loc[y == 1, n].isna().sum()),
                             "n_kontroll": int((y == 0).sum()), "n_beteg": int((y == 1).sum())} for n in Xall])
    return {"eredmenyek": pd.DataFrame(rows), "osszevetes_minoseggel": pd.DataFrame(comp), "alanyok": cat(subj_rows),
            "null": cat(nulls), "hiperparameterek": pd.DataFrame(hyper), "fontossag": pd.DataFrame(imp),
            "felosztas_ellenorzes": split, "szivargas_ellenorzes": cat(leak), "bemenet_hiany": missing,
            "bemenet": pd.concat([subjects, Xall], axis=1)}


# ------------------------------------------------------------------ közlés
def _f(v, d=2, sign=False):
    if v is None or (isinstance(v, (float, np.floating)) and not np.isfinite(v)):
        return "–"
    return (f"{v:+.{d}f}" if sign else f"{v:.{d}f}").replace(".", ",").replace("-", "−")


def summary_markdown(stat=None, mlt=None, meta=None):
    """A táblákból generált, rövid összefoglaló (tablazatos_osszefoglalo.md); a szöveges értelmezés külön, kézzel
    írt fájl (osszefoglalo.md)."""
    meta = meta or {}
    lines = ["# Végtagjellemzők ízületi szögekből: táblázatos összefoglaló", "",
             f"*{JELOLES.capitalize()} · kód: `{str(meta.get('git_head', ''))[:12]}` · {meta.get('idopont', '')}*", ""]
    if stat is not None:
        res = stat["eredmenyek"]
        lines += [f"## A lista ({len(res)} feltételes jellemző; BH: m = {len(res)})", "",
                  "| dimenzió | jellemző (ízület) | feladat | n pár | kontroll | beteg | Cliff-féle δ (95%) | p | q | "
                  "É1 p | É6 | ρ megbízható arány | kategória |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in res.itertuples():
            lines.append(f"| {r.celterulet} | `{r.jellemzo}` ({r.izuletcsoport}) | {r.feladat}. | {_f(float(r.n_par), 0)} | "
                         f"{_f(r.kontroll_median, 3)} | {_f(r.beteg_median, 3)} | {_f(r.cliff_delta, sign=True)} "
                         f"({_f(r.cliff_also, sign=True)}; {_f(r.cliff_felso, sign=True)}) | {_f(r.p, 3)} | "
                         f"{_f(r.q_bh, 3)} | {_f(r.e1_p, 3)} | {r.e6_stabilitas if isinstance(r.e6_stabilitas, str) else '–'} | "
                         f"{_f(r.rho_megbizhato_arany, sign=True)} | **{r.kategoria}** |")
        dim = stat["dimenziok"]
        lines += ["", "## Dimenziónként", "",
                  "| dimenzió | lista: értékelhető / összes | névleges (p < 0,05) | q < 0,05 | szelekcióval terhelt (K7) | "
                  "\\|δ\\| medián (max) | feltáró: névleges / próba (véletlenül várható) | ebből a beteg kisebb |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in dim.itertuples():
            ex = (f"{int(r.feltaro_nevleges)} / {int(r.feltaro_n)} ({_f(r.feltaro_varhato_veletlenul, 1)})"
                  if hasattr(r, "feltaro_n") else "–")
            lines.append(f"| {r.dimenzio} | {r.lista_ertekelheto} / {r.lista_n} | {r.lista_nevleges_p} | {r.lista_q_alatt} | "
                         f"{r.lista_szelekcio_k7} | {_f(r.lista_abs_delta_median)} ({_f(r.lista_abs_delta_max)}) | {ex} | "
                         f"{int(r.feltaro_nevleges_beteg_kisebb) if hasattr(r, 'feltaro_n') else '–'} |")
    if mlt is not None:
        lines += ["", "## Gépi tanulás (a terv beállításaival)", "",
                  "| bemenet | modell (szerep) | AUC (95%) | perm. p | csak-minőség AUC (változat) | ΔAUC (95%) | "
                  "kategória (5.2, leíró) |", "|---|---|---|---|---|---|---|"]
        for r in mlt["osszevetes_minoseggel"].itertuples():
            lines.append(f"| {r.bemenet} | {r.modell_nev} ({r.szerep}) | {_f(r.auc_mozgas)} ({_f(r.auc_also)}; "
                         f"{_f(r.auc_felso)}) | {_f(r.perm_p, 3)} | {_f(r.auc_minoseg)} ({r.minoseg_valtozat}) | "
                         f"{_f(r.delta_auc, sign=True)} ({_f(r.delta_also, sign=True)}; {_f(r.delta_felso, sign=True)}) | "
                         f"{r.kategoria} |")
    lines += ["", "*Minden kategória leíró: a lista feltételes (egyik jellemzője sem megy át a megbízhatósági "
                  "feltételeken), az elemzés feltáró.*"]
    return "\n".join(lines) + "\n"


def write_tables(tables, out_dir, meta=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for key, df in tables.items():
        df.to_csv(out_dir / f"{key}.csv", index=False, encoding="utf-8")
    if meta is not None:
        (out_dir / "futas_adatai.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return [out_dir / f"{k}.csv" for k in tables]


def forest_figure(res, path):
    """Ábra: a lista jellemzőinek Cliff-féle δ-ja (beteg vs kontroll) 95%-os bootstrap intervallummal, dimenziónként
    színezve; teli jel: q < 0,05. Jobb oldalt a párcsoportok száma, a p, a q és a kategória."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = dict(zip(DIMENZIOK, ("#1f6f8b", "#b5651d", "#5b8c3a", "#8e3b6b", "#555555")))
    fig, ax = plt.subplots(figsize=(12.5, 0.42 * len(res) + 1.8))
    for lim in (0.147, 0.33, 0.474):
        for sgn in (-1, 1):
            ax.axvline(sgn * lim, color="0.85", lw=0.9, ls="--", zorder=0)
    ax.axvline(0, color="0.4", lw=1.1, zorder=1)
    labels = []
    for y, r in enumerate(res.itertuples()):
        col = colors[r.celterulet]
        if np.isfinite(r.cliff_delta):
            ax.hlines(y, r.cliff_also, r.cliff_felso, color=col, lw=2, zorder=2)
            ax.scatter(r.cliff_delta, y, s=55, facecolors=col if r.q_bh < 0.05 else "white", edgecolors=col,
                       linewidths=1.5, zorder=3)
        labels.append(f"{r.celterulet}: {r.jellemzo} ({r.izuletcsoport}), {r.feladat}. f.")
        n = int(r.n_par) if np.isfinite(r.n_par) else 0
        ax.text(1.03, y, f"n = {n};  p = {_f(r.p, 3)};  q = {_f(r.q_bh, 2)};  {r.kategoria}",
                transform=ax.get_yaxis_transform(), va="center", fontsize=8, color="0.25")
    ax.set_yticks(range(len(res)), labels, fontsize=8)
    ax.set_ylim(len(res) - 0.4, -0.6)
    ax.set_xlim(-1.02, 1.02)
    ax.set_xlabel("Cliff-féle δ (beteg vs kontroll; + = a betegeknél nagyobb), 95%-os bootstrap intervallum", fontsize=9)
    ax.set_title(f"Végtagjellemzők ízületi szögekből – {CSALAD} család (BH, m = {len(res)}); feltáró",
                 fontsize=10, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return Path(path)
