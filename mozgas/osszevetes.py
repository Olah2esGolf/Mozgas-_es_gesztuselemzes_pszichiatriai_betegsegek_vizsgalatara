"""A mozgásjellemzők csoport-összevetése.

A lépések és a megvalósításuk:
- 1. jellemzők: plan_features. A reliability.VEGLEGES_JAVASLAT adja a 10 elsődleges és a 3 másodlagos
  jellemzőt, mindegyiket az elsődleges feladatával. Egyoldali próba csak az IRANY szótár elemeinél van
  (járássebesség: a betegeknél kisebb; a törzs és a fej előre dőlése: a betegeknél nagyobb).
- 2.1 aggregálás: recording_table → select_values (kizárások) → alanyszint (medián) → párcsoport (a 2 + 2-es
  csoportban átlag, a bias.paired_comparison-ben). Az egycsoportos párcsoport a páros próbából
  kimarad, a kevert modellben benne van.
- 2.2–2.3 elsődleges próba: paired_tests. Páros Wilcoxon-próba, Cliff-féle δ párcsoport-bootstrappal,
  Benjamini–Hochberg családonként. A család mérete rögzített: a nem értékelhető jellemző p = 1-gyel számít.
- 2.4 érzékenység: mixed_models (É1), sensitivity (É2–É4), results_table (robusztusság és az 5.1 kategóriái);
  leíró érzékenységvizsgálatok: branch_sensitivity (É5, finom ág), jackknife (É6, egy párcsoport
  kihagyása), extend_results (az É5, az É6 és az e1_eltunik oszlopai; a kategóriákat nem változtatják).
- 2.5 közlés: subject_table (alanyszintű értékek minden jellemzőre és feladatra).
- 4. kizárás: balance_table (K1, K3 és a K6 egyensúly-szabály), validity_table (érvényesség, K7), outliers (K8).
- 1.3 feltáró elemzés: exploratory_tests (kétoldali, korrekció nélkül).
A gépi tanulás (3.) a mozgas/ml.py-ban van. Az egész egy hívással: run_comparison (a futtató és a
scripts/csoport_osszevetes.py is ezt hívja).
"""
import datetime
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import bias, io, qc, reliability
from .config import RANDOM_SEED

GROUPS = ("kontroll", "beteg")
CSALAD = {"javasolt": "elsődleges", "feltételes": "másodlagos"}
# egyoldali hipotézisek (terv 1.1): a beteg − kontroll különbség iránya; minden más próba kétoldali
IRANY = {("torzs_elore_fok", "törzs"): "greater",
         ("fej_elore_fok", "fej"): "greater",
         ("globalis_sebesseg_p90", "egész test"): "less"}
# csak leíró várakozás (gyenge vagy vegyes evidencia; a próba kétoldali)
LEIRO_IRANY = {("torzs_oldal_szoras_fok", "törzs"): "nagyobb",
               ("kadencia", "láb"): "kisebb",
               ("lepes_szabalyossag", "láb"): "kisebb"}
# feltáró jellemzők várt iránya (pszichomotoros meglassultság; terv 1.1 vége), csak leíró
FELTARO_IRANY = {"aktiv_arany": "kisebb", "sebesseg_median": "kisebb", "sebesseg_p90": "kisebb"}
ABS_FEATURES = ("torzs_oldal_fok", "vall_aszimmetria_cm")     # feltáró: az aszimmetria nagysága (|érték|)
ALT_TEXT = {"two-sided": "kétoldali", "greater": "egyoldali (beteg > kontroll)", "less": "egyoldali (beteg < kontroll)"}
ALT_SIGN = {"greater": 1, "less": -1}

ALPHA = 0.05
BALANCE_PP = 0.10           # K6: ennyi különbség a kizártak arányában (20 + 19 alanynál kb. 2 alany)
OUTLIER_Z = 4.0             # K8: |robusztus z| e fölött listázva (nem kizárva)
MIN_PAIRS = bias.MIN_PAIRS
N_BOOT = bias.N_BOOT
COVAR_NUMERIC = ("kamera_z_m", "tajolas_fok", "megbizhato_arany")
COVAR_CATEGORICAL = ("kep_meret",)
COVAR_REFERENCE = {"kep_meret": "1920x1080"}
ROMANO = ((0.147, "elhanyagolható"), (0.33, "kicsi"), (0.474, "közepes"), (np.inf, "nagy"))
VARIANTS = {"elsodleges": "elsődleges",
            "E2": "É2: a 2. feladat 70% alatti felvételei nélkül",
            "E3": "É3: a keves_adat másik kezelése",
            "E4": "É4: kizárás nélkül (K1 nélkül)"}


# ------------------------------------------------------------------ 1. a terv jellemzői
def plan_features(final=None):
    """A terv jellemzői: (jellemző, ízületcsoport, elsődleges feladat, célterület, család, irány)."""
    rows = []
    for j, p, task, area, status, _ in (reliability.VEGLEGES_JAVASLAT if final is None else final):
        alt = IRANY.get((j, p), "two-sided")
        rows.append({"mutato": f"{j} | {p}", "jellemzo": j, "izuletcsoport": p, "feladat": str(task),
                     "celterulet": area, "csalad": CSALAD[status], "irany": alt, "proba": ALT_TEXT[alt],
                     "leiro_irany": LEIRO_IRANY.get((j, p), "")})
    return pd.DataFrame(rows)


def effect_label(delta):
    # Romano és mtsai (2006) küszöbei
    if not np.isfinite(delta):
        return ""
    return next(label for lim, label in ROMANO if abs(delta) < lim)


# ------------------------------------------------------------------ 2.1 adat
def covariates(tech, qc_table):
    """Felvételenkénti kovariánsok: kamera-távolság, tájolás (a becslő-ellenőrzés technikai táblájából),
    felbontás, valamint a megbízható arány (a QC-táblából; ugyanez adja a K1-et és az É2-t)."""
    t = pd.DataFrame({"felvetel": tech["felvetel"], "kamera_z_m": tech["kamera_z_median_m"].astype(float),
                      "tajolas_fok": tech["tajolas_median_fok"].astype(float),
                      "kep_meret": tech["kep_szelesseg_px"].astype(int).astype(str) + "x"
                                   + tech["kep_magassag_px"].astype(int).astype(str)})
    return t.merge(qc_table[["felvetel", "megbizhato_arany"]], on="felvetel", how="outer")


def recording_table(feat, tech, qc_table, plan=None):
    """A terv jellemzőinek felvétel-szintű értékei az elsődleges feladatukban, a kovariánsokkal és a kizárási
    jelzőkkel (k1: megbízható < 50%; alatt70: < 70%; keves_adat: a features.csv-ből)."""
    plan = plan_features() if plan is None else plan
    f = feat.assign(feladat=feat["feladat"].astype(str))
    d = f.merge(plan, on=["jellemzo", "izuletcsoport", "feladat"], how="inner")
    d = d.merge(covariates(tech, qc_table), on="felvetel", how="left")
    d["keves_adat"] = d["keves_adat"].astype(bool)
    d["k1"] = d["megbizhato_arany"] < qc.EXCLUDE_RELIABLE
    d["alatt70"] = d["megbizhato_arany"] < qc.MIN_RELIABLE
    return d.reset_index(drop=True)


# ------------------------------------------------------------------ 4. kizárás (K1, K3, K6)
def _balance_row(step, task, mutato, d, removed, threshold):
    per = d.assign(_r=np.asarray(removed, bool)).groupby(["csoport", "alany"], as_index=False)["_r"].any()
    row, names = {"lepes": step, "feladat": task, "mutato": mutato}, []
    for g in GROUPS:
        x = per[per["csoport"] == g]
        n, k = len(x), int(x["_r"].sum())
        row.update({f"{g}_n": n, f"{g}_kizart": k, f"{g}_arany": k / n if n else np.nan})
        names += list(x.loc[x["_r"], "alany"])
    diff = abs(row["kontroll_arany"] - row["beteg_arany"])
    row["kulonbseg_pp"] = 100 * diff
    # ha a különbség nem számolható (hiányzó csoport), a szabály marad (alapértelmezés)
    row["elsodleges_alkalmazza"] = not (np.isfinite(diff) and diff >= threshold - 1e-12)
    row["kizart_alanyok"] = ", ".join(sorted(names, key=io.natural_key))
    return row


def balance_table(rec, threshold=BALANCE_PP):
    """K6 (az 52.6 pontosítása): minden kizárási lépésre külön kiszámoljuk, hogy a két csoport alanyainak hány
    százaléka esik ki. A K1 (megbízható < 50%) feladatonként, a K3 (keves_adat) jellemzőnként számít; csak
    darabszámokat használ, jellemzőértéket nem. Ha a különbség ≥ threshold, az elsődleges elemzés a lépés
    nélkül fut (elsodleges_alkalmazza = False). A nevező az adott feladat felvételével rendelkező alanyok."""
    rows = []
    for task, d in rec.drop_duplicates("felvetel").groupby("feladat"):
        rows.append(_balance_row("K1", task, "", d, d["k1"], threshold))
    for (m, task), d in rec.groupby(["mutato", "feladat"], sort=False):
        rows.append(_balance_row("K3", task, m, d, d["keves_adat"] & d["ertek"].notna(), threshold))
    return pd.DataFrame(rows)


def rule_decisions(bal, plan):
    """Jellemzőnként: alkalmazzuk-e az elsődleges elemzésben a K1-et és a K3-at (a K6 szerint)."""
    k1 = bal[bal["lepes"] == "K1"].set_index("feladat")["elsodleges_alkalmazza"]
    k3 = bal[bal["lepes"] == "K3"].set_index("mutato")["elsodleges_alkalmazza"]
    out = plan[["mutato", "feladat"]].copy()
    out["k1"] = out["feladat"].map(k1).fillna(True).astype(bool)
    out["k3"] = out["mutato"].map(k3).fillna(True).astype(bool)
    return out.set_index("mutato")


def select_values(rec, dec, variant="elsodleges"):
    """A kizárások alkalmazása (változatonként, VARIANTS). Visszaad: a megmaradt, nem NaN felvétel-szintű sorok."""
    k1 = rec["mutato"].map(dec["k1"]).fillna(True).astype(bool)
    k3 = rec["mutato"].map(dec["k3"]).fillna(True).astype(bool)
    if variant == "E3":
        k3 = ~k3
    if variant == "E4":
        k1 = pd.Series(False, index=rec.index)
    drop = (rec["k1"] & k1) | (rec["keves_adat"] & k3)
    if variant == "E2":
        drop |= rec["alatt70"].fillna(False).astype(bool) & (rec["feladat"] == "2")
    return rec[~drop & rec["ertek"].notna()]


def validity_table(rec, dec, plan, threshold=BALANCE_PP):
    """Érvényességi tábla (nem próba): jellemzőnként és csoportonként az alanyok, a NaN-ok, a keves_adat-ok, a
    K1 és a 70% alatti felvételek száma, a felhasznált másodpercek mediánja; a K6 döntései és a K7 (a
    másodlagos jellemzőknél ≥ 10 százalékpontos NaN-különbség → szelekcióval terhelt)."""
    rows = []
    for p in plan.itertuples():
        d = rec[rec["mutato"] == p.mutato]
        row = {"mutato": p.mutato, "feladat": p.feladat, "csalad": p.csalad,
               "k1_alkalmazva": bool(dec.loc[p.mutato, "k1"]), "k3_alkalmazva": bool(dec.loc[p.mutato, "k3"])}
        for g in GROUPS:
            x = d[d["csoport"] == g]
            n = x["alany"].nunique()
            row.update({f"{g}_n": n, f"{g}_nan": int(x["ertek"].isna().sum()),
                        f"{g}_keves_adat": int((x["keves_adat"] & x["ertek"].notna()).sum()),
                        f"{g}_k1": int(x["k1"].sum()),
                        f"{g}_alatt70": int(x["alatt70"].sum()) if p.feladat == "2" else 0,
                        f"{g}_felhasznalt_s_median": x["felhasznalt_s"].median() if "felhasznalt_s" in x else np.nan,
                        f"{g}_nan_arany": x["ertek"].isna().mean() if len(x) else np.nan})
        diff = abs(row["kontroll_nan_arany"] - row["beteg_nan_arany"])
        row["nan_kulonbseg_pp"] = 100 * diff
        row["szelekcio_k7"] = bool(p.csalad == "másodlagos" and np.isfinite(diff) and diff >= threshold - 1e-12)
        rows.append(row)
    return pd.DataFrame(rows)


def outliers(rec, z=OUTLIER_Z):
    """K8: a |robusztus z| > z értékek listája jellemzőnként (a feladat összes felvételén); nem zárjuk ki őket."""
    rows = []
    for m, d in rec[rec["ertek"].notna()].groupby("mutato", sort=False):
        x = d["ertek"].astype(float)
        mad = 1.4826 * (x - x.median()).abs().median()
        if not mad > 0:
            continue
        rz = (x - x.median()) / mad
        for i in d.index[rz.abs() > z]:
            rows.append({"mutato": m, "felvetel": d.at[i, "felvetel"], "ertek": d.at[i, "ertek"],
                         "robusztus_z": float(rz[i])})
    return pd.DataFrame(rows, columns=["mutato", "felvetel", "ertek", "robusztus_z"])


# ------------------------------------------------------------------ 2.2–2.3 elsődleges próba
def subject_wide(vals):
    # alanyszint: az alany felvételeinek mediánja (feladatonként egy felvétel van, így az maga az érték)
    return vals.pivot_table(index=["par", "alany", "csoport"], columns="mutato", values="ertek",
                            aggfunc="median").reset_index()


def _n_complete(wide, m):
    if m not in wide:
        return 0
    g = wide.dropna(subset=[m]).groupby("par")["csoport"].nunique()
    return int((g == 2).sum())


def paired_tests(vals, plan, n_boot=N_BOOT, min_pairs=MIN_PAIRS):
    """Páros Wilcoxon-próba (a terv iránya szerint) és Cliff-féle δ jellemzőnként; BH családonként, a nem
    értékelhető jellemző p = 1-gyel (a család mérete így rögzített: elsődleges m = 10, másodlagos m = 3)."""
    wide = subject_wide(vals) if len(vals) else pd.DataFrame(columns=["par", "alany", "csoport"])
    rows = []
    for p in plan.itertuples():
        base = {"mutato": p.mutato, "jellemzo": p.jellemzo, "izuletcsoport": p.izuletcsoport, "feladat": p.feladat,
                "csalad": p.csalad, "proba": p.proba, "alternativa": p.irany}
        try:
            if p.mutato not in wide or wide[p.mutato].notna().sum() == 0:
                raise ValueError("nincs érték")
            r = bias.paired_comparison(wide[["par", "alany", "csoport", p.mutato]], [p.mutato], n_boot=n_boot,
                                       min_pairs=min_pairs, alternative=p.irany).iloc[0].to_dict()
        except (ValueError, KeyError) as e:
            msg = str(e) if isinstance(e, ValueError) else f"hiányzó csoport: {e}"
            rows.append({**base, "n_par": _n_complete(wide, p.mutato), "hiba": f"nem értékelhető: {msg}"})
            continue
        r.pop("mutato")
        r.pop("alternativa", None)
        rows.append({**base, **r, "hiba": ""})
    t = pd.DataFrame(rows)
    for c in ("kontroll_median", "beteg_median", "kulonbseg_median", "beteg_nagyobb_par", "wilcoxon_W", "wilcoxon_p",
              "cliff_delta", "cliff_also", "cliff_felso"):
        if c not in t:
            t[c] = np.nan
    t["hatasnagysag"] = t["cliff_delta"].map(effect_label)
    t["q_bh"] = np.nan
    for _, idx in t.groupby("csalad").groups.items():
        t.loc[idx, "q_bh"] = bias.bh_qvalues(t.loc[idx, "wilcoxon_p"].fillna(1.0))
    return t


def pair_values(vals, plan):
    """Párcsoportonként a kontroll- és a betegérték (a csoporton belüli átlag) és a különbség (leíró)."""
    s = vals.groupby(["mutato", "par", "csoport", "alany"], as_index=False)["ertek"].median()
    v = s.pivot_table(index=["mutato", "par"], columns="csoport", values="ertek", aggfunc="mean")
    v = v.reindex(columns=list(GROUPS))
    n = s.pivot_table(index=["mutato", "par"], columns="csoport", values="alany", aggfunc="count")
    n = n.reindex(index=v.index, columns=list(GROUPS)).fillna(0).astype(int)
    t = pd.DataFrame({"n_kontroll": n["kontroll"], "n_beteg": n["beteg"], "kontroll": v["kontroll"],
                      "beteg": v["beteg"]}).reset_index()
    t["kulonbseg"] = t["beteg"] - t["kontroll"]
    t = plan[["mutato", "jellemzo", "izuletcsoport", "feladat", "csalad"]].merge(t, on="mutato")
    return t[["csalad", "mutato", "jellemzo", "izuletcsoport", "feladat", "par", "n_kontroll", "n_beteg", "kontroll",
              "beteg", "kulonbseg"]]


# ------------------------------------------------------------------ 2.4 érzékenység
def sided_p(t, dof, alternative):
    """A t-statisztika p-je a terv iránya szerint."""
    if not (np.isfinite(t) and np.isfinite(dof) and dof > 0):
        return np.nan
    if alternative == "greater":
        return float(stats.t.sf(t, dof))
    if alternative == "less":
        return float(stats.t.cdf(t, dof))
    return float(2 * stats.t.sf(abs(t), dof))


def mixed_one(d, alternative, min_groups=MIN_PAIRS):
    """É1: érték ~ csoport + felbontás + kamera-távolság + tájolás + megbízható arány + (1 | párcsoport), REML
    (bias.mixed_model, 'between-within' szabadságfok). Az állandó (vagy hiányzó) kovariáns kimarad.
    Visszaad: a csoporthatás sora; ValueError, ha a modell nem illeszthető."""
    d = d.dropna(subset=["ertek"])
    num = tuple(c for c in COVAR_NUMERIC if d[c].nunique() > 1)
    cat = tuple(c for c in COVAR_CATEGORICAL if d[c].nunique() > 1)
    if d["csoport"].nunique() < 2:
        raise ValueError("csak az egyik csoport van meg")
    r = bias.mixed_model(d, "ertek", numeric=num, categorical=cat, subject_col="par", reference=COVAR_REFERENCE,
                         min_subjects=min_groups)
    c = r["egyutthatok"]
    g = c[c["tag"].str.startswith("csoport=")].iloc[0]
    return {"n": r["n"], "n_parcsoport": r["n_alany"], "kovariansok": ", ".join((*num, *cat)),
            "icc_parcsoport": r["icc"], "becsles": float(g["becsles"]), "se": float(g["se"]), "df": float(g["df"]),
            "ci_also": float(g["ci_also"]), "ci_felso": float(g["ci_felso"]), "t": float(g["t"]),
            "p": sided_p(float(g["t"]), float(g["df"]), alternative)}


def mixed_models(vals, plan, min_groups=MIN_PAIRS):
    """É1 jellemzőnként, az elsődleges feladatban, alanyszintű sorokon (az egycsoportos párcsoport alanya is). A p a terv
    iránya szerint; BH családonként, a nem illeszthető modell p = 1-gyel."""
    rows = []
    for p in plan.itertuples():
        base = {"mutato": p.mutato, "feladat": p.feladat, "csalad": p.csalad, "proba": p.proba}
        try:
            rows.append({**base, **mixed_one(vals[vals["mutato"] == p.mutato], p.irany, min_groups), "hiba": ""})
        except (ValueError, IndexError, np.linalg.LinAlgError) as e:
            rows.append({**base, "hiba": f"nem illeszthető: {e}"})
    t = pd.DataFrame(rows)
    for c in ("becsles", "ci_also", "ci_felso", "p"):
        if c not in t:
            t[c] = np.nan
    t["q_bh"] = np.nan
    for _, idx in t.groupby("csalad").groups.items():
        t.loc[idx, "q_bh"] = bias.bh_qvalues(t.loc[idx, "p"].fillna(1.0))
    return t


def sensitivity(rec, dec, plan, n_boot=N_BOOT, min_pairs=MIN_PAIRS):
    """É2–É4: a páros próba a kizárások más változataival. Az É2 csak a 2. feladat jellemzőire vonatkozik; ha
    ott kevesebb mint min_pairs teljes párcsoport marad, az É1 modellje fut a megmaradt alanyokon (terv 2.4),
    és az előjel a modell becsléséből jön."""
    rows = []
    for key in ("E2", "E3", "E4"):
        vals = select_values(rec, dec, key)
        res = paired_tests(vals, plan, n_boot, min_pairs).set_index("mutato")
        for p in plan.itertuples():
            base = {"valtozat": VARIANTS[key], "mutato": p.mutato, "feladat": p.feladat, "csalad": p.csalad}
            if key == "E2" and p.feladat != "2":
                rows.append({**base, "modszer": "nem alkalmazható (nem a 2. feladat)"})
                continue
            r = res.loc[p.mutato]
            if r["hiba"] == "":
                rows.append({**base, "modszer": "páros próba", "n_par": r["n_par"],
                             "kulonbseg_median": r["kulonbseg_median"], "cliff_delta": r["cliff_delta"],
                             "p": r["wilcoxon_p"], "elojel": float(np.sign(r["kulonbseg_median"]))})
                continue
            if key == "E2":
                try:
                    m = mixed_one(vals[vals["mutato"] == p.mutato], p.irany)
                    rows.append({**base, "modszer": "kevert modell (kevés teljes párcsoport)", "n_par": r["n_par"],
                                 "becsles": m["becsles"], "p": m["p"], "elojel": float(np.sign(m["becsles"]))})
                    continue
                except (ValueError, IndexError, np.linalg.LinAlgError) as e:
                    rows.append({**base, "modszer": "nem értékelhető", "n_par": r["n_par"], "hiba": str(e)})
                    continue
            rows.append({**base, "modszer": "nem értékelhető", "n_par": r["n_par"], "hiba": r["hiba"]})
    t = pd.DataFrame(rows)
    for c in ("n_par", "kulonbseg_median", "cliff_delta", "becsles", "p", "elojel", "hiba"):
        if c not in t:
            t[c] = np.nan
    t["hiba"] = t["hiba"].fillna("")
    return t


# ------------------------------------------------------------------ 5.1 eredménykategóriák
def results_table(prim, mm, sens, valid, plan):
    """Jellemzőnként az elsődleges próba, az É1, az É2–É4 iránya, a robusztusság és az 5.1 kategóriája.

    - robusztus: az É1 csoporthatása azonos irányú és p < 0,05 (az elsődleges próba irányában), és az É2–É4
      értékelhető változataiban a különbségek mediánjának (az É2 modelljénél a becslésnek) előjele azonos;
    - kategória (elsődleges család): ellentétes irányú (egyoldali hipotézisnél a medián különbség a várttal
      ellentétes) → eredmény (q < 0,05 és robusztus) → a minőséggel összefonódott (q < 0,05, de az É1-ben
      eltűnik vagy előjelet vált) → nem robusztus (q < 0,05, az É1 rendben, de az É2–É4 valamelyike
      ellentétes előjelű, vagy az É1 nem illeszthető) → névleges (p < 0,05) → nem kimutatható;
    - másodlagos család: szelekcióval terhelt (K7) → névleges (p < 0,05; q < 0,05 is csak névleges) →
      nem kimutatható.
    """
    mm = mm.set_index("mutato")
    valid = valid.set_index("mutato")
    rows = []
    for r in prim.itertuples():
        p = plan.set_index("mutato").loc[r.mutato]
        m = mm.loc[r.mutato]
        s = sens[(sens["mutato"] == r.mutato) & sens["elojel"].notna()]
        sign0 = float(np.sign(r.kulonbseg_median)) if np.isfinite(r.kulonbseg_median) else np.nan
        e1_fit = m["hiba"] == ""
        e1_ok = bool(e1_fit and np.sign(m["becsles"]) == sign0 and sign0 != 0 and m["p"] < ALPHA)
        sens_ok = bool((s["elojel"] == sign0).all()) if np.isfinite(sign0) else False
        robust = e1_ok and sens_ok
        szelekcio = bool(valid.loc[r.mutato, "szelekcio_k7"])
        if r.hiba:
            cat = "nem értékelhető"
        elif p["csalad"] == "másodlagos":
            cat = ("szelekcióval terhelt" if szelekcio else "névleges" if r.wilcoxon_p < ALPHA
                   else "nem kimutatható")
        elif p["irany"] in ALT_SIGN and sign0 == -ALT_SIGN[p["irany"]]:
            cat = "ellentétes irányú"
        elif r.q_bh < ALPHA:
            cat = ("eredmény" if robust else "nem robusztus (az É1 nem illeszthető)" if not e1_fit
                   else "a minőséggel összefonódott" if not e1_ok else "nem robusztus")
        elif r.wilcoxon_p < ALPHA:
            cat = "névleges"
        else:
            cat = "nem kimutatható"
        rows.append({"csalad": p["csalad"], "mutato": r.mutato, "jellemzo": p["jellemzo"],
                     "izuletcsoport": p["izuletcsoport"], "feladat": p["feladat"], "celterulet": p["celterulet"],
                     "proba": p["proba"], "leiro_irany": p["leiro_irany"], "n_par": r.n_par,
                     "kontroll_median": r.kontroll_median, "beteg_median": r.beteg_median,
                     "kulonbseg_median": r.kulonbseg_median, "beteg_nagyobb_par": r.beteg_nagyobb_par,
                     "wilcoxon_W": r.wilcoxon_W, "p": r.wilcoxon_p, "q_bh": r.q_bh, "cliff_delta": r.cliff_delta,
                     "cliff_also": r.cliff_also, "cliff_felso": r.cliff_felso, "hatasnagysag": r.hatasnagysag,
                     "e1_becsles": m["becsles"], "e1_ci_also": m["ci_also"], "e1_ci_felso": m["ci_felso"],
                     "e1_p": m["p"], "e1_q_bh": m["q_bh"], "e1_rendben": e1_ok,
                     "e2_e4_elojel": ", ".join(f"{v.split(':')[0]}: {'+' if e > 0 else '−' if e < 0 else '0'}"
                                               for v, e in zip(s["valtozat"], s["elojel"])),
                     "e2_e4_rendben": sens_ok, "robusztus": robust, "szelekcio_k7": szelekcio, "kategoria": cat,
                     "hiba": r.hiba})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ É5, É6 (leíró), közlés
BRANCH = "finom"
E5_NAME = "É5: finom ág"
JACK_COLS = ["kihagyott", "mutato", "feladat", "csalad", "n_par", "kulonbseg_median", "cliff_delta", "wilcoxon_p",
             "q_bh", "hiba"]


def branch_recording_table(branch_feat, feat, tech, qc_table, plan=None, branch=BRANCH):
    """É5: a terv jellemzőinek felvételenkénti értékei a másik (alapból a finom) ágon, a kovariánsokkal és a kizárási
    jelzőkkel (mint a recording_table). Forrás: a megbízhatóság tisztítási-változat táblája
    (outputs/features/megbizhatosag_tisztitasi_valtozatok.csv, csoportcímke nélküli); a pár- és a csoportcímke a
    features.csv-ből jön. A keves_adat és a felhasznált másodperc a finom ági sorból."""
    b = branch_feat[branch_feat["ag"] == branch] if "ag" in branch_feat else branch_feat
    ids = feat[["felvetel", "par", "csoport"]].drop_duplicates("felvetel")
    b = b.drop(columns=[c for c in ("par", "csoport") if c in b]).merge(ids, on="felvetel", how="inner")
    return recording_table(b, tech, qc_table, plan)


def _sign_match(a, b):
    # előjel-egyezés; ha bármelyik hiányzik: NaN (object oszlop: True / False / NaN)
    eq = pd.Series(np.sign(a) == np.sign(b), index=a.index, dtype=object)
    return eq.where(a.notna() & b.notna(), np.nan)


def branch_sensitivity(rec_branch, dec, plan, prim, n_boot=N_BOOT, min_pairs=MIN_PAIRS):
    """É5 (leíró): a páros próba és a δ a finom ági értékeken, az elsődleges elemzés kizárásaival (a K6
    döntései a kinematikai ágból: dec) és irányával; a különbségek mediánjának előjele az elsődlegeshez mérve.
    A „robusztus” feltételbe és az 5.1 kategóriáiba nem számít bele."""
    vals = select_values(rec_branch, dec, "elsodleges")
    t = paired_tests(vals, plan, n_boot, min_pairs)
    t["elsodleges_kulonbseg_median"] = t["mutato"].map(prim.set_index("mutato")["kulonbseg_median"])
    t["elojel_egyezik"] = _sign_match(t["kulonbseg_median"], t["elsodleges_kulonbseg_median"])
    t.insert(0, "valtozat", E5_NAME)
    return t


def complete_pairs_by_feature(vals):
    """Jellemzőnként azok a párcsoportok, amelyekben mindkét csoportnak van (nem NaN) értéke."""
    if not len(vals):
        return {}
    wide = subject_wide(vals)
    out = {}
    for m in wide.columns.difference(["par", "alany", "csoport"]):
        g = wide.dropna(subset=[m]).groupby("par")["csoport"].nunique()
        out[m] = sorted(g.index[g == 2], key=io.natural_key)
    return out


def jackknife(vals, plan, prim, min_pairs=MIN_PAIRS, alpha=ALPHA):
    """É6 (leíró): az elsődleges adaton (vals) minden, az adott jellemzőnél teljes párcsoportot egyszer
    kihagyva újra a páros próba és a δ (a terv iránya szerint; a BH kihagyásonként a családon belül, rögzített
    családmérettel). A δ intervalluma itt nem kell (n_boot = 1).

    Visszaad: (hosszú tábla kihagyásonként, összesítő jellemzőnként). Az összesítő: a p és a δ tartománya, hány
    kihagyásnál vált előjelet a különbségek mediánja, hány kihagyásnál p ≥ alpha (illetve q ≥ alpha, p < alpha),
    hány kihagyás nem értékelhető, melyik kihagyás adja a legnagyobb p-t, és a stabilitás:
    - stabil: a teljes adaton p < alpha, és egyik kihagyásnál sincs előjelváltás, p ≥ alpha vagy nem értékelhető eset;
    - nem stabil: a teljes adaton p < alpha, de valamelyik kihagyásnál igen;
    - nem alkalmazható (p ≥ 0,05): a teljes adaton nincs névleges eltérés.
    A „robusztus” feltételbe és az 5.1 kategóriáiba nem számít bele."""
    complete = complete_pairs_by_feature(vals)
    groups = sorted(set().union(*complete.values()) if complete else set(), key=io.natural_key)
    parts = []
    for g in groups:
        t = paired_tests(vals[vals["par"] != g], plan, n_boot=1, min_pairs=min_pairs)
        t = t[t["mutato"].map(lambda m: g in complete.get(m, ()))]
        parts.append(t.assign(kihagyott=g)[JACK_COLS])
    long = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=JACK_COLS)
    base = prim.set_index("mutato")
    rows = []
    for p in plan.itertuples():
        b = base.loc[p.mutato]
        d = long[long["mutato"] == p.mutato]
        row = {"mutato": p.mutato, "feladat": p.feladat, "csalad": p.csalad, "n_kihagyas": len(d),
               "p_teljes": b["wilcoxon_p"], "delta_teljes": b["cliff_delta"],
               "kulonbseg_median_teljes": b["kulonbseg_median"]}
        if b["hiba"] or not len(d):
            rows.append({**row, "stabilitas": "nem értékelhető"})
            continue
        ok = d[d["hiba"] == ""]
        sign0 = np.sign(b["kulonbseg_median"])
        flips = int((np.sign(ok["kulonbseg_median"]) != sign0).sum())
        n_ge = int((ok["wilcoxon_p"] >= alpha).sum())
        n_bad = int(len(d) - len(ok))
        worst = ok.loc[ok["wilcoxon_p"].idxmax(), "kihagyott"] if len(ok) else ""
        if not b["wilcoxon_p"] < alpha:
            stab = "nem alkalmazható (p ≥ 0,05)"
        else:
            stab = "stabil" if flips == 0 and n_ge == 0 and n_bad == 0 else "nem stabil"
        rows.append({**row, "p_min": ok["wilcoxon_p"].min(), "p_max": ok["wilcoxon_p"].max(),
                     "delta_min": ok["cliff_delta"].min(), "delta_max": ok["cliff_delta"].max(),
                     "n_elojelvaltas": flips, "n_p_ge_alfa": n_ge, "n_p_lt_alfa": int((ok["wilcoxon_p"] < alpha).sum()),
                     "n_q_ge_alfa": int((ok["q_bh"] >= alpha).sum()), "n_nem_ertekelheto": n_bad,
                     "legnagyobb_p_kihagyott": worst, "stabilitas": stab})
    return long, pd.DataFrame(rows)


def extend_results(res, e5=None, e6=None, alpha=ALPHA):
    """A leíró érzékenységi oszlopok az eredménytáblához (a kategóriát és a robusztusságot nem változtatják):
    - e1_eltunik: a névlegesen (p < alpha) eltérő jellemzőknél az É1-ben p ≥ alpha vagy előjelváltás ('igen' /
      'nem'; 'nem alkalmazható', ha p ≥ alpha; 'É1 nem illeszthető');
    - e5_*: az É5 (finom ág) különbség-mediánja, δ-ja, p-je és az előjel egyezése;
    - e6_*: az É6 (párcsoport-kihagyás) stabilitása, a p és a δ tartománya, az előjelváltások száma."""
    out = res.copy()

    def e1(r):
        if r.hiba or not r.p < alpha:
            return "nem alkalmazható"
        if not np.isfinite(r.e1_becsles):
            return "É1 nem illeszthető"
        gone = (not r.e1_p < alpha) or np.sign(r.e1_becsles) != np.sign(r.kulonbseg_median)
        return "igen" if gone else "nem"

    out["e1_eltunik"] = [e1(r) for r in out.itertuples()]
    e5_cols = {"kulonbseg_median": "e5_kulonbseg_median", "cliff_delta": "e5_cliff_delta", "wilcoxon_p": "e5_p",
               "elojel_egyezik": "e5_elojel_egyezik"}
    e5i = e5.set_index("mutato") if e5 is not None and len(e5) else None
    for src, dst in e5_cols.items():
        out[dst] = out["mutato"].map(e5i[src]) if e5i is not None else np.nan
    e6_cols = ("stabilitas", "p_max", "delta_min", "delta_max", "n_elojelvaltas", "n_p_ge_alfa",
               "legnagyobb_p_kihagyott")
    e6i = e6.set_index("mutato") if e6 is not None and len(e6) else None
    for c in e6_cols:
        out[f"e6_{c}"] = out["mutato"].map(e6i[c]) if e6i is not None and c in e6i else np.nan
    return out


def subject_table(feat, qc_table, plan=None, dec=None):
    """Alanyszintű értékek minden jellemzőre és feladatra (terv 2.1: az alany adott feladatú felvételeinek mediánja;
    feladatonként egy felvétel van, így ez maga a felvétel értéke), a felhasznált (megbízható, a szélektől levágott)
    másodpercekkel, a kizárási jelzőkkel és a terv szerinti családdal. elsodleges_elemzesben: az érték bekerül-e
    az elemzésbe: a terv jellemzőinél (elsődleges feladatukban) a K6 döntései szerinti K1/K3-mal (dec), minden másnál
    a feltáró elemzés szabálya szerint (K1 és K3)."""
    plan = plan_features() if plan is None else plan
    f = feat.assign(feladat=feat["feladat"].astype(str)).merge(qc_table[["felvetel", "megbizhato_arany"]],
                                                                 on="felvetel", how="left")
    for c in ("jellemzocsoport", "mertekegyseg", "ag", "nan_ok"):        # leíró oszlopok (a kitalált bemenetből hiányozhatnak)
        if c not in f:
            f[c] = ""
    f["mutato"] = f["jellemzo"] + " | " + f["izuletcsoport"]
    f["k1"] = f["megbizhato_arany"] < qc.EXCLUDE_RELIABLE
    f["keves_adat"] = f["keves_adat"].astype(bool)
    f["nan_ok"] = f["nan_ok"].fillna("").astype(str)
    keys = ["par", "alany", "csoport", "feladat", "jellemzocsoport", "jellemzo", "izuletcsoport", "mutato",
            "mertekegyseg", "ag"]
    s = f.groupby(keys, as_index=False, dropna=False).agg(
        ertek=("ertek", "median"), felhasznalt_s=("felhasznalt_s", "sum"), n_felvetel=("felvetel", "nunique"),
        felvetel=("felvetel", lambda x: ", ".join(sorted(x, key=io.natural_key))),
        megbizhato_arany=("megbizhato_arany", "median"), keves_adat=("keves_adat", "any"), k1=("k1", "any"),
        nan_ok=("nan_ok", lambda x: "; ".join(sorted({v for v in x if v}))))
    fam = {(m, t): c for m, t, c in zip(plan["mutato"], plan["feladat"], plan["csalad"])}
    s["terv_csalad"] = [fam.get((m, t), "feltáró") for m, t in zip(s["mutato"], s["feladat"])]
    planned = s["terv_csalad"] != "feltáró"
    if dec is None:
        dec = pd.DataFrame({"k1": True, "k3": True}, index=plan["mutato"])
    use_k1 = s["mutato"].map(dec["k1"]).where(planned, True).fillna(True).astype(bool)
    use_k3 = s["mutato"].map(dec["k3"]).where(planned, True).fillna(True).astype(bool)
    s["elsodleges_elemzesben"] = ~((s["k1"] & use_k1) | (s["keves_adat"] & use_k3) | s["ertek"].isna())
    order = {"elsődleges": 0, "másodlagos": 1, "feltáró": 2}
    s = s.sort_values(["terv_csalad", "feladat", "jellemzocsoport", "jellemzo", "izuletcsoport", "csoport", "alany"],
                      key=lambda c: c.map(order) if c.name == "terv_csalad" else c).reset_index(drop=True)
    cols = ["terv_csalad", "feladat", "jellemzocsoport", "jellemzo", "izuletcsoport", "mertekegyseg", "ag", "par",
            "csoport", "alany", "felvetel", "n_felvetel", "ertek", "felhasznalt_s", "megbizhato_arany", "keves_adat",
            "k1", "elsodleges_elemzesben", "nan_ok"]
    return s[cols]


# ------------------------------------------------------------------ 1.3 feltáró elemzés
def exploratory_tests(feat, qc_table, plan=None, n_boot=N_BOOT, min_pairs=MIN_PAIRS):
    """Minden más jellemző × ízületcsoport × feladat (a terv 1.1–1.2 kombinációi nélkül; az aszimmetriák
    abszolút értékével kiegészítve): páros Wilcoxon kétoldali, Cliff-féle δ, KORREKCIÓ NÉLKÜL; csak
    hipotézisalkotáshoz. Kizárás: a K1 és a K3 alapszabálya (egyensúly-szabály nélkül)."""
    plan = plan_features() if plan is None else plan
    f = feat.assign(feladat=feat["feladat"].astype(str)).merge(qc_table[["felvetel", "megbizhato_arany"]],
                                                                 on="felvetel", how="left")
    f = f[~((f["megbizhato_arany"] < qc.EXCLUDE_RELIABLE) | f["keves_adat"].astype(bool) | f["ertek"].isna())]
    a = f[f["jellemzo"].isin(ABS_FEATURES)].assign(ertek=lambda d: d["ertek"].abs(),
                                                   jellemzo=lambda d: d["jellemzo"] + "_abs")
    f = pd.concat([f, a], ignore_index=True)
    f["mutato"] = f["jellemzo"] + " | " + f["izuletcsoport"]
    planned = set(zip(plan["mutato"], plan["feladat"]))
    f = f[[(m, t) not in planned for m, t in zip(f["mutato"], f["feladat"])]]
    f = f[f["feladat"].isin(bias.compared_tasks(f))]
    if not len(f):
        return pd.DataFrame(), pd.DataFrame()
    wide = f.pivot_table(index=["par", "alany", "csoport", "feladat"], columns="mutato", values="ertek",
                         aggfunc="median").reset_index()
    metrics = sorted(f["mutato"].unique())
    res, skipped = bias.paired_by_stratum(wide, metrics, "feladat", n_boot, min_pairs)
    for df in (res, skipped):
        split = df["mutato"].str.split(" | ", regex=False)
        df.insert(0, "jellemzo", split.str[0])
        df.insert(1, "izuletcsoport", split.str[1])
    if len(res):
        res["hatasnagysag"] = res["cliff_delta"].map(effect_label)
        res["leiro_irany"] = res["jellemzo"].map(FELTARO_IRANY).fillna("")
        res["megjegyzes"] = "feltáró: korrekció nélkül, nem eredmény"
    return res, skipped


# ------------------------------------------------------------------ futás adatai
def git_head(root=io.ROOT):
    """A munkapéldány HEAD commitja (git nélkül, a .git mappából olvasva); ha nem olvasható: 'ismeretlen'."""
    g = Path(root) / ".git"
    try:
        head = (g / "HEAD").read_text(encoding="utf-8").strip()
        if not head.startswith("ref:"):
            return head
        ref = head[4:].strip()
        if (g / ref).exists():
            return (g / ref).read_text(encoding="utf-8").strip()
        for line in (g / "packed-refs").read_text(encoding="utf-8").splitlines():
            if line.endswith(" " + ref):
                return line.split()[0]
    except OSError:
        pass
    return "ismeretlen"


def run_metadata(**params):
    """A kód commitja, a csomagverziók és a paraméterek."""
    import scipy
    import sklearn
    return {"git_head": git_head(),
            "idopont": datetime.datetime.now().isoformat(timespec="seconds"), "python": platform.python_version(),
            "numpy": np.__version__, "scipy": scipy.__version__, "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__, "random_seed": RANDOM_SEED, **params}


# ------------------------------------------------------------------ az egész egy hívással
def run_comparison(feat, tech, qc_table, windows, out_dir, n_boot=N_BOOT, n_perm=None, n_jobs=1, figures=True,
                   do_ml=True, do_exploratory=True, validity_only=False, min_pairs=MIN_PAIRS, ml_models=None,
                   branch_feat=None, summary_name="osszefoglalo.md", log=print, mark=None):
    """A terv szerinti teljes csoport-összevetés (a terv 6. szakaszának sorrendjében):
    1. érvényességi tábla és K6 (csak darabszámok) → 2. elsődleges statisztika → 3. érzékenység (É1–É4, és a leíró
    leíró É5–É6-ja) → 4. gépi tanulás → 5. másodlagos jellemzők (az elsődlegesekkel együtt, külön családként) →
    6. feltáró elemzés.

    validity_only: csak az 1. lépés (a csoportkülönbségek kiszámolása nélkül). Kevesebb mint min_pairs teljes
    párcsoportnál a statisztika nem fut, csak a leíró táblák. ml_models: a futtatott modellek (alap: mind a négy;
    a teszteknél kevesebb). branch_feat: a finom ági felvételenkénti értékek az É5-höz (a tisztítási-változat
    tábla; ha None, az É5 kimarad). summary_name: a táblákból generált Markdown-összefoglaló neve.
    Visszaad: (táblák szótára, mentett fájlok)."""
    from . import ml
    ml_models = tuple(ml.MODEL_ORDER if ml_models is None else ml_models)
    mark = mark or (lambda label: None)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plan = plan_features()
    rec = recording_table(feat, tech, qc_table, plan)
    bal = balance_table(rec)
    dec = rule_decisions(bal, plan)
    tables = {"terv_jellemzok": plan, "egyensuly": bal, "ervenyesseg": validity_table(rec, dec, plan),
              "kiugro_ertekek": outliers(rec)}
    complete = io.complete_pair_groups(rec[["par", "alany", "csoport"]].drop_duplicates()
                                       .rename(columns={"par": "pair_group"}).to_dict("records"))
    params = {"n_boot": n_boot, "n_perm": n_perm if n_perm is not None else ml.N_PERM, "min_pairs": min_pairs,
              "teljes_parcsoportok": len(complete), "csak_ervenyesseg": validity_only, "ml_modellek": list(ml_models),
              "gepi_tanulas": bool(do_ml), "feltaro": bool(do_exploratory), "e5_finom_ag": branch_feat is not None}
    for b in bal[~bal["elsodleges_alkalmazza"]].itertuples():
        what = f"{b.lepes} ({b.feladat}. feladat{', ' + b.mutato if b.mutato else ''})"
        log(f"  K6: {what} az elsődleges elemzésben nem alkalmazva: kontroll {b.kontroll_kizart}/{b.kontroll_n}, "
            f"beteg {b.beteg_kizart}/{b.beteg_n} ({b.kulonbseg_pp:.0f} százalékpont)")
    mark("(érvényesség, K6)")
    if not validity_only:
        primary = select_values(rec, dec, "elsodleges")
        tables["leiro_parok"] = pair_values(primary, plan)
        tables["alany_jellemzok"] = subject_table(feat, qc_table, plan, dec)
        if len(complete) >= min_pairs:
            tables["elsodleges_proba"] = paired_tests(primary, plan, n_boot, min_pairs)
            mark("(páros próba)")
            tables["kevert_modell"] = mixed_models(primary, plan, min_pairs)
            tables["erzekenyseg"] = sensitivity(rec, dec, plan, n_boot, min_pairs)
            res = results_table(tables["elsodleges_proba"], tables["kevert_modell"], tables["erzekenyseg"],
                                tables["ervenyesseg"], plan)
            if branch_feat is not None:
                rb = branch_recording_table(branch_feat, feat, tech, qc_table, plan)
                tables["erzekenyseg_ag"] = branch_sensitivity(rb, dec, plan, tables["elsodleges_proba"], n_boot,
                                                              min_pairs)
            else:
                log("  É5 (finom ág) kihagyva: nincs finom ági tábla (branch_feat)")
            tables["stabilitas_kihagyasonkent"], tables["stabilitas"] = jackknife(primary, plan,
                                                                                  tables["elsodleges_proba"], min_pairs)
            tables["eredmenyek"] = extend_results(res, tables.get("erzekenyseg_ag"), tables["stabilitas"])
            mark("(érzékenység)")
            if do_ml:
                tables.update(ml.run_ml(primary, rec, plan, windows, n_perm=params["n_perm"], n_boot=n_boot,
                                        n_jobs=n_jobs, min_pairs=min_pairs, models=ml_models, log=log))
                mark("(gépi tanulás)")
            if do_exploratory:
                tables["feltaro"], tables["feltaro_kihagyva"] = exploratory_tests(feat, qc_table, plan, n_boot,
                                                                                  min_pairs)
                mark("(feltáró)")
        else:
            log(f"  {len(complete)} teljes párcsoport < {min_pairs}: csak a leíró tábla készül")
    paths = []
    for key, df in tables.items():
        df.to_csv(out_dir / f"{key}.csv", index=False, encoding="utf-8")
        paths.append(out_dir / f"{key}.csv")
    meta = run_metadata(**params)
    (out_dir / "futas_adatai.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    paths.append(out_dir / "futas_adatai.json")
    paths.append(write_summary(tables, meta, out_dir / summary_name))
    if figures and "eredmenyek" in tables:
        from . import viz
        fig_dir = out_dir / "abrak"
        viz.plot_feature_differences(tables["leiro_parok"], tables["eredmenyek"], fig_dir=fig_dir, show=False)
        paths.append(fig_dir / "paros_kulonbsegek.png")
        res = tables["eredmenyek"]
        for task in sorted(res.loc[res["csalad"] == "elsődleges", "feladat"].unique(), reverse=True):
            name = f"alanyok_{task}_feladat"
            viz.plot_subject_values(primary, res, task, family="elsődleges", name=name, fig_dir=fig_dir, show=False)
            paths.append(fig_dir / f"{name}.png")
        viz.plot_effect_forest(res, fig_dir=fig_dir, show=False)
        paths.append(fig_dir / "hatasnagysag_forest.png")
        viz.plot_sensitivity_deltas(res, tables["erzekenyseg"], tables.get("erzekenyseg_ag"), tables["stabilitas"],
                                    fig_dir=fig_dir, show=False)
        paths.append(fig_dir / "hatasnagysag_erzekenyseg.png")
        null = tables.get("ml_null")
        res = tables.get("ml_eredmenyek")
        if null is not None and len(null):
            r = res[(res["modell"] == "logreg") & (res["bemenet"] == "mozgás") & (res["valtozat"] == "fő")]
            if len(r) and np.isfinite(r["perm_p"].iloc[0]):
                r = r.iloc[0]
                nl = null[(null["modell"] == "logreg") & (null["bemenet"] == "mozgás") & (null["valtozat"] == "fő")]
                viz.plot_classifier_null({"auc": r["auc"], "perm_p": r["perm_p"], "perm_egzakt": r["perm_egzakt"],
                                          "n_par": r["n_par"], "null_auc": nl["null_auc"]},
                                         name="ml_null_logreg", fig_dir=fig_dir, show=False)
                paths.append(fig_dir / "ml_null_logreg.png")
    return tables, paths


# ------------------------------------------------------------------ kitalált bemenet (tesztekhez)
def synthetic_inputs(n_pairs=12, effects=None, seed=RANDOM_SEED, two_plus_two=True, control_only=True, windows=4):
    """Kitalált bemenet a terv jellemzőire: (features, technikai tábla, QC-tábla, ablakok), ismert hatással.

    effects: {mutato: eltolás szórásegységben (beteg − kontroll)}. Párcsoportok: S01…; ha two_plus_two, az S01-ben
    2 kontroll és 2 beteg van; ha control_only, egy csak kontrollos párcsoport (S99) is. A felbontás az S01-ben
    1280×720, máshol 1920×1080. Érték = párcsoport-hatás (σ = 0,5) + alanyzaj (σ = 1) + hatás
    + 0,3 · (távolság − 5). A QC-mutatók véletlenek (a csoporttól függetlenek)."""
    rng = np.random.default_rng(seed)
    plan = plan_features()
    effects = effects or {}
    subjects = []
    for i in range(n_pairs):
        pid = f"S{i + 1:02d}"
        subjects += [(pid, f"C9{i + 1:02d}", "kontroll"), (pid, f"DEP9{i + 1:02d}", "beteg")]
    if two_plus_two:
        subjects += [("S01", "C990", "kontroll"), ("S01", "DEP990", "beteg")]
    if control_only:
        subjects.append(("S99", "C999", "kontroll"))
    pair_u = {p: rng.normal(0, 0.5) for p, _, _ in subjects}
    feat, tech, qcr, win = [], [], [], []
    for pid, s, g in subjects:
        sick = g == "beteg"
        for task in ("2", "3"):
            name = f"{s}_{task}"
            dist = rng.uniform(4.5, 5.8)
            rel = rng.uniform(0.75, 1.0) if task == "2" else rng.uniform(0.95, 1.0)
            w, h = (1280, 720) if pid == "S01" else (1920, 1080)
            ids = {"par": pid, "felvetel": name, "alany": s, "csoport": g, "feladat": task}
            tech.append({**ids, "kamera_z_median_m": dist, "tajolas_median_fok": rng.uniform(0, 60),
                         "kep_szelesseg_px": w, "kep_magassag_px": h, "megbizhato_arany": rel})
            qcr.append({**ids, "megbizhato_arany": rel})
            for k in range(windows):
                win.append({**ids, "ablak": k, **{q: rng.uniform(0.01, 0.2) for q in bias.QC_FEATURES},
                            "mozgas_log": rng.normal(1.5, 0.5), "kamera_z_m": dist, "tajolas_fok": rng.uniform(0, 60)})
            for p in plan[plan["feladat"] == task].itertuples():
                v = pair_u[pid] + rng.normal(0, 1) + effects.get(p.mutato, 0.0) * sick + 0.3 * (dist - 5)
                feat.append({**ids, "jellemzo": p.jellemzo, "izuletcsoport": p.izuletcsoport, "ertek": v,
                             "felhasznalt_s": 30.0, "keves_adat": False, "ag": "kinematikai", "nan_ok": ""})
    return pd.DataFrame(feat), pd.DataFrame(tech), pd.DataFrame(qcr), pd.DataFrame(win)


def _fmt(v, d=2):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "–"
    if isinstance(v, (bool, np.bool_)):
        return "igen" if v else "nem"
    if isinstance(v, (int, np.integer)):
        return str(v)
    return f"{v:.{d}f}".replace(".", ",") if isinstance(v, (float, np.floating)) else str(v)


def write_summary(tables, meta, path):
    """Rövid Markdown-összefoglaló a táblákból (a részletek a CSV-kben)."""
    lines = ["# A mozgásjellemzők csoport-összevetése", "",
             f"*Kód: "
             f"`{meta['git_head'][:12]}` · {meta['idopont']} · {meta['teljes_parcsoportok']} teljes párcsoport*", ""]
    bal = tables["egyensuly"]
    off = bal[~bal["elsodleges_alkalmazza"]]
    lines += ["## Kizárás (K6)", ""]
    lines += ([f"- {b.lepes}, {b.feladat}. feladat{' (' + b.mutato + ')' if b.mutato else ''}: az elsődleges elemzés "
               f"**nélküle** fut (kontroll {b.kontroll_kizart}/{b.kontroll_n}, beteg {b.beteg_kizart}/{b.beteg_n})"
               for b in off.itertuples()] or ["- minden kizárási lépés kiegyensúlyozott, mind alkalmazva"])
    if "eredmenyek" not in tables:
        lines += ["", "Statisztika nem készült (csak érvényesség vagy kevés teljes párcsoport)."]
        Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
        return Path(path)
    res = tables["eredmenyek"]
    for fam in ("elsődleges", "másodlagos"):
        d = res[res["csalad"] == fam]
        lines += ["", f"## {fam.capitalize()} jellemzők", "",
                  "| jellemző | feladat | próba | n | kontroll | beteg | Cliff-féle δ (95%) | p | q | É1 (95%) | "
                  "robusztus | É5 előjel | É6 | kategória |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in d.itertuples():
            e5 = getattr(r, "e5_elojel_egyezik", np.nan)
            e5 = "–" if not isinstance(e5, (bool, np.bool_)) else ("azonos" if e5 else "ellentétes")
            lines.append(f"| `{r.jellemzo}` ({r.izuletcsoport}) | {r.feladat}. | {r.proba} | {_fmt(r.n_par)} | "
                         f"{_fmt(r.kontroll_median, 3)} | {_fmt(r.beteg_median, 3)} | {_fmt(r.cliff_delta)} "
                         f"({_fmt(r.cliff_also)}; {_fmt(r.cliff_felso)}) | {_fmt(r.p, 3)} | {_fmt(r.q_bh, 3)} | "
                         f"{_fmt(r.e1_becsles, 3)} ({_fmt(r.e1_ci_also, 3)}; {_fmt(r.e1_ci_felso, 3)}) | "
                         f"{_fmt(r.robusztus)} | {e5} | {getattr(r, 'e6_stabilitas', '–')} | **{r.kategoria}** |")
    if "ml_osszevetes" in tables:
        lines += ["", "## Gépi tanulás", "",
                  "| modell | szerep | AUC (95%) | perm. p | csak-minőség AUC | ΔAUC (95%) | kategória |",
                  "|---|---|---|---|---|---|---|"]
        for r in tables["ml_osszevetes"].itertuples():
            lines.append(f"| {r.modell_nev} | {r.szerep} | {_fmt(r.auc_mozgas)} ({_fmt(r.auc_also)}; "
                         f"{_fmt(r.auc_felso)}) | {_fmt(r.perm_p, 3)} | {_fmt(r.auc_minoseg)} ({r.minoseg_valtozat}) | "
                         f"{_fmt(r.delta_auc)} ({_fmt(r.delta_also)}; {_fmt(r.delta_felso)}) | **{r.kategoria}** |")
    lines += ["", "*A kategóriák a terv 5. szakasza szerint. Az É5 (finom ág) és az É6 (egy párcsoport kihagyása) leíró "
                  "(leíró), a kategóriát nem változtatja. Feltáró eredmények (`feltaro.csv`): korrekció nélkül, "
                  "csak hipotézisalkotáshoz.*"]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return Path(path)
