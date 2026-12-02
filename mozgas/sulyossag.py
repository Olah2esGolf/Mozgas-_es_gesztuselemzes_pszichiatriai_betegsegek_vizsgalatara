"""A betegség súlyosságának (HAM-D, BDI) becslése kamerafüggetlen mozgásjellemzőkből.

Feltáró elemzés; minden kategória hipotézisszintű.

- A HAM-D és a BDI CÉLVÁLTOZÓ, soha nem bemenet; a csoportcímke sem bemenet.
- Bemenet (build_inputs): a 7.6c végtaglistája (outputs/vegtag/ml/bemenet.csv), az A elemzés P1–P6 (3. feladat) és
  B1–B4 (2+4) jellemzője (outputs/testtartas_billeges/alany_ertekek.csv), a kor, a nem és a BMI
  (outputs/intake/alanyok.csv, ÉRZÉKENY). Egy oszlop kimarad, ha az alanyok kevesebb mint felénél van értéke (címke
  nélkül).
- (a) 38 alany: ridge (elsődleges) és random forest regresszió, leave-one-pair-out, belső páros 4 részes választás;
  Spearman-ρ, MAE, páron belüli permutáció; összevetés a csak a csoportot becslő modellel (group_model), a
  csoport-orákulummal és a csak-demográfia ridge-dzsel.
- (b) 19 beteg: parciális Spearman a korra (BH), erősen regularizált ridge leave-one-out-tal, szabad permutáció;
  erőbecslés (analitikus és szimulációs).
- (c) határesetek (HAM-D 5–9): leíró tábla és ábra.
- Minőség: a becsült pontszám és a QC-mutatók Spearman-ρ-ja (qc_check).

A kimenetek (outputs/sulyossag/) alanyonkénti klinikai pontszámokat tartalmaznak: ÉRZÉKENY, nem verziókezelt.
"""
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import io, ml
from .config import RANDOM_SEED

JELOLES = ("Feltáró elemzés; minden kategória hipotézisszintű. ÉRZÉKENY: alanyonkénti klinikai "
           "pontszámok, nem verziókezelt.")
OUT_DIR = io.OUT_DIR / "sulyossag"
ALANYOK_FILE = io.OUT_DIR / "intake" / "alanyok.csv"                       # ÉRZÉKENY
VEGTAG_INPUT = io.OUT_DIR / "vegtag" / "ml" / "bemenet.csv"
TB_VALUES = io.OUT_DIR / "testtartas_billeges" / "alany_ertekek.csv"
GROUND_FILE = io.OUT_DIR / "kamera" / "doles_alany.csv"

TARGETS = {"hamd": "HAM-D", "bdi": "BDI"}
POSTURE = ["torzs_lab_szagittalis_fok", "torzs_comb_szagittalis_fok", "torzs_lab_frontalis_fok",
           "torzs_comb_frontalis_fok", "fej_torzs_szagittalis_ful_fok", "fej_torzs_szagittalis_orr_fok"]
SWAY = ["torzs_medence_oldal_amplitudo_fok", "torzs_medence_oldal_amplitudo_szoras_fok", "csipo_oldal_kiteres_cm",
        "csipo_oldal_kiteres_szoras_cm"]
POSTURE_TASK, SWAY_TASK = "3", "2+4"
DEMO = ["kor", "nem_ferfi", "bmi"]
TASKS_QC = ("1", "2", "3", "4")

MIN_OBSERVED = 0.5            # az oszlop kimarad, ha az alanyok kevesebb mint felénél van értéke (címke nélkül)
RIDGE_ALPHAS_A = (1.0, 10.0, 100.0, 1000.0)
RIDGE_ALPHAS_B = (10.0, 100.0, 1000.0, 10000.0)
RF_TREES = 300
RF_MAX_FEATURES = 1 / 3
RF_GRID = [{"max_depth": d, "min_samples_leaf": leaf} for d in (3, None) for leaf in (5, 3)]
MIN_N_PARTIAL = 10
QC_RHO = 0.3
BORDER = (5, 9)               # HAM-D határesetek (mindkét csoportban)
POWER_RHOS = (0.3, 0.5, 0.7)
POWER_SIMS = 200
SPEARMAN_VAR = 1.06           # a Spearman-ρ Fisher-z varianciájának szorzója (Fieller és mtsai, 1957)
CACHE_VERSION = 1


def grid(model, stage):
    """A hiperparaméter-rács a legerősebben regularizálttól (holtversenynél az előbb álló nyer)."""
    if model == "ridge":
        alphas = RIDGE_ALPHAS_A if stage == "a" else RIDGE_ALPHAS_B
        return [{"alpha": a} for a in sorted(alphas, reverse=True)]
    if model == "rf":
        return list(RF_GRID)
    raise ValueError(f"ismeretlen modell: {model}")


# ------------------------------------------------------------------ 1. bemenet
def demographics(alanyok):
    """Kor, nem (férfi = 1), BMI alanyonként."""
    a = alanyok.set_index("alany")
    return pd.DataFrame({"kor": a["kor"].astype(float), "nem_ferfi": (a["nem"] == "férfi").astype(float),
                         "bmi": a["bmi"].astype(float)})


def build_inputs(vegtag_bemenet, tb_vals, alanyok, min_observed=MIN_OBSERVED):
    """Az alanyszintű bemenet és a célváltozók.

    Az alanyok a 7.6c bemenetének alanyai (a teljes 1:1 párok tagjai); a pár a hivatalos 1:1 pár (alanyok.csv `par`).
    Visszaad: (subjects: par, alany, csoport, hamd, bdi, diagnozis, gyogyszeres; X: DataFrame a megtartott
    oszlopokkal; info: oszloponként a forrás, a nem hiányzó darabszám és hogy megmaradt-e). A kiválasztás címkét és
    pontszámot nem használ."""
    a = alanyok.set_index("alany")
    subj = vegtag_bemenet[["alany"]].copy()
    subj["par"] = subj["alany"].map(a["par"])
    subj["csoport"] = subj["alany"].map(io.group_of_subject)
    for c in ("hamd", "bdi"):
        subj[c] = subj["alany"].map(a[c]).astype(float)
    subj["diagnozis"] = subj["alany"].map(a["diagnozis"])
    subj["gyogyszeres"] = subj["alany"].map(a["gyogyszeres"])
    check = subj.groupby("par")["csoport"].agg(lambda s: tuple(sorted(s)))
    bad = check[check != ("beteg", "kontroll")]
    if len(bad) or subj["par"].isna().any():
        raise ValueError(f"nem teljes 1:1 pár: {list(bad.index)}")
    order = {p: i for i, p in enumerate(sorted(subj["par"].unique(), key=io.natural_key))}
    subj = subj.assign(_k=subj["par"].map(order)).sort_values(["_k", "csoport"]).drop(columns="_k")
    subj = subj.reset_index(drop=True)
    cols, info = {}, []
    vb = vegtag_bemenet.set_index("alany")
    for c in vb.columns:
        if c in ("par", "csoport") or c.startswith("terv:"):
            continue
        cols[f"végtag: {c}"] = subj["alany"].map(vb[c]).astype(float)
        info.append(("végtag (7.6c)", f"végtag: {c}"))
    tv = tb_vals.assign(feladat=tb_vals["feladat"].astype(str))
    for names, task, src in ((POSTURE, POSTURE_TASK, "testtartás (A1)"), (SWAY, SWAY_TASK, "billegés (A2)")):
        for f in names:
            d = tv[(tv["jellemzo"] == f) & (tv["feladat"] == task)].groupby("alany")["ertek"].median()
            name = f"{src.split()[0]}: {f} @{task}"
            cols[name] = subj["alany"].map(d).astype(float)
            info.append((src, name))
    dem = demographics(alanyok)
    for c in DEMO:
        cols[c] = subj["alany"].map(dem[c]).astype(float)
        info.append(("demográfia", c))
    X = pd.DataFrame(cols)
    obs = X.notna().mean()
    inf = pd.DataFrame([{"forras": s, "bemenet": n, "n_ertek": int(X[n].notna().sum()), "n_alany": len(X),
                         "arany": float(obs[n]), "megtartva": bool(obs[n] >= min_observed - 1e-12)} for s, n in info])
    X = X[inf.loc[inf["megtartva"], "bemenet"].tolist()]
    return subj, X, inf


def movement_columns(X):
    return [c for c in X.columns if c not in DEMO]


# ------------------------------------------------------------------ 2. leíró rész
def depression_category(diag):
    if diag is None or (isinstance(diag, float) and np.isnan(diag)) or str(diag).strip() in ("", "-"):
        return "nincs adat"
    return "depresszió szerepel" if "depresszi" in str(diag).lower() else "más diagnózis"


def medication_category(v):
    if v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() == "":
        return "nincs adat"
    return str(v)


def _q(x, q):
    return float(np.nanpercentile(x, q)) if np.isfinite(x).any() else np.nan


def describe_scores(subj, alanyok):
    """A pontszámok eloszlása csoportonként, a HAM-D–BDI egyezés és az összefüggés a korral, a nemmel, a BMI-vel, a
    diagnózissal és a gyógyszerszedéssel (leíró, korrekció nélkül). Visszaad: (eloszlás, egyezés, összefüggés)."""
    dem = demographics(alanyok)
    s = subj.assign(kor=subj["alany"].map(dem["kor"]), nem_ferfi=subj["alany"].map(dem["nem_ferfi"]),
                    bmi=subj["alany"].map(dem["bmi"]), diag_kat=subj["diagnozis"].map(depression_category),
                    gyogy_kat=subj["gyogyszeres"].map(medication_category))
    dist = []
    for t, tn in TARGETS.items():
        for g in ("kontroll", "beteg", "együtt"):
            x = (s[t] if g == "együtt" else s.loc[s["csoport"] == g, t]).to_numpy(float)
            dist.append({"pontszam": tn, "csoport": g, "n": int(np.isfinite(x).sum()), "median": _q(x, 50),
                         "q1": _q(x, 25), "q3": _q(x, 75), "min": float(np.nanmin(x)), "max": float(np.nanmax(x)),
                         "atlag": float(np.nanmean(x)), "szoras": float(np.nanstd(x, ddof=1))})
    agree = []
    for g in ("beteg", "kontroll", "együtt"):
        d = s if g == "együtt" else s[s["csoport"] == g]
        r = stats.spearmanr(d["hamd"], d["bdi"])
        agree.append({"csoport": g, "n": len(d), "spearman_rho": float(r.statistic), "p": float(r.pvalue)})
    # a BDI és a HAM-D átfedése a csoportok között
    for t, tn in TARGETS.items():
        c, b = s.loc[s["csoport"] == "kontroll", t], s.loc[s["csoport"] == "beteg", t]
        agree.append({"csoport": f"{tn}: elkülönülés", "n": len(s), "spearman_rho": np.nan, "p": np.nan,
                      "auc_csoport": ml.auc((s["csoport"] == "beteg").to_numpy(int), s[t].to_numpy(float)),
                      "kontroll_max": float(c.max()), "beteg_min": float(b.min()),
                      "atfedo_alany": int(((s[t] >= b.min()) & (s[t] <= c.max())).sum())})
    assoc = []
    for g in ("beteg", "kontroll"):
        d = s[s["csoport"] == g]
        for t, tn in TARGETS.items():
            for v, vn in (("kor", "kor"), ("bmi", "BMI")):
                r = stats.spearmanr(d[v], d[t])
                assoc.append({"csoport": g, "pontszam": tn, "valtozo": vn, "proba": "Spearman", "n": len(d),
                              "hatas": float(r.statistic), "p": float(r.pvalue), "reszletek": ""})
            m, f = d.loc[d["nem_ferfi"] == 1, t], d.loc[d["nem_ferfi"] == 0, t]
            assoc.append(_mw(g, tn, "nem (férfi vs nő)", m, f))
            if g != "beteg":
                continue
            cats = {k: d.loc[d["diag_kat"] == k, t] for k in ("depresszió szerepel", "más diagnózis", "nincs adat")}
            ok = [v for v in cats.values() if len(v) >= 2]
            kw = stats.kruskal(*ok) if len(ok) >= 2 else None
            assoc.append({"csoport": g, "pontszam": tn, "valtozo": "diagnózis (3 kategória)", "proba": "Kruskal–Wallis",
                          "n": len(d), "hatas": float(kw.statistic) if kw else np.nan,
                          "p": float(kw.pvalue) if kw else np.nan,
                          "reszletek": "; ".join(f"{k}: n = {len(v)}, medián {v.median():.0f}" for k, v in cats.items())})
            assoc.append(_mw(g, tn, "diagnózis (depresszió szerepel vs a többi)", cats["depresszió szerepel"],
                             d.loc[d["diag_kat"] != "depresszió szerepel", t]))
            gy = {k: d.loc[d["gyogy_kat"] == k, t] for k in ("igen", "nem", "nincs adat")}
            row = _mw(g, tn, "gyógyszer (igen vs nem)", gy["igen"], gy["nem"])
            row["reszletek"] = "; ".join(f"{k}: n = {len(v)}, medián {v.median():.0f}" for k, v in gy.items())
            assoc.append(row)
    return pd.DataFrame(dist), pd.DataFrame(agree), pd.DataFrame(assoc)


def _mw(g, tn, name, a, b):
    """Mann–Whitney-próba; hatás: Cliff-féle δ (a − b)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return {"csoport": g, "pontszam": tn, "valtozo": name, "proba": "Mann–Whitney", "n": len(a) + len(b),
                "hatas": np.nan, "p": np.nan, "reszletek": f"n = {len(a)} vs {len(b)}"}
    r = stats.mannwhitneyu(a, b, alternative="two-sided")
    delta = float(np.mean(np.sign(a[:, None] - b[None, :])))
    return {"csoport": g, "pontszam": tn, "valtozo": name, "proba": "Mann–Whitney (Cliff-féle δ)", "n": len(a) + len(b),
            "hatas": delta, "p": float(r.pvalue),
            "reszletek": f"n = {len(a)} vs {len(b)}; medián {np.median(a):.1f} vs {np.median(b):.1f}"}


# ------------------------------------------------------------------ 3. regresszió beágyazott keresztvalidációval
def make_reg(model, params, seed=RANDOM_SEED):
    """Pipeline: medián-pótlás → standardizálás → modell; minden lépés a tanító sorokon illesztődik."""
    if model == "ridge":
        est = Ridge(alpha=params["alpha"])
    elif model == "rf":
        est = RandomForestRegressor(n_estimators=RF_TREES, max_features=RF_MAX_FEATURES, random_state=seed, n_jobs=1,
                                    **params)
    else:
        raise ValueError(f"ismeretlen modell: {model}")
    return Pipeline([("potlas", SimpleImputer(strategy="median", keep_empty_features=True)),
                     ("std", StandardScaler()), ("modell", est)])


def _fit(model, params, seed, X, y):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return make_reg(model, params, seed).fit(X, y)


def _inner(groups, inner_k, seed):
    k = len(set(groups)) if inner_k is None else inner_k
    return ml.inner_folds(groups, k, seed)


def select_params(model, stage, X, y, groups, inner_k, seed=RANDOM_SEED):
    """A rácsból a belső foldok átlagos négyzetes hibája szerinti legjobb (holtversenynél az előbb álló, azaz az
    erősebben regularizált). Visszaad: (index, belső MSE)."""
    g = grid(model, stage)
    folds = _inner(groups, inner_k, seed)
    best, best_mse = 0, np.inf
    for i, params in enumerate(g):
        err = []
        for test in folds:
            est = _fit(model, params, seed, X[~test], y[~test])
            err.append(np.mean((est.predict(X[test]) - y[test]) ** 2))
        m = float(np.mean(err))
        if m < best_mse - 1e-12:
            best, best_mse = i, m
    return best, best_mse


def outer_fold(X, y, groups, k, g, model, stage, inner_k, seed=RANDOM_SEED):
    groups = np.asarray(groups).astype(str)
    test = groups == g
    tr = ~test
    i, mse = select_params(model, stage, X[tr], y[tr], groups[tr], inner_k, seed + k)
    params = grid(model, stage)[i]
    est = _fit(model, params, seed, X[tr], y[tr])
    return test, est.predict(X[test]), {"teszt": g, "parameterek": json.dumps(params), "belso_mse": mse}, est


def nested_cv(X, y, groups, model, stage, inner_k=ml.INNER_K, seed=RANDOM_SEED):
    """Külső kör: egy csoport (pár vagy alany) kihagyása; belső választás a tanító csoportokon.
    Visszaad: (foldon kívüli becslések, foldonként a választott beállítás)."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    groups = np.asarray(groups).astype(str)
    pred = np.full(len(y), np.nan)
    chosen = []
    for k, g in enumerate(ml._sorted_groups(groups)):
        test, p, ch, _ = outer_fold(X, y, groups, k, g, model, stage, inner_k, seed)
        pred[test] = p
        chosen.append(ch)
    return pred, chosen


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return np.nan
    return float(stats.spearmanr(a[ok], b[ok]).statistic)


def mae(pred, y):
    return float(np.mean(np.abs(np.asarray(pred, float) - np.asarray(y, float))))


# ------------------------------------------------------------------ permutáció
def within_pair_permutations(y_group, pairs, n_perm, seed=RANDOM_SEED):
    """Indexpermutációk, amelyek a pontszámokat csak a páron belül cserélik (ml.permutation_labels kiosztásaiból:
    ahol a „beteg” tag megváltozik, a két tag pontszáma helyet cserél). Visszaad: ([n_perm, n] indexek, egzakt)."""
    y_group = np.asarray(y_group, int)
    pairs = np.asarray(pairs).astype(str)
    labels, exact = ml.permutation_labels(y_group, pairs, n_perm, seed)
    members = [np.flatnonzero(pairs == g) for g in ml._sorted_groups(pairs)]
    if any(len(m) != 2 for m in members):
        raise ValueError("a páron belüli csere 1 + 1-es párokat vár")
    idx = np.tile(np.arange(len(y_group)), (len(labels), 1))
    for r, lab in enumerate(labels):
        for m in members:
            if lab[m[0]] != y_group[m[0]]:
                idx[r, m] = m[::-1]
    return idx, exact


def free_permutations(n, n_perm, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)
    return np.array([rng.permutation(n) for _ in range(n_perm)]), False


def _null_chunk(X, y, idx, groups, model, stage, inner_k, seed):
    out = []
    for ix in idx:
        yy = y[ix]
        p, _ = nested_cv(X, yy, groups, model, stage, inner_k, seed)
        out.append((spearman(p, yy), mae(p, yy)))
    return out


def permutation_null(X, y, idx, groups, model, stage, inner_k, seed=RANDOM_SEED, n_jobs=1, cache_dir=None):
    """A null-eloszlás [n_perm, 2] (ρ, MAE): a teljes beágyazott CV minden permutált célváltozóra; fájlba mentve
    (a kulcs a bemenet, a célváltozó, a permutációk, a modell és a beállítások lenyomata)."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    path = None
    if cache_dir is not None:
        h = hashlib.sha1()
        for part in (np.nan_to_num(np.ascontiguousarray(X), nan=-9.87e300).tobytes(), y.tobytes(),
                     np.ascontiguousarray(idx).tobytes(), "|".join(map(str, groups)).encode(),
                     f"{model}|{stage}|{inner_k}|{seed}|{json.dumps(grid(model, stage))}|{RF_TREES}|"
                     f"{RF_MAX_FEATURES}|{CACHE_VERSION}".encode()):
            h.update(part)
        path = Path(cache_dir) / f"null_{model}_{stage}_{h.hexdigest()[:16]}.npy"
        if path.exists():
            return np.load(path)
    if n_jobs == 1 or len(idx) < 2:
        null = np.array(_null_chunk(X, y, idx, groups, model, stage, inner_k, seed))
    else:
        from joblib import Parallel, delayed, effective_n_jobs
        chunks = np.array_split(np.arange(len(idx)), min(len(idx), 4 * effective_n_jobs(n_jobs)))
        parts = Parallel(n_jobs=n_jobs)(delayed(_null_chunk)(X, y, idx[c], groups, model, stage, inner_k, seed)
                                        for c in chunks)
        null = np.array([r for part in parts for r in part])
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, null)
    return null


def perm_p_rho(null, observed, exact=False):
    if not len(null) or not np.isfinite(observed):
        return np.nan
    hits = np.sum(np.nan_to_num(null[:, 0], nan=-np.inf) >= observed - 1e-12)
    return float(hits / len(null)) if exact else float((1 + hits) / (1 + len(null)))


def perm_p_mae(null, observed, exact=False):
    if not len(null):
        return np.nan
    hits = np.sum(null[:, 1] <= observed + 1e-12)
    return float(hits / len(null)) if exact else float((1 + hits) / (1 + len(null)))


# ------------------------------------------------------------------ összehasonlítási alapok
def group_model(X, y, y_group, pairs, seed=RANDOM_SEED):
    """A csak a csoportot becslő modell: L2 logisztikus regresszió (ml.MODELS['logreg'], ml.nested_cv, ugyanaz a
    leave-one-pair-out felosztás) → P(beteg); a becsült pontszám P · (a tanító fold betegeinek átlaga) + (1 − P) ·
    (a kontrolljaié). A csoport-orákulum: a valódi csoport tanító fold-átlaga. Visszaad: (P, csoportbecslő pontszám,
    orákulum)."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    y_group = np.asarray(y_group, int)
    pairs = np.asarray(pairs).astype(str)
    P, _, _ = ml.nested_cv(X, y_group, pairs, "logreg", seed)
    score, oracle = np.full(len(y), np.nan), np.full(len(y), np.nan)
    for g in ml._sorted_groups(pairs):
        test = pairs == g
        tr = ~test
        m1, m0 = y[tr & (y_group == 1)].mean(), y[tr & (y_group == 0)].mean()
        score[test] = P[test] * m1 + (1 - P[test]) * m0
        oracle[test] = np.where(y_group[test] == 1, m1, m0)
    return P, score, oracle


def mean_baseline(y, groups):
    """A tanító fold átlagát becslő alap (csoport-kihagyással)."""
    y = np.asarray(y, float)
    groups = np.asarray(groups).astype(str)
    out = np.full(len(y), np.nan)
    for g in ml._sorted_groups(groups):
        test = groups == g
        out[test] = y[~test].mean()
    return out


def bootstrap(y, preds, clusters, n_boot=ml.N_BOOT, seed=RANDOM_SEED):
    """Klaszter- (pár- vagy alany-) bootstrap a rögzített becsléseken, minden becslésvektorra UGYANAZOKKAL a
    mintákkal. Visszaad: [n_boot, len(preds), 2] (ρ, MAE)."""
    y = np.asarray(y, float)
    clusters = np.asarray(clusters).astype(str)
    uniq = ml._sorted_groups(clusters)
    members = [np.flatnonzero(clusters == g) for g in uniq]
    rng = np.random.default_rng(seed)
    out = np.full((n_boot, len(preds), 2), np.nan)
    for b in range(n_boot):
        idx = np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))])
        for j, p in enumerate(preds):
            pp = np.asarray(p, float)[idx]
            out[b, j] = (spearman(pp, y[idx]), mae(pp, y[idx]))
    return out


def _ci(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (np.nan, np.nan)


def within_group(pred, y, y_group):
    return {f"rho_{g}": spearman(np.asarray(pred)[y_group == k], np.asarray(y)[y_group == k])
            for g, k in (("kontroll", 0), ("beteg", 1))}


# ------------------------------------------------------------------ ellenőrzések
def leakage_check(X, y, groups, model, stage, inner_k=ml.INNER_K, seed=RANDOM_SEED, folds=None):
    """Szivárgás-próba foldonként: a teszt csoport célváltozójának megváltoztatása (véletlen értékekre) a teszt
    becslését nem változtathatja meg; a pótlás mediánja és a standardizálás átlaga a tanító sorokból jön."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    groups = np.asarray(groups).astype(str)
    rng = np.random.default_rng(seed)
    rows = []
    for k, g in enumerate(ml._sorted_groups(groups)):
        if folds is not None and k >= folds:
            break
        test, p1, _, est = outer_fold(X, y, groups, k, g, model, stage, inner_k, seed)
        y2 = y.copy()
        y2[test] = rng.uniform(0, 60, test.sum())
        _, p2, _, _ = outer_fold(X, y2, groups, k, g, model, stage, inner_k, seed)
        Xtr = X[~test]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(Xtr, axis=0)
        fin = np.isfinite(med)
        med_ok = np.allclose(np.asarray(est.named_steps["potlas"].statistics_, float)[fin], med[fin])
        std_ok = np.allclose(est.named_steps["std"].mean_, est[:-2].transform(Xtr).mean(axis=0))
        diff = float(np.max(np.abs(p1 - p2)))
        rows.append({"modell": model, "elemzes": stage, "teszt": g, "max_becsles_elteres": diff,
                     "celvaltozo_fuggetlen": diff < 1e-9, "potlas_tanitobol": bool(med_ok),
                     "std_tanitobol": bool(std_ok), "rendben": bool(diff < 1e-9 and med_ok and std_ok)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ (a) minden alany
def _reg_row(name, target, model, pred, y, y_group, null, exact, boot_j, n_inputs):
    rho, m = spearman(pred, y), mae(pred, y)
    lo, hi = _ci(boot_j[:, 0])
    mlo, mhi = _ci(boot_j[:, 1])
    # az orákulum a csoporton belül csak a tanító fold-átlag ingadozása (a kihagyott értékkel ellentétes): nem értelmes
    wg = {"rho_kontroll": np.nan, "rho_beteg": np.nan} if name == "csoport-orákulum" else within_group(pred, y, y_group)
    return {"pontszam": TARGETS[target], "becslo": name, "modell": model, "n_alany": len(y), "n_bemenet": n_inputs,
            "rho": rho, "rho_also": lo, "rho_felso": hi, "mae": m, "mae_also": mlo, "mae_felso": mhi,
            "perm_p_rho": perm_p_rho(null, rho, exact) if null is not None else np.nan,
            "perm_p_mae": perm_p_mae(null, m, exact) if null is not None else np.nan,
            "null_rho_p95": float(np.nanpercentile(null[:, 0], 95)) if null is not None and len(null) else np.nan,
            "n_perm": len(null) if null is not None else 0, **wg}


def category_a(perm_p, delta_lo):
    if not np.isfinite(perm_p):
        return "nincs permutáció"
    if perm_p >= 0.05:
        return "nem eredmény"
    return "a csoporton túli többlet (jelzés)" if np.isfinite(delta_lo) and delta_lo > 0 else "csoport-elkülönítés"


def run_a(subj, X, n_perm=ml.N_PERM, n_boot=ml.N_BOOT, n_jobs=1, cache_dir=None, rf_perm=True, models=("ridge", "rf"),
          seed=RANDOM_SEED, log=print):
    """(a) 38 alany. Visszaad: táblák szótára (eredmenyek, osszevetes, becslesek, hiperparameterek, felosztas,
    szivargas)."""
    Xn = X.to_numpy(float)
    Xd = X[DEMO].to_numpy(float)
    pairs = subj["par"].astype(str).to_numpy()
    y_group = (subj["csoport"] == "beteg").to_numpy(int)
    split = ml.split_check(pairs, subj["alany"], y_group)
    idx, exact = within_pair_permutations(y_group, pairs, n_perm, seed)
    rows, comp, est_rows, hyper, leak = [], [], [], [], []
    P, _, _ = group_model(Xn, subj["hamd"].to_numpy(float), y_group, pairs, seed)
    auc_group = ml.auc(y_group, P)
    for t in TARGETS:
        y = subj[t].to_numpy(float)
        _, gscore, oracle = group_model(Xn, y, y_group, pairs, seed)
        preds, nulls = {}, {}
        for model in models:
            p, ch = nested_cv(Xn, y, pairs, model, "a", ml.INNER_K, seed)
            preds[model] = p
            hyper.extend({"pontszam": TARGETS[t], "modell": model, "bemenet": "mozgás + demográfia", **c} for c in ch)
            do = n_perm and (model == "ridge" or rf_perm)
            nulls[model] = permutation_null(Xn, y, idx, pairs, model, "a", ml.INNER_K, seed, n_jobs,
                                            cache_dir) if do else None
            leak.append(leakage_check(Xn, y, pairs, model, "a", ml.INNER_K, seed, None if model == "ridge" else 3)
                        .assign(pontszam=TARGETS[t]))
            log(f"  (a) {TARGETS[t]}, {model}: ρ = {spearman(p, y):.2f}, MAE = {mae(p, y):.2f}"
                + (f", perm. p = {perm_p_rho(nulls[model], spearman(p, y), exact):.3g}" if do else ""))
        pd_demo, ch = nested_cv(Xd, y, pairs, "ridge", "a", ml.INNER_K, seed)
        hyper.extend({"pontszam": TARGETS[t], "modell": "ridge", "bemenet": "csak demográfia", **c} for c in ch)
        null_d = permutation_null(Xd, y, idx, pairs, "ridge", "a", ml.INNER_K, seed, n_jobs, cache_dir) \
            if n_perm else None
        vecs = [preds[m] for m in models] + [gscore, oracle, pd_demo]
        names = [(m, "mozgás + demográfia", Xn.shape[1]) for m in models] + \
            [("logreg → pontszám", "csoportbecslő", Xn.shape[1]), ("valódi csoport", "csoport-orákulum", 0),
             ("ridge", "csak demográfia", Xd.shape[1])]
        boot = bootstrap(y, vecs, pairs, n_boot, seed)
        for j, (model, name, nin) in enumerate(names):
            null = nulls.get(model) if name == "mozgás + demográfia" else (null_d if name == "csak demográfia" else None)
            rows.append(_reg_row(name, t, model, vecs[j], y, y_group, null, exact, boot[:, j], nin))
        jg = len(models)
        for j, model in enumerate(models):
            d = boot[:, j, 0] - boot[:, jg, 0]
            dm = boot[:, j, 1] - boot[:, jg, 1]
            dd = boot[:, j, 0] - boot[:, jg + 2, 0]
            lo, hi = _ci(d)
            r = rows[-len(names) + j]
            comp.append({"pontszam": TARGETS[t], "modell": model, "rho": r["rho"], "perm_p_rho": r["perm_p_rho"],
                         "rho_csoportbecslo": spearman(gscore, y), "delta_rho": r["rho"] - spearman(gscore, y),
                         "delta_rho_also": lo, "delta_rho_felso": hi,
                         "mae": r["mae"], "mae_csoportbecslo": mae(gscore, y), "delta_mae": r["mae"] - mae(gscore, y),
                         "delta_mae_also": _ci(dm)[0], "delta_mae_felso": _ci(dm)[1],
                         "rho_orakulum": spearman(oracle, y), "mae_orakulum": mae(oracle, y),
                         "rho_demografia": spearman(pd_demo, y),
                         "delta_rho_demografia": r["rho"] - spearman(pd_demo, y),
                         "delta_rho_demografia_also": _ci(dd)[0], "delta_rho_demografia_felso": _ci(dd)[1],
                         "auc_csoportbecslo": auc_group, "kategoria": category_a(r["perm_p_rho"], lo)})
        est_rows.append(subj[["par", "alany", "csoport"]].assign(
            pontszam=TARGETS[t], valodi=y, **{f"becsles_{m}": preds[m] for m in models}, becsles_csoportbecslo=gscore,
            p_beteg=P, becsles_orakulum=oracle, becsles_demografia=pd_demo))
    return {"a_eredmenyek": pd.DataFrame(rows), "a_osszevetes": pd.DataFrame(comp),
            "a_becslesek": pd.concat(est_rows, ignore_index=True), "a_hiperparameterek": pd.DataFrame(hyper),
            "a_felosztas": split, "a_szivargas": pd.concat(leak, ignore_index=True)}


# ------------------------------------------------------------------ (b) csak a betegek
def partial_spearman(x, y, z):
    """Parciális Spearman-ρ (x, y | z): a rangok z rangjára illesztett maradékainak Pearson-korrelációja; p a
    t-eloszlásból (df = n − 3). Csak a teljes sorokon. Visszaad: (ρ, p, n)."""
    x, y, z = (np.asarray(v, float) for v in (x, y, z))
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    n = int(ok.sum())
    if n < 4:
        return np.nan, np.nan, n
    rx, ry, rz = (stats.rankdata(v[ok]) for v in (x, y, z))
    A = np.column_stack([np.ones(n), rz])
    ex, ey = (v - A @ np.linalg.lstsq(A, v, rcond=None)[0] for v in (rx, ry))
    if np.std(ex) == 0 or np.std(ey) == 0:
        return np.nan, np.nan, n
    r = float(np.corrcoef(ex, ey)[0, 1])
    df = n - 3
    t = r * np.sqrt(df / max(1e-15, 1 - r * r))
    return r, float(2 * stats.t.sf(abs(t), df)), n


def bh(p):
    """Benjamini–Hochberg q-értékek (NaN → 1)."""
    p = np.nan_to_num(np.asarray(p, float), nan=1.0)
    n = len(p)
    o = np.argsort(p)
    q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1.0)


def partial_table(subj, X, min_n=MIN_N_PARTIAL):
    """A betegeknél jellemzőnként a parciális Spearman (korra) a HAM-D-vel és a BDI-vel; BH pontszámonként a
    mozgásjellemzőkre."""
    sick = (subj["csoport"] == "beteg").to_numpy()
    Xs = X[sick].reset_index(drop=True)
    s = subj[sick].reset_index(drop=True)
    rows = []
    for t in TARGETS:
        for c in movement_columns(X):
            r, p, n = partial_spearman(Xs[c], s[t], Xs["kor"])
            if n < min_n:
                r, p = np.nan, np.nan
            raw = spearman(Xs[c], s[t])
            rows.append({"pontszam": TARGETS[t], "bemenet": c, "n": n, "rho_parcialis": r, "p": p,
                         "rho_nyers": raw, "hiba": "" if n >= min_n else f"{n} beteg < {min_n}"})
    tab = pd.DataFrame(rows)
    tab["q_bh"] = np.nan
    for t, idx in tab.groupby("pontszam").groups.items():
        tab.loc[idx, "q_bh"] = bh(tab.loc[idx, "p"])
    tab["m_bh"] = tab.groupby("pontszam")["bemenet"].transform("size")
    tab["kategoria"] = np.where(tab["q_bh"] < 0.05, "q < 0,05 (hipotézis)",
                                np.where(tab["p"] < 0.05, "névleges (hipotézis)", "nem kimutatható"))
    tab.loc[tab["hiba"] != "", "kategoria"] = "nem értékelhető"
    return tab


def category_b(perm_p, rho, m, m_base, qc_flag):
    if not np.isfinite(perm_p):
        return "nincs permutáció"
    if perm_p >= 0.05:
        return "nem kimutatható"
    if rho > 0 and m < m_base and not qc_flag:
        return "becsülhető a betegeken belül (hipotézis)"
    return "jelzés"


def run_b(subj, X, n_perm=ml.N_PERM, n_boot=ml.N_BOOT, n_jobs=1, cache_dir=None, seed=RANDOM_SEED, log=print):
    """(b) 19 beteg: parciális korrelációk és a LOO ridge (a kategória a minőségi gyanú nélkül; azt a qc_check után
    a finalize_b teszi hozzá). Visszaad: táblák szótára."""
    sick = (subj["csoport"] == "beteg").to_numpy()
    s = subj[sick].reset_index(drop=True)
    Xs = X[sick].reset_index(drop=True)
    ids = s["alany"].astype(str).to_numpy()
    Xn, Xd = Xs.to_numpy(float), Xs[DEMO].to_numpy(float)
    idx, exact = free_permutations(len(s), n_perm, seed)
    rows, est_rows, hyper, leak, nulls = [], [], [], [], {}
    for t in TARGETS:
        y = s[t].to_numpy(float)
        base = mean_baseline(y, ids)
        out = {}
        for name, Xm in (("mozgás + demográfia", Xn), ("csak demográfia", Xd)):
            p, ch = nested_cv(Xm, y, ids, "ridge", "b", None, seed)
            hyper.extend({"pontszam": TARGETS[t], "bemenet": name, **c} for c in ch)
            null = permutation_null(Xm, y, idx, ids, "ridge", "b", None, seed, n_jobs, cache_dir) if n_perm else None
            nulls[(t, name)] = null
            out[name] = (p, null, Xm.shape[1])
        leak.append(leakage_check(Xn, y, ids, "ridge", "b", None, seed).assign(pontszam=TARGETS[t]))
        vecs = [out[k][0] for k in out] + [base]
        boot = bootstrap(y, vecs, ids, n_boot, seed)
        for j, name in enumerate(list(out) + ["átlagbecslő"]):
            p = vecs[j]
            null = out[name][1] if name in out else None
            rho, m = spearman(p, y), mae(p, y)
            row = {"pontszam": TARGETS[t], "bemenet": name, "modell": "ridge" if name in out else "tanító átlag",
                   "n_alany": len(y), "n_bemenet": out[name][2] if name in out else 0, "rho": rho,
                   "rho_also": _ci(boot[:, j, 0])[0], "rho_felso": _ci(boot[:, j, 0])[1], "mae": m,
                   "mae_also": _ci(boot[:, j, 1])[0], "mae_felso": _ci(boot[:, j, 1])[1], "mae_atlagbecslo": mae(base, y),
                   "perm_p_rho": perm_p_rho(null, rho, exact) if null is not None else np.nan,
                   "perm_p_mae": perm_p_mae(null, m, exact) if null is not None else np.nan,
                   "null_rho_p95": float(np.nanpercentile(null[:, 0], 95)) if null is not None and len(null) else np.nan,
                   "n_perm": len(null) if null is not None else 0}
            rows.append(row)
            log(f"  (b) {TARGETS[t]}, {name}: ρ = {rho:.2f}, MAE = {m:.2f} (átlag: {mae(base, y):.2f})"
                + (f", perm. p = {row['perm_p_rho']:.3g}" if null is not None else ""))
        est_rows.append(s[["par", "alany", "csoport"]].assign(
            pontszam=TARGETS[t], valodi=y, becsles_ridge=out["mozgás + demográfia"][0],
            becsles_demografia=out["csak demográfia"][0], becsles_atlag=base))
    return {"b_parcialis": partial_table(subj, X), "b_eredmenyek": pd.DataFrame(rows),
            "b_becslesek": pd.concat(est_rows, ignore_index=True), "b_hiperparameterek": pd.DataFrame(hyper),
            "b_szivargas": pd.concat(leak, ignore_index=True)}, nulls


# ------------------------------------------------------------------ erőbecslés
def min_detectable_rho(n, k=1, alpha=0.05, power=0.8, spearman_var=SPEARMAN_VAR):
    """A 80%-os erővel kimutatható legkisebb |ρ| (kétoldali α; Fisher-z, a Spearman-varianciaszorzóval; k
    kontrollált változó)."""
    df = n - 3 - k
    if df <= 0:
        return np.nan
    z = (stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)) * np.sqrt(spearman_var / df)
    return float(np.tanh(z))


def power_of_rho(rho, n, k=1, alpha=0.05, spearman_var=SPEARMAN_VAR):
    df = n - 3 - k
    se = np.sqrt(spearman_var / df)
    zc = stats.norm.ppf(1 - alpha / 2)
    z = np.arctanh(rho) / se
    return float(stats.norm.sf(zc - z) + stats.norm.cdf(-zc - z))


def power_table(partial, m_bh=None):
    """Analitikus erőbecslés n = 19-re és a ténylegesen elérhető n-ekre, α = 0,05 és a BH legszigorúbb lépcsője."""
    rows = []
    ns = sorted({19, *partial["n"].dropna().astype(int).unique()})
    m = int(partial.groupby("pontszam").size().max()) if m_bh is None else m_bh
    for n in ns:
        for a, an in ((0.05, "α = 0,05"), (0.05 / m, f"α = 0,05 / {m} (BH legszigorúbb lépcső)")):
            rows.append({"n": n, "alfa": a, "alfa_leiras": an, "min_rho_80": min_detectable_rho(n, 1, a),
                         **{f"ero_rho_{str(r).replace('.', '_')}": power_of_rho(r, n, 1, a) for r in POWER_RHOS}})
    return pd.DataFrame(rows)


def _sim_chunk(Xn, cols, rhos, seeds, stage, null95):
    out = []
    for r, sd in zip(rhos, seeds):
        rng = np.random.default_rng(sd)
        j = cols[rng.integers(len(cols))]
        x = Xn[:, j].copy()
        x[~np.isfinite(x)] = np.nanmedian(x)
        x = (x - x.mean()) / x.std()
        y = r * x + np.sqrt(1 - r * r) * rng.standard_normal(len(x))
        y = 15 + 6 * y              # a HAM-D-hez hasonló skála (a ridge skálafüggetlen a célváltozóra)
        ids = np.array([f"s{i}" for i in range(len(y))])
        p, _ = nested_cv(Xn, y, ids, "ridge", stage, None, RANDOM_SEED)
        rcv = spearman(p, y)
        out.append({"valodi_rho": r, "seed": sd, "jellemzo_index": int(j), "rho_cv": rcv,
                    **{f"szignifikans_{k}": bool(np.isfinite(rcv) and rcv > v) for k, v in null95.items()}})
    return out


def power_simulation(Xs_movement_demo, movement_idx, null95, rhos=POWER_RHOS, n_sims=POWER_SIMS, n_jobs=1,
                     seed=RANDOM_SEED):
    """Szimulációs erőbecslés a (b) regressziójára: a valódi bemeneti mátrixon szintetikus célváltozó (egy véletlen
    valódi mozgásjellemző lineáris függvénye + zaj, Pearson-ρ = rhos), a LOO ridge ρ-ja a valódi permutációs null
    95. percentilise (null95: {címke: érték}) fölött → szignifikáns. A valódi pontszámokat nem használja."""
    Xn = np.asarray(Xs_movement_demo, float)
    jobs = [(r, seed + 1000 * k + i) for k, r in enumerate(rhos) for i in range(n_sims)]
    rr, ss = [j[0] for j in jobs], [j[1] for j in jobs]
    if n_jobs == 1:
        res = _sim_chunk(Xn, list(movement_idx), rr, ss, "b", null95)
    else:
        from joblib import Parallel, delayed, effective_n_jobs
        chunks = np.array_split(np.arange(len(jobs)), min(len(jobs), 4 * effective_n_jobs(n_jobs)))
        parts = Parallel(n_jobs=n_jobs)(delayed(_sim_chunk)(Xn, list(movement_idx), [rr[i] for i in c],
                                                            [ss[i] for i in c], "b", null95) for c in chunks)
        res = [x for p in parts for x in p]
    long = pd.DataFrame(res)
    agg = long.groupby("valodi_rho").agg(n_szim=("rho_cv", "size"), rho_cv_median=("rho_cv", "median"),
                                         **{f"ero_{k}": (f"szignifikans_{k}", "mean") for k in null95}).reset_index()
    return long, agg


# ------------------------------------------------------------------ minőségi mutatók
def qc_subjects(tech, qct, cam, subjects):
    """Alanyonkénti minőségi és kamera-mutatók: megbízható arány (1–4. feladat átlaga és a 2. feladat), hosszú
    kiesés aránya (1–4.), kamera-távolság (1–4., kamera_z_median_m), kameradőlés (talaj-változat)."""
    t = tech.assign(feladat=tech["feladat"].astype(str))
    t = t[t["feladat"].isin(TASKS_QC)]
    q = qct.assign(feladat=qct["feladat"].astype(str))
    q = q[q["feladat"].isin(TASKS_QC)]
    out = pd.DataFrame({"alany": list(subjects)})
    out["megbizhato_arany_1_4"] = out["alany"].map(t.groupby("alany")["megbizhato_arany"].mean())
    out["megbizhato_arany_2"] = out["alany"].map(t[t["feladat"] == "2"].groupby("alany")["megbizhato_arany"].mean())
    out["hosszu_kieses_arany_1_4"] = out["alany"].map(q.groupby("alany")["hosszu_kieses_arany"].mean())
    out["kamera_tavolsag_m_1_4"] = out["alany"].map(t.groupby("alany")["kamera_z_median_m"].mean())
    out["kameradoles_talaj_fok"] = out["alany"].map(cam.set_index("alany")["korr_bolintas_fok"])
    return out


QC_COLS = ["megbizhato_arany_1_4", "megbizhato_arany_2", "hosszu_kieses_arany_1_4", "kamera_tavolsag_m_1_4",
           "kameradoles_talaj_fok"]


def _partial_group(a, b, grp):
    """Rangokon, a csoporttal illesztett parciális korreláció."""
    a, b, grp = (np.asarray(v, float) for v in (a, b, grp))
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 8:
        return np.nan
    A = np.column_stack([np.ones(ok.sum()), grp[ok]])
    res = [v - A @ np.linalg.lstsq(A, v, rcond=None)[0] for v in (stats.rankdata(a[ok]), stats.rankdata(b[ok]))]
    return float(np.corrcoef(*res)[0, 1])


def qc_check(est, qcs, stage, rho_max=QC_RHO):
    """A becsült (és a valódi) pontszám Spearman-ρ-ja a minőségi mutatókkal. (a): mind a 38 alanyon és a csoporttal
    illesztve, a gyanú a parciális |ρ| ≥ rho_max; (b): a betegeken belül, a gyanú a |ρ| ≥ rho_max."""
    q = qcs.set_index("alany")
    rows = []
    pred_cols = [c for c in est.columns if c.startswith("becsles_") or c in ("valodi", "p_beteg")]
    for (t,), d in est.groupby(["pontszam"]):
        d = d.set_index("alany")
        grp = (d["csoport"] == "beteg").astype(float)
        for pc in pred_cols:
            for qc in QC_COLS:
                qq = d.index.map(q[qc])
                row = {"elemzes": stage, "pontszam": t, "becsles": pc, "mutato": qc,
                       "rho_mind": spearman(d[pc], qq),
                       "rho_kontroll": spearman(d.loc[grp == 0, pc], qq[(grp == 0).to_numpy()]),
                       "rho_beteg": spearman(d.loc[grp == 1, pc], qq[(grp == 1).to_numpy()]),
                       "rho_csoporttal_illesztve": _partial_group(d[pc], qq, grp)}
                key = row["rho_csoporttal_illesztve"] if stage == "a" else row["rho_beteg"]
                row["gyanu"] = bool(pc not in ("valodi", "becsles_orakulum", "becsles_atlag") and np.isfinite(key)
                                    and abs(key) >= rho_max)
                rows.append(row)
    return pd.DataFrame(rows)


def qc_flags(qc, stage, col):
    """Becslésenként: van-e minőségi gyanú (bármelyik mutatóval)."""
    d = qc[(qc["elemzes"] == stage) & (qc["becsles"] == col)]
    return d.groupby("pontszam")["gyanu"].any().to_dict()


def finalize_b(b_res, qc):
    """A (b) kategóriája a minőségi gyanúval (terv 5.5)."""
    flags = qc_flags(qc, "b", "becsles_ridge")
    flags_d = qc_flags(qc, "b", "becsles_demografia")
    r = b_res.copy()
    r["minosegi_gyanu"] = [bool((flags if b == "mozgás + demográfia" else flags_d).get(t, False))
                           if b != "átlagbecslő" else False for t, b in zip(r["pontszam"], r["bemenet"])]
    r["kategoria"] = [category_b(p, rho, m, mb, f) if b != "átlagbecslő" else "alap"
                      for p, rho, m, mb, f, b in zip(r["perm_p_rho"], r["rho"], r["mae"], r["mae_atlagbecslo"],
                                                     r["minosegi_gyanu"], r["bemenet"])]
    return r


# ------------------------------------------------------------------ (c) határesetek
def borderline(est_a, subj, border=BORDER):
    """A HAM-D 5–9-es alanyok helye a becslések rangsorában (percentilis a 38 alany között; 1 = a legnagyobb
    becslés). Leíró."""
    hamd = subj.set_index("alany")["hamd"]
    rows = []
    for (t,), d in est_a.groupby(["pontszam"]):
        d = d.set_index("alany")
        pcs = [c for c in d.columns if c.startswith("becsles_") or c == "p_beteg"]
        pct = {c: d[c].rank(pct=True) for c in pcs}
        for a in d.index[(d.index.map(hamd) >= border[0]) & (d.index.map(hamd) <= border[1])]:
            rows.append({"pontszam": t, "alany": a, "csoport": d.at[a, "csoport"], "hamd": hamd[a],
                         "valodi": d.at[a, "valodi"], **{c: d.at[a, c] for c in pcs},
                         **{f"{c}_percentilis": float(pct[c][a]) for c in pcs},
                         "kontroll_becsles_median": float(d.loc[d["csoport"] == "kontroll", "becsles_ridge"].median()),
                         "beteg_becsles_median": float(d.loc[d["csoport"] == "beteg", "becsles_ridge"].median())})
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["pontszam", "alany", "csoport", "hamd", "valodi"])


def borderline_figure(est_a, subj, path, border=BORDER):
    """Leíró ábra: a (a) ridge foldon kívüli becslése a valódi HAM-D, illetve BDI függvényében, és a csoportbecslő
    P(beteg) a HAM-D függvényében; a határesetek (HAM-D 5–9) kiemelve."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hamd = subj.set_index("alany")["hamd"]
    col = {"kontroll": "#1f77b4", "beteg": "#ff7f0e"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    panels = [("HAM-D", "becsles_ridge", "a HAM-D becslése (ridge, foldon kívül)"),
              ("BDI", "becsles_ridge", "a BDI becslése (ridge, foldon kívül)"),
              ("HAM-D", "p_beteg", "P(beteg) (csoportbecslő, foldon kívül)")]
    for ax, (t, c, ylab) in zip(axes, panels):
        d = est_a[est_a["pontszam"] == t].copy()
        d["hamd"] = d["alany"].map(hamd)
        d["hatar"] = d["hamd"].between(*border)
        xcol = "valodi" if c != "p_beteg" else "hamd"
        for g in ("kontroll", "beteg"):
            dd = d[(d["csoport"] == g) & ~d["hatar"]]
            ax.scatter(dd[xcol], dd[c], s=30, color=col[g], alpha=0.7, label=g)
            dh = d[(d["csoport"] == g) & d["hatar"]]
            ax.scatter(dh[xcol], dh[c], s=70, color=col[g], edgecolor="black", linewidth=1.5,
                       label=f"{g}, HAM-D {border[0]}–{border[1]}")
            for r in dh.itertuples():
                ax.annotate(r.alany, (getattr(r, xcol), getattr(r, c)), fontsize=7, xytext=(3, 3),
                            textcoords="offset points")
        if c != "p_beteg":
            lim = [min(d[xcol].min(), d[c].min()) - 1, max(d[xcol].max(), d[c].max()) + 1]
            ax.plot(lim, lim, color="grey", lw=0.8, ls="--")
        else:
            ax.axhline(0.5, color="grey", lw=0.8, ls="--")
        if t == "HAM-D" and c != "p_beteg" or c == "p_beteg":
            ax.axvspan(border[0] - 0.5, border[1] + 0.5, color="grey", alpha=0.12)
        ax.set_xlabel(f"valódi {'HAM-D' if c == 'p_beteg' else t}")
        ax.set_ylabel(ylab)
    axes[0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Határesetek (HAM-D 5–9) – feltáró, leíró ábra; következtetés nélkül", fontsize=10)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    fig.savefig(Path(path).with_suffix(".pdf"))
    plt.close(fig)
