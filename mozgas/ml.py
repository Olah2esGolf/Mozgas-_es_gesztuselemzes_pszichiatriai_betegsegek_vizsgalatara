"""Gépi tanulás: az elsődleges elemzés és a kiegészítő elemzés (outputs/ml/).

A TERV ELEMZÉSE (run_ml; a scripts/csoport_osszevetes.py és a run_all hívja → outputs/stats/ml_*.csv):
- Egység: az alany, a teljes párcsoportokban (az egycsoportos párcsoport kimarad). Bemenet: az elsődleges jellemzők
  alanyszintű értékei, ugyanazokkal a kizárásokkal, mint a statisztikában (osszevetes.select_values).
  Minőségi és technikai változó nem bemenet.
- Modellek (MODELS):
  - L2 logisztikus regresszió (elsődleges);
  - lineáris SVM és random forest (támogató);
  - MLP (feltáró).

  A pótlás (medián), a standardizálás és a hiperparaméter-választás a külső tanító foldon belül történik.
- Keresztvalidáció: a külső kör leave-one-pair-group-out. A belső kör 4 részes, párcsoportokra csoportosított
  felosztás rögzített maggal, a belső foldok átlagos AUC-jával; holtversenynél a rácsban előbb álló (egyszerűbb)
  beállítás nyer.
- Metrikák:
  - AUC a foldon kívüli pontszámokon;
  - kiegyensúlyozott pontosság (küszöb: 0,5, az SVM-nél 0);
  - a párcsoporton belüli helyes sorrend aránya;
  - 95%-os bootstrap-intervallum (párcsoportok, 2000 ismétlés, a rögzített pontszámokon);
  - permutációs teszt: címkecsere párcsoporton belül, a teljes beágyazott keresztvalidáció újrafut.
- Összehasonlítási alap: a csak-minőség modell (bias.QC_FEATURES a 2. és a 3. feladatban; nyers és
  körülményekre illesztett). Az alap a kettő közül a nagyobb AUC-jú; ΔAUC páros bootstrappal.
- Érzékenység:
  - É-ML1: a jellemzők a saját feladatuk technikai kovariánsaira illesztve, a tanító foldon (címke nélkül);
  - É-ML2: a 13 jellemzős változat.
- Permutációs teszt: a négy fő mozgásmodellnél; a csak-minőség alapoknál és az É-ML1/2-nél csak az
  elsődleges modellnél (a random forest permutációja a futásidő zöme).

KIEGÉSZÍTŐ ELEMZÉS (run_extended; scripts/gepi_tanulas.py → outputs/ml/). Modellek: L2 logisztikus regresszió, lineáris SVM, random
forest (EXT_MODELS), a terv rácsaival és beágyazott keresztvalidációjával.
- A: a terv modellje újra, bővített metrikákkal (érzékenység, specificitás, foldonkénti szórás, ROC, ismételt
  véletlenszám-mag), kóddal ellenőrzött felosztással (split_check) és szivárgás-próbával (leakage_check).
  Érzékenység: az egycsoportos párcsoport alanyával (A1), az előre dőlés két jellemzője nélkül (A2), a négy kameradőlés-gyanús jellemző
  nélkül (A3).
- B: a 10 elsődleges jellemző minden feladatban (alanyonként egy sor, feladatonkénti oszlopok). A hiányzó feladatot
  a tanító foldon számolt medián pótolja, és feladatonként egy hiányjelző oszlop kerül mellé (TaskImputer). A
  kizárás a terv K1/K3 szabálya, a K6 egyensúly-szabály minden feladatra kiterjesztve (extended_values), hogy a hiány
  ne legyen csoportfüggő minőségi jel. Érzékenység: hiányjelző nélkül (B1), az előre dőlés nélkül (B2).
- C: feladatonkénti modellek (1–5.; az 1. feladat a K3 nélkül is), mindegyik a saját feladatának csak-minőség
  alapjával, ugyanazokon az alanyokon.
- Összehasonlítási alapok: párcsoporton belüli permutáció (N_PERM) és a csak-minőség modell (nyers és illesztett;
  a nagyobb AUC-jú a mérce), ΔAUC páros bootstrappal. A permutáció a fő modelleknél (A, B) mindhárom modellre,
  máshol a logisztikus regresszióra és az SVM-re fut (a random forest permutációja ~4 óra).
- Értelmezés: standardizált együtthatók (foldok átlaga és szórása) és permutációs fontosság (egyes jellemzők,
  feladatok és jellemzőcsaládok együtt keverve), összevetve a statisztikai csoport-összevetés (outputs/stats)
  eredményeivel.
"""
import hashlib
import itertools
import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import bias, io
from .config import RANDOM_SEED

N_PERM = 1000
N_BOOT = 2000
INNER_K = 4
N_IMPORTANCE = 10           # a permutációs fontosság ismétlései (leíró)
RF_TREES = 300
MLP_HIDDEN = (8,)
QC_TASKS = ("2", "3")
COV_COLS = ("kamera_z_m", "tajolas_fok", "megbizhato_arany")
LOW_RES = "1280x720"
# a rácsok a legegyszerűbbtől a legösszetettebbig (holtversenynél az előbb álló nyer)
MODELS = {
    "logreg": {"nev": "L2 logisztikus regresszió", "szerep": "elsődleges",
               "racs": [{"C": c} for c in (0.01, 0.1, 1.0, 10.0)]},
    "svm": {"nev": "lineáris SVM", "szerep": "támogató", "racs": [{"C": c} for c in (0.001, 0.01, 0.1, 1.0)]},
    "rf": {"nev": "random forest", "szerep": "támogató",
           "racs": [{"max_depth": d, "min_samples_leaf": leaf} for d in (3, None) for leaf in (5, 3, 1)]},
    "mlp": {"nev": "neurális háló (MLP)", "szerep": "feltáró", "racs": [{"alpha": a} for a in (10.0, 1.0, 0.1)]},
}
MODEL_ORDER = ("logreg", "svm", "rf", "mlp")
THRESHOLD = {"svm": 0.0}            # a többi modellnél 0,5 (valószínűség)
ALPHA = 0.05

# kiegészítő elemzés (run_extended)
EXT_MODELS = ("logreg", "svm", "rf")
TASKS_ALL = ("1", "2", "3", "4", "5")     # a sitting kimarad
MIN_OBSERVED = 0.25         # B: az oszlop csak akkor bemenet, ha a tanító fold alanyainak legalább negyedénél van értéke
N_IMPORTANCE_EXT = 30       # a permutációs fontosság ismétlései a kiegészítő elemzésben
N_SEEDS = 10                # ismételt futás ennyi véletlenszám-maggal (a modellillesztés változékonysága)
SEED_STEP = 100
TASK_SEP = " @"             # a feladatonkénti oszlopnév: 'jellemző | ízületcsoport @feladat'
FORWARD_LEAN = ("torzs_elore_fok | törzs", "fej_elore_fok | fej")
CAMERA_SUSPECT = FORWARD_LEAN + ("torzs_oldal_szoras_fok | törzs", "vall_aszimmetria_szoras_cm | törzs")
CACHE_VERSION = 1           # a permutációs null gyorsítótárának kulcsa (a CV-kód változásakor növelendő)


# ------------------------------------------------------------------ modellek
class Residualizer(BaseEstimator, TransformerMixin):
    """A jellemzők illesztése kovariánsokra (legkisebb négyzetek, címke nélkül), a tanító adaton illesztve.

    groups: [(jellemző-oszlopok, kovariáns-oszlopok)]; a kimenetből a kovariáns-oszlopok kimaradnak."""

    def __init__(self, groups=()):
        self.groups = groups

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.coef_ = []
        for f_idx, c_idx in self.groups:
            Z = np.column_stack([np.ones(len(X)), X[:, list(c_idx)]])
            self.coef_.append(np.linalg.lstsq(Z, X[:, list(f_idx)], rcond=None)[0])
        covs = {c for _, cs in self.groups for c in cs}
        self.keep_ = [i for i in range(X.shape[1]) if i not in covs]
        return self

    def transform(self, X):
        X = np.array(X, float, copy=True)
        for (f_idx, c_idx), b in zip(self.groups, self.coef_):
            Z = np.column_stack([np.ones(len(X)), X[:, list(c_idx)]])
            X[:, list(f_idx)] = X[:, list(f_idx)] - Z @ b
        return X[:, self.keep_]


class TaskImputer(BaseEstimator, TransformerMixin):
    """Medián-pótlás feladatonkénti hiányjelzővel; mindent a tanító adaton illeszt (kiegészítő elemzés, B).

    blocks: [(feladat, oszlopindexek)]; names: a bemeneti oszlopnevek.
    - Egy oszlop csak akkor marad, ha a tanító sorok legalább min_observed hányadában van értéke (az 1. feladat a K3
      után szinte üres: abból nincs mit pótolni).
    - A hiányzó értéket a tanító sorok mediánja pótolja.
    - indicator: feladatonként egy 0/1 oszlop (1: az alanynál a feladat valamelyik megtartott értéke hiányzik); csak
      akkor kerül be, ha a tanító adaton nem állandó.
    A kimeneti oszlopnevek: names_out_."""

    def __init__(self, blocks=(), names=(), indicator=True, min_observed=MIN_OBSERVED):
        self.blocks = blocks
        self.names = names
        self.indicator = indicator
        self.min_observed = min_observed

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        obs = np.isfinite(X).mean(axis=0) if len(X) else np.zeros(X.shape[1])
        self.keep_ = np.flatnonzero((obs > 0) & (obs >= self.min_observed - 1e-12))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            self.medians_ = np.nanmedian(X[:, self.keep_], axis=0) if len(self.keep_) else np.zeros(0)
        kept = set(int(j) for j in self.keep_)
        self.indicators_ = []
        if self.indicator:
            for name, idx in self.blocks:
                cols = [int(j) for j in idx if int(j) in kept]
                if not cols:
                    continue
                miss = ~np.isfinite(X[:, cols]).all(axis=1)
                if 0 < miss.sum() < len(miss):
                    self.indicators_.append((str(name), cols))
        names = list(self.names) if len(self.names) else [f"x{j}" for j in range(X.shape[1])]
        self.names_out_ = [names[j] for j in self.keep_] + [f"hiányzik: {n}. feladat" for n, _ in self.indicators_]
        return self

    def transform(self, X):
        X = np.asarray(X, float)
        Z = X[:, self.keep_].copy()
        miss = ~np.isfinite(Z)
        if miss.any():
            Z[miss] = self.medians_[np.nonzero(miss)[1]]
        ind = [(~np.isfinite(X[:, c]).all(axis=1)).astype(float) for _, c in self.indicators_]
        return np.column_stack([Z, *ind]) if ind else Z


def make_model(model, params, seed=RANDOM_SEED, resid=None, imputer=None):
    """Pipeline: pótlás (alap: medián; imputer: pl. TaskImputer) → (kovariánsokra illesztés) → standardizálás →
    modell. Minden lépés a tanító adaton illesztődik (a Pipeline.fit a tanító sorokat kapja)."""
    if model == "logreg":
        est = LogisticRegression(C=params["C"], class_weight="balanced", max_iter=5000)
    elif model == "svm":
        est = SVC(kernel="linear", C=params["C"], class_weight="balanced")
    elif model == "rf":
        est = RandomForestClassifier(n_estimators=RF_TREES, max_features="sqrt", class_weight="balanced",
                                     random_state=seed, **params)
    elif model == "mlp":
        est = MLPClassifier(hidden_layer_sizes=MLP_HIDDEN, alpha=params["alpha"], solver="lbfgs", max_iter=2000,
                            random_state=seed)
    else:
        raise ValueError(f"ismeretlen modell: {model}")
    steps = [("potlas", clone(imputer) if imputer is not None
              else SimpleImputer(strategy="median", keep_empty_features=True))]
    if resid:
        steps.append(("illesztes", Residualizer(resid)))
    steps += [("std", StandardScaler()), ("modell", est)]
    return Pipeline(steps)


def score(est, X, model):
    # SVM: döntési függvény; a többi: a beteg osztály valószínűsége
    return est.decision_function(X) if model == "svm" else est.predict_proba(X)[:, 1]


def _fit(model, params, seed, resid, X, y, imputer=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return make_model(model, params, seed, resid, imputer).fit(X, y)


# ------------------------------------------------------------------ metrikák
def auc(y, s):
    """AUC rangokból (kötésnél átlagrang; azonos a roc_auc_score-ral)."""
    y = np.asarray(y)
    r = stats.rankdata(s)
    n1 = y.sum()
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def metrics(y, s, groups, thr, full=False):
    """(AUC, kiegyensúlyozott pontosság a thr küszöbnél, a párcsoporton belüli helyes sorrend aránya); full: ezek után
    az érzékenység (a betegek helyes aránya) és a specificitás (a kontrollok helyes aránya) is.
    A helyes sorrend: a párcsoporton belüli (beteg, kontroll) alanypárok közül hányban nagyobb a beteg pontszáma
    (egyenlőség: 0,5)."""
    y, s, groups = np.asarray(y), np.asarray(s, float), np.asarray(groups)
    pred = (s >= thr).astype(int)
    sens = pred[y == 1].mean()
    spec = (1 - pred[y == 0]).mean()
    bacc = 0.5 * (sens + spec)
    within = []
    for g in np.unique(groups):
        m = groups == g
        d = s[m & (y == 1)][:, None] - s[m & (y == 0)][None, :]
        within.append(((np.sign(d) + 1) / 2).ravel())
    within = np.concatenate(within) if within else np.array([])
    out = (auc(y, s), float(bacc), float(within.mean()) if len(within) else np.nan)
    return out + (float(sens), float(spec)) if full else out


def _sorted_groups(groups):
    return sorted({str(g) for g in groups}, key=io.natural_key)


def bootstrap_metrics(y, scores, groups, thresholds, n_boot=N_BOOT, seed=RANDOM_SEED):
    """A párcsoportokat (minden alanyukkal) visszatevéssel mintavételezve a metrikák eloszlása, a rögzített
    foldon kívüli pontszámokon; több pontszám-vektornál UGYANAZOKKAL a mintákkal (páros bootstrap).
    Visszaad: [n_boot, len(scores), 5] (AUC, kiegyensúlyozott pontosság, helyes sorrend, érzékenység,
    specificitás)."""
    y = np.asarray(y)
    groups = np.asarray(groups).astype(str)
    uniq = _sorted_groups(groups)
    members = [np.flatnonzero(groups == g) for g in uniq]
    rng = np.random.default_rng(seed)
    out = np.full((n_boot, len(scores), 5), np.nan)
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        for b in range(n_boot):
            pick = rng.integers(0, len(uniq), len(uniq))
            idx = np.concatenate([members[i] for i in pick])
            gid = np.concatenate([np.full(len(members[i]), k) for k, i in enumerate(pick)])
            if y[idx].min() == y[idx].max():
                continue                    # egyosztályú minta (csak egycsoportos párcsoportnál fordulhat elő)
            for j, (s, thr) in enumerate(zip(scores, thresholds)):
                out[b, j] = metrics(y[idx], np.asarray(s)[idx], gid, thr, full=True)
    return out


def fold_metrics(y, s, groups, thr):
    """Foldonkénti (párcsoportonkénti) metrikák a foldon kívüli pontszámokon. Egy foldban 2–4 alany van, ezért az
    AUC itt a párcsoporton belüli helyes sorrend (1 + 1-nél 0, 0,5 vagy 1); egyosztályú foldban az AUC
    és a kiegyensúlyozott pontosság nem értelmezett (NaN). Leíró: a bizonytalanságot a bootstrap adja."""
    y, s, groups = np.asarray(y), np.asarray(s, float), np.asarray(groups).astype(str)
    rows = []
    for g in _sorted_groups(groups):
        m = groups == g
        yy, ss = y[m], s[m]
        pred = (ss >= thr).astype(int)
        two = 0 < yy.sum() < len(yy)
        rows.append({"teszt_par": g, "n_alany": int(m.sum()), "n_beteg": int(yy.sum()),
                     "n_kontroll": int(len(yy) - yy.sum()), "auc": auc(yy, ss) if two else np.nan,
                     "kiegyensulyozott_pontossag": (float(0.5 * (pred[yy == 1].mean() + (1 - pred[yy == 0]).mean()))
                                                    if two else np.nan),
                     "pontossag": float((pred == yy).mean())})
    return pd.DataFrame(rows)


def roc_points(y, s):
    """A ROC-görbe pontjai az összegyűjtött foldon kívüli pontszámokból."""
    fpr, tpr, thr = roc_curve(np.asarray(y), np.asarray(s, float), drop_intermediate=False)
    return pd.DataFrame({"fpr": fpr, "tpr": tpr, "kuszob": thr})


def evaluate(y, scores, groups, model, n_boot=N_BOOT, seed=RANDOM_SEED):
    """A metrikák (AUC, kiegyensúlyozott pontosság, helyes sorrend, érzékenység, specificitás) az összegyűjtött
    foldon kívüli pontszámokon, 95%-os bootstrap-intervallummal, és foldonként (átlag, szórás)."""
    thr = THRESHOLD.get(model, 0.5)
    a, bacc, within, sens, spec = metrics(y, scores, groups, thr, full=True)
    boot = bootstrap_metrics(y, [scores], groups, [thr], n_boot, seed)[:, 0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ci = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    folds = fold_metrics(y, scores, groups, thr)
    out = {"auc": a, "kiegyensulyozott_pontossag": bacc, "paros_helyes_arany": within, "erzekenyseg": sens,
           "specificitas": spec, "auc_also": ci[0, 0], "auc_felso": ci[1, 0], "kp_also": ci[0, 1], "kp_felso": ci[1, 1],
           "ph_also": ci[0, 2], "ph_felso": ci[1, 2], "erz_also": ci[0, 3], "erz_felso": ci[1, 3],
           "spec_also": ci[0, 4], "spec_felso": ci[1, 4], "kuszob": thr, "folds": folds}
    for c, key in (("auc", "hajtas_auc"), ("kiegyensulyozott_pontossag", "hajtas_kp"), ("pontossag", "hajtas_pontossag")):
        v = folds[c].dropna()
        out[f"{key}_atlag"] = float(v.mean()) if len(v) else np.nan
        out[f"{key}_szoras"] = float(v.std(ddof=1)) if len(v) > 1 else np.nan
    return out


# ------------------------------------------------------------------ beágyazott keresztvalidáció
def inner_folds(groups, k=INNER_K, seed=RANDOM_SEED):
    """A belső kör: a párcsoportok rögzített maggal k részre osztva (maszkok a sorokra)."""
    groups = np.asarray(groups).astype(str)
    uniq = np.array(_sorted_groups(groups))
    parts = np.array_split(uniq[np.random.default_rng(seed).permutation(len(uniq))], min(k, len(uniq)))
    return [np.isin(groups, p) for p in parts]


def select_params(model, X, y, groups, seed=RANDOM_SEED, resid=None, imputer=None):
    """A rácsból a belső foldok átlagos AUC-ja szerinti legjobb (holtversenynél az előbb álló). Visszaad:
    (index, belső AUC)."""
    grid = MODELS[model]["racs"]
    if len(grid) == 1:
        return 0, np.nan
    folds = inner_folds(groups, INNER_K, seed)
    best, best_auc = 0, -np.inf
    for i, params in enumerate(grid):
        aucs = []
        for test in folds:
            tr = ~test
            if y[tr].min() == y[tr].max() or y[test].min() == y[test].max():
                continue
            est = _fit(model, params, seed, resid, X[tr], y[tr], imputer)
            aucs.append(auc(y[test], score(est, X[test], model)))
        a = float(np.mean(aucs)) if aucs else -np.inf
        if a > best_auc + 1e-12:
            best, best_auc = i, a
    return best, best_auc


def outer_fold(X, y, groups, k, g, model, seed=RANDOM_SEED, resid=None, imputer=None):
    """A külső kör k-adik foldja: a g párcsoport a teszt; a belső kör (mag: seed + k) csak a tanító párcsoportokon
    választ beállítást, majd a modell a teljes tanító részen tanul. Visszaad: (teszt maszk, teszt pontszámok,
    a választott beállítás, a tanított modell)."""
    groups = np.asarray(groups).astype(str)
    test = groups == g
    tr = ~test
    i, a = select_params(model, X[tr], y[tr], groups[tr], seed + k, resid, imputer)
    params = MODELS[model]["racs"][i]
    est = _fit(model, params, seed, resid, X[tr], y[tr], imputer)
    return test, score(est, X[test], model), {"teszt_par": g, "parameterek": json.dumps(params), "belso_auc": a}, est


def nested_cv(X, y, groups, model, seed=RANDOM_SEED, resid=None, keep=False, imputer=None):
    """Külső kör: leave-one-pair-group-out; minden foldban belső hiperparaméter-választás a tanító párcsoportokon.
    Visszaad: (foldon kívüli pontszámok, foldonként a választott beállítás, [(teszt maszk, modell)] ha keep)."""
    groups = np.asarray(groups).astype(str)
    scores = np.full(len(y), np.nan)
    chosen, fitted = [], []
    for k, g in enumerate(_sorted_groups(groups)):
        test, s, ch, est = outer_fold(X, y, groups, k, g, model, seed, resid, imputer)
        scores[test] = s
        chosen.append(ch)
        if keep:
            fitted.append((test, est))
    return scores, chosen, fitted


# ------------------------------------------------------------------ permutációs teszt
def permutation_labels(y, groups, n_perm=N_PERM, seed=RANDOM_SEED):
    """Címkecsere párcsoporton belül, a csoportlétszám megtartásával (1 + 1: csere, 2 + 2: 6 kiosztás). Ha a
    lehetséges kiosztások száma ≤ n_perm, mindet felsoroljuk (egzakt). Visszaad: (címkék [n, alany], egzakt)."""
    groups = np.asarray(groups).astype(str)
    members = [np.flatnonzero(groups == g) for g in _sorted_groups(groups)]
    options = [list(itertools.combinations(m, int(y[m].sum()))) for m in members]
    if math.prod(len(o) for o in options) <= n_perm:
        draws, exact = list(itertools.product(*options)), True
    else:
        u = np.random.default_rng(seed).random((n_perm, len(options)))
        draws, exact = [[o[int(v * len(o))] for o, v in zip(options, row)] for row in u], False
    labels = np.zeros((len(draws), len(y)), int)
    for i, d in enumerate(draws):
        for sick in d:
            labels[i, list(sick)] = 1
    return labels, exact


def _null_chunk(X, labels, groups, model, seed, resid, imputer=None):
    return [auc(yy, nested_cv(X, yy, groups, model, seed, resid, imputer=imputer)[0]) for yy in labels]


def permutation_null(X, labels, groups, model, seed=RANDOM_SEED, resid=None, n_jobs=1, imputer=None):
    """A permutációs null-eloszlás (a teljes beágyazott keresztvalidáció minden kiosztásra). A kiosztások
    előre rögzítettek, így az eredmény nem függ a szálak számától."""
    if n_jobs == 1 or len(labels) < 2:
        return np.array(_null_chunk(X, labels, groups, model, seed, resid, imputer))
    from joblib import Parallel, delayed, effective_n_jobs
    chunks = np.array_split(np.arange(len(labels)), min(len(labels), 4 * effective_n_jobs(n_jobs)))
    parts = Parallel(n_jobs=n_jobs)(delayed(_null_chunk)(X, labels[idx], groups, model, seed, resid, imputer)
                                    for idx in chunks)
    return np.array([a for part in parts for a in part])


def perm_p(null, observed, exact):
    if not len(null):
        return np.nan
    hits = np.sum(null >= observed - 1e-12)
    return float(hits / len(null)) if exact else float((1 + hits) / (1 + len(null)))


# ------------------------------------------------------------------ egy elemzés
def analyze(X, y, groups, model, seed=RANDOM_SEED, resid=None, n_perm=0, n_boot=N_BOOT, n_jobs=1, keep=False,
            imputer=None):
    """Beágyazott keresztvalidáció, metrikák, bootstrap-intervallum és (n_perm > 0) permutációs teszt."""
    t0 = time.perf_counter()
    scores, chosen, fitted = nested_cv(X, y, groups, model, seed, resid, keep, imputer)
    ev = evaluate(y, scores, groups, model, n_boot, seed)
    null, exact = np.array([]), False
    if n_perm:
        labels, exact = permutation_labels(y, groups, n_perm, seed)
        null = permutation_null(X, labels, groups, model, seed, resid, n_jobs, imputer)
    return {**ev, "scores": scores, "chosen": chosen, "fitted": fitted, "null": null, "perm_egzakt": exact,
            "perm_p": perm_p(null, ev["auc"], exact), "ido_s": time.perf_counter() - t0}


def importance(fitted, X, y, names, model, observed, n_rep=N_IMPORTANCE, seed=RANDOM_SEED):
    """Leíró fontosság: a bemenet összes alany közti keverése után a foldmodellekkel újraszámolt, foldon kívüli
    AUC csökkenése (n_rep ismétlés átlaga és szórása); a lineáris modelleknél a standardizált együtthatók
    foldok közti átlaga és szórása is."""
    rng = np.random.default_rng(seed)
    rows = []
    coefs = (np.array([est[-1].coef_.ravel() for _, est in fitted]) if model in ("logreg", "svm") else None)
    for j, name in enumerate(names):
        drops = []
        for _ in range(n_rep):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            s = np.full(len(y), np.nan)
            for test, est in fitted:
                s[test] = score(est, Xp[test], model)
            drops.append(observed - auc(y, s))
        row = {"modell": model, "bemenet": name, "auc_csokkenes_atlag": float(np.mean(drops)),
               "auc_csokkenes_szoras": float(np.std(drops))}
        if coefs is not None:
            row.update({"egyutthato_std_atlag": float(coefs[:, j].mean()),
                        "egyutthato_std_szoras": float(coefs[:, j].std())})
        rows.append(row)
    return rows


# ------------------------------------------------------------------ bemenetek
def subject_frame(rec, complete_only=True):
    """Az alanyok (par, alany, csoport) rögzített sorrendben; complete_only: csak a teljes párcsoportokból (az egycsoportos
    párcsoport kimarad)."""
    s = rec[["par", "alany", "csoport"]].drop_duplicates()
    if complete_only:
        complete = set(io.complete_pair_groups(s.rename(columns={"par": "pair_group"}).to_dict("records")))
        s = s[s["par"].isin(complete)]
    order = sorted(range(len(s)), key=lambda i: (io.natural_key(s["par"].iloc[i]), s["csoport"].iloc[i],
                                                 io.natural_key(s["alany"].iloc[i])))
    return s.iloc[order].reset_index(drop=True)


def _wide(vals, subjects, cols):
    # alany × oszlop mátrix (a hiányzó érték NaN; a tanító foldon pótolva)
    w = vals.pivot_table(index="alany", columns="mutato", values="ertek", aggfunc="median")
    return w.reindex(index=subjects["alany"], columns=list(cols)).to_numpy(float)


def movement_matrix(vals, subjects, plan, families=("elsődleges",)):
    """Alany × jellemző mátrix (a plan sorrendjében); a hiányzó érték NaN (a tanító foldon pótolva)."""
    cols = list(plan.loc[plan["csalad"].isin(families), "mutato"])
    return _wide(vals, subjects, cols), cols


def covariate_matrix(rec, subjects, plan, families=("elsődleges",)):
    """É-ML1: a jellemzők saját feladatának technikai kovariánsai (távolság, tájolás, megbízható arány,
    1280×720-as felbontás), alanyonként. Visszaad: (mátrix, oszlopnevek, {feladat: oszlopindexek})."""
    tasks = sorted(plan.loc[plan["csalad"].isin(families), "feladat"].unique(), key=io.natural_key)
    r = rec.drop_duplicates(["alany", "feladat"]).set_index(["alany", "feladat"])
    cols, names, by_task = [], [], {}
    for t in tasks:
        by_task[t] = []
        for c in (*COV_COLS, "kep_meret"):
            v = [r[c].get((a, t), np.nan) for a in subjects["alany"]]
            if c == "kep_meret":
                v = [float(x == LOW_RES) if isinstance(x, str) else np.nan for x in v]
            by_task[t].append(len(names))
            cols.append(np.asarray(v, float))
            names.append(f"{'kep_' + LOW_RES if c == 'kep_meret' else c}|{t}")
    return np.column_stack(cols), names, by_task


def qc_matrix(windows, subjects, variant="nyers", tasks=QC_TASKS, features=tuple(bias.QC_FEATURES)):
    """A csak-minőség modell bemenete: a QC-mutatók felvétel-szintű értékei (bias.recording_level) a megadott
    feladatokban, alanyonként és feladatonként egy-egy oszlop; 'illesztett': bias.residualize (címke nélkül)."""
    w = windows.assign(feladat=windows["feladat"].astype(str))
    w = w[w["feladat"].isin(tasks)]
    features = [f for f in features if f in w]
    rec = bias.recording_level(w, features)
    if variant == "illesztett":
        rec = bias.residualize(rec, features)
    wide = rec.pivot_table(index="alany", columns="feladat", values=features, aggfunc="mean")
    cols = [(f, t) for f in features for t in tasks]
    wide = wide.reindex(index=subjects["alany"], columns=pd.MultiIndex.from_tuples(cols))
    return wide.to_numpy(float), [f"{f}|{t}" for f, t in cols]


# ------------------------------------------------------------------ a terv gépi tanulása egy hívással
def _result_row(res, model, bemenet, valtozat, n_inputs, n_perm_req, subjects):
    null = res["null"]
    return {"bemenet": bemenet, "valtozat": valtozat, "modell": model, "modell_nev": MODELS[model]["nev"],
            "szerep": MODELS[model]["szerep"], "n_alany": len(subjects), "n_par": subjects["par"].nunique(),
            "n_bemenet": n_inputs, "auc": res["auc"], "auc_also": res["auc_also"], "auc_felso": res["auc_felso"],
            "kiegyensulyozott_pontossag": res["kiegyensulyozott_pontossag"], "kp_also": res["kp_also"],
            "kp_felso": res["kp_felso"], "paros_helyes_arany": res["paros_helyes_arany"], "ph_also": res["ph_also"],
            "ph_felso": res["ph_felso"], "erzekenyseg": res["erzekenyseg"], "erz_also": res["erz_also"],
            "erz_felso": res["erz_felso"], "specificitas": res["specificitas"], "spec_also": res["spec_also"],
            "spec_felso": res["spec_felso"], "kuszob": res["kuszob"], "perm_p": res["perm_p"],
            "perm_egzakt": res["perm_egzakt"], "n_perm": len(null) if n_perm_req else 0,
            "null_auc_median": float(np.median(null)) if len(null) else np.nan,
            "null_auc_p95": float(np.percentile(null, 95)) if len(null) else np.nan, "ido_s": res["ido_s"]}


def ml_category(perm_pvalue, delta_lo):
    """A terv 5.2 szakasza: érdemi (perm. p < 0,05 és a ΔAUC intervalluma 0 fölött), jelzésértékű (perm. p < 0,05,
    de a ΔAUC intervalluma tartalmazza a 0-t), különben nem eredmény."""
    if not (np.isfinite(perm_pvalue) and perm_pvalue < ALPHA):
        return "nem eredmény"
    return "érdemi" if np.isfinite(delta_lo) and delta_lo > 0 else "jelzésértékű"


def run_ml(vals, rec, plan, windows, n_perm=N_PERM, n_boot=N_BOOT, n_jobs=1, min_pairs=bias.MIN_PAIRS,
           seed=RANDOM_SEED, models=MODEL_ORDER, log=print):
    """A terv gépi tanulási elemzései. vals: az elsődleges változat felvétel-szintű értékei
    (osszevetes.select_values); rec: a terv összes felvétel-szintű sora (a kovariánsokhoz és az alanylistához);
    windows: a becslő-ellenőrzés ablakai (a csak-minőség modellhez; None esetén az alap kimarad).
    Visszaad: {ml_eredmenyek, ml_osszevetes, ml_alanyok, ml_null, ml_hiperparameterek, ml_fontossag,
    ml_felosztas}."""
    subjects = subject_frame(rec)
    bias.check_pairs(subjects, min_pairs)
    y = (subjects["csoport"] == "beteg").to_numpy(int)
    groups = subjects["par"].astype(str).to_numpy()
    X_main, names_main = movement_matrix(vals, subjects, plan, ("elsődleges",))
    X_all, names_all = movement_matrix(vals, subjects, plan, ("elsődleges", "másodlagos"))
    C, c_names, by_task = covariate_matrix(rec, subjects, plan, ("elsődleges",))
    feat_task = plan.set_index("mutato")["feladat"]
    resid = [([j for j, n in enumerate(names_main) if feat_task[n] == t], [len(names_main) + i for i in idx])
             for t, idx in by_task.items()]
    resid = [g for g in resid if g[0]]
    X_resid = np.hstack([X_main, C])
    specs = [("mozgás", "fő", m, X_main, None, names_main, n_perm) for m in models]
    if windows is not None:
        for variant in ("nyers", "illesztett"):
            Xq, _ = qc_matrix(windows, subjects, variant)
            specs += [("csak-minőség", variant, m, Xq, None, None, n_perm if m == "logreg" else 0) for m in models]
    specs += [("mozgás", "É-ML1: technikai kovariánsokra illesztve", m, X_resid, resid, None,
               n_perm if m == "logreg" else 0) for m in models]
    specs += [("mozgás", "É-ML2: 13 jellemző", m, X_all, None, None, n_perm if m == "logreg" else 0) for m in models]

    rows, subj_rows, nulls, hyper, imp, results = [], [], [], [], [], {}
    for bemenet, valtozat, model, X, rs, names, np_ in specs:
        res = analyze(X, y, groups, model, seed, rs, np_, n_boot, n_jobs, keep=names is not None)
        results[(bemenet, valtozat, model)] = res
        base = {"bemenet": bemenet, "valtozat": valtozat, "modell": model}
        rows.append(_result_row(res, model, bemenet, valtozat, X.shape[1] - (C.shape[1] if rs else 0), np_, subjects))
        subj_rows.append(subjects.assign(**base, pontszam=res["scores"]))
        if len(res["null"]):
            nulls.append(pd.DataFrame({**base, "null_auc": res["null"]}))
        hyper += [{**base, **c} for c in res["chosen"]]
        if names is not None:
            imp += [{**base, **r} for r in importance(res["fitted"], X, y, names, model, res["auc"], seed=seed)]
        log(f"  ML: {bemenet}, {valtozat}, {MODELS[model]['nev']}: AUC {res['auc']:.2f}"
            + (f", perm. p = {res['perm_p']:.3g}" if np_ else "") + f" ({res['ido_s']:.0f} s)")

    comp = []
    for m in models:
        main = results[("mozgás", "fő", m)]
        qcs = [(v, results[("csak-minőség", v, m)]) for v in ("nyers", "illesztett")
               if ("csak-minőség", v, m) in results]
        row = {"modell": m, "modell_nev": MODELS[m]["nev"], "szerep": MODELS[m]["szerep"], "auc_mozgas": main["auc"],
               "auc_also": main["auc_also"], "auc_felso": main["auc_felso"], "perm_p": main["perm_p"]}
        if qcs:
            v, best = max(qcs, key=lambda x: x[1]["auc"])
            thr = THRESHOLD.get(m, 0.5)
            boot = bootstrap_metrics(y, [main["scores"], best["scores"]], groups, [thr, thr], n_boot, seed)
            delta = boot[:, 0, 0] - boot[:, 1, 0]
            lo, hi = np.percentile(delta, [2.5, 97.5])
            row.update({"auc_minoseg": best["auc"], "minoseg_valtozat": v, "delta_auc": main["auc"] - best["auc"],
                        "delta_also": float(lo), "delta_felso": float(hi)})
        else:
            row.update({"auc_minoseg": np.nan, "minoseg_valtozat": "nincs", "delta_auc": np.nan,
                        "delta_also": np.nan, "delta_felso": np.nan})
        row["kategoria"] = ml_category(row["perm_p"], row["delta_also"])
        row["ertelmezes"] = {"elsődleges": "a terv 5.2 kategóriája",
                             "támogató": "csak támogató: az elsődleges modell nélkül feltáró megfigyelés",
                             "feltáró": "feltáró: nem alapja következtetésnek"}[MODELS[m]["szerep"]]
        if np.isfinite(row["auc_mozgas"]) and row["auc_mozgas"] < 0.5:
            row["ertelmezes"] += "; a 0,5 alatti AUC nem fordított előrejelzés"
        comp.append(row)
    cat = lambda x: pd.concat(x, ignore_index=True) if x else pd.DataFrame()   # noqa: E731
    return {"ml_eredmenyek": pd.DataFrame(rows), "ml_osszevetes": pd.DataFrame(comp), "ml_alanyok": cat(subj_rows),
            "ml_null": cat(nulls), "ml_hiperparameterek": pd.DataFrame(hyper), "ml_fontossag": pd.DataFrame(imp),
            "ml_felosztas": bias.lopo_split_table(groups, subjects["alany"])}


# ================================================================== kiegészítő elemzés (outputs/ml)
# ------------------------------------------------------------------ ellenőrzések
def split_check(groups, subjects, labels=None, k=INNER_K, seed=RANDOM_SEED):
    """A beágyazott felosztás ellenőrzése kóddal, pontosan úgy, ahogy a nested_cv felosztja az adatot:
    - külső kör: minden párcsoport pontosan egyszer teszt, minden alany pontosan egyszer teszt, és a teszt
      párcsoport egyetlen alanya sincs a tanító részben (párcsoport- és alany-átfedés: 0);
    - belső kör (foldonként a seed + k maggal): a belső részek a külső tanító párcsoportok partíciói, a külső teszt
      párcsoport nincs bennük, és a belső teszt és tanító rész párcsoportjai és alanyai sem fedik egymást.
    Hiba esetén AssertionError. Visszaad: foldonként egy sor."""
    groups = np.asarray(groups).astype(str)
    subjects = np.asarray(subjects).astype(str)
    labels = None if labels is None else np.asarray(labels)
    rows, problems = [], []
    tested = pd.Series(0, index=pd.Index(subjects).unique())
    for kk, g in enumerate(_sorted_groups(groups)):
        test = groups == g
        tr = ~test
        g_tr, s_tr = groups[tr], subjects[tr]
        inner = inner_folds(g_tr, k, seed + kk)
        inner_overlap = sum(len(set(g_tr[f]) & set(g_tr[~f])) + len(set(s_tr[f]) & set(s_tr[~f])) for f in inner)
        partition = bool(np.all(np.sum(inner, axis=0) == 1)) if inner else False
        row = {"teszt_par": g, "teszt_alanyok": ", ".join(sorted(set(subjects[test]), key=io.natural_key)),
               "n_teszt": int(test.sum()), "n_tanito": int(tr.sum()), "tanito_parok_db": len(set(g_tr)),
               "atfedes_par": len(set(groups[test]) & set(g_tr)), "atfedes_alany": len(set(subjects[test]) & set(s_tr)),
               "belso_reszek": len(inner), "belso_atfedes": int(inner_overlap), "belso_particio": partition,
               "kulso_teszt_a_belsoben": int(g in set(g_tr))}
        if labels is not None:
            yy = labels[test]
            row["teszt_osztalyok"] = f"{int((yy == 0).sum())} kontroll + {int((yy == 1).sum())} beteg"
        rows.append(row)
        tested[list(set(subjects[test]))] += 1
        if row["atfedes_par"] or row["atfedes_alany"] or row["belso_atfedes"] or not partition \
                or row["kulso_teszt_a_belsoben"]:
            problems.append(g)
    if (tested != 1).any():
        problems.append(f"nem egyszer tesztelt alanyok: {list(tested.index[tested != 1])}")
    if problems:
        raise AssertionError(f"átfedés a keresztvalidáció felosztásában: {problems}")
    return pd.DataFrame(rows)


def leakage_check(X, y, groups, model, seed=RANDOM_SEED, imputer=None):
    """Szivárgás-próba a valódi bemeneten, foldonként:
    (1) a teszt párcsoport címkéinek megfordítása nem változtathatja meg a rá adott pontszámot;
    (2) a pótlás mediánjai a tanító sorokból számolódnak (a teszt sorok nélkül);
    (3) a standardizálás átlaga a pótolt tanító sorok átlaga.
    Visszaad: foldonként egy sor (rendben: mindhárom teljesül)."""
    groups = np.asarray(groups).astype(str)
    rows = []
    for k, g in enumerate(_sorted_groups(groups)):
        test, s1, _, est = outer_fold(X, y, groups, k, g, model, seed, None, imputer)
        y2 = y.copy()
        y2[test] = 1 - y2[test]
        _, s2, _, _ = outer_fold(X, y2, groups, k, g, model, seed, None, imputer)
        Xtr = X[~test]
        imp = est.named_steps["potlas"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            if isinstance(imp, TaskImputer):
                med_ok = np.allclose(imp.medians_, np.nanmedian(Xtr[:, imp.keep_], axis=0))
            else:
                med = np.nanmedian(Xtr, axis=0)
                fin = np.isfinite(med)          # a csupa-hiány oszlopot a SimpleImputer 0-val tölti
                med_ok = np.allclose(np.asarray(imp.statistics_, float)[fin], med[fin])
        Z = est[:-2].transform(Xtr)
        std_ok = np.allclose(est.named_steps["std"].mean_, Z.mean(axis=0))
        diff = float(np.max(np.abs(s1 - s2)))
        rows.append({"modell": model, "teszt_par": g, "max_pontszam_elteres": diff,
                     "cimkefuggetlen": diff < 1e-12, "potlas_tanitobol": bool(med_ok), "std_tanitobol": bool(std_ok),
                     "rendben": bool(diff < 1e-12 and med_ok and std_ok)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ értelmezés
def coef_table(fitted, names):
    """A lineáris modellek standardizált együtthatói foldonként → bemenetenként a foldok átlaga, szórása, a foldok
    száma, amelyben a bemenet szerepelt, és a pozitív előjelű foldok aránya (+: a nagyobb érték a beteg felé húz)."""
    rows = []
    for k, (_, est) in enumerate(fitted):
        nm = getattr(est.named_steps["potlas"], "names_out_", None) or list(names)
        for n, c in zip(nm, est[-1].coef_.ravel()):
            rows.append({"bemenet": n, "fold": k, "egyutthato": float(c)})
    d = pd.DataFrame(rows)
    return d.groupby("bemenet", sort=False).agg(
        egyutthato_atlag=("egyutthato", "mean"), egyutthato_szoras=("egyutthato", lambda v: float(np.std(v))),
        n_fold=("fold", "nunique"), pozitiv_arany=("egyutthato", lambda v: float((v > 0).mean()))).reset_index()


def _imp_items(fitted, X, y, model, observed, items, n_rep, seed):
    out = []
    for i, name, kind, idx in items:
        rng = np.random.default_rng(seed + 7919 * (i + 1))      # elemenként rögzített: nem függ a szálak számától
        drops = []
        for _ in range(n_rep):
            perm = rng.permutation(len(y))
            Xp = X.copy()
            Xp[:, idx] = X[perm][:, idx]
            s = np.full(len(y), np.nan)
            for test, est in fitted:
                s[test] = score(est, Xp[test], model)
            drops.append(observed - auc(y, s))
        out.append({"bemenet": name, "tipus": kind, "n_oszlop": len(idx), "auc_csokkenes_atlag": float(np.mean(drops)),
                    "auc_csokkenes_szoras": float(np.std(drops)),
                    "auc_csokkenes_p05": float(np.percentile(drops, 5)),
                    "auc_csokkenes_p95": float(np.percentile(drops, 95))})
    return out


def perm_importance(fitted, X, y, model, observed, items, n_rep=N_IMPORTANCE_EXT, seed=RANDOM_SEED, n_jobs=1):
    """Permutációs fontosság a foldon kívüli előrejelzésen (leíró): a megadott oszlopcsoport sorait az összes alany
    között EGYÜTT keverve (a csoporton belüli összefüggés megmarad) a foldmodellekkel újraszámolt AUC csökkenése,
    n_rep ismétlés átlaga, szórása és 5–95. percentilise. items: [(név, típus, oszlopindexek)]. A hiányzó érték a
    keveréssel együtt mozog (a hiányjelző is). Korrelált jellemzőknél az egyenkénti fontosság alulbecsül; ezért
    vannak csoportos (együtt kevert) elemek is."""
    items = [(i, n, k, list(idx)) for i, (n, k, idx) in enumerate(items)]
    if n_jobs == 1 or len(items) < 2:
        return pd.DataFrame(_imp_items(fitted, X, y, model, observed, items, n_rep, seed))
    from joblib import Parallel, delayed, effective_n_jobs
    chunks = [items[i::effective_n_jobs(n_jobs)] for i in range(min(len(items), effective_n_jobs(n_jobs)))]
    parts = Parallel(n_jobs=n_jobs)(delayed(_imp_items)(fitted, X, y, model, observed, c, n_rep, seed) for c in chunks)
    out = pd.DataFrame([r for p in parts for r in p])
    order = {n: i for i, n, _, _ in items}
    return out.sort_values("bemenet", key=lambda c: c.map(order)).reset_index(drop=True)


def input_effects(X, names, subjects, n_boot=N_BOOT, min_pairs=bias.MIN_PAIRS, seed=RANDOM_SEED):
    """A modell bemenetének páros, leíró csoportkülönbsége oszloponként (a pótlás előtti értékeken): Cliff-féle δ
    párcsoport-bootstrappal és kétoldali páros Wilcoxon-p, korrekció nélkül (a bias.paired_comparison szerint)."""
    wide = subjects[["par", "alany", "csoport"]].reset_index(drop=True).copy()
    for j, n in enumerate(names):
        wide[n] = X[:, j]
    rows = []
    for n in names:
        try:
            r = bias.paired_comparison(wide[["par", "alany", "csoport", n]], [n], n_boot=n_boot, seed=seed,
                                       min_pairs=min_pairs).iloc[0]
            rows.append({"bemenet": n, "n_par": int(r["n_par"]), "cliff_delta": r["cliff_delta"],
                         "cliff_also": r["cliff_also"], "cliff_felso": r["cliff_felso"], "wilcoxon_p": r["wilcoxon_p"],
                         "hiba": ""})
        except ValueError as e:
            rows.append({"bemenet": n, "n_par": np.nan, "cliff_delta": np.nan, "cliff_also": np.nan,
                         "cliff_felso": np.nan, "wilcoxon_p": np.nan, "hiba": str(e)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ bemenetek: minden feladat (B) és feladatonként (C)
def task_plan(feat, plan=None, tasks=TASKS_ALL, families=("elsődleges",)):
    """A terv jellemzői minden olyan feladatban (tasks), ahol a features.csv-ben szerepelnek. A sorrend: feladat, majd
    a terv sorrendje. mutato: 'jellemző | ízületcsoport @feladat'; alap_mutato: a terv neve; terv_sor: a jellemző
    elsődleges feladata-e (itt az elsődleges elemzés kizárási szabálya érvényes)."""
    from . import osszevetes as O
    plan = O.plan_features() if plan is None else plan
    p = plan[plan["csalad"].isin(families)].reset_index(drop=True)
    have = set(zip(feat["jellemzo"], feat["izuletcsoport"], feat["feladat"].astype(str)))
    rows = []
    for t in sorted(tasks, key=io.natural_key):
        for r in p.to_dict("records"):
            if (r["jellemzo"], r["izuletcsoport"], t) in have:
                rows.append({**r, "mutato": f"{r['mutato']}{TASK_SEP}{t}", "alap_mutato": r["mutato"], "feladat": t,
                             "terv_sor": t == str(r["feladat"])})
    return pd.DataFrame(rows)


def extended_values(feat, tech, qc_table, plan=None, tasks=TASKS_ALL, k3_off_tasks=()):
    """A B és a C bemenete: a terv elsődleges jellemzőinek felvétel-szintű értékei minden feladatban, a terv
    kizárásaival: K1 (feladatonként) és K3 (jellemző × feladatonként), mindkettő a K6 egyensúly-szabállyal (a terv
    saját soraiban ez azonos a terv döntésével). Így egyik lépés sem vesz el a két csoportból ≥ 10 százalékponttal
    eltérő arányban, a hiány nem csoportfüggő minőségi jel. k3_off_tasks: ezekben a feladatokban a K3 nélkül
    (érzékenység). Visszaad: (értékek, kiterjesztett terv, felvétel-szintű tábla, K6-tábla, döntések)."""
    from . import osszevetes as O
    xp = task_plan(feat, plan, tasks)
    rec = O.recording_table(feat, tech, qc_table, xp)
    bal = O.balance_table(rec)
    dec = O.rule_decisions(bal, xp)
    if k3_off_tasks:
        dec = dec.copy()
        dec.loc[dec["feladat"].isin([str(t) for t in k3_off_tasks]), "k3"] = False
    return O.select_values(rec, dec), xp, rec, bal, dec


def task_blocks(names, task_of):
    """[(feladat, oszlopindexek)] a feladatok sorrendjében."""
    tasks = sorted({task_of[n] for n in names}, key=io.natural_key)
    return [(t, [j for j, n in enumerate(names) if task_of[n] == t]) for t in tasks]


def task_subjects(X, subjects):
    """A feladatonkénti modell alanyai: akinek van legalább egy értéke a feladatban, és a párcsoportja ezek között is
    teljes (kontroll és beteg is van). Visszaad: maszk a subjects soraira."""
    have = np.isfinite(X).any(axis=1)
    s = subjects[have]
    complete = set(io.complete_pair_groups(s.rename(columns={"par": "pair_group"}).to_dict("records")))
    return have & subjects["par"].isin(complete).to_numpy()


def missing_table(X, names, blocks, subjects):
    """A hiányjelzők (feladatonként) csoportonkénti gyakorisága a teljes adaton (leíró; a K6 mintájára): hány alanynál
    hiányzik a feladat valamelyik, illetve mindegyik értéke, és a két csoport arányának különbsége."""
    rows = []
    g = subjects["csoport"].to_numpy()
    for t, idx in blocks:
        fin = np.isfinite(X[:, idx])
        row = {"feladat": t, "n_oszlop": len(idx)}
        for grp in ("kontroll", "beteg"):
            m = g == grp
            row.update({f"{grp}_n": int(m.sum()), f"{grp}_valamelyik_hianyzik": int((~fin[m].all(axis=1)).sum()),
                        f"{grp}_mind_hianyzik": int((~fin[m].any(axis=1)).sum())})
        row["kulonbseg_pp"] = 100 * abs(row["kontroll_valamelyik_hianyzik"] / row["kontroll_n"]
                                        - row["beteg_valamelyik_hianyzik"] / row["beteg_n"])
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ futtatás
def _job_observed(X, y, groups, model, seed, keep, imputer):
    t0 = time.perf_counter()
    scores, chosen, fitted = nested_cv(X, y, groups, model, seed, None, keep, imputer)
    return scores, chosen, fitted, time.perf_counter() - t0


def _job_seed(X, y, groups, model, seed, imputer):
    scores = nested_cv(X, y, groups, model, seed, None, imputer=imputer)[0]
    a, bacc, within, sens, spec = metrics(y, scores, groups, THRESHOLD.get(model, 0.5), full=True)
    return {"auc": a, "kiegyensulyozott_pontossag": bacc, "paros_helyes_arany": within, "erzekenyseg": sens,
            "specificitas": spec}


def _cache_key(X, y, groups, model, seed, n_perm, imputer):
    h = hashlib.sha256()
    for part in (np.ascontiguousarray(X, float).tobytes(), np.asarray(y, int).tobytes(),
                 "|".join(map(str, groups)).encode(), model.encode(), str((seed, n_perm, CACHE_VERSION)).encode(),
                 repr(None if imputer is None else imputer.get_params()).encode()):
        h.update(part)
    return h.hexdigest()[:20]


def _reuse_old_null(stats_tables, key, subjects, scores, n_perm):
    """A terv futásának (outputs/stats) permutációs nullja újrahasznosítható, ha ugyanazokon az alanyokon a foldon
    kívüli pontszámok azonosak (azonos bemenet, kód és mag → azonos null). Visszaad: (null, egzakt) vagy None."""
    if not stats_tables or "ml_null" not in stats_tables:
        return None
    bemenet, valtozat, model = key
    old = stats_tables["ml_alanyok"]
    old = old[(old["bemenet"] == bemenet) & (old["valtozat"] == valtozat) & (old["modell"] == model)]
    if len(old) != len(subjects) or list(old["alany"]) != list(subjects["alany"]):
        return None
    if not np.allclose(old["pontszam"].to_numpy(float), scores, rtol=0, atol=1e-10):
        return None
    nl = stats_tables["ml_null"]
    nl = nl[(nl["bemenet"] == bemenet) & (nl["valtozat"] == valtozat) & (nl["modell"] == model)]["null_auc"]
    res = stats_tables["ml_eredmenyek"]
    res = res[(res["bemenet"] == bemenet) & (res["valtozat"] == valtozat) & (res["modell"] == model)]
    if len(nl) != n_perm or not len(res):
        return None
    return nl.to_numpy(float), bool(res["perm_egzakt"].iloc[0])


def _role(eid, model):
    if eid == "A":
        return "elsődleges (terv 5.2)" if model == "logreg" else "támogató (terv)"
    if eid.startswith("A"):
        return "érzékenység"
    if eid.startswith("B"):
        return "feltáró" if eid == "B" else "érzékenység (feltáró)"
    if eid.startswith("C"):
        return "feladatonkénti (feltáró)"
    return "csak-minőség alap"


def run_extended(feat, tech, qc_table, windows, stats_tables=None, n_perm=N_PERM, n_boot=N_BOOT, n_jobs=1,
                 min_pairs=bias.MIN_PAIRS, seed=RANDOM_SEED, models=EXT_MODELS, rf_perm=True, n_seeds=N_SEEDS,
                 n_rep=N_IMPORTANCE_EXT, cache_dir=None, log=print):
    """A kiegészítő gépi tanulási elemzés (A: a terv modellje, B: minden feladat hiányjelzővel, C: feladatonként; a
    modul leírása). feat, tech, qc_table: mint az osszevetes.run_comparison-nél; windows: a becslő-ellenőrzés ablakai
    (a csak-minőség alaphoz); stats_tables: a terv futásának táblái (outputs/stats: eredmenyek, feltaro, ml_*), a
    statisztikai összevetéshez és a terv permutációs nulljainak újrahasznosításához (csak azonos pontszámoknál).
    rf_perm: a B random forest permutációs tesztje (~4 óra). cache_dir: a permutációs nullok gyorsítótára (megszakadt
    futás folytatásához). Visszaad: táblák szótára."""
    from joblib import Parallel, delayed
    from . import osszevetes as O
    timing = {}
    t_all = time.perf_counter()
    models = tuple(m for m in EXT_MODELS if m in models)
    plan = O.plan_features()
    prim = list(plan.loc[plan["csalad"] == "elsődleges", "mutato"])
    rec = O.recording_table(feat, tech, qc_table, plan)
    dec = O.rule_decisions(O.balance_table(rec), plan)
    vals_a = O.select_values(rec, dec)
    subj = subject_frame(rec)
    bias.check_pairs(subj, min_pairs)
    subj39 = subject_frame(rec, complete_only=False)
    vals_b, xp, _, bal_b, dec_b = extended_values(feat, tech, qc_table, plan)
    vals_k3, *_ = extended_values(feat, tech, qc_table, plan, k3_off_tasks=("1",))
    cols_b = list(xp["mutato"])
    task_of = xp.set_index("mutato")["feladat"]
    base_of = xp.set_index("mutato")["alap_mutato"]
    plan_task = plan.set_index("mutato")["feladat"]

    # ---------------------------------------------------------- az elemzések (spec) összeállítása
    specs = []

    def add(eid, leiras, bemenet, X, names, sel, mods, perm, imputer=None, qc=None, imp_items=None, valtozat="",
            feladatok="", keep=False, reuse=None):
        y = (sel["csoport"] == "beteg").to_numpy(int)
        specs.append({"eid": eid, "leiras": leiras, "bemenet": bemenet, "valtozat": valtozat, "feladatok": feladatok,
                      "X": X, "names": list(names), "sel": sel.reset_index(drop=True), "y": y,
                      "groups": sel["par"].astype(str).to_numpy(), "models": tuple(m for m in models if m in mods),
                      "perm": set(perm), "imputer": imputer, "qc": qc, "imp_items": imp_items, "keep": keep,
                      "reuse": reuse or {}})

    def cols_idx(names, wanted):
        return [j for j, n in enumerate(names) if n in wanted]

    # A: a terv modellje
    X_a = _wide(vals_a, subj, prim)
    items_a = [(n, "jellemző", [j]) for j, n in enumerate(prim)]
    items_a += [("előre dőlés: törzs + fej (3.)", "jellemzőpár", cols_idx(prim, FORWARD_LEAN)),
                ("billegés szórása: törzs + váll (2.)", "jellemzőpár", cols_idx(prim, CAMERA_SUSPECT[2:]))]
    items_a += [(f"{t}. feladat ({len(idx)} jellemző)", "feladat", idx)
                for t, idx in task_blocks(prim, plan_task)]
    add("A", "a terv modellje: 10 elsődleges jellemző az elsődleges feladatában", "mozgás", X_a, prim, subj,
        models, models, qc=(QC_TASKS, "38"), imp_items=items_a, feladatok="2., 3.", keep=True,
        reuse={m: ("mozgás", "fő", m) for m in models})
    X_a39 = _wide(vals_a, subj39, prim)
    add("A1", "a terv modellje az egycsoportos párcsoport alanyával (tesztfoldja egyosztályú)", "mozgás", X_a39, prim, subj39,
        ("logreg",), ("logreg",), qc=(QC_TASKS, "39"), feladatok="2., 3.")
    keep2 = [n for n in prim if n not in FORWARD_LEAN]
    add("A2", "a terv modellje az előre dőlés két jellemzője nélkül (8 jellemző)", "mozgás",
        X_a[:, cols_idx(prim, keep2)], keep2, subj, models, ("logreg", "svm"), qc=(QC_TASKS, "38"), feladatok="2., 3.")
    keep3 = [n for n in prim if n not in CAMERA_SUSPECT]
    add("A3", "a terv modellje a négy kameradőlés-gyanús jellemző nélkül (6 jellemző)", "mozgás",
        X_a[:, cols_idx(prim, keep3)], keep3, subj, models, ("logreg", "svm"), qc=(QC_TASKS, "38"),
        feladatok="2., 3.")

    # B: minden feladat, hiányjelzővel
    X_b = _wide(vals_b, subj, cols_b)
    blocks_b = task_blocks(cols_b, task_of)
    items_b = [(n, "oszlop", [j]) for j, n in enumerate(cols_b)]
    items_b += [(f"{t}. feladat ({len(idx)} oszlop)", "feladat", idx) for t, idx in blocks_b]
    items_b += [(f"{b} (minden feladat)", "jellemző (minden feladat)", [j for j, n in enumerate(cols_b)
                                                                       if base_of[n] == b]) for b in prim]
    add("B", "10 elsődleges jellemző minden feladatban, medián-pótlás + feladatonkénti hiányjelző", "mozgás", X_b,
        cols_b, subj, models, models if rf_perm else tuple(m for m in models if m != "rf"),
        imputer=TaskImputer(tuple(blocks_b), tuple(cols_b), True), qc=(TASKS_ALL, "38"), imp_items=items_b,
        feladatok="1–5.", keep=True)
    add("B1", "mint a B, hiányjelző nélkül", "mozgás", X_b, cols_b, subj, ("logreg",), ("logreg",),
        imputer=TaskImputer(tuple(blocks_b), tuple(cols_b), False), qc=(TASKS_ALL, "38"), feladatok="1–5.")
    keep_b2 = [n for n in cols_b if base_of[n] not in FORWARD_LEAN]
    blocks_b2 = task_blocks(keep_b2, task_of)
    add("B2", "mint a B, az előre dőlés két jellemzője nélkül (minden feladatban)", "mozgás",
        X_b[:, cols_idx(cols_b, keep_b2)], keep_b2, subj, models, ("logreg", "svm"),
        imputer=TaskImputer(tuple(blocks_b2), tuple(keep_b2), True), qc=(TASKS_ALL, "38"), feladatok="1–5.")

    # C: feladatonként
    skipped = []
    for t, vv, eid, extra in [(t, vals_b, f"C{t}", "") for t in TASKS_ALL] + [("1", vals_k3, "C1*", " (K3 nélkül)")]:
        cols = [n for n in cols_b if task_of[n] == t]
        if not cols:
            continue
        X_t = _wide(vv, subj, cols)
        keep = task_subjects(X_t, subj)
        sel = subj[keep]
        n_pairs = sel["par"].nunique()
        if n_pairs < min_pairs:
            skipped.append({"elemzes": eid, "feladat": t, "ok": f"{n_pairs} teljes párcsoport < {min_pairs}",
                            "n_alany_ertekkel": int(np.isfinite(X_t).any(axis=1).sum())})
            log(f"  {eid}: {t}. feladat{extra} kimarad ({n_pairs} teljes párcsoport)")
            continue
        add(eid, f"{t}. feladat{extra}: a 10 elsődleges jellemzőből {len(cols)}", "mozgás", X_t[keep], cols, sel,
            models, ("logreg", "svm"), qc=((t,), "C" + ",".join(sel["alany"])), feladatok=f"{t}.")

    # csak-minőség alapok: minden mozgás-elemzéshez ugyanazokon az alanyokon, ugyanazokkal a modellekkel
    need = {}
    for sp in specs:
        tasks_q, skey = sp["qc"]
        d = need.setdefault((tuple(tasks_q), skey), {"sel": sp["sel"], "models": set()})
        d["models"] |= set(sp["models"])
    qkeys = {}
    for (tasks_q, skey), d in need.items():
        sel = d["sel"]
        lab = ("2. és 3. feladat" if tasks_q == QC_TASKS else "minden feladat" if tasks_q == TASKS_ALL
               else f"{tasks_q[0]}. feladat")
        if skey == "39":
            lab += ", az egycsoportos párcsoporttal"
        elif skey.startswith("C"):
            lab += f", {len(sel)} alany"
        for variant in ("nyers", "illesztett"):
            Xq, qn = qc_matrix(windows, sel, variant, tasks_q)
            imp = TaskImputer(tuple(task_blocks(qn, {n: n.split("|")[1] for n in qn})), tuple(qn), True) \
                if len(tasks_q) > 2 else None
            eid = f"Q[{lab}; {variant}]"
            while any(s["eid"] == eid for s in specs):
                eid += "'"
            reuse = ({"logreg": ("csak-minőség", variant, "logreg")} if (tasks_q == QC_TASKS and skey == "38") else {})
            add(eid, f"csak-minőség ({lab}; {variant})", "csak-minőség", Xq, qn, sel, tuple(d["models"]),
                ("logreg",), imputer=imp, qc=None, valtozat=variant, feladatok=", ".join(f"{t}." for t in tasks_q),
                reuse=reuse)
            qkeys[(tasks_q, skey, variant)] = eid

    # ---------------------------------------------------------- 1. a megfigyelt beágyazott CV-k (párhuzamosan)
    t0 = time.perf_counter()
    jobs = [(i, m) for i, sp in enumerate(specs) for m in sp["models"]]
    log(f"  {len(specs)} elemzés, {len(jobs)} beágyazott keresztvalidáció ({n_jobs} szál)")
    outs = Parallel(n_jobs=n_jobs)(
        delayed(_job_observed)(specs[i]["X"], specs[i]["y"], specs[i]["groups"], m, seed, specs[i]["keep"],
                               specs[i]["imputer"]) for i, m in jobs)
    obs = {(specs[i]["eid"], specs[i]["valtozat"], m): o for (i, m), o in zip(jobs, outs)}
    timing["megfigyelt_cv_s"] = time.perf_counter() - t0
    log(f"  megfigyelt futások kész ({timing['megfigyelt_cv_s']:.0f} s)")

    # ---------------------------------------------------------- 2. metrikák, 3. permutációk
    res = {}
    t0 = time.perf_counter()
    for sp in specs:
        for m in sp["models"]:
            key = (sp["eid"], sp["valtozat"], m)
            scores, chosen, fitted, dt = obs[key]
            res[key] = {**evaluate(sp["y"], scores, sp["groups"], m, n_boot, seed), "scores": scores, "chosen": chosen,
                        "fitted": fitted, "ido_cv_s": dt, "null": np.array([]), "perm_egzakt": False,
                        "null_forras": "", "ido_perm_s": 0.0}
    timing["metrikak_s"] = time.perf_counter() - t0
    perm_jobs = [(sp, m) for sp in specs for m in sp["models"] if m in sp["perm"] and n_perm]
    perm_jobs.sort(key=lambda x: (x[1] == "rf", x[0]["eid"] == "B"))       # a hosszú RF-permutáció a végén
    cache = Path(cache_dir) if cache_dir else None
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
    for sp, m in perm_jobs:
        key = (sp["eid"], sp["valtozat"], m)
        r = res[key]
        t0 = time.perf_counter()
        labels, exact = permutation_labels(sp["y"], sp["groups"], n_perm, seed)
        got = _reuse_old_null(stats_tables, sp["reuse"][m], sp["sel"], r["scores"], n_perm) if m in sp["reuse"] \
            else None
        if got is not None:
            r["null"], r["perm_egzakt"], r["null_forras"] = got[0], got[1], "outputs/stats/ml_null.csv (azonos pontszámok)"
        else:
            ck = cache / f"null_{_cache_key(sp['X'], sp['y'], sp['groups'], m, seed, n_perm, sp['imputer'])}.npy" \
                if cache else None
            if ck is not None and ck.exists():
                r["null"], r["null_forras"] = np.load(ck), "gyorsítótár"
            else:
                r["null"] = permutation_null(sp["X"], labels, sp["groups"], m, seed, None, n_jobs, sp["imputer"])
                r["null_forras"] = "új"
                if ck is not None:
                    np.save(ck, r["null"])
            r["perm_egzakt"] = exact
        r["ido_perm_s"] = time.perf_counter() - t0
        log(f"  permutáció: {sp['eid']}, {MODELS[m]['nev']}: AUC {r['auc']:.2f}, "
            f"p = {perm_p(r['null'], r['auc'], r['perm_egzakt']):.3g} ({r['null_forras']}, {r['ido_perm_s']:.0f} s)")
    for r in res.values():
        r["perm_p"] = perm_p(r["null"], r["auc"], r["perm_egzakt"])
    timing["permutacio_s"] = sum(r["ido_perm_s"] for r in res.values())

    # ---------------------------------------------------------- 4. ellenőrzések, mag-ismétlés, értelmezés
    t0 = time.perf_counter()
    split_rows, seen = [], set()
    for sp in specs:
        k = tuple(sp["sel"]["alany"])
        if k in seen:
            continue
        seen.add(k)
        split_rows.append(split_check(sp["groups"], sp["sel"]["alany"], sp["y"], INNER_K, seed)
                          .assign(elemzes=sp["eid"], n_alany=len(k)))
    leak = []
    for eid in ("A", "B"):
        sp = next(s for s in specs if s["eid"] == eid)
        for m in [mm for mm in ("logreg", "svm") if mm in sp["models"]]:
            leak.append(leakage_check(sp["X"], sp["y"], sp["groups"], m, seed, sp["imputer"]).assign(elemzes=eid))
    timing["ellenorzes_s"] = time.perf_counter() - t0
    log(f"  felosztás és szivárgás ellenőrizve ({timing['ellenorzes_s']:.0f} s)")

    t0 = time.perf_counter()
    seed_jobs = [(sp, m, seed + SEED_STEP * i) for sp in specs if sp["eid"] in ("A", "B") for m in sp["models"]
                 for i in range(n_seeds)]
    seed_out = Parallel(n_jobs=n_jobs)(delayed(_job_seed)(sp["X"], sp["y"], sp["groups"], m, s, sp["imputer"])
                                       for sp, m, s in seed_jobs)
    seeds = pd.DataFrame([{"elemzes": sp["eid"], "modell": m, "mag": s, **o}
                          for (sp, m, s), o in zip(seed_jobs, seed_out)])
    timing["magok_s"] = time.perf_counter() - t0
    log(f"  {n_seeds} véletlenszám-mag kész ({timing['magok_s']:.0f} s)")

    t0 = time.perf_counter()
    imp_rows, coef_rows = [], []
    for sp in specs:
        if not sp["imp_items"]:
            continue
        for m in sp["models"]:
            r = res[(sp["eid"], sp["valtozat"], m)]
            pi = perm_importance(r["fitted"], sp["X"], sp["y"], m, r["auc"], sp["imp_items"], n_rep, seed, n_jobs)
            imp_rows.append(pi.assign(elemzes=sp["eid"], modell=m))
            if m in ("logreg", "svm"):
                coef_rows.append(coef_table(r["fitted"], sp["names"]).assign(elemzes=sp["eid"], modell=m))
    timing["fontossag_s"] = time.perf_counter() - t0
    log(f"  fontosság kész ({timing['fontossag_s']:.0f} s)")

    # ---------------------------------------------------------- táblák
    rows, subj_rows, null_rows, fold_rows, roc_rows = [], [], [], [], []
    for sp in specs:
        for m in sp["models"]:
            key = (sp["eid"], sp["valtozat"], m)
            r = res[key]
            base = {"elemzes": sp["eid"], "bemenet": sp["bemenet"], "valtozat": sp["valtozat"], "modell": m}
            n_in = (len(r["fitted"][0][1].named_steps["potlas"].names_out_) if r["fitted"]
                    and hasattr(r["fitted"][0][1].named_steps["potlas"], "names_out_") else len(sp["names"]))
            rows.append({**base, "leiras": sp["leiras"], "feladatok": sp["feladatok"], "modell_nev": MODELS[m]["nev"],
                         "szerep": _role(sp["eid"], m), "n_alany": len(sp["y"]), "n_beteg": int(sp["y"].sum()),
                         "n_par": len(set(sp["groups"])), "n_bemenet": len(sp["names"]),
                         "n_bemenet_modellben": n_in if sp["keep"] else np.nan,
                         **{c: r[c] for c in ("auc", "auc_also", "auc_felso", "kiegyensulyozott_pontossag", "kp_also",
                                              "kp_felso", "erzekenyseg", "erz_also", "erz_felso", "specificitas",
                                              "spec_also", "spec_felso", "paros_helyes_arany", "ph_also", "ph_felso",
                                              "kuszob", "hajtas_auc_atlag", "hajtas_auc_szoras", "hajtas_kp_atlag",
                                              "hajtas_kp_szoras", "hajtas_pontossag_atlag", "hajtas_pontossag_szoras",
                                              "perm_p", "perm_egzakt", "null_forras")},
                         "n_perm": len(r["null"]),
                         "null_auc_median": float(np.median(r["null"])) if len(r["null"]) else np.nan,
                         "null_auc_p95": float(np.percentile(r["null"], 95)) if len(r["null"]) else np.nan,
                         "ido_cv_s": r["ido_cv_s"], "ido_perm_s": r["ido_perm_s"]})
            thr = THRESHOLD.get(m, 0.5)
            subj_rows.append(sp["sel"].assign(**base, pontszam=r["scores"], beteg_predikcio=(r["scores"] >= thr)
                                              .astype(int)))
            if len(r["null"]):
                null_rows.append(pd.DataFrame({**base, "null_auc": r["null"]}))
            ch = pd.DataFrame(r["chosen"])
            fold_rows.append(r["folds"].merge(ch, on="teszt_par", how="left").assign(**base))
            roc_rows.append(roc_points(sp["y"], r["scores"]).assign(**base))
    results = pd.DataFrame(rows)
    if len(seeds):
        sd = seeds.groupby(["elemzes", "modell"])["auc"].agg(
            mag_auc_min="min", mag_auc_max="max",
            mag_auc_szoras=lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else np.nan)
        results = results.merge(sd.reset_index(), on=["elemzes", "modell"], how="left")

    # összevetés a csak-minőség alappal (ugyanazok az alanyok és a modell; a nagyobb AUC-jú változat a mérce)
    comp = []
    for sp in specs:
        if sp["bemenet"] != "mozgás":
            continue
        tasks_q, skey = sp["qc"]
        for m in sp["models"]:
            r = res[(sp["eid"], "", m)]
            cands = [(v, res[(qkeys[(tasks_q, skey, v)], v, m)]) for v in ("nyers", "illesztett")
                     if (qkeys.get((tasks_q, skey, v)), v, m) in res]
            row = {"elemzes": sp["eid"], "leiras": sp["leiras"], "modell": m, "modell_nev": MODELS[m]["nev"],
                   "szerep": _role(sp["eid"], m), "n_alany": len(sp["y"]), "auc_mozgas": r["auc"],
                   "auc_also": r["auc_also"], "auc_felso": r["auc_felso"], "perm_p": r["perm_p"],
                   "n_perm": len(r["null"])}
            if cands:
                v, best = max(cands, key=lambda x: x[1]["auc"])
                thr = THRESHOLD.get(m, 0.5)
                boot = bootstrap_metrics(sp["y"], [r["scores"], best["scores"]], sp["groups"], [thr, thr], n_boot, seed)
                delta = boot[:, 0, 0] - boot[:, 1, 0]
                lo, hi = np.nanpercentile(delta, [2.5, 97.5])
                row.update({"minoseg_elemzes": qkeys[(tasks_q, skey, v)], "minoseg_valtozat": v,
                            "auc_minoseg": best["auc"], "minoseg_also": best["auc_also"],
                            "minoseg_felso": best["auc_felso"], "minoseg_perm_p": best["perm_p"],
                            "delta_auc": r["auc"] - best["auc"], "delta_also": float(lo), "delta_felso": float(hi)})
            row["kategoria"] = (ml_category(row["perm_p"], row.get("delta_also", np.nan)) if len(r["null"])
                                else "– (nincs permutációs teszt)")
            comp.append(row)
    comp = pd.DataFrame(comp)

    # értelmezés: összevetés a statisztikai csoport-összevetéssel (outputs/stats)
    imp = pd.concat(imp_rows, ignore_index=True) if imp_rows else pd.DataFrame()
    coefs = pd.concat(coef_rows, ignore_index=True) if coef_rows else pd.DataFrame()
    eff_b = input_effects(X_b, cols_b, subj, n_boot, min_pairs, seed)
    vs = _compare_with_stats(imp, coefs, eff_b, stats_tables, prim, xp)

    per_task = comp[comp["elemzes"].str.startswith("C")].merge(
        results[["elemzes", "modell", "n_par", "n_bemenet", "kiegyensulyozott_pontossag", "erzekenyseg",
                 "specificitas"]], on=["elemzes", "modell"], how="left")
    per_task.insert(1, "feladat", per_task["elemzes"].str[1])

    split = pd.concat(split_rows, ignore_index=True)
    leak = pd.concat(leak, ignore_index=True) if leak else pd.DataFrame()
    timing["osszesen_s"] = time.perf_counter() - t_all
    inputs = subj.assign(**{n: X_b[:, j] for j, n in enumerate(cols_b)})
    cat = lambda x: pd.concat(x, ignore_index=True) if x else pd.DataFrame()   # noqa: E731
    return {"eredmenyek": results, "osszevetes_minoseggel": comp, "feladatonkent": per_task,
            "alanyok": cat(subj_rows), "hajtasok": cat(fold_rows), "roc": cat(roc_rows), "null": cat(null_rows),
            "magok": seeds, "fontossag": imp, "egyutthatok": coefs, "fontossag_vs_statisztika": vs,
            "bemenet_hatasok": eff_b, "bemenet_minden_feladat": inputs,
            "hianyjelzok": missing_table(X_b, cols_b, blocks_b, subj), "egyensuly_minden_feladat": bal_b,
            "kizarasok_minden_feladat": dec_b.reset_index(), "felosztas_ellenorzes": split,
            "szivargas_ellenorzes": leak, "kihagyva": pd.DataFrame(skipped, columns=["elemzes", "feladat", "ok",
                                                                                    "n_alany_ertekkel"]),
            "_ido": timing}


def _compare_with_stats(imp, coefs, eff_b, stats_tables, prim, xp):
    """Jellemzőnként (A) és oszloponként (B): a logisztikus regresszió átlagos együtthatója, a három modell
    permutációs fontossága és rangja, valamint a statisztikai csoport-összevetés (outputs/stats) eredménye: az A-nál
    a terv elsődleges próbája (δ, p, q, kategória), a B-nél a modell bemenetén számolt leíró páros δ és p, a terv
    soraiban a terv kategóriájával. iranyegyezes: a logisztikus együttható és a δ előjele azonos-e."""
    if imp is None or not len(imp):
        return pd.DataFrame()
    out = []
    st = stats_tables.get("eredmenyek") if stats_tables else None
    cat_of = dict(zip(st["mutato"], st["kategoria"])) if st is not None else {}
    for eid in ("A", "B"):
        d = imp[(imp["elemzes"] == eid) & imp["tipus"].isin(["jellemző", "oszlop"])]
        if not len(d):
            continue
        w = d.pivot_table(index="bemenet", columns="modell", values="auc_csokkenes_atlag", sort=False)
        w.columns = [f"fontossag_{c}" for c in w.columns]
        w = w.reset_index()
        for c in [c for c in w.columns if c.startswith("fontossag_")]:
            w[c.replace("fontossag_", "rang_")] = w[c].rank(ascending=False, method="min").astype(int)
        if len(coefs):
            cf = coefs[(coefs["elemzes"] == eid) & (coefs["modell"] == "logreg")][["bemenet", "egyutthato_atlag",
                                                                                   "egyutthato_szoras"]]
            w = w.merge(cf.rename(columns={"egyutthato_atlag": "logreg_egyutthato",
                                           "egyutthato_szoras": "logreg_egyutthato_szoras"}), on="bemenet", how="left")
        if eid == "A":
            if st is not None:
                s = st[["mutato", "feladat", "cliff_delta", "cliff_also", "cliff_felso", "p", "q_bh", "kategoria"]]
                w = w.merge(s.rename(columns={"mutato": "bemenet"}), on="bemenet", how="left")
                w["forras"] = "terv, elsődleges próba (outputs/stats/eredmenyek.csv)"
        else:
            e = eff_b.rename(columns={"wilcoxon_p": "p"})[["bemenet", "n_par", "cliff_delta", "cliff_also",
                                                           "cliff_felso", "p"]]
            w = w.merge(e, on="bemenet", how="left")
            info = xp.set_index("mutato")
            w["feladat"] = w["bemenet"].map(info["feladat"])
            w["kategoria"] = [cat_of.get(info["alap_mutato"].get(b), "") if bool(info["terv_sor"].get(b, False))
                              else "feltáró" for b in w["bemenet"]]
            w["forras"] = "a B bemenetén számolt leíró páros δ (korrekció nélkül)"
        if "logreg_egyutthato" in w and "cliff_delta" in w:
            w["iranyegyezes"] = np.sign(w["logreg_egyutthato"]) == np.sign(w["cliff_delta"])
        out.append(w.assign(elemzes=eid))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


# ------------------------------------------------------------------ kiírás (kiegészítő elemzés)
EXT_LABELS = {"A": "A: a terv modellje (10 jellemző, elsődleges feladat)", "A1": "A1: az egycsoportos párcsoporttal",
              "A2": "A2: az előre dőlés két jellemzője nélkül", "A3": "A3: a 4 kameradőlés-gyanús jellemző nélkül",
              "B": "B: minden feladat + hiányjelző", "B1": "B1: minden feladat, hiányjelző nélkül",
              "B2": "B2: minden feladat, előre dőlés nélkül"}


def _label(eid, results=None):
    if eid in EXT_LABELS:
        return EXT_LABELS[eid]
    if eid.startswith("C"):
        lab = f"{eid[1]}. feladat" + (" (K3 nélkül)" if eid.endswith("*") else "")
        if results is not None:
            r = results[results["elemzes"] == eid]
            if len(r):
                lab += f" ({int(r['n_alany'].iloc[0])} alany, {int(r['n_par'].iloc[0])} pár)"
        return lab
    return eid


def _f(v, d=2, sign=False):
    if v is None or not np.isfinite(v):
        return "–"
    s = f"{v:+.{d}f}" if sign else f"{v:.{d}f}"
    return s.replace(".", ",")


def _fp(p):
    if p is None or not np.isfinite(p):
        return "–"
    return (f"{p:.3f}" if p >= 0.001 else f"{p:.1e}").replace(".", ",")


def _ci(r, est, lo, hi, d=2, sign=False):
    return f"{_f(r[est], d, sign)} [{_f(r[lo], d, sign)}; {_f(r[hi], d, sign)}]"


def extended_summary(t, meta):
    """Generált Markdown-összefoglaló a kiegészítő elemzés tábláiból (a szöveges értelmezés: osszefoglalo.md)."""
    res, comp = t["eredmenyek"], t["osszevetes_minoseggel"]
    mov = res[res["bemenet"] == "mozgás"]
    L = ["# Gépi tanulás, kiegészítő elemzés: táblázatos összefoglaló (generált)", "",
         f"*Futás: {meta.get('idopont', '')} · kód `{str(meta.get('git_head', ''))[:7]}`"
         f" · {meta.get('n_perm')} permutáció, {meta.get('n_boot')} bootstrap · futásidő "
         f"{_f(meta.get('ido', {}).get('osszesen_s', np.nan) / 3600, 1)} óra · az értelmezés: `osszefoglalo.md`.*", "",
         "Egység: az alany; külső kör: leave-one-pair-group-out; belső kör: 4 részes, párcsoportokra "
         "csoportosított rácskeresés; a metrikák az összes fold összegyűjtött, foldon kívüli pontszámaiból.", ""]
    sp, lk = t["felosztas_ellenorzes"], t["szivargas_ellenorzes"]
    over = int(sp[["atfedes_par", "atfedes_alany", "belso_atfedes"]].to_numpy().sum())
    L += ["## Felosztás és szivárgás (kóddal ellenőrizve)", "",
          f"- {sp['elemzes'].nunique()} különböző alanyhalmaz, összesen {len(sp)} külső fold: a tanító és a teszt "
          f"rész párcsoport- és alany-átfedése, valamint a belső kör átfedése összesen **{over}**; minden alany "
          "pontosan egyszer teszt.",
          f"- Szivárgás-próba (A és B, logreg és SVM): {int(lk['rendben'].sum())}/{len(lk)} fold rendben (a teszt "
          "párcsoport címkéinek megfordítása nem változtat a rá adott pontszámon; a pótlás mediánja és a standardizálás "
          "átlaga a tanító sorokból jön).", ""]
    L += ["## A fő modellek", "",
          "| elemzés | modell | n | AUC [95%] | kiegy. pontosság [95%] | érzékenység [95%] | specificitás [95%] | "
          "perm. p (null 95. pc.) | csak-minőség AUC | ΔAUC [95%] | kategória (5.2) |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for e in ("A", "B"):
        for r in mov[mov["elemzes"] == e].itertuples():
            c = comp[(comp["elemzes"] == e) & (comp["modell"] == r.modell)].iloc[0]
            L.append(f"| {_label(e)} | {r.modell_nev} | {r.n_alany} | {_ci(r._asdict(), 'auc', 'auc_also', 'auc_felso')} | "
                     f"{_ci(r._asdict(), 'kiegyensulyozott_pontossag', 'kp_also', 'kp_felso')} | "
                     f"{_ci(r._asdict(), 'erzekenyseg', 'erz_also', 'erz_felso')} | "
                     f"{_ci(r._asdict(), 'specificitas', 'spec_also', 'spec_felso')} | {_fp(r.perm_p)} "
                     f"({_f(r.null_auc_p95)}) | {_f(c['auc_minoseg'])} ({c.get('minoseg_valtozat', '')}) | "
                     f"{_ci(c, 'delta_auc', 'delta_also', 'delta_felso', sign=True)} | {c['kategoria']} |")
    L += ["", "Küszöb a kiegyensúlyozott pontossághoz, az érzékenységhez és a specificitáshoz: 0,5 valószínűség "
          "(logreg, random forest), 0 (SVM döntési függvény). A kategória a terv 5.2 szabálya; csak az A logisztikus "
          "regressziójánál megerősítő, máshol leíró.", "",
          "## Változékonyság: foldok és véletlenszám-mag", "",
          f"| elemzés | modell | fold-AUC átlag ± SD | fold kiegy. pontosság átlag ± SD | AUC {meta.get('n_seeds', '')} "
          "maggal: min–max (SD) |",
          "|---|---|---|---|---|"]
    for r in mov[mov["elemzes"].isin(["A", "B"])].itertuples():
        L.append(f"| {r.elemzes} | {r.modell_nev} | {_f(r.hajtas_auc_atlag)} ± {_f(r.hajtas_auc_szoras)} | "
                 f"{_f(r.hajtas_kp_atlag)} ± {_f(r.hajtas_kp_szoras)} | {_f(getattr(r, 'mag_auc_min', np.nan))}–"
                 f"{_f(getattr(r, 'mag_auc_max', np.nan))} ({_f(getattr(r, 'mag_auc_szoras', np.nan))}) |")
    L += ["", "Egy foldban 2 vagy 4 alany van, ezért a fold-AUC a párcsoporton belüli helyes sorrend (1 + 1-nél 0 vagy "
          "1); a szórása nagy, és nem a teljes AUC bizonytalansága (azt a bootstrap adja).", "",
          "## Érzékenység és feladatonkénti modellek", "",
          "| elemzés | modell | n | AUC [95%] | perm. p | csak-minőség AUC | ΔAUC [95%] | kategória |",
          "|---|---|---|---|---|---|---|---|"]
    for r in comp[~comp["elemzes"].isin(["A", "B"])].itertuples():
        L.append(f"| {_label(r.elemzes, res)} | {r.modell_nev} | {r.n_alany} | "
                 f"{_ci(r._asdict(), 'auc_mozgas', 'auc_also', 'auc_felso')} | {_fp(r.perm_p)} | {_f(r.auc_minoseg)} | "
                 f"{_ci(r._asdict(), 'delta_auc', 'delta_also', 'delta_felso', sign=True)} | {r.kategoria} |")
    sk = t.get("kihagyva")
    if sk is not None and len(sk):
        L += [""] + [f"- Kimaradt: {r.elemzes} ({r.feladat}. feladat): {r.ok}; értékkel {r.n_alany_ertekkel} alany."
                     for r in sk.itertuples()]
    vs = t["fontossag_vs_statisztika"]
    if len(vs):
        L += ["", "## Jellemzőfontosság és a statisztikai csoport-összevetés", "",
              "| elemzés | bemenet | logreg együttható | perm. fontosság: logreg / SVM / RF | δ [95%] | kategória |",
              "|---|---|---|---|---|---|"]
        for e in ("A", "B"):
            d = vs[vs["elemzes"] == e].sort_values("fontossag_logreg", ascending=False)
            d = d if e == "A" else d.head(12)
            for r in d.itertuples():
                L.append(f"| {e} | {r.bemenet} | {_f(getattr(r, 'logreg_egyutthato', np.nan), sign=True)} | "
                         f"{_f(getattr(r, 'fontossag_logreg', np.nan), 3)} / {_f(getattr(r, 'fontossag_svm', np.nan), 3)}"
                         f" / {_f(getattr(r, 'fontossag_rf', np.nan), 3)} | "
                         f"{_ci(r._asdict(), 'cliff_delta', 'cliff_also', 'cliff_felso', sign=True)} | {r.kategoria} |")
        L += ["", "A B-nél csak a 12 legfontosabb oszlop (logreg szerint); a δ ott a modell bemenetén számolt leíró páros "
              "δ (korrekció nélkül). Csoportos (együtt kevert) fontosság: `fontossag.csv`."]
    mt = t["hianyjelzok"]
    L += ["", "## Hiányjelzők (B; a teljes adaton, leíró)", "", "| feladat | kontroll: hiányzik | beteg: hiányzik | "
          "különbség (százalékpont) |", "|---|---|---|---|"]
    for r in mt.itertuples():
        L.append(f"| {r.feladat}. | {r.kontroll_valamelyik_hianyzik}/{r.kontroll_n} | "
                 f"{r.beteg_valamelyik_hianyzik}/{r.beteg_n} | {_f(r.kulonbseg_pp, 0)} |")
    return "\n".join(L) + "\n"


def extended_figures(t, fig_dir, show=False):
    """A kiegészítő elemzés ábrái (PNG): AUC-áttekintés (A, B és érzékenység; feladatonként), ROC, null-eloszlás,
    jellemzőfontosság (A; B csoportosan). Visszaad: a fájlok listája."""
    from . import viz
    fig_dir = Path(fig_dir)
    res, comp, imp, coefs = t["eredmenyek"], t["osszevetes_minoseggel"], t["fontossag"], t["egyutthatok"]
    labels = {e: _label(e, res) for e in comp["elemzes"].unique()}
    out = []
    main = [e for e in ("A", "A1", "A2", "A3", "B", "B1", "B2") if (comp["elemzes"] == e).any()]
    viz.plot_ml_auc(comp, main, labels, "AUC: a terv modellje, minden feladat és az érzékenységvizsgálatok",
                    name="auc_attekintes", fig_dir=fig_dir, show=show)
    tasks = sorted([e for e in comp["elemzes"].unique() if e.startswith("C")], key=lambda e: (e[1], e))
    if tasks:
        viz.plot_ml_auc(comp, tasks, labels, "AUC feladatonként (a 10 elsődleges jellemző az adott feladatban)",
                        name="auc_feladatonkent", fig_dir=fig_dir, show=show)
        out.append(fig_dir / "auc_feladatonkent.png")
    viz.plot_ml_roc(t["roc"], comp, ("A", "B"), {"A": labels["A"], "B": labels["B"]}, name="roc", fig_dir=fig_dir,
                    show=show)
    viz.plot_ml_null(t["null"], res, ("A", "B"), {"A": "A", "B": "B"}, name="null_eloszlas", fig_dir=fig_dir,
                     show=show)
    out += [fig_dir / f"{n}.png" for n in ("auc_attekintes", "roc", "null_eloszlas")]
    vs = t["fontossag_vs_statisztika"]
    if len(imp):
        a = vs[vs["elemzes"] == "A"].sort_values("fontossag_logreg", ascending=False)
        rows = [(f"{r.bemenet} ({r.feladat}.) · {r.kategoria}", r.bemenet) for r in a.itertuples()]
        grp = imp[(imp["elemzes"] == "A") & (imp["tipus"] != "jellemző")].drop_duplicates("bemenet")
        rows += [None] + [(f"együtt: {b}", b) for b in grp["bemenet"]]
        viz.plot_ml_importance(imp[imp["elemzes"] == "A"], coefs[coefs["elemzes"] == "A"] if len(coefs) else coefs,
                               rows, "A: a terv modellje – jellemzőfontosság (felirat: a statisztikai összevetés "
                               "kategóriája)", name="fontossag_terv", fig_dir=fig_dir, show=show)
        b = imp[imp["elemzes"] == "B"]
        if len(b):
            rows = [(f"{n}", n) for n in b.loc[b["tipus"] == "feladat", "bemenet"].drop_duplicates()]
            rows += [None] + [(n, n) for n in b.loc[b["tipus"] == "jellemző (minden feladat)", "bemenet"]
                              .drop_duplicates()]
            top = vs[vs["elemzes"] == "B"].sort_values("fontossag_logreg", ascending=False).head(10)
            rows += [None] + [(f"{r.bemenet} · {r.kategoria}", r.bemenet) for r in top.itertuples()]
            viz.plot_ml_importance(b, coefs[coefs["elemzes"] == "B"] if len(coefs) else coefs, rows,
                                   "B: minden feladat – fontosság feladatonként, jellemzőnként (minden feladatban "
                                   "együtt) és a 10 legfontosabb oszlop", name="fontossag_minden_feladat",
                                   fig_dir=fig_dir, show=show)
            out.append(fig_dir / "fontossag_minden_feladat.png")
        out.append(fig_dir / "fontossag_terv.png")
    return out


def write_extended(t, out_dir, meta, figures=True, summary_name="tablazatos_osszefoglalo.md"):
    """A kiegészítő elemzés táblái (CSV), a futás adatai (JSON), a generált összefoglaló és az ábrák. Visszaad: a
    fájlok listája."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for key, df in t.items():
        if key.startswith("_"):
            continue
        df.to_csv(out_dir / f"{key}.csv", index=False, encoding="utf-8")
        paths.append(out_dir / f"{key}.csv")
    meta = {**meta, "ido": t.get("_ido", {})}
    (out_dir / "futas_adatai.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str),
                                               encoding="utf-8")
    (out_dir / summary_name).write_text(extended_summary(t, meta), encoding="utf-8")
    paths += [out_dir / "futas_adatai.json", out_dir / summary_name]
    if figures:
        paths += extended_figures(t, out_dir / "abrak")
    return paths
