"""A gépi tanulás (mozgas/ml.py) tesztjei kitalált adaton.

Ellenőrizzük, hogy a teszt párcsoport címkéje nem szivárog a modellbe, a permutáció párcsoporton belül marad, a
párhuzamos futás azonos az egyszálúval, a kovariáns-illesztés eltávolítja a technikai hatást, és a terv 5.2-es
kategóriáit.
"""
import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from mozgas import ml, osszevetes as O, pipeline


def _data(n_groups=10, shift=0.0, seed=0, n_feat=5):
    rng = np.random.default_rng(seed)
    groups = np.repeat([f"P{i:02d}" for i in range(n_groups)], 2)
    y = np.tile([0, 1], n_groups)
    X = rng.normal(size=(len(y), n_feat))
    X[:, :2] += shift * y[:, None]
    return X, y, groups


def test_auc_matches_sklearn_with_ties():
    y = np.array([0, 1, 0, 1, 1, 0, 1, 0])
    s = np.array([0.1, 0.4, 0.4, 0.8, 0.2, 0.2, 0.9, 0.5])
    assert ml.auc(y, s) == pytest.approx(roc_auc_score(y, s))


def test_metrics_within_pair_order():
    y = np.array([0, 1, 0, 1])
    s = np.array([0.2, 0.9, 0.6, 0.6])
    groups = np.array(["A", "A", "B", "B"])
    _, bacc, within = ml.metrics(y, s, groups, 0.5)
    assert within == pytest.approx((1 + 0.5) / 2)          # A: helyes, B: döntetlen
    assert bacc == pytest.approx(0.5 * (1.0 + 0.5))


def test_residualizer_removes_covariate():
    rng = np.random.default_rng(0)
    cov = rng.normal(size=200)
    f = 2.0 * cov + 0.1 * rng.normal(size=200)
    X = np.column_stack([f, rng.normal(size=200), cov])
    r = ml.Residualizer([([0], [2])]).fit(X)
    out = r.transform(X)
    assert out.shape == (200, 2)                            # a kovariáns oszlop kimarad
    assert abs(np.corrcoef(out[:, 0], cov)[0, 1]) < 1e-6
    assert np.allclose(out[:, 1], X[:, 1])                  # a nem illesztett jellemző változatlan


def test_permutation_labels_stay_within_groups():
    groups = np.array(["A", "A", "B", "B", "C", "C", "D", "D", "D", "D"])
    y = np.array([0, 1, 1, 0, 0, 1, 0, 1, 1, 0])
    labels, exact = ml.permutation_labels(y, groups, n_perm=1000)
    assert exact and len(labels) == 2 * 2 * 2 * 6 and len({tuple(r) for r in labels}) == len(labels)
    for g in np.unique(groups):
        assert (labels[:, groups == g].sum(axis=1) == y[groups == g].sum()).all()
    labels, exact = ml.permutation_labels(y, groups, n_perm=10)
    assert not exact and labels.shape == (10, 10)


def test_test_group_labels_do_not_leak():
    # a teszt párcsoport címkéjének megváltoztatása nem változtathatja meg a rá adott előrejelzést
    X, y, groups = _data(8, shift=1.0)
    s1, _, _ = ml.nested_cv(X, y, groups, "logreg")
    y2 = y.copy()
    m = groups == "P03"
    y2[m] = 1 - y2[m]
    s2, _, _ = ml.nested_cv(X, y2, groups, "logreg")
    assert np.allclose(s1[m], s2[m])
    assert not np.allclose(s1[~m], s2[~m])                  # a többi foldban viszont tanítóadat lett


def test_inner_folds_use_training_groups_only():
    groups = np.repeat([f"P{i}" for i in range(9)], 2)
    folds = ml.inner_folds(groups, 4, seed=3)
    assert len(folds) == 4 and np.all(np.sum(folds, axis=0) == 1)       # partíció
    for f in folds:                                                     # egy párcsoport sosem kerül ketté
        for g in np.unique(groups):
            assert f[groups == g].all() or not f[groups == g].any()


def test_signal_detected_and_null_not():
    X, y, groups = _data(10, shift=2.0)
    res = ml.analyze(X, y, groups, "logreg", n_perm=30, n_boot=100)
    assert res["auc"] > 0.9 and res["perm_p"] <= 1 / 31 + 1e-12 and res["auc_also"] > 0.7
    X0, y0, g0 = _data(10, shift=0.0, seed=5)
    res0 = ml.analyze(X0, y0, g0, "logreg", n_perm=30, n_boot=100)
    assert res0["perm_p"] > 0.05


def test_parallel_null_is_identical():
    X, y, groups = _data(6, shift=0.5)
    labels, _ = ml.permutation_labels(y, groups, n_perm=12)
    a = ml.permutation_null(X, labels, groups, "logreg", n_jobs=1)
    b = ml.permutation_null(X, labels, groups, "logreg", n_jobs=2)
    assert np.allclose(a, b)


def test_ml_category():
    assert ml.ml_category(0.01, 0.05) == "érdemi"
    assert ml.ml_category(0.01, -0.02) == "jelzésértékű"
    assert ml.ml_category(0.2, 0.3) == "nem eredmény"
    assert ml.ml_category(np.nan, 0.3) == "nem eredmény"


@pytest.mark.parametrize("model", ["svm", "rf", "mlp"])
def test_other_models_run(model):
    X, y, groups = _data(4, shift=1.5)
    s, chosen, _ = ml.nested_cv(X, y, groups, model)
    assert np.isfinite(s).all() and len(chosen) == 4


def test_run_ml_tables():
    feat, tech, qct, win = O.synthetic_inputs(8, {"globalis_sebesseg_p90 | egész test": -1.5})
    plan = O.plan_features()
    rec = O.recording_table(feat, tech, qct, plan)
    vals = O.select_values(rec, O.rule_decisions(O.balance_table(rec), plan))
    out = ml.run_ml(vals, rec, plan, win, n_perm=4, n_boot=50, models=("logreg",), log=lambda *a: None)
    res = out["ml_eredmenyek"]
    assert set(zip(res["bemenet"], res["valtozat"])) == {
        ("mozgás", "fő"), ("csak-minőség", "nyers"), ("csak-minőség", "illesztett"),
        ("mozgás", "É-ML1: technikai kovariánsokra illesztve"), ("mozgás", "É-ML2: 13 jellemző")}
    assert res.set_index("valtozat").loc["É-ML2: 13 jellemző", "n_bemenet"] == 13
    assert res.set_index("valtozat").loc["fő", "n_bemenet"] == 10
    # a csak kontrollos S99 kimarad; 8 párcsoport + a 2 + 2-es S01
    subj = out["ml_alanyok"].query("valtozat == 'fő'")
    assert "C999" not in set(subj["alany"]) and len(subj) == 18
    assert pipeline.check_lopo(out["ml_felosztas"], sorted(subj["par"].unique())) == []
    comp = out["ml_osszevetes"].iloc[0]
    assert comp["minoseg_valtozat"] in ("nyers", "illesztett") and np.isfinite(comp["delta_also"])
    assert len(out["ml_fontossag"]) == 10 and "egyutthato_std_atlag" in out["ml_fontossag"]


# ------------------------------------------------------------------ kiegészítő elemzés (run_extended)
def _block_data(n_groups=8, shift=1.0, seed=0):
    # két "feladat": 0–2. oszlop az 1., 3–5. oszlop a 2. feladat; a 2. feladat hiányzik az első három párcsoportnál
    X, y, groups = _data(n_groups, shift=shift, seed=seed, n_feat=6)
    X[np.isin(groups, ["P00", "P01", "P02"]), 3:] = np.nan
    blocks = (("1", [0, 1, 2]), ("2", [3, 4, 5]))
    names = tuple(f"j{j} @{1 if j < 3 else 2}" for j in range(6))
    return X, y, groups, blocks, names


def test_task_imputer_uses_training_rows_only():
    X, y, groups, blocks, names = _block_data()
    tr = ~np.isin(groups, ["P00", "P05"])
    imp = ml.TaskImputer(blocks, names, indicator=True).fit(X[tr])
    assert np.allclose(imp.medians_, np.nanmedian(X[tr], axis=0))
    assert imp.names_out_[-1] == "hiányzik: 2. feladat" and len(imp.names_out_) == 7
    Z = imp.transform(X[~tr])
    test_missing = np.isin(groups[~tr], ["P00"])            # a P00-nál a 2. feladat hiányzik
    assert np.allclose(Z[test_missing, 3:6], imp.medians_[3:6]) and (Z[test_missing, 6] == 1).all()
    assert (Z[~test_missing, 6] == 0).all() and np.isfinite(Z).all()
    # min_observed: a ritkán megfigyelt oszlop kimarad, és nincs belőle hiányjelző
    X2 = X.copy()
    X2[2:, 0] = np.nan
    imp2 = ml.TaskImputer(blocks, names, True, min_observed=0.25).fit(X2)
    assert names[0] not in imp2.names_out_ and imp2.transform(X2).shape[1] == len(imp2.names_out_)
    assert ml.TaskImputer(blocks, names, indicator=False).fit(X).transform(X).shape == (len(X), 6)


def test_metrics_full_sensitivity_specificity():
    y = np.array([0, 1, 0, 1, 0, 1])
    s = np.array([0.2, 0.9, 0.7, 0.3, 0.1, 0.8])
    groups = np.array(["A", "A", "B", "B", "C", "C"])
    a, bacc, within, sens, spec = ml.metrics(y, s, groups, 0.5, full=True)
    assert sens == pytest.approx(2 / 3) and spec == pytest.approx(2 / 3) and bacc == pytest.approx(2 / 3)
    assert ml.metrics(y, s, groups, 0.5) == (a, bacc, within)          # a régi alak változatlan


def test_fold_metrics_single_class_fold():
    y = np.array([0, 1, 0, 1, 0])
    s = np.array([0.2, 0.9, 0.7, 0.3, 0.4])
    groups = np.array(["A", "A", "B", "B", "Z"])                        # Z: csak kontroll
    f = ml.fold_metrics(y, s, groups, 0.5).set_index("teszt_par")
    assert f.loc["A", "auc"] == 1.0 and f.loc["B", "auc"] == 0.0
    assert np.isnan(f.loc["Z", "auc"]) and np.isnan(f.loc["Z", "kiegyensulyozott_pontossag"])
    assert f.loc["Z", "pontossag"] == 1.0
    ev = ml.evaluate(y, s, groups, "logreg", n_boot=50)
    assert np.isfinite(ev["auc"]) and ev["hajtas_auc_atlag"] == pytest.approx(0.5)


def test_split_check_passes_and_detects_overlap():
    X, y, groups = _data(9)
    subjects = np.array([f"S{i}" for i in range(len(y))])
    t = ml.split_check(groups, subjects, y)
    assert len(t) == 9 and (t[["atfedes_par", "atfedes_alany", "belso_atfedes"]] == 0).all().all()
    assert t["belso_particio"].all() and set(t["teszt_osztalyok"]) == {"1 kontroll + 1 beteg"}
    bad = subjects.copy()
    bad[3] = bad[0]                                                     # egy alany két párcsoportban
    with pytest.raises(AssertionError):
        ml.split_check(groups, bad, y)


@pytest.mark.parametrize("with_imputer", [False, True])
def test_leakage_check_on_pipeline(with_imputer):
    X, y, groups, blocks, names = _block_data()
    imp = ml.TaskImputer(blocks, names, True) if with_imputer else None
    t = ml.leakage_check(X, y, groups, "logreg", imputer=imp)
    assert len(t) == 8 and t["rendben"].all()


def test_task_imputer_test_labels_do_not_leak():
    X, y, groups, blocks, names = _block_data(shift=1.0)
    imp = ml.TaskImputer(blocks, names, True)
    s1, _, _ = ml.nested_cv(X, y, groups, "logreg", imputer=imp)
    y2 = y.copy()
    m = groups == "P01"
    y2[m] = 1 - y2[m]
    s2, _, _ = ml.nested_cv(X, y2, groups, "logreg", imputer=imp)
    assert np.allclose(s1[m], s2[m]) and np.isfinite(s1).all()


def test_extended_values_keep_plan_decisions():
    feat, tech, qct, _ = O.synthetic_inputs(8)
    plan = O.plan_features()
    rec = O.recording_table(feat, tech, qct, plan)
    dec = O.rule_decisions(O.balance_table(rec), plan)
    vals, xp, _, _, dec_x = ml.extended_values(feat, tech, qct, plan)
    own = xp[xp["terv_sor"]].set_index("mutato")
    for m, row in own.iterrows():                                       # a terv saját sorain a terv döntése
        assert tuple(dec_x.loc[m, ["k1", "k3"]]) == tuple(dec.loc[row["alap_mutato"], ["k1", "k3"]])
    assert set(xp["feladat"]) == {"2", "3"} and xp["mutato"].str.contains(" @").all()


def test_run_extended_tables_and_null_reuse():
    feat, tech, qct, win = O.synthetic_inputs(8, {"torzs_oldal_szoras_fok | törzs": -1.5})
    plan = O.plan_features()
    rec = O.recording_table(feat, tech, qct, plan)
    vals = O.select_values(rec, O.rule_decisions(O.balance_table(rec), plan))
    old = ml.run_ml(vals, rec, plan, win, n_perm=4, n_boot=30, models=("logreg",), log=lambda *a: None)
    out = ml.run_extended(feat, tech, qct, win, stats_tables=old, n_perm=4, n_boot=30, models=("logreg", "svm"),
                          n_seeds=2, n_rep=2, log=lambda *a: None)
    res = out["eredmenyek"].set_index(["elemzes", "modell"])
    assert {"A", "A1", "A2", "A3", "B", "B1", "B2", "C2", "C3"} <= set(res.index.get_level_values(0))
    assert res.loc[("A", "logreg"), "null_forras"].startswith("outputs/stats")       # azonos pontszám → újrahasznosítva
    assert res.loc[("A", "svm"), "null_forras"] == "új" and res.loc[("A", "logreg"), "n_perm"] == 4
    assert res.loc[("A1", "logreg"), "n_alany"] == res.loc[("A", "logreg"), "n_alany"] + 1    # a csak kontrollos S99
    for c in ("erzekenyseg", "spec_also", "hajtas_auc_szoras", "mag_auc_szoras"):
        assert c in res and np.isfinite(res.loc[("A", "logreg"), c])
    assert (out["felosztas_ellenorzes"][["atfedes_par", "atfedes_alany", "belso_atfedes"]] == 0).all().all()
    assert out["szivargas_ellenorzes"]["rendben"].all()
    comp = out["osszevetes_minoseggel"].set_index(["elemzes", "modell"])
    assert np.isfinite(comp.loc[("A", "logreg"), "delta_also"]) and comp.loc[("B", "svm"), "minoseg_elemzes"]
    assert set(out["feladatonkent"]["feladat"]) == {"2", "3"}
    imp = out["fontossag"]
    assert {"jellemző", "jellemzőpár", "feladat", "oszlop", "jellemző (minden feladat)"} <= set(imp["tipus"])
    vs = out["fontossag_vs_statisztika"]
    assert set(vs["elemzes"]) == {"A", "B"} and "iranyegyezes" in vs                # a B-nél a bemenet δ-jából
    assert vs.loc[vs["elemzes"] == "B", "iranyegyezes"].notna().all()
    assert len(out["roc"]) and len(out["null"]) and len(out["magok"]) == 2 * 2 * 2
