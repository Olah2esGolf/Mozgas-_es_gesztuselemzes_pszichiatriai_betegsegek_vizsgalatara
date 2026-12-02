"""A súlyosság-elemzés (mozgas/sulyossag.py) tesztjei kitalált adaton (valódi alanyadat nélkül)."""
import numpy as np
import pandas as pd
import pytest

from mozgas import sulyossag as S


def fake_tables(n_pairs=10, seed=0):
    """Kitalált bemenetek: n_pairs 1:1 pár (C9xx / DEP9xx), a pontszám egy mozgásjellemzőből és a csoportból."""
    rng = np.random.default_rng(seed)
    rows, vb, tb = [], [], []
    for i in range(n_pairs):
        par = f"Pair{i + 1}"
        for g, code in (("kontroll", f"C9{i:02d}"), ("beteg", f"DEP9{i:02d}")):
            sig = rng.normal()
            sick = g == "beteg"
            hamd = (15 if sick else 2) + (4 if sick else 1) * sig + rng.normal(0, 0.5)
            rows.append({"alany": code, "par": par, "kor": float(rng.integers(20, 60)),
                         "nem": "férfi" if i % 2 else "nő", "bmi": float(rng.normal(24, 3)), "hamd": hamd,
                         "bdi": 2 * hamd + rng.normal(0, 1), "diagnozis": "Depresszió" if sick and i % 3 else "",
                         "gyogyszeres": "igen" if sick and i % 2 else ("nem" if sick else "")})
            vb.append({"par": par, "alany": code, "csoport": g, "jel | x": sig + rng.normal(0, 0.2),
                       "zaj | y": rng.normal(), "ritka | z": rng.normal() if i < 2 else np.nan,
                       "terv: nem kell @3": 1.0})
            for f in S.POSTURE:
                tb.append({"alany": code, "feladat": S.POSTURE_TASK, "jellemzo": f, "ertek": rng.normal()})
            for f in S.SWAY:
                tb.append({"alany": code, "feladat": S.SWAY_TASK, "jellemzo": f,
                           "ertek": rng.normal() if "csipo" not in f else np.nan})
    return pd.DataFrame(vb), pd.DataFrame(tb), pd.DataFrame(rows)


def test_build_inputs_drops_sparse_and_excludes_targets():
    vb, tb, al = fake_tables()
    subj, X, info = S.build_inputs(vb, tb, al)
    assert len(subj) == 20 and X.shape[0] == 20
    assert "végtag: ritka | z" not in X.columns                  # 4/20 < 50%
    assert not any("csipo" in c for c in X.columns)
    assert not any(c.startswith("végtag: terv:") for c in X.columns)
    assert "hamd" not in X.columns and "bdi" not in X.columns and "csoport" not in X.columns
    assert set(S.DEMO) <= set(X.columns)
    assert (subj.groupby("par")["csoport"].nunique() == 2).all()


def test_build_inputs_rejects_incomplete_pair():
    vb, tb, al = fake_tables()
    al.loc[al["alany"] == "DEP900", "par"] = "Pair2"
    with pytest.raises(ValueError):
        S.build_inputs(vb, tb, al)


def test_within_pair_permutation_only_swaps_inside_pairs():
    y_group = np.array([0, 1] * 8)
    pairs = np.repeat([f"P{i}" for i in range(8)], 2)
    idx, exact = S.within_pair_permutations(y_group, pairs, 50)
    assert idx.shape == (50, 16) and not exact
    for row in idx:
        assert (pairs[row] == pairs).all()
        assert sorted(row) == list(range(16))
    assert (idx != np.arange(16)).any()


def test_partial_spearman_removes_covariate():
    rng = np.random.default_rng(1)
    z = rng.normal(size=200)
    x = z + 0.3 * rng.normal(size=200)
    y = z + 0.3 * rng.normal(size=200)
    r_raw = S.spearman(x, y)
    r, p, n = S.partial_spearman(x, y, z)
    assert r_raw > 0.7 and abs(r) < 0.2 and n == 200
    y2 = y + 2 * x
    assert S.partial_spearman(x, y2, z)[0] > 0.5


def test_bh_matches_definition():
    q = S.bh([0.01, 0.04, 0.03, np.nan])
    assert np.allclose(q, [0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, 1.0])


def test_regression_recovers_signal_and_no_leakage():
    vb, tb, al = fake_tables(12)
    subj, X, _ = S.build_inputs(vb, tb, al)
    sick = (subj["csoport"] == "beteg").to_numpy()
    Xs = X[sick].to_numpy(float)
    y = subj.loc[sick, "hamd"].to_numpy(float)
    ids = subj.loc[sick, "alany"].to_numpy()
    p, _ = S.nested_cv(Xs, y, ids, "ridge", "b", None)
    assert np.isfinite(p).all()
    leak = S.leakage_check(Xs, y, ids, "ridge", "b", None, folds=4)
    assert leak["rendben"].all()
    pairs = subj["par"].to_numpy()
    leak_a = S.leakage_check(X.to_numpy(float), subj["hamd"].to_numpy(float), pairs, "rf", "a", folds=2)
    assert leak_a["rendben"].all()


def test_regression_learns_strong_linear_signal():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(40, 5))
    y = 10 + 5 * X[:, 0] + rng.normal(0, 0.5, 40)
    pairs = np.repeat([f"P{i}" for i in range(20)], 2)
    p, ch = S.nested_cv(X, y, pairs, "ridge", "a")
    assert S.spearman(p, y) > 0.85 and len(ch) == 20


def test_group_model_and_oracle():
    vb, tb, al = fake_tables(10)
    subj, X, _ = S.build_inputs(vb, tb, al)
    y = subj["hamd"].to_numpy(float)
    yg = (subj["csoport"] == "beteg").to_numpy(int)
    P, score, oracle = S.group_model(X.to_numpy(float), y, yg, subj["par"].to_numpy())
    assert ((P >= 0) & (P <= 1)).all()
    lo, hi = np.minimum(oracle[yg == 0].min(), oracle.min()), oracle.max()
    assert ((score >= lo - 1e-9) & (score <= hi + 1e-9)).all()
    assert (oracle[yg == 1] > oracle[yg == 0].max()).all()


def test_power_analytic():
    r19 = S.min_detectable_rho(19)
    assert 0.55 < r19 < 0.7
    assert S.min_detectable_rho(40) < r19
    assert S.min_detectable_rho(19, alpha=0.0025) > r19
    assert abs(S.power_of_rho(r19, 19) - 0.8) < 0.01


def test_qc_check_flags_quality_following_prediction():
    vb, tb, al = fake_tables(10)
    subj, X, _ = S.build_inputs(vb, tb, al)
    rng = np.random.default_rng(5)
    qcs = pd.DataFrame({"alany": subj["alany"], **{c: rng.normal(size=len(subj)) for c in S.QC_COLS}})
    est = subj[["par", "alany", "csoport"]].assign(pontszam="HAM-D", valodi=subj["hamd"],
                                                   becsles_ridge=qcs["megbizhato_arany_1_4"].to_numpy() * 3 + 1,
                                                   becsles_rf=rng.normal(size=len(subj)))
    qc = S.qc_check(est, qcs, "a")
    assert qc[(qc["becsles"] == "becsles_ridge") & (qc["mutato"] == "megbizhato_arany_1_4")]["gyanu"].all()
    assert not qc[qc["becsles"] == "valodi"]["gyanu"].any()


def test_run_b_and_categories_small():
    vb, tb, al = fake_tables(10)
    subj, X, _ = S.build_inputs(vb, tb, al)
    tabs, nulls = S.run_b(subj, X, n_perm=5, n_boot=20, log=lambda *a: None)
    r = tabs["b_eredmenyek"]
    assert set(r["bemenet"]) == {"mozgás + demográfia", "csak demográfia", "átlagbecslő"}
    assert tabs["b_szivargas"]["rendben"].all()
    part = tabs["b_parcialis"]
    assert (part.groupby("pontszam")["m_bh"].first() == len(S.movement_columns(X))).all()
    assert S.category_b(0.01, 0.4, 3.0, 4.0, False).startswith("becsülhető")
    assert S.category_b(0.01, 0.4, 3.0, 4.0, True) == "jelzés"
    assert S.category_b(0.2, 0.4, 3.0, 4.0, False) == "nem kimutatható"
    assert S.category_a(0.01, 0.05) == "a csoporton túli többlet (jelzés)"
    assert S.category_a(0.01, -0.1) == "csoport-elkülönítés"
    assert S.category_a(0.3, 0.2) == "nem eredmény"


def test_run_a_small():
    vb, tb, al = fake_tables(8)
    al.loc[al["alany"] == "C900", "hamd"] = 6.0          # egy határeset
    subj, X, _ = S.build_inputs(vb, tb, al)
    tabs = S.run_a(subj, X, n_perm=4, n_boot=20, rf_perm=False, models=("ridge",), log=lambda *a: None)
    assert set(tabs["a_eredmenyek"]["becslo"]) == {"mozgás + demográfia", "csoportbecslő", "csoport-orákulum",
                                                     "csak demográfia"}
    assert tabs["a_szivargas"]["rendben"].all()
    assert len(tabs["a_becslesek"]) == 2 * len(subj)
    b = S.borderline(tabs["a_becslesek"], subj)
    assert len(b) >= 2 and "C900" in set(b["alany"])          # mindkét pontszám táblájában
    assert ((b["hamd"] >= 5) & (b["hamd"] <= 9)).all()


def test_describe_scores_runs():
    vb, tb, al = fake_tables(10)
    subj, X, _ = S.build_inputs(vb, tb, al)
    dist, agree, assoc = S.describe_scores(subj, al)
    assert set(dist["csoport"]) == {"kontroll", "beteg", "együtt"}
    assert {"kor", "BMI", "nem (férfi vs nő)", "gyógyszer (igen vs nem)"} <= set(assoc["valtozo"])
