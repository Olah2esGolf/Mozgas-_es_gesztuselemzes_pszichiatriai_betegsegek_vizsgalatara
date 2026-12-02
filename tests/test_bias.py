"""A becslő-ellenőrzés (mozgas.bias) tesztjei: a statisztikai eszközök kitalált párokon, az ablakok a valódi adaton."""
import numpy as np
import pandas as pd
import pytest

from mozgas import bias, io
from mozgas.cleaning import iter_clean

from _pelda import K, needs

needs_data = needs(f"{K}_1")


# ------------------------------------------------------------------ geometria
def test_body_yaw_sign():
    # kamera felé néző test: bal váll a kép jobb oldalán (+x), a nyak a csípő fölött (−y) -> 0°
    kp = np.zeros((1, 70, 3))
    from mozgas.skeleton import KP
    kp[0, KP["left_shoulder"]], kp[0, KP["right_shoulder"]] = (0.2, -1.4, 0), (-0.2, -1.4, 0)
    kp[0, KP["left_hip"]], kp[0, KP["right_hip"]] = (0.1, -0.9, 0), (-0.1, -0.9, 0)
    kp[0, KP["neck"]] = (0, -1.5, 0)
    assert bias.body_yaw_deg(kp)[0] == pytest.approx(0, abs=1e-6)
    back = kp.copy()
    back[..., 0] *= -1                       # háttal: a bal oldal a kép bal oldalán
    assert abs(bias.body_yaw_deg(back)[0]) == pytest.approx(180, abs=1e-6)
    side = kp[..., [2, 1, 0]].copy()         # a vállvonal a mélység irányában: profil
    side[..., 0] = 0
    side[0, KP["left_shoulder"], 2], side[0, KP["right_shoulder"], 2] = 0.2, -0.2
    side[0, KP["left_hip"], 2], side[0, KP["right_hip"], 2] = 0.1, -0.1
    assert abs(bias.body_yaw_deg(side)[0]) == pytest.approx(90, abs=1e-6)


def test_cliffs_delta():
    assert bias.cliffs_delta([2, 3], [0, 1]) == 1.0
    assert bias.cliffs_delta([0, 1], [2, 3]) == -1.0
    assert bias.cliffs_delta([1, 2], [1, 2]) == 0.0


# ------------------------------------------------------------------ statisztikai eszközök, szintetikus párokon
def test_too_few_pairs_refused():
    d = bias.synthetic_pairs(n_pairs=1, windows=5)
    subj = bias.subject_level(d, ["gyanus_arany"])
    with pytest.raises(ValueError, match="legalább"):
        bias.paired_comparison(subj, ["gyanus_arany"])
    with pytest.raises(ValueError, match="legalább"):
        bias.mixed_model(d, "gyanus_arany")
    with pytest.raises(ValueError, match="legalább"):
        bias.quality_classifier(d, n_perm=10)


def test_check_pairs_rejects_bad_pairing():
    d = bias.synthetic_pairs(n_pairs=6, windows=3)
    # egycsoportos párcsoport: kimarad, és így 5 teljes párcsoport kevés
    one_sided = d.copy()
    one_sided.loc[one_sided["alany"] == "C901", "csoport"] = "beteg"
    assert bias.check_pairs(one_sided, min_pairs=5) == ["S02", "S03", "S04", "S05", "S06"]
    with pytest.raises(ValueError, match="legalább"):
        bias.check_pairs(one_sided)
    # egy alany nem lehet két párcsoportban
    moved = d.copy()
    moved.loc[(moved["alany"] == "C901") & (moved["feladat"] == "1"), "par"] = "S02"
    with pytest.raises(ValueError, match="több párcsoportban"):
        bias.check_pairs(moved)


def _grouped_pairs(n_pairs=7, windows=4, seed=11, **kw):
    # kitalált párok, de az első két pár egy 2 + 2-es párcsoport, és van egy
    # csak-kontroll párcsoport
    d = bias.synthetic_pairs(n_pairs=n_pairs, windows=windows, seed=seed, **kw)
    d.loc[d["par"] == "S02", "par"] = "S01"
    extra = d[d["alany"] == "C903"].assign(alany="C999", par="S99")
    extra["felvetel"] = extra["felvetel"].str.replace("C903", "C999")
    return pd.concat([d, extra], ignore_index=True)


def test_pair_groups_in_paired_tools():
    d = _grouped_pairs(group_effect=1.5)
    assert bias.check_pairs(d) == ["S01", "S03", "S04", "S05", "S06", "S07"]
    subj = bias.subject_level(d, ["gyanus_arany"])
    t = bias.paired_comparison(subj, ["gyanus_arany"], n_boot=50).iloc[0]
    assert t["n_par"] == 6                                     # a 2 + 2-es egy pár, a csak-kontroll kimarad
    s01 = subj[subj["par"] == "S01"].groupby("csoport")["gyanus_arany"].median()
    others = subj[subj["par"].isin(["S03", "S04", "S05", "S06", "S07"])].pivot(
        index="par", columns="csoport", values="gyanus_arany")
    diffs = np.append((others["beteg"] - others["kontroll"]).to_numpy(), s01["beteg"] - s01["kontroll"])
    assert t["kulonbseg_median"] == pytest.approx(np.median(diffs))
    # osztályozó: a 2 + 2-es párcsoport egy fold, a permutáció a csoportlétszámot tartja (C(4, 2) = 6 kiosztás)
    rec = d.groupby(["par", "alany", "csoport", "feladat", "felvetel"], as_index=False)[bias.QC_FEATURES].mean()
    r = bias.quality_classifier(rec, n_perm=1000)
    assert r["perm_egzakt"] and len(r["null_auc"]) == 6 * 2 ** 5
    split = r["felosztas"].set_index("teszt_par")
    assert split.loc["S01", "teszt_alanyok"] == "C901, C902, DEP901, DEP902" and "S99" not in split.index
    assert (split["atfedes_alany"] == "").all()
    assert set(r["alany_pontszam"]["alany"]) == set(rec.loc[rec["par"] != "S99", "alany"])


def test_paired_comparison_detects_effect():
    strong = bias.subject_level(bias.synthetic_pairs(n_pairs=12, windows=10, group_effect=1.5, seed=1),
                                ["gyanus_arany", "zaj_diff2_xy_mm"])
    t = bias.paired_comparison(strong, ["gyanus_arany", "zaj_diff2_xy_mm"], n_boot=500)
    assert (t["wilcoxon_p"] < 0.01).all()
    assert (t["cliff_also"] > 0.3).all() and (t["cliff_felso"] <= 1).all()
    null = bias.subject_level(bias.synthetic_pairs(n_pairs=12, windows=10, group_effect=0.0, seed=2), ["gyanus_arany"])
    t0 = bias.paired_comparison(null, ["gyanus_arany"], n_boot=500)
    assert t0["cliff_also"].iloc[0] < 0 < t0["cliff_felso"].iloc[0]
    # rétegezve (feladatonként) is lefut
    by_task = bias.subject_level(bias.synthetic_pairs(n_pairs=8, windows=5, seed=3), ["gyanus_arany"], by=["feladat"])
    assert len(bias.paired_comparison(by_task, ["gyanus_arany"], by="feladat", n_boot=100)) == 5


def test_mixed_model_recovers_effects():
    d = bias.synthetic_pairs(n_pairs=30, windows=15, group_effect=0.8, tau=0.4, seed=4)
    res = bias.mixed_model(d, "gyanus_arany", numeric=("mozgas_log", "kamera_z_m", "tajolas_fok"),
                           categorical=("feladat",), transform="logit")
    c = res["egyutthatok"].set_index("tag")
    g = c.loc["csoport=beteg (ref: kontroll)"]
    assert g["szint"] == "alany" and g["df"] == 60 - 2
    assert abs(g["becsles"] - 0.8) < 3 * g["se"]
    assert c.loc["mozgas_log", "becsles"] == pytest.approx(0.6, abs=0.03)
    assert c.loc["kamera_z_m", "becsles"] == pytest.approx(0.3, abs=0.05)
    assert c.loc["tajolas_fok", "becsles"] == pytest.approx(0.01, abs=0.002)
    assert res["tau2"] == pytest.approx(0.4 ** 2, rel=0.5)
    assert res["sigma2"] == pytest.approx(0.3 ** 2, rel=0.1)
    # nullhatásnál a becslés a 0 közelében (|t| < 3); a körülmények kategóriaként is mehetnek
    # (200 szimulált nulladaton, 10 párral a 95%-os intervallum lefedettsége 93% volt)
    d0 = bias.synthetic_pairs(n_pairs=30, windows=15, group_effect=0.0, seed=5)
    c0 = bias.mixed_model(d0, "gyanus_arany", transform="logit")["egyutthatok"].set_index("tag")
    assert abs(c0.loc["csoport=beteg (ref: kontroll)", "t"]) < 3
    assert "tajolas_sav=profil (ref: szemből)" in c0.index


def test_mixed_model_matches_ols_without_subject_effect():
    # τ = 0 és kiegyensúlyozott adat: a fix hatások egyeznek a sima legkisebb négyzetekkel
    d = bias.synthetic_pairs(n_pairs=10, windows=10, tau=0.0, seed=6)
    res = bias.mixed_model(d, "zaj_diff2_xy_mm", numeric=("mozgas_log",), categorical=(), transform="log")
    X = np.column_stack([np.ones(len(d)), (d["csoport"] == "beteg").to_numpy(float), d["mozgas_log"]])
    beta = np.linalg.lstsq(X, np.log(d["zaj_diff2_xy_mm"]), rcond=None)[0]
    assert res["egyutthatok"]["becsles"].to_numpy() == pytest.approx(beta, abs=0.02)


def test_quality_classifier_power_and_null():
    strong = bias.subject_level(bias.synthetic_pairs(n_pairs=10, windows=8, group_effect=2.0, tau=0.2, seed=7),
                                bias.QC_FEATURES, by=["feladat"])
    r = bias.quality_classifier(strong, n_perm=200)
    assert r["auc"] > 0.9 and r["paros_helyes_arany"] >= 0.8
    assert r["perm_p"] < 0.05 and not r["perm_egzakt"]
    assert set(r["alany_pontszam"]["alany"]) == set(strong["alany"])
    null = bias.subject_level(bias.synthetic_pairs(n_pairs=6, windows=8, group_effect=0.0, seed=8),
                              bias.QC_FEATURES, by=["feladat"])
    r0 = bias.quality_classifier(null, n_perm=1000)
    assert r0["perm_egzakt"] and len(r0["null_auc"]) == 2 ** 6
    assert r0["perm_p"] > 0.05


def test_matched_difference_removes_confounding():
    # nincs csoporthatás, de a betegek többet mozognak és a hiba a mozgással nő:
    # a nyers különbség pozitív, az illesztett közel 0
    d = bias.synthetic_pairs(n_pairs=1, windows=400, group_effect=0.0, motion_shift=1.0, tau=0.0, seed=9)
    m = bias.matched_difference(d, ["gyanus_arany"], cells=("mozgas_sav", "kamera_sav", "tajolas_sav", "feladat"))
    row = m.iloc[0]
    assert row["kulonbseg_nyers"] > 0.01
    assert abs(row["kulonbseg_illesztett"]) < 0.3 * row["kulonbseg_nyers"]
    assert 0 < row["kontroll_kozos_arany"] <= 1 and 0 < row["beteg_kozos_arany"] <= 1


def test_subject_level_aggregation():
    # arány: átlag (az ablakok többsége 0 -> a medián 0 volna), zaj: medián
    d = pd.DataFrame({"par": "P", "alany": "C1", "csoport": "kontroll", "feladat": "2",
                      "megbizhatatlan_arany": [0, 0, 0, 0.8], "zaj_diff2_xy_mm": [1, 2, 3, 40]})
    s = bias.subject_level(d, ["megbizhatatlan_arany", "zaj_diff2_xy_mm"], by=("feladat",)).iloc[0]
    assert s["megbizhatatlan_arany"] == pytest.approx(0.2) and s["zaj_diff2_xy_mm"] == pytest.approx(2.5)
    assert bias.subject_level(d, ["zaj_diff2_xy_mm"], agg="mean").iloc[0]["zaj_diff2_xy_mm"] == pytest.approx(11.5)


def test_matched_difference_weights_subjects_equally():
    # 2 + 2-es párcsoport, egy cella: az egyik kontrollnak sokkal több ablaka van -> a csoport értéke mégis a két
    # alany átlagának átlaga; a 3-nál kevesebb ablakos alany a cellából kimarad
    rows = [("C1", "kontroll", 0.0, 30), ("C2", "kontroll", 1.0, 3), ("D1", "beteg", 0.5, 4), ("D2", "beteg", 0.9, 2)]
    d = pd.DataFrame([{"par": "P1", "alany": s, "csoport": g, "gyanus_arany": v, "mozgas_sav": "a"}
                      for s, g, v, n in rows for _ in range(n)])
    m = bias.matched_difference(d, ["gyanus_arany"], cells=("mozgas_sav",)).iloc[0]
    assert m["kontroll_illesztett"] == pytest.approx(0.5) and m["beteg_illesztett"] == pytest.approx(0.5)
    assert m["kontroll_nyers"] == pytest.approx(0.5) and m["beteg_nyers"] == pytest.approx(0.7)
    assert m["beteg_kozos_arany"] == pytest.approx(4 / 6) and m["kontroll_kozos_arany"] == 1.0
    cs = bias.common_support(d, cells=("mozgas_sav",))
    assert cs[d["alany"] == "D2"].sum() == 0 and cs[d["alany"] != "D2"].all()


def test_group_effect_models_strata_and_resolution():
    d = bias.synthetic_pairs(n_pairs=8, windows=6, group_effect=0.0, seed=12)
    d["kep_meret"] = np.where(d["alany"].isin(["C901", "DEP901"]), "1280x720", "1920x1080")
    t, coefs = bias.group_effect_models(d, ["gyanus_arany", "zaj_diff2_xy_mm"])
    assert (t["hiba"] == "").all() and t["kovariansok"].str.contains("kep_meret").all()
    assert "kep_meret=1280x720 (ref: 1920x1080)" in set(coefs["tag"])
    assert t["q_bh"].notna().all() and t["csoport_szorzo"].gt(0).all()
    # feladatonként: a feladat egyszintű, kimarad a modellből; ha a referenciaszint hiányzik, a leggyakoribb lesz az
    tt, cc = bias.group_effect_models(d, ["gyanus_arany"], by="feladat", reference={"tajolas_sav": "nincs ilyen"})
    assert len(tt) == 5 and not tt["kovariansok"].str.contains("feladat").any()
    assert (tt["hiba"] == "").all()
    refs = cc.loc[cc["tag"].str.startswith("tajolas_sav="), "tag"].str.extract(r"ref: (.+)\)")[0]
    assert len(refs) and not (refs == "nincs ilyen").any()


def test_group_effect_models_resolution_confounded_with_task():
    # mint a főpróbában: csak az egyik feladat más felbontású → a felbontás a feladattal egybeesik, kimarad
    d = bias.synthetic_pairs(n_pairs=8, windows=4, seed=13)
    d["kep_meret"] = np.where(d["feladat"] == "5", "1920x1080", "1280x720")
    t, _ = bias.group_effect_models(d, ["gyanus_arany"])
    assert (t["hiba"] == "").all() and not t["kovariansok"].str.contains("kep_meret").any()
    assert t["kovariansok"].str.contains("feladat").all()


def test_residualize_removes_conditions():
    d = bias.synthetic_pairs(n_pairs=8, windows=10, group_effect=0.0, motion_shift=1.0, tau=0.0, seed=13)
    rec = bias.recording_level(d)
    r = bias.residualize(rec, ["zaj_diff2_xy_mm"])
    y = np.log(rec["zaj_diff2_xy_mm"])
    assert abs(np.corrcoef(y, rec["mozgas_log"])[0, 1]) > 0.5            # a nyers zaj a mozgással nő
    assert abs(np.corrcoef(r["zaj_diff2_xy_mm"], rec["mozgas_log"])[0, 1]) < 1e-6
    assert "csoport" in r and (r["csoport"] == rec["csoport"]).all()     # a címkét nem használja, nem is változtatja


def test_quality_classifier_parallel_is_identical():
    rec = bias.recording_level(bias.synthetic_pairs(n_pairs=7, windows=4, group_effect=0.5, seed=14))
    a = bias.quality_classifier(rec, n_perm=40, n_jobs=1)
    b = bias.quality_classifier(rec, n_perm=40, n_jobs=2)
    assert a["auc"] == b["auc"] and a["perm_p"] == b["perm_p"]
    assert np.array_equal(a["null_auc"], b["null_auc"])


def test_qc_statistics_on_grouped_pairs():
    d = _grouped_pairs(n_pairs=8, windows=8, seed=15, group_effect=1.0)
    s = bias.qc_statistics(d, n_boot=50, n_perm=30)
    p = s["paros_qc"]
    assert set(p["feladat"]) == {"1", "2", "3", "4", "5"} and (p["n_par"] == 7).all()   # S99 (csak kontroll) kimarad
    assert set(s["kevert_modell_qc_feladatonkent"]["reteg"]) == {"1", "2", "3", "4", "5"}
    assert (s["kevert_modell_qc"]["hiba"] == "").all() and (s["kevert_modell_qc_felvetel"]["hiba"] == "").all()
    clf = s["osztalyozo"].set_index(["reteg", "valtozat"])
    assert ("összes", "illesztett") in clf.index and len(clf) == 12 and (clf["hiba"] == "").all()
    split = s["lopo_felosztas"]
    assert len(split) == 7 and (split["atfedes_alany"] == "").all() and "S99" not in set(split["teszt_par"])
    m = s["illesztett_osszesito"]
    assert set(m["feladat"]) == {"1", "2", "3", "4", "5", "összes"}
    assert m["nyers_wilcoxon_p"].between(0, 1).all()


def test_report_tables_on_synthetic():
    d = bias.synthetic_pairs(n_pairs=2, windows=20, seed=10)
    tech = pd.DataFrame([{"alany": s, "par": p, "csoport": g, "felvetel": f"{s}_1", "hossz_s": 10.0,
                          "kep_szelesseg_px": 1280, "kep_magassag_px": 720, "fps": 30.0, "fps_forras": "kézi",
                          "fokusz_px": 1468.6, "kamera_z_median_m": 5.0, "latszo_magassag_px": 420.0, "mm_per_px": 3.4,
                          "ref_felvetel": f"{s}_1", "ref_tpose_frame_db": 30,
                          **{c: 1.0 for c in [*bias.REF_BONES, "boka_orr_lanc_cm"]}}
                         for (p, s, g) in d[["par", "alany", "csoport"]].drop_duplicates().itertuples(index=False)])
    t = bias.report_tables(d, tech)
    assert set(t) >= {"ablakok", "savok", "illesztett_kulonbseg", "technikai_alany", "feladatok"}
    assert set(t["illesztett_kulonbseg"]["par"]) == {"S01", "S02"}


# ------------------------------------------------------------------ valódi adat
@needs_data
def test_windows_on_real_recording():
    rec = next(iter_clean([f"{K}_1"]))
    rows = bias.recording_windows(rec, pair_id="P01")
    W = int(round(bias.WINDOW_S * rec["fps"]))
    assert len(rows) == len(rec["kp3d"]) // W
    df = pd.DataFrame(rows)
    shares = [c for c in df.columns if c.endswith("_arany")]
    assert ((df[shares] >= 0) & (df[shares] <= 1)).all().all()
    # az ablakok átlaga = a felvétel arányai ugyanazokon a képkockákon
    n = len(rows) * W
    from mozgas.skeleton import BODY
    assert df["gyanus_hampel_arany"].mean() == pytest.approx(rec["mask"]["hampel"][:n, BODY].mean())
    assert df["megbizhatatlan_arany"].mean() == pytest.approx(1 - rec["frame_ok"][:n].mean())
    assert (df["kamera_z_m"].between(4, 7)).all() and (df["tajolas_fok"].median() < 30)
    tech = bias.technical_row(rec, "P01")
    assert tech["fokusz_per_kepatlo"] == pytest.approx(1.0, abs=1e-3)
    assert 140 < tech["boka_orr_lanc_cm"] < 180
