"""Az elemzési terv statisztikai részének (mozgas/osszevetes.py) tesztjei kitalált bemeneten (synthetic_inputs).

Ellenőrizzük a jellemzőlistát és az irányokat, az egyoldali
próbát, a K6 egyensúly-szabályt, a változatok kizárásait, a K7-et és a K8-at, a rögzített BH-családméretet, a
kevert modellt (párcsoport véletlen hatás, kovariánsok) és az 5.1 kategóriáit ismert hatásokon; az É5-öt
(finom ág), az É6-ot (párcsoport-kihagyás), az e1_eltunik jelzőt és az alanyszintű táblát.
"""
import json

import numpy as np
import pandas as pd
import pytest

from mozgas import bias, osszevetes as O, reliability

EFFECTS = {"globalis_sebesseg_p90 | egész test": -1.5, "torzs_elore_fok | törzs": 1.5, "fej_elore_fok | fej": -1.5}


@pytest.fixture(scope="module")
def inputs():
    return O.synthetic_inputs(14, EFFECTS)


@pytest.fixture(scope="module")
def stats_tables(inputs):
    feat, tech, qct, _ = inputs
    plan = O.plan_features()
    rec = O.recording_table(feat, tech, qct, plan)
    bal = O.balance_table(rec)
    dec = O.rule_decisions(bal, plan)
    primary = O.select_values(rec, dec)
    prim = O.paired_tests(primary, plan, n_boot=200)
    mm = O.mixed_models(primary, plan)
    sens = O.sensitivity(rec, dec, plan, n_boot=100)
    valid = O.validity_table(rec, dec, plan)
    return {"plan": plan, "rec": rec, "dec": dec, "primary": primary, "prim": prim, "mm": mm, "sens": sens,
            "res": O.results_table(prim, mm, sens, valid, plan)}


def test_plan_features_match_final_list():
    plan = O.plan_features()
    assert len(plan) == len(reliability.VEGLEGES_JAVASLAT) == 13
    assert (plan["csalad"] == "elsődleges").sum() == 10 and (plan["csalad"] == "másodlagos").sum() == 3
    assert set(plan["feladat"]) == {"2", "3"} and plan["mutato"].is_unique
    one_sided = plan[plan["irany"] != "two-sided"].set_index("mutato")["irany"].to_dict()
    assert one_sided == {"torzs_elore_fok | törzs": "greater", "fej_elore_fok | fej": "greater",
                         "globalis_sebesseg_p90 | egész test": "less"}
    # a másodlagos jellemzők mind kétoldaliak
    assert (plan.loc[plan["csalad"] == "másodlagos", "irany"] == "two-sided").all()


def test_paired_comparison_one_sided():
    rng = np.random.default_rng(1)
    rows = []
    for i in range(10):
        base = rng.normal()
        rows += [{"par": f"P{i}", "alany": f"C{i}", "csoport": "kontroll", "x": base},
                 {"par": f"P{i}", "alany": f"D{i}", "csoport": "beteg", "x": base + 0.8 + 0.3 * rng.normal()}]
    subj = pd.DataFrame(rows)
    two = bias.paired_comparison(subj, ["x"], n_boot=50).iloc[0]
    greater = bias.paired_comparison(subj, ["x"], n_boot=50, alternative="greater").iloc[0]
    less = bias.paired_comparison(subj, ["x"], n_boot=50, alternative={"x": "less"}).iloc[0]
    assert greater["wilcoxon_p"] == pytest.approx(two["wilcoxon_p"] / 2)
    assert less["wilcoxon_p"] > 0.99 and greater["alternativa"] == "greater"
    assert greater["cliff_delta"] == two["cliff_delta"]          # a hatásnagyság nem függ az iránytól


def test_balance_rule_k6(inputs):
    feat, tech, qct, _ = inputs
    plan = O.plan_features()
    rec = O.recording_table(feat, tech, qct, plan)
    m2, m1 = "ldlj | bal láb", "ldlj | jobb láb"
    two = rec.index[(rec["mutato"] == m2) & rec["alany"].isin(["C901", "C902"])]
    one = rec.index[(rec["mutato"] == m1) & (rec["alany"] == "C901")]
    rec.loc[two.union(one), "keves_adat"] = True
    bal = O.balance_table(rec)
    k3 = bal[bal["lepes"] == "K3"].set_index("mutato")
    # 16 kontroll, 15 beteg: 2 / 16 = 12,5 százalékpont ≥ 10 → az elsődleges elemzés a K3 nélkül; 1 / 16 → marad
    assert not k3.loc[m2, "elsodleges_alkalmazza"] and k3.loc[m2, "kontroll_kizart"] == 2
    assert k3.loc[m1, "elsodleges_alkalmazza"]
    assert k3.loc[m2, "kizart_alanyok"] == "C901, C902"
    dec = O.rule_decisions(bal, plan)
    prim = O.select_values(rec, dec)
    assert ((prim["mutato"] == m2) & (prim["alany"] == "C901")).any()          # K3 nélkül: benne marad
    assert not ((prim["mutato"] == m1) & (prim["alany"] == "C901")).any()      # K3-mal: kimarad
    e3 = O.select_values(rec, dec, "E3")                                          # É3: fordítva
    assert not ((e3["mutato"] == m2) & (e3["alany"] == "C901")).any()
    assert ((e3["mutato"] == m1) & (e3["alany"] == "C901")).any()


def test_variants_k1_and_e2(inputs):
    feat, tech, qct, _ = inputs
    plan = O.plan_features()
    qct = qct.copy()
    qct.loc[qct["felvetel"] == "C903_2", "megbizhato_arany"] = 0.40      # K1 (és 70% alatt)
    qct.loc[qct["felvetel"] == "DEP904_2", "megbizhato_arany"] = 0.60    # csak 70% alatt
    qct.loc[qct["felvetel"] == "DEP905_3", "megbizhato_arany"] = 0.60    # 70% alatt, de a 3. feladatban
    rec = O.recording_table(feat, tech, qct, plan)
    dec = O.rule_decisions(O.balance_table(rec), plan)
    assert dec["k1"].all()                                               # 1 / 16 kontroll: kiegyensúlyozott
    got = {k: set(O.select_values(rec, dec, k)["felvetel"]) for k in ("elsodleges", "E2", "E4")}
    assert "C903_2" not in got["elsodleges"] and "C903_2" in got["E4"]
    assert "DEP904_2" in got["elsodleges"] and "DEP904_2" not in got["E2"]
    assert "DEP905_3" in got["E2"]                                       # az É2 csak a 2. feladatra vonatkozik


def test_planned_effects_and_categories(stats_tables):
    res = stats_tables["res"].set_index("mutato")
    assert res.loc["globalis_sebesseg_p90 | egész test", "kategoria"] == "eredmény"
    assert res.loc["torzs_elore_fok | törzs", "kategoria"] == "eredmény"
    # a várttal ellentétes irányú hatás egyoldali hipotézisnél nem eredmény
    assert res.loc["fej_elore_fok | fej", "kategoria"] == "ellentétes irányú"
    assert res.loc["fej_elore_fok | fej", "p"] > 0.5
    nulls = [m for m in res.index if m not in EFFECTS]
    assert not (res.loc[nulls, "kategoria"] == "eredmény").any()
    # a másodlagos család nem adhat "eredményt"
    assert set(res.loc[res["csalad"] == "másodlagos", "kategoria"]) <= {"névleges", "nem kimutatható",
                                                                        "szelekcióval terhelt", "nem értékelhető"}


def test_bh_family_size_is_fixed(inputs):
    feat, tech, qct, _ = inputs
    plan = O.plan_features()
    feat = feat.copy()
    feat.loc[feat["jellemzo"] == "vall_aszimmetria_cm", "ertek"] = np.nan
    rec = O.recording_table(feat, tech, qct, plan)
    dec = O.rule_decisions(O.balance_table(rec), plan)
    prim = O.paired_tests(O.select_values(rec, dec), plan, n_boot=50)
    fam = prim[prim["csalad"] == "elsődleges"]
    bad = fam["mutato"] == "vall_aszimmetria_cm | törzs"
    assert fam.loc[bad, "hiba"].iloc[0].startswith("nem értékelhető")
    expected = bias.bh_qvalues(fam["wilcoxon_p"].fillna(1.0))           # m = 10, a hiányzó p = 1
    assert np.allclose(fam["q_bh"], expected)
    assert np.all(fam.loc[~bad, "q_bh"] >= bias.bh_qvalues(fam.loc[~bad, "wilcoxon_p"]) - 1e-12)


def test_mixed_model_pair_group_and_covariates(stats_tables):
    mm = stats_tables["mm"].set_index("mutato")
    r = mm.loc["globalis_sebesseg_p90 | egész test"]
    assert r["hiba"] == "" and r["n_parcsoport"] == 15                  # 14 teljes + a csak kontrollos S99
    assert r["n"] == 31                                                 # a C999 is benne van
    assert set(r["kovariansok"].split(", ")) == {"kamera_z_m", "tajolas_fok", "megbizhato_arany", "kep_meret"}
    assert r["becsles"] < 0 and r["p"] < 0.05                           # egyoldali (beteg < kontroll)
    # a p a terv iránya szerint: az egyoldali p a kétoldali fele, ha a becslés a várt irányú
    assert O.sided_p(-2.0, 10, "less") == pytest.approx(O.sided_p(-2.0, 10, "two-sided") / 2)


def test_sensitivity_rows(stats_tables):
    sens = stats_tables["sens"]
    e2 = sens[sens["valtozat"].str.startswith("É2")]
    task3 = e2[e2["feladat"] == "3"]
    assert (task3["modszer"].str.startswith("nem alkalmazható")).all()
    assert (e2.loc[e2["feladat"] == "2", "modszer"] == "páros próba").all()
    assert set(sens["valtozat"].str[:2]) == {"É2", "É3", "É4"}


def test_k7_selection_flag(inputs):
    feat, tech, qct, _ = inputs
    plan = O.plan_features()
    feat = feat.copy()
    hit = (feat["jellemzo"] == "kadencia") & feat["alany"].isin(["C901", "C902", "C903"])
    feat.loc[hit, "ertek"] = np.nan
    rec = O.recording_table(feat, tech, qct, plan)
    dec = O.rule_decisions(O.balance_table(rec), plan)
    valid = O.validity_table(rec, dec, plan).set_index("mutato")
    assert valid.loc["kadencia | láb", "szelekcio_k7"] and valid.loc["kadencia | láb", "kontroll_nan"] == 3
    assert not valid.loc["globalis_sebesseg_p90 | egész test", "szelekcio_k7"]   # elsődleges: nincs K7
    primary = O.select_values(rec, dec)
    prim = O.paired_tests(primary, plan, n_boot=50)
    res = O.results_table(prim, O.mixed_models(primary, plan), O.sensitivity(rec, dec, plan, n_boot=50), valid.reset_index(),
                          plan).set_index("mutato")
    assert res.loc["kadencia | láb", "kategoria"] == "szelekcióval terhelt"


def test_outliers_are_listed_not_removed(inputs):
    feat, tech, qct, _ = inputs
    plan = O.plan_features()
    feat = feat.copy()
    feat.loc[(feat["jellemzo"] == "torzs_oldal_fok") & (feat["alany"] == "C905"), "ertek"] = 50.0
    rec = O.recording_table(feat, tech, qct, plan)
    out = O.outliers(rec)
    assert list(out.loc[out["mutato"] == "torzs_oldal_fok | törzs", "felvetel"]) == ["C905_3"]
    assert "csoport" not in out                                         # a lista csoportbontás nélküli
    dec = O.rule_decisions(O.balance_table(rec), plan)
    assert (O.select_values(rec, dec)["ertek"] == 50.0).any()


def test_pair_values_two_plus_two(inputs):
    feat, tech, qct, _ = inputs
    plan = O.plan_features()
    rec = O.recording_table(feat, tech, qct, plan)
    pv = O.pair_values(O.select_values(rec, O.rule_decisions(O.balance_table(rec), plan)), plan)
    s01 = pv[(pv["par"] == "S01") & (pv["mutato"] == "kadencia | láb")].iloc[0]
    v = rec[(rec["mutato"] == "kadencia | láb") & (rec["par"] == "S01")].set_index("alany")["ertek"]
    assert s01["n_kontroll"] == 2 and s01["kontroll"] == pytest.approx(v[["C901", "C990"]].mean())
    s99 = pv[(pv["par"] == "S99")].iloc[0]
    assert s99["n_beteg"] == 0 and np.isnan(s99["kulonbseg"])


def test_exploratory_excludes_planned_combinations(inputs):
    feat, _, qct, _ = inputs
    res, _ = O.exploratory_tests(feat, qct, n_boot=50)
    planned = set(zip(O.plan_features()["mutato"], O.plan_features()["feladat"]))
    assert not any((m, str(t)) in planned for m, t in zip(res["mutato"], res["feladat"]))
    assert {"torzs_oldal_fok_abs", "vall_aszimmetria_cm_abs"} <= set(res["jellemzo"])
    assert (res["megjegyzes"].str.startswith("feltáró")).all() and "q_bh" not in res


def _branch(feat, flip=None):
    # kitalált finom ági tábla: a kinematikai értékek, csoport- és párcímke nélkül; flip: ennél a jellemzőnél előjelcsere
    b = feat.drop(columns=["par", "csoport"]).assign(ag="finom")
    if flip:
        hit = b["jellemzo"] == flip
        b.loc[hit, "ertek"] = -b.loc[hit, "ertek"]
    return b


def test_branch_sensitivity_e5(inputs, stats_tables):
    feat, tech, qct, _ = inputs
    t = stats_tables
    rb = O.branch_recording_table(_branch(feat, flip="globalis_sebesseg_p90"), feat, tech, qct, t["plan"])
    assert set(rb["csoport"]) == {"kontroll", "beteg"} and rb["par"].notna().all()     # a címkék a features-ből
    e5 = O.branch_sensitivity(rb, t["dec"], t["plan"], t["prim"], n_boot=50).set_index("mutato")
    assert e5.loc["globalis_sebesseg_p90 | egész test", "elojel_egyezik"] == False   # noqa: E712
    same = e5.drop(index="globalis_sebesseg_p90 | egész test")
    assert (same["elojel_egyezik"] == True).all()                                   # noqa: E712
    # azonos értékeknél azonos a próba is
    prim = t["prim"].set_index("mutato")
    assert np.allclose(same["wilcoxon_p"], prim.loc[same.index, "wilcoxon_p"])
    assert (e5["valtozat"] == O.E5_NAME).all()


def test_jackknife_e6(stats_tables):
    t = stats_tables
    long, summ = O.jackknife(t["primary"], t["plan"], t["prim"])
    summ = summ.set_index("mutato")
    m = "globalis_sebesseg_p90 | egész test"
    complete = O.complete_pairs_by_feature(t["primary"])[m]
    assert summ.loc[m, "n_kihagyas"] == len(complete) == 14                          # S01…S14; az S99 nem teljes
    assert "S99" not in set(long["kihagyott"])
    # egy kihagyás eredménye = a próba a párcsoport nélkül
    g = complete[3]
    direct = O.paired_tests(t["primary"][t["primary"]["par"] != g], t["plan"], n_boot=1).set_index("mutato")
    row = long[(long["kihagyott"] == g) & (long["mutato"] == m)].iloc[0]
    assert row["wilcoxon_p"] == pytest.approx(direct.loc[m, "wilcoxon_p"])
    assert row["q_bh"] == pytest.approx(direct.loc[m, "q_bh"])
    # erős, várt irányú hatás: a teljes adaton p < 0,05, és egyik kihagyás sem fordítja meg
    assert summ.loc[m, "p_teljes"] < 0.05 and summ.loc[m, "n_elojelvaltas"] == 0
    assert summ.loc[m, "stabilitas"] in ("stabil", "nem stabil")
    assert summ.loc[m, "p_max"] >= summ.loc[m, "p_min"]
    nulls = summ[summ["p_teljes"] >= 0.05]
    assert len(nulls) and (nulls["stabilitas"].str.startswith("nem alkalmazható")
                           | (nulls["stabilitas"] == "nem értékelhető")).all()


def test_stability_labels():
    # kézzel összerakott kihagyásos eredmény: egy előjelváltás → nem stabil
    plan = O.plan_features().iloc[:1]
    m = plan["mutato"].iloc[0]
    rows = []
    for i in range(8):
        base = float(i)
        rows += [{"par": f"P{i}", "alany": f"C{i}", "csoport": "kontroll", "mutato": m, "ertek": base},
                 {"par": f"P{i}", "alany": f"D{i}", "csoport": "beteg", "mutato": m, "ertek": base + 1.0 + 0.1 * i}]
    vals = pd.DataFrame(rows)
    prim = O.paired_tests(vals, plan, n_boot=20)
    _, s = O.jackknife(vals, plan, prim)
    assert prim["wilcoxon_p"].iloc[0] < 0.05 and s["stabilitas"].iloc[0] == "stabil"
    assert s["n_kihagyas"].iloc[0] == 8 and s["n_elojelvaltas"].iloc[0] == 0
    # 6 pár: egy kihagyás után 5 < 6 → nem értékelhető kihagyás → nem stabil
    _, s6 = O.jackknife(vals[vals["par"].isin([f"P{i}" for i in range(6)])], plan,
                        O.paired_tests(vals[vals["par"].isin([f"P{i}" for i in range(6)])], plan, n_boot=20))
    assert s6["n_nem_ertekelheto"].iloc[0] == 6 and s6["stabilitas"].iloc[0] == "nem stabil"


def test_extend_results_e1_flag(stats_tables):
    res = stats_tables["res"].copy()
    m = "globalis_sebesseg_p90 | egész test"
    i = res.index[res["mutato"] == m][0]
    out = O.extend_results(res).set_index("mutato")
    assert out.loc[m, "e1_eltunik"] == "nem"                                          # a kitalált hatás az É1-ben is megvan
    assert (out.loc[out["p"] >= 0.05, "e1_eltunik"] == "nem alkalmazható").all()
    res.loc[i, "e1_p"] = 0.3                                                          # az É1-ben eltűnik
    assert O.extend_results(res).set_index("mutato").loc[m, "e1_eltunik"] == "igen"
    s0 = np.sign(res.loc[i, "kulonbseg_median"])
    res.loc[i, ["e1_p", "e1_becsles"]] = [0.01, -s0 * 1.0]
    assert O.extend_results(res).set_index("mutato").loc[m, "e1_eltunik"] == "igen"  # előjelváltás, p < 0,05
    res.loc[i, "e1_becsles"] = np.nan
    assert O.extend_results(res).set_index("mutato").loc[m, "e1_eltunik"] == "É1 nem illeszthető"
    # É5 és É6 nélkül az oszlopok léteznek, üresek; a kategória nem változik
    assert out["e5_elojel_egyezik"].isna().all() and "e6_stabilitas" in out
    assert (out["kategoria"] == stats_tables["res"].set_index("mutato")["kategoria"]).all()


def test_subject_table(inputs, stats_tables):
    feat, _, qct, _ = inputs
    t = stats_tables
    feat = feat.copy()
    hit = (feat["jellemzo"] == "ldlj") & (feat["izuletcsoport"] == "bal láb") & (feat["alany"] == "C905")
    feat.loc[hit, "keves_adat"] = True
    feat.loc[hit, "felhasznalt_s"] = 7.5
    dec = t["dec"].copy()
    dec.loc["ldlj | bal láb", "k3"] = False                                           # mintha a K6 kikapcsolta volna
    s = O.subject_table(feat.assign(mertekegyseg="", jellemzocsoport="x"), qct, t["plan"], dec)
    assert not s.duplicated(["alany", "feladat", "jellemzo", "izuletcsoport"]).any()
    assert len(s) == len(feat)                                                        # feladatonként egy felvétel
    r = s[(s["alany"] == "C905") & (s["jellemzo"] == "ldlj") & (s["izuletcsoport"] == "bal láb")].iloc[0]
    assert r["keves_adat"] and r["felhasznalt_s"] == 7.5 and r["elsodleges_elemzesben"]  # K3 nélkül: benne
    assert r["terv_csalad"] == "elsődleges"
    assert set(s["terv_csalad"]) <= {"elsődleges", "másodlagos", "feltáró"}


def test_run_comparison_outputs(inputs, tmp_path):
    feat, tech, qct, win = inputs
    tables, paths = O.run_comparison(feat, tech, qct, win, tmp_path / "o", n_boot=50, n_perm=5, ml_models=("logreg",),
                                     figures=False, branch_feat=_branch(feat), log=lambda *a: None)
    names = {p.name for p in paths}
    for f in ("eredmenyek.csv", "elsodleges_proba.csv", "kevert_modell.csv", "erzekenyseg.csv", "egyensuly.csv",
              "ml_osszevetes.csv", "ml_felosztas.csv", "feltaro.csv", "futas_adatai.json", "osszefoglalo.md",
              "alany_jellemzok.csv", "erzekenyseg_ag.csv", "stabilitas.csv", "stabilitas_kihagyasonkent.csv"):
        assert f in names and (tmp_path / "o" / f).exists(), f
    meta = json.loads((tmp_path / "o" / "futas_adatai.json").read_text(encoding="utf-8"))
    assert "git_head" in meta and meta["n_perm"] == 5
    assert meta["e5_finom_ag"]
    text = (tmp_path / "o" / "osszefoglalo.md").read_text(encoding="utf-8")
    assert "eredmény" in text and "É5 előjel" in text
    assert {"e1_eltunik", "e5_elojel_egyezik", "e6_stabilitas"} <= set(tables["eredmenyek"].columns)


def test_run_comparison_figures(inputs, tmp_path):
    feat, tech, qct, win = inputs
    _, paths = O.run_comparison(feat, tech, qct, win, tmp_path / "f", n_boot=30, do_ml=False, do_exploratory=False,
                                branch_feat=_branch(feat), summary_name="tablazat.md", log=lambda *a: None)
    for f in ("alanyok_3_feladat.png", "alanyok_2_feladat.png", "hatasnagysag_forest.png",
              "hatasnagysag_erzekenyseg.png", "paros_kulonbsegek.png"):
        assert (tmp_path / "f" / "abrak" / f).exists(), f
    assert (tmp_path / "f" / "tablazat.md").exists() and not (tmp_path / "f" / "osszefoglalo.md").exists()


def test_validity_only_computes_no_group_difference(inputs, tmp_path):
    feat, tech, qct, win = inputs
    tables, _ = O.run_comparison(feat, tech, qct, win, tmp_path / "v", validity_only=True, figures=False,
                                 log=lambda *a: None)
    assert set(tables) == {"terv_jellemzok", "egyensuly", "ervenyesseg", "kiugro_ertekek"}
    assert not (tmp_path / "v" / "eredmenyek.csv").exists() and not (tmp_path / "v" / "leiro_parok.csv").exists()


def test_few_pairs_descriptive_only(tmp_path):
    feat, tech, qct, win = O.synthetic_inputs(3, two_plus_two=False, control_only=False)
    tables, _ = O.run_comparison(feat, tech, qct, win, tmp_path / "k", figures=False, log=lambda *a: None)
    assert "leiro_parok" in tables and "eredmenyek" not in tables and "ml_eredmenyek" not in tables
