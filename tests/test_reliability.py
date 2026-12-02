"""A jellemző-megbízhatósági segédek (mozgas.reliability) tesztjei szintetikus adaton."""
import numpy as np
import pandas as pd
import pytest

from mozgas import features as F
from mozgas import reliability as R
from tests.test_features import FPS, KIN, make_rec, noisy, skeleton


def test_icc_oneway_extremes():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(6), 10)
    # csak a felvételek között van különbség -> ICC ≈ 1
    v = groups * 10.0 + rng.normal(0, 0.01, len(groups))
    icc, sd_b, sd_w = R.icc_oneway(v, groups)
    assert icc > 0.99 and sd_b > 100 * sd_w
    # csak az ablakok között van szórás -> ICC ≈ 0 (kis mintán lehet negatív is)
    v = rng.normal(0, 1, len(groups))
    assert abs(R.icc_oneway(v, groups)[0]) < 0.3
    # ismert varianciakomponensek: σ_b = 2, σ_w = 1 -> ICC = 4 / 5
    g = np.repeat(np.arange(400), 8)
    v = rng.normal(0, 2, 400)[g] + rng.normal(0, 1, len(g))
    assert R.icc_oneway(v, g)[0] == pytest.approx(0.8, abs=0.03)
    assert np.isnan(R.icc_oneway([1.0, 2.0], [0, 0])[0])


def test_window_ranges_and_masking():
    T = int(40 * FPS)
    ranges = R.window_ranges(T, FPS, 15)
    assert ranges[0] == (0, 450) and ranges[-1][1] == T and len(ranges) == 3
    rec = make_rec(skeleton(T))
    w = R.window_rec(rec, 450, 900, FPS)
    pad = int(round(R.PAD_S * FPS))
    assert len(w["frame_ok"]) == 450 + 2 * pad and w["frame_ok"].sum() == 450
    assert not w["frame_ok"][:pad].any() and not w["frame_ok"][-pad:].any()


def test_window_feature_matches_whole_recording_for_stationary_signal():
    # stacionárius jelen az ablakok átlaga ≈ a teljes felvétel értéke, és az ablakok közti szórás kicsi
    kp = skeleton(int(90 * FPS))
    t = np.arange(len(kp)) / FPS
    for name in F.PARTS["bal kar"]:
        kp[:, F.KP[name], 2] += 0.05 * np.sin(2 * np.pi * 0.8 * t)
    rec = make_rec(noisy(kp))
    whole = {r["izuletcsoport"]: r["ertek"] for r in F.recording_features(rec, KIN, "kinematikai")[0]
             if r["jellemzo"] == "sebesseg_median"}
    vals = []
    for a, b in R.window_ranges(len(kp), FPS):
        rows, ctx = F.recording_features(R.window_rec(rec, a, b, FPS), KIN, "kinematikai")
        if ctx.seconds >= R.MIN_WINDOW_USED_S:
            vals += [r["ertek"] for r in rows if r["jellemzo"] == "sebesseg_median" and r["izuletcsoport"] == "bal kar"]
    assert len(vals) == 6
    assert np.mean(vals) == pytest.approx(whole["bal kar"], rel=0.05)
    assert np.std(vals) / np.mean(vals) < 0.05


def _rows(values, feature="sebesseg_median", part="fej"):
    return pd.DataFrame([{"felvetel": f"C900_{r}", "feladat": "3", "jellemzo": feature, "izuletcsoport": part,
                          "ag": ag, "ablak": k, "ertek": v} for (r, ag, k), v in values.items()])


def test_stability_and_qc_sensitivity_tables():
    rng = np.random.default_rng(1)
    vals = {(r, "kinematikai", k): r + rng.normal(0, 0.1) for r in range(4) for k in range(6)}
    win = _rows(vals)
    st = R.stability_table(win).iloc[0]
    assert st["icc"] > 0.9 and st["n_felvetel"] == 4 and st["n_ablak"] == 24 and st["nan_arany"] == 0
    # felvételen belül a jellemző követi a távolságot -> nagy ρ; a felvételek közti eltolás nem számít
    qc = pd.DataFrame([{"felvetel": f"C900_{r}", "ablak": k, "megbizhato_arany": 1.0, "zaj_d2_mm": 1.0,
                        "kamera_z_m": 5 + 10 * r + (win.loc[(win.felvetel == f"C900_{r}") & (win.ablak == k),
                                                            "ertek"].iloc[0] - r), "tajolas_fok": 0.0}
                       for r in range(4) for k in range(6)])
    q = R.qc_sensitivity(win, qc).iloc[0]
    assert q["rho_kamera_z_m"] > 0.95 and q["qc_legerosebb"] == "kamera_z_m"
    assert np.isnan(q["rho_megbizhato_arany"])          # állandó QC-mutató: nincs mit korrelálni


def test_cleaning_sensitivity_score_rules():
    # kinematikai ágú jellemző: a nyers és a finom változat közül a nagyobb eltérés számít;
    # finom ágú (spektrális) jellemzőnél csak a nyers, a kinematikai ág szűrése nem
    rows = []
    for r, base in enumerate([1.0, 2.0, 3.0, 4.0]):
        for ag, d in (("kinematikai", 0.0), ("finom", 0.5), ("nyers", 0.1)):
            rows.append({"felvetel": f"C900_{r}", "jellemzo": "sebesseg_median", "izuletcsoport": "fej",
                         "ag": ag, "ertek": base + d})
        for ag, d in (("finom", 0.0), ("kinematikai", -5.0), ("nyers", 0.1)):
            rows.append({"felvetel": f"C900_{r}", "jellemzo": "mikro_teljesitmeny_6_12Hz", "izuletcsoport": "fej",
                         "ag": ag, "ertek": 10 * base + d})
    s = R.cleaning_sensitivity(pd.DataFrame(rows)).set_index("jellemzo")
    sd = np.std([1, 2, 3, 4], ddof=1)
    assert s.loc["sebesseg_median", "tisztitas_pont"] == pytest.approx(0.5 / sd)
    assert s.loc["mikro_teljesitmeny_6_12Hz", "tisztitas_pont"] == pytest.approx(0.1 / (10 * sd))
    assert s.loc["mikro_teljesitmeny_6_12Hz", "valtozas_masik_ag_sd"] == pytest.approx(5 / (10 * sd))


def test_task_windows_plans():
    T = int(20 * FPS)
    (plan,) = R.task_windows("2", T, FPS)
    assert plan[0] == [(0, T // 2), (T // 2, T)] and plan[1] == pytest.approx(0.5 * 10) and plan[2] is None
    std, half = R.task_windows("4", int(60 * FPS), FPS)
    assert len(std[0]) == 4 and std[2] == "nem_ritmus" and half[2] == "ritmus" and half[3] == R.HALF_ID
    (plan3,) = R.task_windows("3", int(60 * FPS), FPS)
    assert len(plan3[0]) == 4 and plan3[1] == R.MIN_WINDOW_USED_S


def test_stability_by_task_uses_subjects_and_tasks():
    rng = np.random.default_rng(2)
    rows = []
    # 3. feladat: rögzített alanyszintek (szórás ~2), ablakzaj 0,5 -> ICC ≈ 4 / 4,25; 4. feladat: csak ablakzaj
    for task, levels in (("3", np.linspace(-3, 3, 12)), ("4", np.zeros(12))):
        for s, level in enumerate(levels):
            rows += [{"feladat": task, "alany": f"S{s}", "felvetel": f"S{s}_{task}", "jellemzo": "x",
                      "izuletcsoport": "fej", "ablak": k, "ertek": level + rng.normal(0, 0.5)} for k in range(4)]
    st = R.stability_by_task(pd.DataFrame(rows)).set_index("feladat")
    assert st.loc["3", "icc"] > 0.85 and st.loc["3", "n_alany"] == 12
    assert st.loc["4", "icc"] < 0.3                      # csak ablakzaj: nincs alanyok közti különbség


def test_nan_table_and_ranking_by_task():
    feat = pd.DataFrame([{"feladat": "2", "jellemzo": "kadencia", "izuletcsoport": "láb", "felvetel": f"S{i}_2",
                          "ertek": np.nan if i < 3 else 100.0, "keves_adat": False,
                          "nan_ok": "kevés lépés (4 < 6)" if i < 3 else ""} for i in range(10)])
    n = R.nan_by_task(feat).iloc[0]
    assert n["nan_arany"] == pytest.approx(0.3) and n["sok_nan"] and n["nan_fo_ok"] == "kevés lépés"
    key = {"feladat": "2", "jellemzo": "kadencia", "izuletcsoport": "láb"}
    stab = pd.DataFrame([{**key, "icc": 0.7, "n_alany": 12, "n_ablak": 24, "nan_arany_ablak": 0.0}])
    clean = pd.DataFrame([{**key, "tisztitas_pont": 0.1, "n_felvetel_tisztitas": 20}])
    qcs = pd.DataFrame([{**key, "qc_max_abs_rho": np.nan, "n_felvetel_qc": 0}])
    r = R.ranking_by_task(stab, clean, qcs, R.nan_by_task(feat)).iloc[0]
    assert r["stabil"] == 1 and r["tisztitas_robusztus"] == 1 and np.isnan(r["qc_robusztus"])
    assert not r["atmegy"] and r["statusz"].startswith("sok NaN")   # a NaN-arány 30% > 20%
    ok = R.ranking_by_task(stab, clean, qcs, R.nan_by_task(feat.assign(ertek=100.0))).iloc[0]
    assert ok["atmegy"] and ok["statusz"] == "átmegy (QC nem értékelhető)"


def test_add_arm_mean():
    d = pd.DataFrame([{"felvetel": "A", "jellemzo": "sebesseg_median", "izuletcsoport": p, "ag": "kinematikai",
                       "ertek": v} for p, v in (("bal kar", 2.0), ("jobb kar", 4.0), ("fej", 9.0))])
    out = R.add_arm_mean(d, ["felvetel", "jellemzo", "ag"])
    assert out.loc[out["izuletcsoport"] == R.ARM_MEAN, "ertek"].item() == 3.0
    miss = R.add_arm_mean(d.iloc[[0, 2]], ["felvetel", "jellemzo", "ag"])
    assert np.isnan(miss.loc[miss["izuletcsoport"] == R.ARM_MEAN, "ertek"].item())


def test_final_list_proposal_is_consistent():
    feats = {f.name: f for f in F.FEATURES}
    keys = set()
    for name, part, task, area, status, reason in R.VEGLEGES_JAVASLAT:
        assert name in feats and part in feats[name].parts and task in F.task_set(feats[name].tasks)
        assert task != "5"                                   # az 5. feladat csak feltáró
        assert status in ("javasolt", "feltételes") and area and len(reason) > 20
        keys.add((name, part))
    assert len(keys) == len(R.VEGLEGES_JAVASLAT) <= 20
    # a Markdown egy minimális rangsorból is elkészül, és minden elem szerepel benne
    rank = pd.DataFrame([{"feladat": t, "jellemzo": n, "izuletcsoport": p, "jellemzocsoport": feats[n].group,
                          "icc": 0.7, "n_alany": 20, "tisztitas_pont": 0.1, "qc_max_abs_rho": np.nan, "nan_arany": 0.0,
                          "nan_fo_ok": "", "sok_nan": False, "atmegy": s == "javasolt", "statusz": "átmegy"}
                         for n, p, t, _, s, _ in R.VEGLEGES_JAVASLAT])
    md = R.final_list_markdown(rank)
    assert all(f"`{n}` | {p} |" in md for n, p, *_ in R.VEGLEGES_JAVASLAT)


def test_recommended_lists_refer_to_existing_features():
    names = {f.name: f.parts for f in F.FEATURES}
    for name, part, reason in R.JAVASOLT + R.FELTETELES:
        assert name in names and part in names[name] and len(reason) > 20
    assert 10 <= len(R.JAVASOLT) <= 20
    assert not {(n, p) for n, p, _ in R.JAVASOLT} & {(n, p) for n, p, _ in R.FELTETELES}
