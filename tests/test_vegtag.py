"""A végtagjellemzők (mozgas.features.VEGTAG_FEATURES; ízületi szögekből és a medencéhez viszonyított mozgás
nagyságából) és a hozzájuk tartozó elemzés (mozgas.vegtag) tesztjei kitalált vázon."""
import numpy as np
import pandas as pd
import pytest

from mozgas import features as F
from mozgas import vegtag as V
from mozgas.skeleton import KP

from test_features import FPS, KIN, make_rec, noisy, skeleton

STRIDE = 1.1        # [s] kettős lépés
W = 2 * np.pi / STRIDE


def rows(rec):
    return F.recording_features(rec, KIN, "kinematikai", registry=F.VEGTAG_FEATURES)[0]


def vvalue(rec, name, part, field="ertek"):
    hit = [r for r in rows(rec) if r["jellemzo"] == name and r["izuletcsoport"] == part]
    assert len(hit) == 1, f"{name} / {part}: {len(hit)} sor"
    return hit[0][field]


def limbs(T, hip=None, knee=None, shoulder=None, elbow=None):
    """Váz a megadott szagittális ízületi szögekkel [°] ({oldal: (T,) tömb vagy szám}; alap: 0). A csípő és a váll
    előre (+) lendül, a térd hátra, a könyök előre hajlik; a test a kamera felé néz (előre = −z, le = +y)."""
    kp = skeleton(T)
    z = np.zeros(T)

    def get(d, s):
        return np.radians(np.broadcast_to((d or {}).get(s, 0.0), (T,)).astype(float))

    def direction(a):
        return np.stack([z, np.cos(a), -np.sin(a)], axis=1)

    for s in ("left", "right"):
        h, k, sh, e = get(hip, s), get(knee, s), get(shoulder, s), get(elbow, s)
        knee_p = kp[:, KP[f"{s}_hip"]] + 0.43 * direction(h)
        ankle = knee_p + 0.38 * direction(h - k)
        kp[:, KP[f"{s}_knee"]], kp[:, KP[f"{s}_ankle"]] = knee_p, ankle
        for n, off in (("heel", (0, 0.05, 0.04)), ("big_toe", (0, 0.06, -0.12)), ("small_toe", (0.02, 0.06, -0.10))):
            kp[:, KP[f"{s}_{n}"]] = ankle + np.array(off)
        elbow_p = kp[:, KP[f"{s}_shoulder"]] + 0.27 * direction(sh)
        for n in ("elbow", "olecranon", "cubital_fossa"):
            kp[:, KP[f"{s}_{n}"]] = elbow_p
        kp[:, KP[f"{s}_wrist"]] = elbow_p + 0.25 * direction(sh + e)
    kp[:, 21:41], kp[:, 42:62] = kp[:, [KP["right_wrist"]]], kp[:, [KP["left_wrist"]]]
    return kp


def walker(seconds=30.0, knee_amp=(60.0, 60.0), arm=20.0, arm_shift_s=0.0, jitter=None):
    """Helyben járó váz: a térdhajlítás kettős lépésenként egy csúcs (a két térd ellenfázisban), a csípő és az
    ellentétes váll együtt lendül. jitter: a fázis lassú, véletlen ingadozása (szabálytalan lépésidő)."""
    T = int(seconds * FPS)
    t = np.arange(T) / FPS
    ph = W * t
    if jitter is not None:
        ph = ph + jitter
    knee = {"left": knee_amp[0] * (1 - np.cos(ph)) / 2, "right": knee_amp[1] * (1 - np.cos(ph + np.pi)) / 2}
    hip = {"left": 20 * np.sin(ph + np.pi / 2), "right": 20 * np.sin(ph - np.pi / 2)}
    ps = ph + W * arm_shift_s
    shoulder = {"left": arm * np.sin(ps - np.pi / 2), "right": arm * np.sin(ps + np.pi / 2)}
    return limbs(T, hip, knee, shoulder, {"left": 15.0, "right": 15.0})


def rotation(rx, ry, rz):
    out = np.eye(3)
    for axis, deg in enumerate((rx, ry, rz)):
        c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        i, j = [k for k in range(3) if k != axis]
        R = np.eye(3)
        R[i, i], R[i, j], R[j, i], R[j, j] = c, -s, s, c
        out = R @ out
    return out


t60 = np.arange(int(60 * FPS)) / FPS


# ------------------------------------------------------------------ nyilvántartás
def test_limb_features_are_a_separate_registry():
    old = {f.name for f in F.FEATURES}
    new = {f.name for f in F.VEGTAG_FEATURES}
    assert len(F.FEATURES) == 53 and not old & new
    assert {f.group for f in F.VEGTAG_FEATURES} == set(F.VT_GROUPS)
    assert all(f.branch == "kinematikai" and f.definition and f.unit for f in F.VEGTAG_FEATURES)
    rec = make_rec(skeleton(300), name="C900_2")
    assert not {r["jellemzo"] for r in F.recording_features(rec, KIN, "kinematikai")[0]} & new
    cat = F.feature_catalog(F.VEGTAG_FEATURES)
    assert set(cat["jellemzo"]) == new and len(F.feature_catalog()) == 53
    # a ritmus és a koordináció csak a 2. és a 4. feladatban
    names3 = {r["jellemzo"] for r in rows(make_rec(skeleton(300), name="C900_3"))}
    assert "terd_kadencia" not in names3 and "mozgastartomany_fok" in names3


# ------------------------------------------------------------------ szögjelek
def test_joint_angles():
    T = 60
    kp = limbs(T, hip={"left": 20.0}, knee={"left": 30.0, "right": 5.0}, shoulder={"right": 25.0},
               elbow={"left": 40.0})
    ctx = F.Context(make_rec(kp), KIN, "kinematikai")
    assert F.joint_angle(ctx, "térd", "bal")[0] == pytest.approx(30.0)
    assert F.joint_angle(ctx, "térd", "jobb")[0] == pytest.approx(5.0)
    assert F.joint_angle(ctx, "könyök", "bal")[0] == pytest.approx(40.0)
    assert F.joint_angle(ctx, "könyök", "jobb")[0] == pytest.approx(0.0, abs=1e-5)
    assert F.joint_angle(ctx, "csípő", "bal")[0] == pytest.approx(20.0)
    assert F.joint_angle(ctx, "váll", "jobb")[0] == pytest.approx(25.0)
    # az előjeles szagittális szög megkülönbözteti az előre és a hátra lendülést, a bezárt szög nem
    back = F.Context(make_rec(limbs(T, shoulder={"right": -25.0})), KIN, "kinematikai")
    assert F.sagittal_angle(ctx, "váll", "jobb")[0] == pytest.approx(25.0)
    assert F.sagittal_angle(back, "váll", "jobb")[0] == pytest.approx(-25.0)
    assert F.joint_angle(back, "váll", "jobb")[0] == pytest.approx(25.0)
    # T-pose: a felkar a törzsre merőleges
    tp = skeleton(T)
    tp[:, KP["left_elbow"]] = tp[:, KP["left_shoulder"]] + np.array([0.27, 0, 0])
    assert F.joint_angle(F.Context(make_rec(tp), KIN, "kinematikai"), "váll", "bal")[0] == pytest.approx(90.0)


# ------------------------------------------------------------------ sebesség, mozgástartomány
def test_angular_speed_and_range_of_a_sine():
    A, f = 30.0, 0.47       # nem a képfrekvencia egész osztója (különben a medián két diszkrét érték közé esik)
    kp = limbs(len(t60), elbow={"left": 40 + A * np.sin(2 * np.pi * f * t60)})
    rec = make_rec(kp)
    peak = 2 * np.pi * f * A
    assert vvalue(rec, "szogsebesseg_median", "bal könyök") == pytest.approx(peak * np.cos(np.pi / 4), rel=0.01)
    assert vvalue(rec, "szogsebesseg_p90", "bal könyök") == pytest.approx(peak * np.cos(0.05 * np.pi), rel=0.01)
    assert vvalue(rec, "mozgastartomany_fok", "bal könyök") == pytest.approx(2 * A * np.sin(0.45 * np.pi), rel=0.01)
    assert vvalue(rec, "mozgastartomany_fok", "bal könyök", "mertekegyseg") == "°"
    # a mozdulatlan oldal: 0; az oldal nélküli ízület a két oldal átlaga
    assert vvalue(rec, "szogsebesseg_median", "jobb könyök") == pytest.approx(0, abs=1e-6)
    assert vvalue(rec, "szogsebesseg_median", "könyök") == pytest.approx(peak * np.cos(np.pi / 4) / 2, rel=0.01)
    assert vvalue(rec, "szogsebesseg_median", "bal térd") == pytest.approx(0, abs=1e-6)


def test_endpoint_speed_and_acceleration():
    kp = skeleton(len(t60))
    A, f = 0.10, 0.93
    kp[:, KP["left_wrist"], 2] += A * np.sin(2 * np.pi * f * t60)
    rec = make_rec(kp)
    assert vvalue(rec, "vegpont_sebesseg_median", "bal csukló") == pytest.approx(
        100 * 2 * np.pi * f * A * np.cos(np.pi / 4), rel=0.02)
    assert vvalue(rec, "vegpont_gyorsulas_median", "bal csukló") == pytest.approx(
        (2 * np.pi * f) ** 2 * A * np.sin(np.pi / 4), rel=0.03)
    assert vvalue(rec, "vegpont_gyorsulas_p90", "bal csukló", "mertekegyseg") == "m/s²"
    assert vvalue(rec, "vegpont_sebesseg_p90", "jobb boka") == pytest.approx(0, abs=1e-9)
    assert vvalue(rec, "vegpont_sebesseg_median", "csukló") == pytest.approx(
        100 * 2 * np.pi * f * A * np.cos(np.pi / 4) / 2, rel=0.02)


def test_speed_does_not_cross_unreliable_frames():
    kp = limbs(len(t60))
    ok = np.ones(len(t60), dtype=bool)
    ok[600:700] = False
    kp[600:700, KP["left_wrist"], 0] += 1.0
    rec = make_rec(kp, ok=ok)
    assert vvalue(rec, "szogsebesseg_p90", "bal könyök") == pytest.approx(0, abs=1e-6)
    assert vvalue(rec, "vegpont_gyorsulas_p90", "bal csukló") == pytest.approx(0, abs=1e-9)
    assert not np.isfinite(vvalue(make_rec(kp, ok=np.zeros(len(t60), dtype=bool)), "mozgastartomany_fok", "térd"))


# ------------------------------------------------------------------ simaság
def test_angle_ldlj_smooth_vs_jerky_and_noise_only():
    base = 40 + 30 * np.sin(2 * np.pi * 0.5 * t60)
    smooth = make_rec(noisy(limbs(len(t60), elbow={"left": base})), name="C900_1")
    jerky = make_rec(noisy(limbs(len(t60), elbow={"left": base + 4 * np.sin(2 * np.pi * 4 * t60)})), name="C900_1")
    assert vvalue(jerky, "szog_ldlj", "bal könyök") < vvalue(smooth, "szog_ldlj", "bal könyök") - 1
    # csak zaj: a szögsebesség a zajküszöb alatt marad, nincs mozgásszakasz -> NaN és az ok
    assert np.isnan(vvalue(smooth, "szog_ldlj", "jobb térd"))
    assert vvalue(smooth, "szog_ldlj", "jobb térd", "nan_ok").startswith("nincs legalább")
    assert np.isnan(vvalue(smooth, "szog_ldlj", "könyök"))               # a két oldal átlaga: az egyik hiányzik
    ctx = F.Context(smooth, KIN, "kinematikai")
    for j in F.JOINTS:
        thr = F.noise_angle_speed_threshold(j, FPS, 6.0)
        assert 1 < thr < 60
        assert np.mean(F._angle_speed(ctx, j, "jobb")[ctx.used] > thr) < 0.05


# ------------------------------------------------------------------ ritmus
def test_knee_rhythm_regular_walk():
    rec = make_rec(noisy(walker()), name="C900_2")
    assert vvalue(rec, "terd_kadencia", "láb") == pytest.approx(120 / STRIDE, abs=1.0)
    assert vvalue(rec, "terd_kadencia", "láb", "mertekegyseg") == "lépés/perc"
    assert vvalue(rec, "terd_lepesido_cv", "láb") < 0.04
    assert vvalue(rec, "terd_szabalyossag", "láb") > 0.9
    assert vvalue(rec, "terd_kadencia", "láb", "felhasznalt_s") > 25
    assert not vvalue(rec, "terd_kadencia", "láb", "keves_adat")


def test_irregular_timing_lowers_regularity_and_raises_cv():
    rng = np.random.default_rng(3)
    n = int(30 * FPS)
    drift = np.cumsum(rng.normal(0, 0.06, n))                 # lassan bolyongó fázis: változó lépésidő
    regular = make_rec(noisy(walker(), seed=2), name="C900_2")
    irregular = make_rec(noisy(walker(jitter=drift), seed=2), name="C900_2")
    assert vvalue(irregular, "terd_lepesido_cv", "láb") > vvalue(regular, "terd_lepesido_cv", "láb") + 0.05
    assert vvalue(irregular, "terd_szabalyossag", "láb") < vvalue(regular, "terd_szabalyossag", "láb") - 0.04


def test_rhythm_nan_reasons():
    still = make_rec(noisy(limbs(len(t60))), name="C900_2")
    assert np.isnan(vvalue(still, "terd_kadencia", "láb"))
    assert vvalue(still, "terd_kadencia", "láb", "nan_ok").startswith("rövid egyenes járásszakaszok")
    assert vvalue(still, "terd_lepesido_cv", "láb", "nan_ok").startswith("kevés lépés")
    short = make_rec(noisy(walker(seconds=2.5), seed=1), name="C900_2")
    assert np.isnan(vvalue(short, "terd_lepesido_cv", "láb"))
    assert np.isnan(vvalue(short, "terd_fazis_csatolas", "láb"))


def test_turns_are_cut_out():
    kp = walker(seconds=24.0)
    T = len(kp)
    t = np.arange(T) / FPS
    yaw = np.radians(180 * np.clip((t - 11) / 2, 0, 1))        # 11–13 s: 180°-os fordulás a függőleges körül
    c, s = np.cos(yaw), np.sin(yaw)
    turned = kp.copy()
    turned[..., 0] = c[:, None] * kp[..., 0] + s[:, None] * kp[..., 2]
    turned[..., 2] = -s[:, None] * kp[..., 0] + c[:, None] * kp[..., 2]
    ctx = F.Context(make_rec(turned, name="C900_2"), KIN, "kinematikai")
    straight = F.straight_mask(ctx)
    assert not straight[int(11.3 * FPS):int(12.7 * FPS)].any()
    assert straight[int(1 * FPS):int(10 * FPS)].all() and straight[int(14 * FPS):int(23 * FPS)].all()
    _, steps, bouts = F.knee_gait(ctx)
    assert len(bouts) == 2
    assert all(b <= 11.3 * FPS or a >= 12.7 * FPS for a, b in bouts)
    assert all(e <= 11.3 * FPS or s0 >= 12.7 * FPS for s0, e, _, _ in steps)
    # a „(fordulókkal)” változat a fordulót nem vágja ki: egyetlen, hosszabb járásszakasz
    rec = make_rec(turned, name="C900_2")
    both = F.knee_gait(ctx, straight_only=False)[2]
    assert len(both) == 1 and both[0][0] < 11.3 * FPS < 12.7 * FPS < both[0][1]
    part = "láb" + F.VT_TURNS
    assert vvalue(rec, "terd_kadencia", part, "felhasznalt_s") > vvalue(rec, "terd_kadencia", "láb", "felhasznalt_s") + 1
    assert vvalue(rec, "terd_kadencia", part) == pytest.approx(120 / STRIDE, abs=1.5)
    # egyenes járásnál a lépésenkénti törzsmozgás nem számít fordulónak
    assert F.straight_mask(F.Context(make_rec(noisy(walker()), name="C900_2"), KIN, "kinematikai"))[30:-30].all()


# ------------------------------------------------------------------ koordináció
def test_knee_phase_and_arm_leg_coordination():
    rec = make_rec(noisy(walker()), name="C900_2")
    assert vvalue(rec, "terd_fazis_csatolas", "láb") > 0.9
    assert vvalue(rec, "terd_fazis_elteres_fok", "láb") < 10
    assert vvalue(rec, "vall_terd_fazis_csatolas", "kar–láb") > 0.9
    # a váll jele −cos(φ + ω·s), az ellenoldali térdé cos(φ): a keresztkorreláció csúcsa s − T/2-nél van
    # (pozitív = a váll jár előbb); ha a kar 0,1 s-mal korábban lendül, a késleltetés 0,1 s-mal nő
    lags = [vvalue(make_rec(noisy(walker(arm_shift_s=s)), name="C900_2"), "vall_terd_keses_s", "kar–láb")
            for s in (0.3, 0.4)]
    assert lags[0] == pytest.approx(0.3 - STRIDE / 2, abs=0.02)
    assert lags[1] - lags[0] == pytest.approx(0.1, abs=0.02)
    # karlendítés nélkül: NaN és az ok
    still = make_rec(noisy(walker(arm=0.0), seed=4), name="C900_2")
    assert np.isnan(vvalue(still, "vall_terd_fazis_csatolas", "kar–láb"))
    assert vvalue(still, "vall_terd_keses_s", "kar–láb", "nan_ok").startswith("nincs mérhető karlendítés")
    assert vvalue(still, "terd_fazis_csatolas", "láb") > 0.9                    # a térdeké ettől független


def test_range_asymmetry():
    rec = make_rec(walker(knee_amp=(60.0, 40.0)), name="C900_2")
    assert vvalue(rec, "tartomany_aszimmetria", "térd") == pytest.approx(100 * 20 / 50, abs=1.0)
    assert vvalue(rec, "tartomany_aszimmetria", "csípő") == pytest.approx(0, abs=1.0)
    assert vvalue(rec, "tartomany_aszimmetria", "térd", "mertekegyseg") == "%"
    # ha nincs érdemi mozgás (a könyök a kitalált járónál mozdulatlan): NaN és az ok
    assert np.isnan(vvalue(rec, "tartomany_aszimmetria", "könyök"))
    assert vvalue(rec, "tartomany_aszimmetria", "könyök", "nan_ok").startswith("nincs érdemi mozgás")


# ------------------------------------------------------------------ forgatás-invariancia
def test_constant_rotation_does_not_change_limb_features():
    rec = make_rec(noisy(walker()), name="C900_2")
    base = pd.DataFrame(rows(rec))
    for R in (rotation(7, 0, 0), rotation(-4, 25, 6), V.random_rotation(np.random.default_rng(0), 10.0)):
        rot = pd.DataFrame(rows(V.rotate(rec, R)))
        assert np.array_equal(base["ertek"].isna(), rot["ertek"].isna())
        ok = base["ertek"].notna()
        assert np.allclose(rot.loc[ok, "ertek"], base.loc[ok, "ertek"], rtol=1e-6, atol=1e-8)
    # ellenpélda: a terv testtartás-jellemzője a kamera függőlegeséhez mér, a döntéssel változik
    old = lambda r: [x["ertek"] for x in F.recording_features(r, KIN, "kinematikai")[0]      # noqa: E731
                     if x["jellemzo"] == "torzs_elore_fok"][0]
    assert abs(old(V.rotate(rec, rotation(7, 0, 0))) - old(rec)) > 5


def test_rotation_summary_relative_to_typical_size():
    long = pd.DataFrame({"jellemzo": "x", "izuletcsoport": "p", "alap": [0.0, 10.0, 20.0, np.nan],
                         "forgatott": [0.05, 10.0, 20.5, np.nan]})
    s = V.rotation_summary(long).iloc[0]
    # a 0 körüli értéknél a nevező a jellemző nagysága (|alap| mediánja = 10), nem a puszta |alap|
    assert s["max_rel_elteres"] == pytest.approx(0.025) and not s["rendben"] and s["nan_valtozas"] == 0
    flip = V.rotation_summary(long.assign(forgatott=[0.0, 10.0, 20.0, 1.0])).iloc[0]
    assert flip["nan_valtozas"] == 1 and not flip["rendben"]


# ------------------------------------------------------------------ lista, statisztika, gépi tanulás (kitalált adat)
def synthetic(n_pairs=10, effects=None, seed=0, nan_controls=None):
    """Kitalált bemenet a lista és a terv jellemzőire: az osszevetes.synthetic_inputs alanyai (2. és 3. feladat), az
    1. feladat technikai, QC- és ablaksoraival kiegészítve. effects: {mutato: eltolás szórásegységben};
    nan_controls: {mutato: a kontrollok ekkora hányadánál NaN}."""
    from mozgas import osszevetes as O
    rng = np.random.default_rng(seed)
    plan_feat, tech, qcr, win = O.synthetic_inputs(n_pairs, seed=seed)

    def with_task1(d):
        one = d[d["feladat"] == "2"].assign(feladat="1")
        one["felvetel"] = one["alany"] + "_1"
        return pd.concat([d, one], ignore_index=True)

    tech, qcr, win = with_task1(tech), with_task1(qcr), with_task1(win)
    subj = tech[["par", "alany", "csoport"]].drop_duplicates()
    pair_u = {p: rng.normal(0, 0.5) for p in subj["par"].unique()}
    rows = []
    for p in V.list_plan().itertuples():
        for s in subj.itertuples():
            v = pair_u[s.par] + rng.normal() + (effects or {}).get(p.mutato, 0.0) * (s.csoport == "beteg")
            if s.csoport == "kontroll" and rng.random() < (nan_controls or {}).get(p.mutato, 0.0):
                v = np.nan
            rows.append({"felvetel": f"{s.alany}_{p.feladat}", "par": s.par, "alany": s.alany, "csoport": s.csoport,
                         "feladat": p.feladat, "jellemzo": p.jellemzo, "jellemzocsoport": "", "izuletcsoport":
                         p.izuletcsoport, "ertek": v, "mertekegyseg": "", "felhasznalt_s": 30.0, "keves_adat": False,
                         "ag": "kinematikai", "nan_ok": "" if np.isfinite(v) else "kitalált hiány"})
    return pd.DataFrame(rows), plan_feat, tech, qcr, win


def test_list_is_conditional_and_well_formed():
    assert 0 < len(V.LISTA) <= 15
    plan = V.list_plan()
    assert set(plan["celterulet"]) == set(V.DIMENZIOK)                 # mind a négy dimenzió + a mozgástartomány
    assert plan["mutato"].is_unique and (plan["irany"] == "two-sided").all()
    reg = {f.name: f for f in F.VEGTAG_FEATURES}
    for j, p, task, area, exp, why in V.LISTA:
        assert p in reg[j].parts and task in F.task_set(reg[j].tasks) and task in V.LIST_TASKS and task != "3"
        assert not p.startswith(("bal ", "jobb ")) and exp in ("", "kisebb", "nagyobb") and why
        assert V.GROUP_DIM[reg[j].group] == area
    assert not set(plan["jellemzo"]) & {f.name for f in F.FEATURES}


def test_statistics_family_categories_and_nan_rule():
    from mozgas import bias
    strong, holes = "szogsebesseg_median | térd", "terd_kadencia | láb" + F.VT_TURNS
    feat, _, tech, qcr, _ = synthetic(12, effects={strong: -2.5}, nan_controls={holes: 0.5}, seed=3)
    t = V.run_statistics(feat, tech, qcr, n_boot=200, exploratory=False, log=lambda *_: None)
    res = t["eredmenyek"].set_index("mutato")
    assert len(res) == len(V.LISTA) and (res["csalad"] == V.CSALAD).all()
    # egy család: a BH a teljes listán fut, a nem értékelhető jellemző p = 1-gyel
    assert np.allclose(res["q_bh"], bias.bh_qvalues(res["p"].fillna(1.0).to_numpy()))
    # a feltételes családban a q < 0,05 is csak névleges (hipotézis), nem „eredmény”
    assert res.loc[strong, "cliff_delta"] < -0.6 and res.loc[strong, "q_bh"] < 0.05
    assert res.loc[strong, "kategoria"] == "névleges (q < 0,05)"
    assert not res["kategoria"].isin(["eredmény"]).any()
    # K7: csoportonként eltérő NaN-arány -> szelekcióval terhelt (vagy kevés pár: nem értékelhető)
    assert res.loc[holes, "szelekcio_k7"] and res.loc[holes, "kategoria"] in ("szelekcióval terhelt", "nem értékelhető")
    dim = t["dimenziok"].set_index("dimenzio")
    assert list(dim.index) == list(V.DIMENZIOK) and dim["lista_n"].sum() == len(V.LISTA)
    assert dim.loc["sebesség", "lista_q_alatt"] >= 1
    assert {"rho_megbizhato_arany", "rho_kamera_z_m"} <= set(t["qc_fugges"].columns)
    md = V.summary_markdown(t)
    assert "feltáró" in md.lower() and strong.split(" | ")[0] in md


def test_ml_two_inputs_split_leakage_and_cache(tmp_path):
    from mozgas import ml
    feat, plan_feat, tech, qcr, win = synthetic(9, effects={"szogsebesseg_median | térd": -3.0}, seed=5)
    subjects, y, groups, inputs = V.ml_inputs(feat, plan_feat, tech, qcr)
    assert len(subjects) == 20 and set(np.unique(y)) == {0, 1}                  # a csak-kontroll párcsoport kimarad
    Xa, names_a, tasks_a = inputs["a"]
    Xb, names_b, tasks_b = inputs["b"]
    assert Xa.shape[1] == len(V.LISTA) and Xb.shape[1] == len(V.LISTA) + 6
    assert tasks_a == ("1", "2") and tasks_b == ("1", "2", "3")
    assert not any(s.split(" @")[0].replace("terv: ", "") in ml.CAMERA_SUSPECT for s in names_b)
    kw = dict(n_perm=6, n_boot=40, models=("logreg",), cache_dir=tmp_path, log=lambda *_: None)
    t = V.run_ml(feat, plan_feat, tech, qcr, win, **kw)
    assert t["felosztas_ellenorzes"][["atfedes_par", "atfedes_alany", "belso_atfedes"]].to_numpy().sum() == 0
    assert t["szivargas_ellenorzes"]["rendben"].all()
    comp = t["osszevetes_minoseggel"].set_index("elemzes")
    assert set(comp.index) == {"a", "b"} and comp["auc_mozgas"].between(0, 1).all()
    assert comp.loc["a", "auc_mozgas"] > 0.7                                     # az erős kitalált hatás megtanulható
    assert set(comp["kategoria"]) <= {"érdemi", "jelzésértékű", "nem eredmény"}
    assert len(list(tmp_path.glob("null_logreg_*.npy"))) == 6                    # 2 mozgás + 2 × 2 csak-minőség
    again = V.run_ml(feat, plan_feat, tech, qcr, win, **kw)                      # gyorsítótárból: azonos null
    assert np.array_equal(again["null"]["null_auc"], t["null"]["null_auc"])


def test_rotation_check_table_flags_dependent_features():
    recs = [make_rec(noisy(walker(), seed=k), name=f"C90{k}_2") for k in range(2)]
    chk = V.rotation_check(recs, KIN, n_rot=2, max_deg=8.0, seed=1)
    assert len(chk) and chk["rendben"].all() and chk["max_rel_elteres"].max() < 1e-5
    # a régi nyilvántartással a kamerafüggő jellemzők megbuknak (az ellenőrzés tényleg érzékeny)
    bad = V.rotation_check(recs, KIN, n_rot=2, max_deg=8.0, seed=1, registry=F.FEATURES)
    assert not bad.set_index(["jellemzo", "izuletcsoport"]).loc[("torzs_elore_fok", "törzs"), "rendben"]
