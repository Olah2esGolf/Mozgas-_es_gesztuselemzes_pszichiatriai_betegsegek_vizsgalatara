"""A testtartás- és billegés-elemzés (mozgas.testtartas_billeges) tesztjei kitalált vázon: testtartás a test saját rendszerében,
billegés és csípőkitérés lépésciklusonként, forgatásinvariancia, azonos adatmennyiség, kategóriák."""
import numpy as np
import pandas as pd
import pytest

from mozgas import features as F
from mozgas import testtartas_billeges as T
from mozgas.skeleton import HIP_MID, KP, with_root

from test_features import FPS, KIN, make_rec, skeleton
from test_vegtag import STRIDE, W, rotation, walker

UPPER = [KP[n] for n in ("neck", "left_shoulder", "right_shoulder", "left_acromion", "right_acromion", "nose",
                         "left_eye", "right_eye", "left_ear", "right_ear", "left_elbow", "right_elbow",
                         "left_olecranon", "right_olecranon", "left_cubital_fossa", "right_cubital_fossa",
                         "left_wrist", "right_wrist")] + list(range(21, 42)) + list(range(42, 63))
HEAD = [KP[n] for n in ("nose", "left_eye", "right_eye", "left_ear", "right_ear")]


def rows(rec):
    return F.recording_features(rec, KIN, "kinematikai", registry=T.REGISTRY)[0]


def val(rec, name):
    hit = [r for r in rows(rec) if r["jellemzo"] == name]
    assert len(hit) == 1, f"{name}: {len(hit)} sor"
    return hit[0]["ertek"]


def rot_x(deg):
    return rotation(deg, 0, 0)


def bend(kp, idx, pivot, R):
    """A pontok (idx) elforgatása a pivot körül; R: (3, 3) vagy (T, 3, 3)."""
    out = kp.copy()
    p = kp[:, idx] - pivot[:, None, :]
    out[:, idx] = (np.einsum("tij,tpj->tpi", R, p) if R.ndim == 3 else p @ R.T) + pivot[:, None, :]
    return out


def hip_mid(kp):
    return with_root(kp)[:, HIP_MID]


@pytest.fixture(autouse=True)
def vertical():
    T.set_ground_up({"C900": [0.0, -1.0, 0.0]})
    yield
    T.set_ground_up(None)


# ------------------------------------------------------------------ nyilvántartás
def test_separate_registry_and_tasks():
    assert not {f.name for f in T.REGISTRY} & {f.name for f in F.FEATURES + F.VEGTAG_FEATURES}
    assert len(F.FEATURES) == 53
    n3 = {r["jellemzo"] for r in rows(make_rec(skeleton(300), name="C900_3"))}
    n2 = {r["jellemzo"] for r in rows(make_rec(skeleton(300), name="C900_2"))}
    assert set(T.POSTURE) <= n3 and not set(T.SWAY) & n3
    assert set(T.SWAY + T.GAIT) <= n2 and not set(T.POSTURE) & n2
    assert {"csipo_oldal_kiteres_cm", "haladasi_sebesseg_m_s"} <= {f.name for f in T.REGISTRY if f.func.ground}


# ------------------------------------------------------------------ A1: testtartás
def test_upright_posture_and_nose_offset():
    rec = make_rec(skeleton(300), name="C900_3")
    for n in ("torzs_lab_szagittalis_fok", "torzs_comb_szagittalis_fok", "torzs_lab_frontalis_fok",
              "torzs_comb_frontalis_fok", "fej_torzs_szagittalis_ful_fok"):
        assert val(rec, n) == pytest.approx(0.0, abs=1e-6)
    assert val(rec, "fej_torzs_szagittalis_orr_fok") == pytest.approx(np.degrees(np.arctan2(0.08, 0.15)), abs=1e-6)


@pytest.mark.parametrize("cam_tilt", [0.0, 8.0, -6.0])
def test_forward_lean_is_measured_relative_to_legs_not_camera(cam_tilt):
    kp = skeleton(300)
    # a törzs 10°-kal előre (a test előre iránya −z; az x tengely körül, a csípőközép körül)
    kp = bend(kp, UPPER, hip_mid(kp), rot_x(10))
    # a fej a törzshöz képest további 15°-kal előre, a nyak körül
    kp = bend(kp, HEAD, kp[:, KP["neck"]], rot_x(15))
    rec = make_rec(kp @ rot_x(cam_tilt).T, name="C900_3")
    assert val(rec, "torzs_lab_szagittalis_fok") == pytest.approx(10.0, abs=0.01)
    assert val(rec, "torzs_comb_szagittalis_fok") == pytest.approx(10.0, abs=0.01)
    assert val(rec, "fej_torzs_szagittalis_ful_fok") == pytest.approx(15.0, abs=0.01)
    assert val(rec, "torzs_lab_frontalis_fok") == pytest.approx(0.0, abs=0.01)
    # a kamera-koordinátás szög a kamera dőlésével együtt mozog
    cam_angle = [r["ertek"] for r in F.recording_features(rec, KIN, "kinematikai")[0] if r["jellemzo"] == "torzs_elore_fok"]
    assert cam_angle[0] == pytest.approx(10.0 + cam_tilt, abs=0.05) or cam_angle[0] == pytest.approx(10.0 - cam_tilt, abs=0.05)


def test_frontal_lean_sign():
    kp = skeleton(300)
    # a törzs 5°-kal a test bal oldala (+x) felé: a z tengely körül
    kp = bend(kp, UPPER, hip_mid(kp), rotation(0, 0, 5))
    rec = make_rec(kp, name="C900_3")
    assert val(rec, "torzs_lab_frontalis_fok") == pytest.approx(5.0, abs=0.01)
    assert val(rec, "torzs_comb_frontalis_fok") == pytest.approx(5.0, abs=0.01)
    assert val(rec, "torzs_lab_szagittalis_fok") == pytest.approx(0.0, abs=0.01)


def test_task1_uses_rest_segments_only():
    n = int(20 * FPS)
    kp = skeleton(n)
    half = n // 2
    # az első felében a törzs előre-hátra hajladozik (nem nyugvó), a második felében 4°-kal előre dől és áll
    t = np.arange(half) / FPS
    Rt = np.stack([rot_x(-20 * np.sin(2 * np.pi * 0.5 * s)) for s in t])
    kp[:half] = bend(kp[:half], UPPER, hip_mid(kp[:half]), Rt)
    kp[half:] = bend(kp[half:], UPPER, hip_mid(kp[half:]), rot_x(4))
    rec = make_rec(kp, name="C900_1")
    assert val(rec, "torzs_lab_szagittalis_fok") == pytest.approx(4.0, abs=0.05)
    still = make_rec(np.repeat(kp[:1], n, axis=0), name="C900_1")
    assert np.isfinite(val(still, "torzs_lab_szagittalis_fok"))


# ------------------------------------------------------------------ A2: billegés
def walking(sway_deg=6.0, hip_cm=2.0, speed=1.0, seconds=30.0, tilt=0.0, vary=0.0):
    """Egyenesen előre (−z) haladó váz: a felsőtest a medencéhez képest a kettős lépés frekvenciájával oldalra
    billeg (±sway_deg/2), a csípőközép oldalra kitér (±hip_cm/2), a cam_t egyenletesen halad."""
    kp = walker(seconds)
    n = len(kp)
    t = np.arange(n) / FPS
    m = 1 + vary * np.sin(2 * np.pi * 0.07 * t)          # lassú amplitúdó-ingadozás (nem nulla szórás)
    Rt = np.stack([rotation(0, 0, sway_deg / 2 * mi * np.sin(W * s)) for s, mi in zip(t, m)])
    kp = bend(kp, UPPER, hip_mid(kp), Rt)
    cam = np.stack([hip_cm / 200 * m * np.sin(W * t), 0 * t, 8.0 - speed * t], axis=1)
    R = rot_x(tilt)
    return make_rec(kp @ R.T, name="C900_2", cam=cam @ R.T), R


@pytest.mark.parametrize("tilt", [0.0, 7.0])
def test_sway_hip_excursion_and_gait(tilt):
    rec, R = walking(tilt=tilt)
    T.set_ground_up({"C900": R @ np.array([0.0, -1.0, 0.0])})
    assert val(rec, "torzs_medence_oldal_amplitudo_fok") == pytest.approx(6.0, abs=0.4)
    assert val(rec, "torzs_medence_oldal_amplitudo_szoras_fok") < 0.3
    assert val(rec, "csipo_oldal_kiteres_cm") == pytest.approx(2.0, abs=0.25)
    assert val(rec, "csipo_oldal_kiteres_szoras_cm") < 0.2
    assert val(rec, "lepesciklus_ido_s") == pytest.approx(STRIDE, abs=0.05)
    assert val(rec, "haladasi_sebesseg_m_s") == pytest.approx(1.0, abs=0.02)
    assert val(rec, "haladas_kamera_szog_fok") == pytest.approx(0.0, abs=1.0)
    assert val(rec, "lepesciklus_db") >= 20


def test_hip_excursion_only_when_walking_along_optical_axis():
    rec, _ = walking()
    rec["cam_t_clean"] = rec["cam_t_clean"][:, [2, 1, 0]] * np.array([1.0, 1.0, 0.0]) + np.array([0, 0, 5.0])
    assert val(rec, "haladas_kamera_szog_fok") == pytest.approx(90.0, abs=1.0)
    assert np.isnan(val(rec, "csipo_oldal_kiteres_cm"))         # a kitérés a mélység irányába esne
    assert val(rec, "haladasi_sebesseg_m_s") == pytest.approx(1.0, abs=0.02)


def test_larger_sway_gives_larger_amplitude_and_few_strides_nan():
    small, _ = walking(sway_deg=4.0, hip_cm=1.0)
    large, _ = walking(sway_deg=10.0, hip_cm=4.0)
    assert val(large, "torzs_medence_oldal_amplitudo_fok") > val(small, "torzs_medence_oldal_amplitudo_fok") + 5
    assert val(large, "csipo_oldal_kiteres_cm") > val(small, "csipo_oldal_kiteres_cm") + 2.5
    short, _ = walking(seconds=1.5)
    r = [x for x in rows(short) if x["jellemzo"] == "torzs_medence_oldal_amplitudo_fok"][0]
    assert np.isnan(r["ertek"]) and "kevés lépésciklus" in r["nan_ok"]


def test_rotation_checks_pass():
    rec, _ = walking(seconds=15.0, vary=0.3)
    # nem nulla szögek (a pontosan 0 értéknél a relatív eltérés a lebegőpontos zaj és egy 1e-12-es nevező hányadosa)
    stand = make_rec(bend(skeleton(300), UPPER, hip_mid(skeleton(300)), rot_x(6) @ rotation(0, 0, 3)),
                     name="C900_3")
    stand["kp3d_clean"] = bend(stand["kp3d_clean"], HEAD, stand["kp3d_clean"][:, KP["neck"]], rot_x(8))
    chk = T.rotation_checks([rec, stand], n_rot=2)
    assert chk["rendben"].all()
    assert set(chk["proba"]) == {"tetszőleges forgatás", "a függőleges körüli forgatás (a haladásiirány-szűrő nélkül)"}
    assert "csipo_oldal_kiteres_cm" in set(chk.loc[chk["proba"].str.startswith("a függőleges"), "jellemzo"])
    assert T.MAX_HEADING_DEG == 30.0                            # a szűrő visszaállt


# ------------------------------------------------------------------ azonos adatmennyiség, kategóriák
def test_equal_data_subsamples_to_pair_minimum():
    rng = np.random.default_rng(1)
    st = pd.DataFrame({"felvetel": ["C1_2"] * 12 + ["D1_2"] * 4 + ["C2_2"] * 2 + ["D2_2"] * 9,
                       "alany": ["C901"] * 12 + ["DEP901"] * 4 + ["C902"] * 2 + ["DEP902"] * 9, "feladat": "2",
                       "torzs_amplitudo_fok": rng.uniform(4, 8, 27), "csipo_kiteres_cm": rng.uniform(1, 3, 27),
                       "ido_s": rng.uniform(1.0, 1.2, 27)})
    par = {"C901": "P1", "DEP901": "P1", "C902": "P2", "DEP902": "P2"}
    eq = T.equal_data(st, par, n_draws=50)
    p1 = eq[eq["par"] == "P1"]
    assert (p1["K"] == 4).all() and p1["ertek"].notna().all()
    # a 4 ciklusos alanynál minden húzás ugyanaz: a statisztika maga
    d = st[st["alany"] == "DEP901"]
    v = p1[(p1["alany"] == "DEP901") & (p1["jellemzo"] == "torzs_medence_oldal_amplitudo_fok")]["ertek"].iloc[0]
    assert v == pytest.approx(np.median(d["torzs_amplitudo_fok"]))
    assert eq[eq["par"] == "P2"]["ertek"].isna().all()          # K = 2 < MIN_STRIDES
    assert eq.equals(T.equal_data(st, par, n_draws=50))         # rögzített mag
    assert T.equal_data(st, par, excluded=["D1_2"], n_draws=5).query("par == 'P1'").empty


def test_pooled_values_combine_walking_tasks():
    st = pd.DataFrame({"felvetel": ["C901_2"] * 2 + ["C901_4"] * 2 + ["C902_2"] * 2,
                       "alany": ["C901"] * 4 + ["C902"] * 2, "feladat": ["2", "2", "4", "4", "2", "2"],
                       "torzs_amplitudo_fok": [4.0, 6.0, 5.0, 7.0, 3.0, 3.5], "csipo_kiteres_cm": [np.nan] * 2 + [2.0, 3.0]
                       + [np.nan] * 2, "ido_s": [1.1, 1.2, 1.0, 1.1, 1.3, 1.2]})
    bt = pd.DataFrame({"felvetel": ["C901_2", "C901_4"], "alany": ["C901", "C901"], "feladat": ["2", "4"],
                       "hossz_s": [1.0, 3.0], "sebesseg_m_s": [1.0, 0.5], "kamera_szog_fok": [80.0, 5.0]})
    p = T.pooled_values(st, bt, subjects=["C901", "C902", "C903"]).set_index(["alany", "jellemzo"])["ertek"]
    assert p[("C901", "torzs_medence_oldal_amplitudo_fok")] == pytest.approx(5.5)     # 4 ciklus, 2 feladat
    assert np.isnan(p[("C901", "csipo_oldal_kiteres_cm")])                             # csak 2 érvényes ciklus
    assert p[("C901", "haladasi_sebesseg_m_s")] == pytest.approx(0.5)                  # hosszal súlyozott medián
    assert np.isnan(p[("C902", "torzs_medence_oldal_amplitudo_fok")])                  # 2 < MIN_STRIDES
    assert np.isnan(p[("C903", "lepesciklus_ido_s")]) and p[("C903", "lepesciklus_db")] == 0
    # a K1-gyel kizárt felvétel ciklusai kimaradnak
    q = T.pooled_values(st, bt, excluded=["C901_4"]).set_index(["alany", "jellemzo"])["ertek"]
    assert np.isnan(q[("C901", "torzs_medence_oldal_amplitudo_fok")])


def test_category_rules():
    base = {"jellemzo": "torzs_medence_oldal_amplitudo_fok", "hiba": "", "wilcoxon_p": 0.001, "q_bh": 0.01,
            "kulonbseg_median": -2.0, "e1_p": 0.01, "e1_becsles": -1.5, "e2_wilcoxon_p": 0.02,
            "e2_kulonbseg_median": -1.0, "k7_szelekcio": False, "megbizhatosag_megbukott": False}
    assert T.category(base) == "különbség"
    assert T.category({**base, "e2_wilcoxon_p": 0.2}) == "nem robusztus"
    assert T.category({**base, "e1_becsles": 1.0}) == "nem robusztus"
    assert T.category({**base, "k7_szelekcio": True}) == "nem robusztus"
    assert T.category({**base, "megbizhatosag_megbukott": True}).startswith("névleges")
    assert T.category({**base, "q_bh": 0.2}) == "névleges"
    assert T.category({**base, "wilcoxon_p": 0.2}) == "nem kimutatható"
    post = {**base, "jellemzo": "torzs_lab_szagittalis_fok", "e2_wilcoxon_p": np.nan}
    assert T.category(post) == "különbség"                      # az É-A2 csak a lépésciklus-jellemzőkre vonatkozik


def test_group_tests_on_synthetic_pairs():
    rng = np.random.default_rng(0)
    rows_, cov_rows = [], []
    for k in range(12):
        for g, code in (("kontroll", f"C{900 + k}"), ("beteg", f"DEP{900 + k}")):
            for f, t in [x for fam in T.FAMILIES.values() for x in fam]:
                v = rng.normal(0, 1) + (3.0 if (f == "torzs_lab_szagittalis_fok" and g == "beteg") else 0)
                rows_.append({"felvetel": f"{code}_{t}", "par": f"P{k}", "alany": code, "csoport": g, "feladat": t,
                              "jellemzo": f, "ertek": v})
    vals = pd.DataFrame(rows_)
    cov = vals.assign(kor=rng.integers(20, 60, len(vals)), nem=np.where(rng.random(len(vals)) < 0.5, "nő", "férfi"),
                      bmi=rng.normal(24, 3, len(vals)), kamera_z_m=rng.normal(5, 0.3, len(vals)),
                      kamera_doles_fok=rng.normal(4, 1, len(vals)))
    # a nem a páron belül állandó
    cov["nem"] = cov["par"].map({f"P{k}": ("nő" if k % 2 else "férfi") for k in range(12)})
    eq = pd.DataFrame(columns=["alany", "par", "feladat", "jellemzo", "ertek", "K"])
    rank = pd.DataFrame(columns=["jellemzo", "feladat", "statusz", "megbukott"])
    res = T.group_tests(vals, eq, cov, rank, n_boot=200).set_index("jellemzo")
    assert res.loc["torzs_lab_szagittalis_fok", "wilcoxon_p"] < 0.01
    assert res.loc["torzs_lab_szagittalis_fok", "kategoria"] == "különbség"
    assert set(res["csalad"]) == set(T.FAMILIES)
    assert res.groupby("csalad").size().to_dict() == {k: len(v) for k, v in T.FAMILIES.items()}
