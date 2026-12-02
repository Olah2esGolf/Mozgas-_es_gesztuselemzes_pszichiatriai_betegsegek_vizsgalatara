"""A mozgásjellemzők (mozgas.features) tesztjei szintetikus vázon és jeleken."""
import numpy as np
import pytest

from mozgas import features as F
from mozgas.config import CleanConfig
from mozgas.skeleton import BODY, KP
from mozgas.smoothing import lowpass

FPS = 30.0
KIN = CleanConfig(SMOOTH_METHOD="butter", CUTOFF_HZ=6.0)
FINE = CleanConfig(SMOOTH_METHOD="none", FIX_BONE_LENGTHS=False)

# álló, kamerával szemben néző váz [m]; x jobbra (a test bal oldala +x), y le, z a kamerától el
_POS = {
    "left_hip": (0.10, -0.90, 0), "right_hip": (-0.10, -0.90, 0), "neck": (0, -1.45, 0),
    "left_shoulder": (0.18, -1.42, 0), "right_shoulder": (-0.18, -1.42, 0),
    "left_acromion": (0.20, -1.43, 0), "right_acromion": (-0.20, -1.43, 0),
    "nose": (0, -1.60, -0.08), "left_eye": (0.03, -1.63, -0.06), "right_eye": (-0.03, -1.63, -0.06),
    "left_ear": (0.07, -1.60, 0), "right_ear": (-0.07, -1.60, 0),
    "left_elbow": (0.20, -1.15, 0), "right_elbow": (-0.20, -1.15, 0),
    "left_olecranon": (0.20, -1.15, 0.02), "right_olecranon": (-0.20, -1.15, 0.02),
    "left_cubital_fossa": (0.20, -1.15, -0.02), "right_cubital_fossa": (-0.20, -1.15, -0.02),
    "left_wrist": (0.22, -0.90, 0), "right_wrist": (-0.22, -0.90, 0),
    "left_knee": (0.10, -0.50, 0), "right_knee": (-0.10, -0.50, 0),
    "left_ankle": (0.10, -0.08, 0), "right_ankle": (-0.10, -0.08, 0),
    "left_heel": (0.10, -0.03, 0.04), "right_heel": (-0.10, -0.03, 0.04),
    "left_big_toe": (0.10, -0.02, -0.12), "right_big_toe": (-0.10, -0.02, -0.12),
    "left_small_toe": (0.14, -0.02, -0.10), "right_small_toe": (-0.14, -0.02, -0.10),
}


def skeleton(T):
    kp = np.zeros((T, 70, 3))
    for name, p in _POS.items():
        kp[:, KP[name]] = p
    kp[:, 21:41] = kp[:, [KP["right_wrist"]]]
    kp[:, 42:62] = kp[:, [KP["left_wrist"]]]
    return kp


def make_rec(kp, name="C900_3", cam=None, ok=None):
    T = len(kp)
    cam = np.tile([0.0, 0.0, 5.0], (T, 1)) if cam is None else cam
    ok = np.ones(T, dtype=bool) if ok is None else ok
    return {"name": name, "fps": FPS, "kp3d_clean": kp, "cam_t_clean": cam, "frame_ok": ok}


def value(rec, cfg, name, part, branch="kinematikai"):
    rows, _ = F.recording_features(rec, cfg, branch)
    hit = [r for r in rows if r["jellemzo"] == name and r["izuletcsoport"] == part]
    assert len(hit) == 1, f"{name} / {part}: {len(hit)} sor"
    return hit[0]["ertek"]


def noisy(kp, cutoff=6.0, seed=0, scale=1.0):
    # a mért zajszintje (AR(1)), a kinematikai ág simításával
    rng = np.random.default_rng(seed)
    # az ujjpontok a csuklóval együtt mozognak, a csukló zajszintjével
    sig = np.stack([F._point_sigma_m(i if i in BODY else KP["left_wrist"]) for i in range(70)]) * scale
    n = F.ar1_noise(kp.shape, sig, F.NOISE_RHO, rng)
    return kp + (lowpass(n, cutoff, FPS) if cutoff else n)


t = np.arange(int(60 * FPS)) / FPS


# ------------------------------------------------------------------ simaság
def test_ldlj_and_sparc_minimum_jerk():
    fps, T = 200.0, 1.0
    tau = np.linspace(0, 1, int(T * fps) + 1)
    x = 0.3 * (10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5)
    pos = np.stack([x, 0 * x, 0 * x], axis=1)
    # minimum-jerk: ∫jerk² = 720 D²/T⁵, v_csúcs = 1,875 D/T -> LDLJ = −ln(720 / 1,875²) ≈ −5,32
    assert F.ldlj(pos, fps) == pytest.approx(-np.log(720 / 1.875 ** 2), abs=0.05)
    v = np.gradient(x) * fps
    s_smooth = F.sparc(v, fps)
    assert -2.0 < s_smooth < -1.3
    # két részmozdulatból álló, "akadozó" profil: kevésbé sima mindkét mérőszám szerint
    jerky = np.concatenate([x[:-1] / 2, 0.15 + x / 2])
    pj = np.stack([jerky, 0 * jerky, 0 * jerky], axis=1)
    assert F.sparc(np.gradient(jerky) * fps, fps) < s_smooth
    assert F.ldlj(pj, fps) < F.ldlj(pos, fps)


# ------------------------------------------------------------------ mozgásmennyiség
def test_static_skeleton_has_no_movement():
    rec = make_rec(skeleton(len(t)))
    for part in F.BODY_PARTS:
        assert value(rec, KIN, "sebesseg_median", part) == pytest.approx(0, abs=1e-9)
        assert value(rec, KIN, "aktiv_arany", part) == 0


def test_noise_only_is_inactive():
    rec = make_rec(noisy(skeleton(len(t))))
    for part in F.BODY_PARTS:
        assert value(rec, KIN, "aktiv_arany", part) < 0.05
        assert value(rec, KIN, "sebesseg_median", part) < F.noise_speed_threshold(
            tuple(F.PART_IDX[part]), FPS, 6.0)


def test_arm_movement_amount():
    kp = skeleton(len(t))
    move = 0.10 * np.sin(2 * np.pi * 1.0 * t)        # 10 cm, 1 Hz előre–hátra
    for name in F.PARTS["bal kar"]:
        kp[:, KP[name], 2] += move
    rec = make_rec(noisy(kp))
    # |v| = 2π · 0,1 · |cos|: medián = 2π · 0,1 · cos(π/4) ≈ 44 cm/s
    assert value(rec, KIN, "sebesseg_median", "bal kar") == pytest.approx(100 * 2 * np.pi * 0.1 * np.cos(np.pi / 4),
                                                                        rel=0.05)
    assert value(rec, KIN, "ut_per_s", "bal kar") == pytest.approx(100 * 4 * 0.1, rel=0.05)   # 4A / periódus
    assert value(rec, KIN, "aktiv_arany", "bal kar") > 0.9
    assert value(rec, KIN, "aktiv_arany", "jobb kar") < 0.05


def test_speed_does_not_cross_gaps():
    kp = skeleton(len(t))
    ok = np.ones(len(t), dtype=bool)
    ok[600:700] = False
    kp[600:700, :, 0] += 1.0                              # hatalmas ugrás a megbízhatatlan szakaszban
    rec = make_rec(kp, ok=ok)
    assert value(rec, KIN, "sebesseg_p90", "fej") == pytest.approx(0, abs=1e-9)
    rows, ctx = F.recording_features(rec, KIN, "kinematikai")
    trim = int(round(F.EDGE_TRIM_S * FPS))
    assert ctx.seconds == pytest.approx((len(t) - 100 - 4 * trim) / FPS)


# ------------------------------------------------------------------ mikromozgás és remegés
def test_tremor_peak_frequency():
    kp = skeleton(len(t))
    tremor = 0.002 * np.sin(2 * np.pi * 8.0 * t)          # 2 mm, 8 Hz (a 6–12 Hz-es sáv belsejében)
    for name in F.PARTS["bal kar"]:
        kp[:, KP[name], 0] += tremor
    rec = make_rec(noisy(kp, cutoff=None, seed=1))
    assert value(rec, FINE, "remeges_frekvencia", "bal kar", "finom") == pytest.approx(8.0, abs=0.15)
    # várható: a csúcs PSD-je ≈ (A²/2) / ENBW = 2 mm² / (1,5 · 30 / 256 Hz), a zajpadló 8 Hz-en ~1,1 mm²/Hz
    assert value(rec, FINE, "remeges_kiemelkedes", "bal kar", "finom") == pytest.approx(10, abs=2)
    # csak zaj: nincs csúcs -> NaN (nem 0)
    assert np.isnan(value(rec, FINE, "remeges_frekvencia", "jobb kar", "finom"))
    assert np.isnan(value(rec, FINE, "remeges_kiemelkedes", "jobb kar", "finom"))
    # a 6–12 Hz-es sávban a zaj feletti teljesítmény ≈ A²/2 (mind a 4 pont mozog), a 3–6 Hz-esben ~0
    p = value(rec, FINE, "mikro_teljesitmeny_6_12Hz", "bal kar", "finom")
    assert p == pytest.approx(2.0 ** 2 / 2, rel=0.3)
    assert value(rec, FINE, "mikro_teljesitmeny_3_6Hz", "bal kar", "finom") < 0.3
    assert value(rec, FINE, "mikro_jel_zaj_arany_6_12Hz", "jobb kar", "finom") == pytest.approx(1, abs=0.25)


def test_no_tremor_peak_when_noise_is_above_model():
    # a valódi zaj a modell háromszorosa (pl. távoli kamera): a sáv egyenletesen a zajpadló fölött van,
    # de ez nem csúcs -> NaN
    rec = make_rec(noisy(skeleton(int(120 * FPS)), cutoff=None, seed=4, scale=3.0))
    for part in F.BODY_PARTS:
        assert np.isnan(value(rec, FINE, "remeges_frekvencia", part, "finom"))
        assert value(rec, FINE, "mikro_jel_zaj_arany_6_12Hz", part, "finom") > 5


def test_noise_floor_model_matches_simulated_noise():
    # a csak zajt tartalmazó jel sávteljesítménye a zajpadló modell szerinti (jel/zaj ≈ 1) minden sávban
    rec = make_rec(noisy(skeleton(int(300 * FPS)), cutoff=None, seed=2))
    for lo, hi in F.BANDS:
        for part in ("fej", "törzs", "bal láb"):
            assert value(rec, FINE, f"mikro_jel_zaj_arany_{lo:g}_{hi:g}Hz", part, "finom") == \
                pytest.approx(1, abs=0.2)


# ------------------------------------------------------------------ testtartás és fej
def _rotate_about(kp, names, center, axis, deg):
    # a megadott pontok forgatása a center körül (Rodrigues)
    a = np.radians(deg)
    k = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    R = np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K
    out = kp.copy()
    for n in names:
        out[:, KP[n]] = (kp[:, KP[n]] - center) @ R.T + center
    return out


UPPER = ["neck", "left_shoulder", "right_shoulder", "left_acromion", "right_acromion", "nose", "left_eye",
         "right_eye", "left_ear", "right_ear", *F.PARTS["bal kar"], *F.PARTS["jobb kar"]]


def test_trunk_lean_and_shoulder_asymmetry():
    kp = skeleton(300)
    hip = np.array([0, -0.9, 0])
    # előre dőlés 10°: a felsőtest a kamera felé (−z) dől; tengely: a test bal–jobb iránya (x)
    lean = _rotate_about(kp, UPPER, hip, (1, 0, 0), 10)
    rec = make_rec(lean)
    assert value(rec, KIN, "torzs_elore_fok", "törzs") == pytest.approx(10, abs=0.1)
    assert value(rec, KIN, "torzsdoles_fok", "törzs") == pytest.approx(10, abs=0.1)
    assert value(rec, KIN, "torzs_oldal_fok", "törzs") == pytest.approx(0, abs=0.1)
    assert value(rec, KIN, "torzsdoles_szoras_fok", "törzs") == pytest.approx(0, abs=1e-6)
    side = _rotate_about(kp, UPPER, hip, (0, 0, 1), 8)     # oldalra dőlés a test bal oldala (+x) felé
    assert value(make_rec(side), KIN, "torzs_oldal_fok", "törzs") == pytest.approx(8, abs=0.1)
    asym = kp.copy()
    asym[:, KP["left_shoulder"], 1] -= 0.02                # a bal váll 2 cm-rel magasabban
    assert value(make_rec(asym), KIN, "vall_aszimmetria_cm", "törzs") == pytest.approx(2, abs=1e-6)


def test_head_rotation_and_head_movement():
    kp = skeleton(len(t))
    head = ["nose", "left_eye", "right_eye", "left_ear", "right_ear"]
    turned = _rotate_about(kp, head, np.array([0, -1.6, 0]), (0, 1, 0), -30)
    rec = make_rec(turned)
    # balra fordulás: az orr a test bal oldala (+x) felé mozdul
    assert turned[0, KP["nose"], 0] > 0
    assert value(rec, KIN, "fejforgas_abs_median_fok", "fej") == pytest.approx(30, abs=0.5)
    # a fej fordulása a törzshöz képest akkor is ugyanaz, ha az egész test elfordul a kamerához képest
    body = _rotate_about(turned, list(_POS), np.array([0, -0.9, 0]), (0, 1, 0), 50)
    body[:, 21:41], body[:, 42:62] = body[:, [KP["right_wrist"]]], body[:, [KP["left_wrist"]]]
    assert value(make_rec(body), KIN, "fejforgas_abs_median_fok", "fej") == pytest.approx(30, abs=0.5)
    # a test egészének mozgása (csípő is) nem fejmozgás a törzshöz képest
    sway = kp.copy() + np.stack([0.05 * np.sin(2 * np.pi * 0.5 * t), 0 * t, 0 * t], axis=1)[:, None]
    assert value(make_rec(sway), KIN, "fej_torzshoz_sebesseg_median", "fej") == pytest.approx(0, abs=1e-6)


# ------------------------------------------------------------------ szimmetria
def test_symmetry():
    kp = skeleton(len(t))
    for side, amp in (("bal kar", 0.10), ("jobb kar", 0.05)):
        for name in F.PARTS[side]:
            kp[:, KP[name], 2] += amp * np.sin(2 * np.pi * t)
    rec = make_rec(noisy(kp))
    assert value(rec, KIN, "szimmetria_arany", "kar") > 1.7
    assert value(rec, KIN, "szimmetria_index", "kar") > 0.25
    # a lábak csak zajt tartalmaznak: nincs értelmes arány, de ha van, 1 körüli
    legs = value(rec, KIN, "szimmetria_arany", "láb")
    assert np.isnan(legs) or 0.3 < legs < 3
    eq = skeleton(len(t))
    for side in ("bal kar", "jobb kar"):
        for name in F.PARTS[side]:
            eq[:, KP[name], 2] += 0.08 * np.sin(2 * np.pi * t)
    assert value(make_rec(noisy(eq, seed=3)), KIN, "szimmetria_arany", "kar") == pytest.approx(1, abs=0.1)


# ------------------------------------------------------------------ globális
def test_global_speed_and_sway():
    T = len(t)
    cam = np.stack([1.0 * t, 0 * t, 5 + 0 * t], axis=1)    # 1 m/s oldalirányban
    rec = make_rec(skeleton(T), name="C900_2", cam=cam)
    assert value(rec, KIN, "globalis_sebesseg_median", "egész test") == pytest.approx(1.0, rel=0.01)
    assert value(rec, KIN, "globalis_ut", "egész test") == pytest.approx(F.Context(rec, KIN, "k").seconds, rel=0.02)
    # álló feladat: a törzs és a fej ±5 mm-t imbolyog előre–hátra (0,3 Hz), a boka áll
    kp = skeleton(T)
    for name in F.PARTS["törzs"] + F.PARTS["fej"]:
        kp[:, KP[name], 2] += -0.005 * np.sin(2 * np.pi * 0.3 * t)
    rec = make_rec(kp, name="C900_3")
    assert value(rec, KIN, "imbolygas_rms_ap", "egész test") == pytest.approx(5 / np.sqrt(2), rel=0.05)
    assert value(rec, KIN, "imbolygas_rms_ml", "egész test") == pytest.approx(0, abs=0.05)
    assert value(rec, KIN, "imbolygas_sebesseg", "egész test") == pytest.approx(4 * 5 * 0.3, rel=0.05)


# ------------------------------------------------------------------ feladatok, katalógus, jelölők
def test_task_applicability_and_flags():
    short = make_rec(skeleton(int(8 * FPS)), name="C900_1")
    rows, _ = F.recording_features(short, KIN, "kinematikai")
    names = {r["jellemzo"] for r in rows}
    assert "sparc" in names and "globalis_sebesseg_median" not in names and "imbolygas_rms_ap" in names
    # a 10 s-os küszöb a ritmus- és koordinációs jellemzőkre nem vonatkozik (saját NaN-szabályuk van)
    assert all(r["keves_adat"] for r in rows if r["jellemzocsoport"] not in ("ritmus", "koordinacio"))
    assert not any(r["keves_adat"] for r in rows if r["jellemzocsoport"] in ("ritmus", "koordinacio"))
    assert {"karmozgas_frekvencia", "ket_kar_korrelacio", "fej_torzs_fordulas_korrelacio"} <= names
    assert "kadencia" not in names
    walk = make_rec(skeleton(len(t)), name="C900_2")
    names = {r["jellemzo"] for r in F.recording_features(walk, KIN, "kinematikai")[0]}
    assert "globalis_sebesseg_median" in names and "imbolygas_rms_ap" not in names
    assert not F.recording_features(walk, FINE, "finom")[0]            # járásnál nincs mikromozgás
    sit = make_rec(skeleton(len(t)), name="C900_sitting")
    fine_rows = F.recording_features(sit, FINE, "finom")[0]
    assert {r["jellemzo"] for r in fine_rows} >= {"remeges_frekvencia", "mikro_teljesitmeny_0.2_1Hz"}
    assert not any(r["keves_adat"] for r in fine_rows)
    assert not F.recording_features(make_rec(skeleton(300), name="C900_uj"), KIN, "kinematikai")[0]


def test_catalog_is_documented():
    cat = F.feature_catalog()
    assert cat["jellemzo"].is_unique
    assert (cat["definicio"].str.len() > 40).all()
    assert cat["mertekegyseg"].astype(bool).all() and cat["feladatok"].astype(bool).all()
    assert set(cat["jellemzocsoport"]) == {"mozgasmennyiseg", "mikromozgas", "simasag", "testtartas", "fej",
                                           "szimmetria", "globalis", "ritmus", "koordinacio"}


# ------------------------------------------------------------------ ritmus és koordináció
def reason(rec, cfg, name, part, branch="kinematikai"):
    hit = [r for r in F.recording_features(rec, cfg, branch)[0] if r["jellemzo"] == name and r["izuletcsoport"] == part]
    return hit[0]["nan_ok"]


def walking_kp(step_times, amp=0.25, arm=0.5):
    """Helyben járó váz: a lépésjel d(t) a megadott lépésidőkkel váltakozó ±2·amp szélsőértékek között (fél
    koszinuszokkal); a bal boka d/2-vel, a jobb −d/2-vel van elöl. A csuklók az ellentétes bokával azonos
    fázisban lendülnek (arm-szoros amplitúdóval). A test a kamera felé néz: az előre irány −z."""
    ev = np.concatenate([[0], np.cumsum(step_times)])
    T = int(ev[-1] * FPS)
    tt = np.arange(T) / FPS
    k = np.clip(np.searchsorted(ev, tt, side="right") - 1, 0, len(step_times) - 1)
    frac = (tt - ev[k]) / np.asarray(step_times)[k]
    d = 2 * amp * np.where(k % 2 == 0, 1.0, -1.0) * np.cos(np.pi * frac)
    kp = skeleton(T)
    for name, ap in (("left_ankle", d / 2), ("right_ankle", -d / 2),
                     ("left_wrist", -arm * d / 2), ("right_wrist", arm * d / 2)):
        kp[:, KP[name], 2] -= ap                    # előre = −z
    kp[:, 21:41], kp[:, 42:62] = kp[:, [KP["right_wrist"]]], kp[:, [KP["left_wrist"]]]
    return kp


def test_gait_rhythm_regular_and_asymmetric():
    rec = make_rec(noisy(walking_kp([0.55] * 40)), name="C900_2")
    assert value(rec, KIN, "kadencia", "láb") == pytest.approx(60 / 0.55, abs=1.0)
    assert value(rec, KIN, "lepesido_cv", "láb") < 0.03
    assert value(rec, KIN, "lepes_szabalyossag", "láb") > 0.9
    assert value(rec, KIN, "lepesido_aszimmetria", "láb") < 3
    # váltakozó 0,5 / 0,6 s-os lépések: SI = 100 · 0,1 / 0,55 ≈ 18,2%, CV ≈ 0,05 / 0,55 ≈ 0,09. A parabolikus
    # eseményidő-finomítás ennél a jelalaknál (a szélsőérték két oldalán eltérő görbület) ~20%-kal alulbecsül
    asym = make_rec(noisy(walking_kp([0.5, 0.6] * 20), seed=1), name="C900_2")
    assert 13 < value(asym, KIN, "lepesido_aszimmetria", "láb") < 19
    assert 0.06 < value(asym, KIN, "lepesido_cv", "láb") < 0.1
    assert value(asym, KIN, "kadencia", "láb") == pytest.approx(60 / 0.55, abs=3)
    # kevés lépés: NaN (nem 0), és az ok
    few = make_rec(noisy(walking_kp([0.55] * 5), seed=2), name="C900_2")
    assert np.isnan(value(few, KIN, "kadencia", "láb"))
    assert reason(few, KIN, "kadencia", "láb").startswith("kevés lépés")
    assert np.isnan(value(few, KIN, "lepes_szabalyossag", "láb"))


def test_gait_irregular_timing_lowers_regularity():
    rng = np.random.default_rng(5)
    irregular = make_rec(noisy(walking_kp(list(rng.uniform(0.4, 0.75, 40))), seed=3), name="C900_2")
    regular = make_rec(noisy(walking_kp([0.55] * 40), seed=3), name="C900_2")
    assert value(irregular, KIN, "lepes_szabalyossag", "láb") < value(regular, KIN, "lepes_szabalyossag", "láb") - 0.2
    assert value(irregular, KIN, "lepesido_cv", "láb") > 0.12


def test_arm_leg_coordination():
    rec = make_rec(noisy(walking_kp([0.55] * 40)), name="C900_2")
    assert value(rec, KIN, "kar_lab_fazis_csatolas", "kar–láb") > 0.9
    assert value(rec, KIN, "kar_lab_fazis_elteres_fok", "kar–láb") < 15
    assert value(rec, KIN, "karlendites_korrelacio", "kar") < -0.9
    # azonos oldali (nem a szokásos) minta: a kar a saját lábával lendül -> ~180° relatív fázis
    same = make_rec(noisy(walking_kp([0.55] * 40, arm=-0.5), seed=4), name="C900_2")
    assert value(same, KIN, "kar_lab_fazis_elteres_fok", "kar–láb") > 160
    # karlendítés nélkül: NaN és az ok
    still = make_rec(noisy(walking_kp([0.55] * 40, arm=0.0), seed=6), name="C900_2")
    assert np.isnan(value(still, KIN, "kar_lab_fazis_csatolas", "kar–láb"))
    assert reason(still, KIN, "kar_lab_fazis_csatolas", "kar–láb").startswith("nincs mérhető karlendítés")


def arm_kp(theta_left, theta_right):
    """A két kar a vállak körül, a frontális síkban; a szög a lefelé iránytól [°] (90 = vízszintes, T-pose)."""
    kp = skeleton(len(theta_left))
    for side, th, sgn in (("left", theta_left, 1), ("right", theta_right, -1)):
        r = np.radians(th)
        u = np.stack([sgn * np.sin(r), np.cos(r), 0 * r], axis=1)
        sh = kp[:, KP[f"{side}_shoulder"]]
        for name, length in (("elbow", 0.27), ("olecranon", 0.27), ("cubital_fossa", 0.27), ("wrist", 0.52)):
            kp[:, KP[f"{side}_{name}"]] = sh + length * u
    kp[:, 21:41], kp[:, 42:62] = kp[:, [KP["right_wrist"]]], kp[:, [KP["left_wrist"]]]
    return kp


def test_arm_rhythm_and_bilateral_correlation():
    tt = np.arange(int(20 * FPS)) / FPS
    th = 45 + 40 * np.sin(2 * np.pi * 0.5 * tt)
    rec = make_rec(noisy(arm_kp(th, th)), name="C900_1")
    assert value(rec, KIN, "karmozgas_frekvencia", "két kar") == pytest.approx(0.5, abs=0.03)
    assert value(rec, KIN, "karmozgas_szabalyossag", "két kar") > 0.9
    assert value(rec, KIN, "ket_kar_korrelacio", "kar") > 0.99
    anti = make_rec(noisy(arm_kp(th, 90 - th), seed=1), name="C900_1")
    assert value(anti, KIN, "ket_kar_korrelacio", "kar") < -0.99
    # egyetlen emelés–tartás–leengedés (mint az 1. feladatban): nincs ritmus, a két kar korrelációja megvan
    one = np.interp(tt[:240], [0, 1, 2, 6, 7, 8], [20, 20, 90, 90, 20, 20])
    single = make_rec(noisy(arm_kp(one, one), seed=2), name="C900_1")
    assert np.isnan(value(single, KIN, "karmozgas_frekvencia", "két kar"))
    assert reason(single, KIN, "karmozgas_frekvencia", "két kar").startswith("nincs ismétlődő karmozdulat")
    assert value(single, KIN, "ket_kar_korrelacio", "kar") > 0.95
    flat = make_rec(noisy(arm_kp(20 + 0 * tt, 20 + 0 * tt), seed=3), name="C900_1")
    assert reason(flat, KIN, "ket_kar_korrelacio", "kar").startswith("nincs karemelés")


def _yaw_rotate(kp, idx, center, deg):
    # képkockánként a függőleges (y) tengely körüli forgatás a center körül; deg: (T,)
    a = np.radians(deg)[:, None]
    out = kp.copy()
    p = kp[:, idx] - center
    out[:, idx, 0] = center[0] + np.cos(a) * p[..., 0] + np.sin(a) * p[..., 2]
    out[:, idx, 2] = center[2] - np.sin(a) * p[..., 0] + np.cos(a) * p[..., 2]
    return out


def test_head_trunk_turning_coordination():
    tt = np.arange(int(20 * FPS)) / FPS
    trunk = 90 * (1 - np.cos(2 * np.pi * 0.25 * tt))           # 0 → 180° → 0 fordulások, 4 s-onként
    head = 90 * (1 - np.cos(2 * np.pi * 0.25 * (tt + 0.1)))    # a fej 0,1 s-mal előbb fordul
    kp = skeleton(len(tt))
    head_idx = [KP[n] for n in ("nose", "left_eye", "right_eye", "left_ear", "right_ear")]
    kp = _yaw_rotate(kp, head_idx, np.array([0, -1.45, 0]), head - trunk)
    kp = _yaw_rotate(kp, list(range(70)), np.array([0, -0.9, 0]), trunk)
    rec = make_rec(noisy(kp), name="C900_1")
    assert value(rec, KIN, "fej_torzs_fordulas_korrelacio", "fej–törzs") > 0.95
    assert value(rec, KIN, "fej_torzs_fordulas_keses_s", "fej–törzs") == pytest.approx(0.1, abs=1.5 / FPS)
    still = make_rec(noisy(skeleton(len(tt)), seed=1), name="C900_1")
    assert np.isnan(value(still, KIN, "fej_torzs_fordulas_korrelacio", "fej–törzs"))
    assert reason(still, KIN, "fej_torzs_fordulas_keses_s", "fej–törzs").startswith("nincs elég fordulás")
