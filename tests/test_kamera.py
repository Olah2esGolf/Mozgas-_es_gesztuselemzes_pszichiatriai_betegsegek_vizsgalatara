"""A kameradőlés-becslő (mozgas/kamera.py) tesztjei kitalált vázon: ismert dőlésű kamera -> a három módszer
visszaadja; a visszaforgatás után a testtartás-jellemzők a dőlés nélküli értéket adják."""
import numpy as np
import pandas as pd
import pytest

from mozgas import features as F
from mozgas import kamera as K
from mozgas.skeleton import KP

from test_features import KIN, make_rec, skeleton, value

FPS = 30.0


def to_camera(x, pitch, roll):
    """Világ- (talajhoz igazított) koordináták -> a megdöntött kamera koordinátái. A világ függőlegese a kamerában
    up_from(pitch, roll)."""
    R = K.rotation_to_up(K.up_from(pitch, roll))        # R @ u = UP, tehát kamera = világ @ R
    return x @ R


def yaw(kp, deg):
    """A váz forgatása a (világ) függőleges tengely körül, képkockánként deg[t] fokkal."""
    a = np.radians(np.broadcast_to(deg, (len(kp),)))
    c, s = np.cos(a)[:, None], np.sin(a)[:, None]
    out = kp.copy()
    out[..., 0] = c * kp[..., 0] + s * kp[..., 2]
    out[..., 2] = -s * kp[..., 0] + c * kp[..., 2]
    return out


def walker(T, pitch, roll, k=1.0):
    """Lassan (a lábak 'állnak') közeledő–távolodó, közben oldalra is kitérő váz, 1,3 m magas kamerával."""
    t = np.arange(T) / FPS
    world = np.c_[0.6 * np.sin(2 * np.pi * t / 23), np.full(T, 1.3), 4.5 + 1.5 * np.sin(2 * np.pi * t / 40)]
    kp = to_camera(skeleton(T), pitch, roll)
    cam = to_camera(world, pitch, roll)
    cam[:, 2] *= k                                       # hibás fókusz: a mélység k-szoros
    return make_rec(kp, "C900_4", cam=cam)


def test_angles_roundtrip_and_rotation():
    for p, r in ((0, 0), (7, 0), (0, -4), (9, 3), (-5, 2)):
        u = K.up_from(p, r)
        assert np.isclose(np.linalg.norm(u), 1)
        assert np.allclose(K.angles_of(u), (p, r), atol=1e-9)
        R = K.rotation_to_up(u)
        assert np.allclose(R @ u, K.UP, atol=1e-12)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-12) and np.isclose(np.linalg.det(R), 1)
    assert np.allclose(K.rotation_to_up(K.UP), np.eye(3))


def test_camera_pitch_looks_like_forward_lean_and_rotation_removes_it():
    # szemből álló, egyenes váz; a lefelé néző kamera (pitch > 0) előre dőlésként jelenik meg
    kp = skeleton(int(15 * FPS))
    base_t = value(make_rec(kp), KIN, "torzs_elore_fok", "törzs")
    base_h = value(make_rec(kp), KIN, "fej_elore_fok", "fej")
    tilted = make_rec(to_camera(kp, 8.0, 0.0))
    assert value(tilted, KIN, "torzs_elore_fok", "törzs") == pytest.approx(base_t + 8.0, abs=0.05)
    assert value(tilted, KIN, "fej_elore_fok", "fej") == pytest.approx(base_h + 8.0, abs=0.05)
    fixed = K.rotate_rec(tilted, K.rotation_to_up(K.up_from(8.0, 0.0)))
    assert value(fixed, KIN, "torzs_elore_fok", "törzs") == pytest.approx(base_t, abs=1e-6)
    assert value(fixed, KIN, "fej_elore_fok", "fej") == pytest.approx(base_h, abs=1e-6)
    assert np.allclose(fixed["kp_cam_clean"], fixed["kp3d_clean"] + fixed["cam_t_clean"][:, None]) if "kp_cam_clean" in fixed else True


def test_camera_tilt_inflates_lean_variability_while_turning():
    # forgó, egyenes váz: dőlt kameránál az oldaldőlés és a vállmagasság-különbség a tájolással változik
    T = int(20 * FPS)
    kp = yaw(skeleton(T), np.linspace(0, 720, T))
    flat = make_rec(kp, "C900_2")
    tilted = make_rec(to_camera(kp, 8.0, 0.0), "C900_2")
    assert value(flat, KIN, "torzs_oldal_szoras_fok", "törzs") < 0.05
    assert value(tilted, KIN, "torzs_oldal_szoras_fok", "törzs") > 4.0
    assert value(tilted, KIN, "vall_aszimmetria_szoras_cm", "törzs") > value(flat, KIN, "vall_aszimmetria_szoras_cm", "törzs") + 2
    fixed = K.rotate_rec(tilted, K.rotation_to_up(K.up_from(8.0, 0.0)))
    assert value(fixed, KIN, "torzs_oldal_szoras_fok", "törzs") < 0.05


@pytest.mark.parametrize("pitch, roll", [(6.0, 0.0), (9.0, -3.0), (2.0, 4.0)])
def test_ground_plane_and_hip_path_recover_tilt(pitch, roll):
    rec = walker(int(80 * FPS), pitch, roll)
    a = K.ground_plane(rec)
    assert a["a_bolintas_ok"] and a["a_oldaldoles_ok"]
    assert a["a_bolintas_fok"] == pytest.approx(pitch, abs=0.3)
    assert a["a_oldaldoles_fok"] == pytest.approx(roll, abs=0.3)
    assert a["a_kamera_magassag_m"] == pytest.approx(1.3 - 0.022, abs=0.03)      # a lábközép ~2 cm-rel a talp fölött
    b = K.hip_path(rec)
    assert b["b_bolintas_ok"]
    assert b["b_bolintas_fok"] == pytest.approx(pitch, abs=0.3)
    assert b["b_oldaldoles_fok"] == pytest.approx(roll, abs=0.3)


def test_ground_plane_ignores_outliers_and_long_standing():
    rec = walker(int(80 * FPS), 6.0, 0.0)
    T = len(rec["kp3d_clean"])
    # a felvétel végén az alany 60 s-ig egy helyben áll, és a becslés ott 30 cm-rel lejjebb csúszik (kiugró)
    cam = np.concatenate([rec["cam_t_clean"], np.tile(rec["cam_t_clean"][-1] + [0, 0.3, 0], (int(60 * FPS), 1))])
    kp = np.concatenate([rec["kp3d_clean"], np.tile(rec["kp3d_clean"][-1], (int(60 * FPS), 1, 1))])
    a = K.ground_plane(make_rec(kp, "C900_4", cam=cam))
    assert a["a_bolintas_fok"] == pytest.approx(6.0, abs=0.3)
    assert a["a_illeszkedo_arany"] < 0.7 and T > 0


def test_wrong_focal_length_scales_ground_pitch_but_not_roll():
    # ha a feltételezett fókusz a valódi k-szorosa, a mélység k-szoros: tan(becsült) = tan(valódi) / k
    rec = walker(int(80 * FPS), 9.0, 3.0, k=1.6)
    a, b = K.ground_plane(rec), K.hip_path(rec)
    expect = K.focal_bias(9.0, 1.6)
    assert 5.0 < expect < 6.0
    assert a["a_bolintas_fok"] == pytest.approx(expect, abs=0.4)
    assert b["b_bolintas_fok"] == pytest.approx(expect, abs=0.4)
    assert a["a_oldaldoles_fok"] == pytest.approx(3.0, abs=0.4)


def test_too_little_extent_is_not_reliable():
    T = int(30 * FPS)
    rec = make_rec(to_camera(skeleton(T), 6.0, 0.0), "C900_4",
                   cam=to_camera(np.tile([0.0, 1.3, 5.0], (T, 1)), 6.0, 0.0))
    a, b = K.ground_plane(rec), K.hip_path(rec)
    assert not a["a_bolintas_ok"] and not b["b_bolintas_ok"]
    short = K.ground_plane(make_rec(skeleton(50), "C900_4"))
    assert not short["a_bolintas_ok"] and "kevés álló" in short["a_megjegyzes"]


@pytest.mark.parametrize("pitch, roll, lean", [(8.0, 0.0, 0.0), (5.0, -3.0, 2.0)])
def test_lean_vs_yaw_recovers_tilt_despite_body_lean(pitch, roll, lean):
    T = int(25 * FPS)
    kp = skeleton(T)
    # a testhez kötött, állandó oldaldőlés (a nyak a test bal oldala felé tolva) nem zavarhat
    up = [KP[n] for n in ("neck", "left_shoulder", "right_shoulder", "left_acromion", "right_acromion", "nose",
                          "left_eye", "right_eye", "left_ear", "right_ear")]
    kp[:, up, 0] += 0.55 * np.tan(np.radians(lean))
    kp = yaw(kp, np.linspace(0, 1080, T))
    c = K.lean_vs_yaw(make_rec(to_camera(kp, pitch, roll), "C900_2"))
    assert c["c_bolintas_ok"] and c["c_oldaldoles_ok"]
    assert c["c_bolintas_fok"] == pytest.approx(pitch, abs=0.3)
    assert c["c_oldaldoles_fok"] == pytest.approx(roll, abs=0.3)
    assert c["c_test_oldaldoles_fok"] == pytest.approx(lean, abs=0.4)


def test_lean_vs_yaw_needs_both_views():
    T = int(25 * FPS)
    c = K.lean_vs_yaw(make_rec(to_camera(skeleton(T), 8.0, 0.0), "C900_2"))       # végig szemből
    assert not c["c_bolintas_ok"] and not c["c_oldaldoles_ok"]
    assert "oldalnézet" in c["c_megjegyzes"]


def test_estimate_recording_has_no_group_and_respects_tasks():
    rec = walker(int(60 * FPS), 6.0, 0.0)
    row = K.estimate_recording(rec)
    assert "csoport" not in row and row["alany"] == "C900" and row["feladat"] == "4"
    assert np.isfinite(row["a_bolintas_fok"]) and np.isfinite(row["b_bolintas_fok"])
    rec3 = dict(rec, name="C900_3")
    row3 = K.estimate_recording(rec3)
    assert np.isnan(row3["a_bolintas_fok"]) and np.isnan(row3["c_bolintas_fok"])
    assert row3["a_megjegyzes"] == "nem ebben a feladatban"


def _recs(rows):
    """Felvételtábla a subject_table-höz: (alany, feladat, {módszer: (bólintás, oldaldőlés) vagy None})."""
    out = []
    for subject, task, est in rows:
        r = {"alany": subject, "feladat": task, "felvetel": f"{subject}_{task}", "a_kamera_magassag_m": 1.3}
        for m in K.METHODS:
            v = est.get(m)
            for i, ang in enumerate(K.ANGLES):
                r[f"{m}_{ang}_fok"] = v[i] if v else np.nan
                r[f"{m}_{ang}_se"] = 0.3 if v else np.nan
                r[f"{m}_{ang}_ok"] = bool(v)
        out.append(r)
    return pd.DataFrame(out)


def test_subject_table_priority_offset_and_flags():
    rows = []
    for i in range(6):                                   # hat alany: a, b és c is van; c = a + 4 (rendszeres eltolás)
        rows += [(f"C90{i}", "4", {"a": (4.0 + i, 0.5), "b": (4.2 + i, 0.4)}), (f"C90{i}", "2", {"c": (8.0 + i, 1.5)})]
    rows += [("C910", "4", {"b": (5.0, 1.0)}), ("C910", "2", {"c": (10.0, 3.0)})]       # nincs a: b és c − eltolás átlaga
    rows += [("C911", "2", {"c": (7.0, 0.0)})]                                            # csak c
    rows += [("C912", "3", {})]                                                           # semmi
    rows += [("C913", "4", {"a": (3.0, 0.0), "b": (6.5, 0.0)})]                           # a és b eltér
    s = K.subject_table(_recs(rows)).set_index("alany")
    assert s["c_eltolas_bolintas_fok"].iloc[0] == pytest.approx(4.0)
    assert s["c_eltolas_oldaldoles_fok"].iloc[0] == pytest.approx(1.0)
    assert s.loc["C900", "korr_bolintas_forras"] == "a" and s.loc["C900", "korr_bolintas_fok"] == pytest.approx(4.0)
    assert s.loc["C900", "elter_bolintas"] == ""         # az eltolás levonása után a c egyezik
    assert s.loc["C910", "korr_bolintas_forras"] == "b+c"
    assert s.loc["C910", "korr_bolintas_fok"] == pytest.approx((5.0 + 10.0 - 4.0) / 2)
    assert s.loc["C911", "korr_bolintas_fok"] == pytest.approx(3.0) and s.loc["C911", "korr_bolintas_forras"] == "c"
    assert s.loc["C912", "korr_bolintas_forras"] == "nincs" and s.loc["C912", "korr_bolintas_fok"] == 0.0
    assert "a-b" in s.loc["C913", "elter_bolintas"] and s.loc["C913", "legnagyobb_elteres_bolintas_fok"] == pytest.approx(3.5)
    # a 'test' változat: a c), ahol van; különben a talaj-változat + eltolás
    assert s.loc["C900", "korrc_bolintas_fok"] == pytest.approx(8.0) and s.loc["C900", "korrc_bolintas_forras"] == "c"
    assert s.loc["C913", "korrc_bolintas_fok"] == pytest.approx(3.0 + 4.0)
    assert s.loc["C912", "korrc_bolintas_fok"] == 0.0
    rot_t, rot_c = K.subject_rotations(s.reset_index(), "talaj"), K.subject_rotations(s.reset_index(), "test")
    assert np.allclose(K.angles_of(rot_t["C900"].T @ K.UP), (4.0, 0.5), atol=1e-9)
    assert np.allclose(K.angles_of(rot_c["C900"].T @ K.UP), (8.0, 0.5), atol=1e-9)
    assert np.allclose(rot_t["C912"], np.eye(3))
    with pytest.raises(ValueError):
        K.subject_rotations(s.reset_index(), "más")
    agree = K.method_agreement(s.reset_index())
    ac = agree[(agree["szog"] == "bolintas") & (agree["elso"] == "a") & (agree["masodik"] == "c")].iloc[0]
    assert ac["n"] == 6 and ac["kulonbseg_atlag"] == pytest.approx(-4.0) and ac["r"] == pytest.approx(1.0)


def test_cell_medians_weight_places_not_time():
    rng = np.random.default_rng(0)
    one_place = np.c_[rng.normal(0, 0.01, 500), np.full(500, 1.0), rng.normal(5, 0.01, 500)]
    other = np.array([[0.0, 1.2, 3.0]] * 6)
    few = np.array([[2.0, 9.0, 9.0]] * 2)                # MIN_CELL_POINTS alatt: kimarad
    C = K.cell_medians(np.concatenate([one_place, other, few]))
    assert len(C) <= 5 and C[:, 1].max() == pytest.approx(1.2) and not np.any(C[:, 1] > 2)


def test_replace_features_only_swaps_requested_rows():
    base = pd.DataFrame({"felvetel": ["C900_3"] * 3 + ["C900_5"], "jellemzo": ["torzs_elore_fok", "ldlj", "torzs_elore_fok",
                                                                             "torzs_elore_fok"],
                         "izuletcsoport": ["törzs", "bal láb", "törzs", "törzs"], "ag": ["kinematikai"] * 2 + ["finom"] +
                         ["kinematikai"], "ertek": [9.0, -14.0, 9.5, 7.0], "felhasznalt_s": 20.0, "keves_adat": False,
                         "nan_ok": ""})
    corr = pd.DataFrame({"felvetel": ["C900_3"] * 2, "jellemzo": ["torzs_elore_fok", "ldlj"], "izuletcsoport": ["törzs", "bal láb"],
                         "ag": "kinematikai", "ertek": [3.0, -15.0], "felhasznalt_s": 20.0, "keves_adat": False, "nan_ok": ""})
    out, n = K.replace_features(base, corr, [("torzs_elore_fok", "törzs")])
    assert n == 1 and out["ertek"].tolist() == [3.0, -14.0, 9.5, 7.0]
    out, n = K.replace_features(base, corr, None)
    assert n == 2 and out["ertek"].tolist() == [3.0, -15.0, 9.5, 7.0]
    assert base["ertek"].tolist() == [9.0, -14.0, 9.5, 7.0]


def test_rotate_clean_dir(tmp_path):
    kp = skeleton(40).astype(np.float32)
    for name in ("C900_3", "C900_5"):
        np.savez_compressed(tmp_path / f"{name}.npz", keypoints_3d=kp, cam_t=np.tile([0, 1.0, 5.0], (40, 1)).astype(np.float32),
                            frame_ok=np.ones(40, bool))
    R = K.rotation_to_up(K.up_from(10.0, 0.0))
    n = K.rotate_clean_dir(tmp_path, tmp_path / "ki", {"C900": R})
    assert n == 1 and not (tmp_path / "ki" / "C900_5.npz").exists()      # az 5. feladat kimarad
    with np.load(tmp_path / "ki" / "C900_3.npz") as d:
        assert np.allclose(d["keypoints_3d"], kp @ R.T, atol=1e-5) and d["frame_ok"].all()
        assert np.allclose(np.linalg.norm(d["keypoints_3d"][0, KP["neck"]] - d["keypoints_3d"][0, KP["left_hip"]]),
                           np.linalg.norm(kp[0, KP["neck"]] - kp[0, KP["left_hip"]]), atol=1e-5)
    assert F.UP is K.UP
