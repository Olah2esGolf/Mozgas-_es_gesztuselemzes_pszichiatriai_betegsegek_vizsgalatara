"""A szögbemenetű neurális háló (mozgas/nn_szogek.py) tesztjei kitalált vázon, CPU-n.

Ellenőrizzük:
- a szögek a 7.6c szögjeleivel (features.joint_angle) egyeznek;
- a háló tényleges bemenete egy állandó forgatás és a skála után változatlan, a 7.7 koordináta-bemenete nem;
- a bemenet az ablak (súlyozott) időbeli átlaga nélkül áll, a kitöltés nulla; a változatok a saját forrásukat
  használják (finom áthidalt, finom, nyers);
- a 7.7 tanító útvonala a szögbemenettel is determinisztikus, és a teszt címkék nem szivárognak;
- a háló a végtagmozgás-jelet megtanulja, az állandó testtartás-jelet nem;
- a teljes vak futást a kimenetekkel.
"""
import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from mozgas import features as F  # noqa: E402
from mozgas import ml, nn, nn_szogek as S  # noqa: E402
from mozgas.skeleton import BODY, KP  # noqa: E402

UPPER = np.arange(nn.N_POINTS) < 12
WRISTS = [BODY.index(KP["left_wrist"]), BODY.index(KP["right_wrist"])]


def _skeleton(rng):
    """Egy durva, emberszerű álló váz a 30 BODY ponton (csípőközéphez viszonyítva, testméretre normálva)."""
    x = rng.normal(0, 0.05, (nn.N_POINTS, 3))
    put = {"neck": (0, -0.40, 0), "left_shoulder": (-0.13, -0.38, 0), "right_shoulder": (0.13, -0.38, 0),
           "left_elbow": (-0.16, -0.18, 0.02), "right_elbow": (0.16, -0.18, 0.02),
           "left_wrist": (-0.17, 0.0, 0.08), "right_wrist": (0.17, 0.0, 0.08),
           "left_hip": (-0.07, 0, 0), "right_hip": (0.07, 0, 0), "left_knee": (-0.08, 0.32, 0.02),
           "right_knee": (0.08, 0.32, 0.02), "left_ankle": (-0.08, 0.6, 0), "right_ankle": (0.08, 0.6, 0)}
    for n, v in put.items():
        x[BODY.index(KP[n])] = v
    return x


def _synthetic(n_pairs=6, posture=0.0, motion=0.0, seed=0):
    """Kitalált adat, mint a test_nn-ben. posture: a betegeknél a felsőtest állandóan előre tolva (testtartás-jel);
    motion: a betegeknél a csuklók nagyobb amplitúdójú lengése (végtagmozgás-jel). Xr: a nyers adat (több zaj,
    néhány kiugró képkocka)."""
    rng = np.random.default_rng(seed)
    base = _skeleton(rng)
    rows, X, XR, R, OK, REL, off = [], [], [], [], [], [], 0
    subjects = []
    for p in range(n_pairs):
        n = 2 if p == 0 else 1
        for grp, pre in (("kontroll", "C"), ("beteg", "DEP")):
            for j in range(n):
                subjects.append((f"P{p + 1}", f"{pre}{900 + p * 10 + j + 1}", grp))
    for par, alany, grp in subjects:
        offset = rng.normal(0, 0.01, (nn.N_POINTS, 3))
        amp = 0.02 + (motion if grp == "beteg" else 0.0)
        for t in nn.TASKS:
            T = 120 if (alany == "C901" and t == "1") else int(rng.integers(220, 400))
            tt = np.arange(T)
            x = np.repeat((base + offset)[None], T, 0)
            ph = 2 * np.pi * tt / rng.uniform(25, 35) + rng.uniform(0, 6)
            x[:, WRISTS, 2] += amp * rng.uniform(0.8, 1.2) * np.sin(ph)[:, None]
            x[:, :, :] += 0.03 * np.sin(2 * np.pi * tt / 40)[:, None, None]      # az egész test eltolódik
            x = x + rng.normal(0, 0.002, x.shape)
            if grp == "beteg":
                x[:, UPPER, 2] += posture
            r = np.ones((T, nn.N_POINTS), bool)
            ok = np.ones(T, bool)
            b = int(rng.integers(0, T - 40))
            ok[b:b + 20] = False
            r[b:b + 20, :] = False
            xr = x + rng.normal(0, 0.004, x.shape)
            xr[b:b + 20] += 0.3                                                   # nyers hiba
            rel = ok & r.all(1)
            rows.append({"felvetel": f"{alany}_{t}", "alany": alany, "par": par, "csoport": grp, "feladat": t,
                         "kezdet": off, "hossz": T, "hossz_s": T / nn.FPS, "skala_m": 1.3, "frame_ok_arany": ok.mean(),
                         "interpolalt_arany": 0.0, "megbizhato_arany": rel.mean()})
            X.append(x.astype(np.float32))
            XR.append(xr.astype(np.float32))
            R.append(r)
            OK.append(ok)
            REL.append(rel)
            off += T
    data = {"X": np.concatenate(X), "Xr": np.concatenate(XR), "R": np.concatenate(R), "ok": np.concatenate(OK),
            "rel": np.concatenate(REL), "recs": pd.DataFrame(rows)}
    return nn.prepare(data)


@pytest.fixture(scope="module")
def data():
    nn.setup_device("cpu")
    return _synthetic()


@pytest.fixture(scope="module")
def dd(data):
    return nn.device_data(data, "cpu")


def _labels(data):
    s = nn.subject_table(data)
    return s, (s["csoport"] == "beteg").to_numpy(int)


class _Ctx:
    def __init__(self, kp):
        self.kp = kp

    def cached(self, key, fn):
        return fn()


def test_angles_match_vegtag_joint_angle():
    rng = np.random.default_rng(1)
    kp = rng.normal(0, 0.3, (50, 71, 3))
    kp[:, 70] = 0.5 * (kp[:, KP["left_hip"]] + kp[:, KP["right_hip"]])
    ctx = _Ctx(kp)
    mine = np.degrees(S.angles_np(kp[:, [KP[n] for n in S.PT_NAMES]]))
    for c, (j, s) in enumerate(S.ANGLES):
        assert np.allclose(mine[:, c], F.joint_angle(ctx, j, s), atol=1e-6), (j, s)
    x13 = torch.as_tensor(kp[:, [KP[n] for n in S.PT_NAMES]])
    assert np.allclose(S.angles_torch(x13).numpy(), S.angles_np(kp[:, [KP[n] for n in S.PT_NAMES]]), atol=1e-12)


def test_input_rotation_invariant_and_control_changes(data):
    rc = S.rotation_check(data, "cpu", variants=S.VARIANT_ORDER)
    own, ctl = rc[~rc["kontroll"]], rc[rc["kontroll"]]
    assert len(own) == 3 * (S.ROT_SMALL + S.ROT_LARGE) and own["valtozatlan"].all()
    assert not ctl["valtozatlan"].any() and (ctl["max_rel_elteres"] > 0.01).all()


def test_input_scale_invariant(data, dd):
    d2 = dict(dd)
    for k in ("X", "Xb", "Xr"):
        d2[k] = dd[k] * 1.3
    for v in S.VARIANT_ORDER:
        a, b = S.window_inputs(dd, data, v), S.window_inputs(d2, data, v)
        assert np.abs(a - b).max() < 1e-4


def test_centering_padding_and_sources(data, dd):
    k = int(np.flatnonzero(data["recs"]["felvetel"] == "C901_1")[0])
    rec, st = torch.tensor([k]), torch.tensor([0])
    for v in S.VARIANT_ORDER:
        inp, pm = nn.make_input(dd, rec, st, v, 1)
        assert inp.shape == (1, S.N_CHANNELS, nn.win_len())
        assert torch.all(inp[0, :, 120:] == 0)                                   # kitöltés
        w = pm[0] / pm[0].sum()
        assert torch.allclose((inp[0] * w[None]).sum(-1), torch.zeros(S.N_CHANNELS), atol=1e-5)   # ablakátlag nélkül
    # a nyers változat a nyers adatot látja: a hibás szakaszon eltér a finomtól
    j = int(np.flatnonzero(~data["rel"][data["offs"][k]:data["offs"][k] + 120])[0])
    fin = nn.make_input(dd, rec, st, "finom0", 1)[0][0, :, j]
    raw = nn.make_input(dd, rec, st, "nyers", 1)[0][0, :, j]
    assert torch.abs(fin - raw).max() > 1e-3
    # az (a) áthidalt adatot lát: a megbízhatatlan képkocka nem az átlagolás része
    _, pm_a = nn.make_input(dd, rec, st, "finom", 1)
    assert pm_a[0, j] == 0


def test_train_eval_deterministic_and_no_leakage(data, dd):
    subj, y = _labels(data)
    specs = nn.cv_specs(subj, y, [0])
    a = nn.train_eval(dd, data, subj, "finom", specs, steps=3)
    b = nn.train_eval(dd, data, subj, "finom", specs, steps=3)
    assert all(np.array_equal(x["scores"], z["scores"]) for x, z in zip(a, b))
    f = nn.train_eval(dd, data, subj, "finom", [{**s, "flip_test": True} for s in specs], steps=3)
    assert nn.leakage_rows(a, f)["rendben"].all()
    nn.split_check_results(a, subj)


def test_learns_limb_motion_not_posture():
    nn.setup_device("cpu")
    for posture, motion, expect in ((0.15, 0.0, False), (0.0, 0.06, True)):
        d = _synthetic(posture=posture, motion=motion, seed=3)
        ddev = nn.device_data(d, "cpu")
        subj, y = _labels(d)
        res = nn.train_eval(ddev, d, subj, "finom", nn.cv_specs(subj, y, [0]), steps=120)
        auc = ml.auc(y, nn.ensemble(nn.collect(res, subj), "finom", [0]))
        assert (auc > 0.85) == expect, (posture, motion, auc)


def test_run_blind_end_to_end(data, tmp_path):
    t = S.run(data, "cpu", ("finom", "nyers"), tmp_path, n_seeds=2, n_seeds_var=2, n_perm=2, n_perm_quality=0,
              steps=2, max_models=1000, ml_dir=tmp_path / "nincs", windows_bias=None, n_boot=50, blind_seed=1,
              rot_clean=False, log=lambda *_: None)
    meta = {**t.pop("_meta"), "idopont": "teszt"}
    assert meta["vak"] and set(t["eredmenyek"]["kiertekeles"]) == {"finom", "nyers"}
    assert t["szivargas_ellenorzes"]["rendben"].all() and t["forgatas_ellenorzes"]["valtozatlan"].sum() == 8
    assert len(t["valtozatok_kozott"]) == 1 and len(t["null"]) == 2 * 2
    paths = S.write_outputs(t, tmp_path / "out", meta, fig=True)
    names = {p.name for p in paths}
    assert {"eredmenyek.csv", "forgatas_ellenorzes.csv", "delta_referenciak.csv", "tablazatos_osszefoglalo.md",
            "roc.png"} <= names
    txt = (tmp_path / "out" / "tablazatos_osszefoglalo.md").read_text(encoding="utf-8")
    assert "VAK" in txt and "Forgatás-ellenőrzés" in txt
