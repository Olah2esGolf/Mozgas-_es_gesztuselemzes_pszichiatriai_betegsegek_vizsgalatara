"""A kétfejű szögháló (mozgas/nn_sulyossag.py) tesztjei kitalált adaton, CPU-n.

Ellenőrizzük:
- a csak-csoport fej (W_REG = 0) bitre a szögháló tanítását (nn.train_eval) adja vissza;
- determinizmus, a felosztás, és hogy a teszt pár csoportja és HAM-D-je nem szivárog (a standardizálás is a tanító
  alanyokból jön);
- a P1 permutáció a csoportot és a HAM-D-t együtt, páron belül cseréli; a P2 csak a betegek HAM-D-jét keveri;
- a kétfejű háló egy végtagmozgásban kódolt súlyosságot (a betegeken belül is) megtanul, ha van, és nem talál, ha nincs;
- a csoportbecslő és az olvasati szabályok;
- a teljes vak futást a kimenetekkel.
A HAM-D értékek kitaláltak.
"""
import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from mozgas import ml, nn, nn_sulyossag as NS  # noqa: E402
from mozgas.skeleton import BODY, KP  # noqa: E402

WRISTS = [BODY.index(KP["left_wrist"]), BODY.index(KP["right_wrist"])]


def _skeleton(rng):
    x = rng.normal(0, 0.05, (nn.N_POINTS, 3))
    put = {"neck": (0, -0.40, 0), "left_shoulder": (-0.13, -0.38, 0), "right_shoulder": (0.13, -0.38, 0),
           "left_elbow": (-0.16, -0.18, 0.02), "right_elbow": (0.16, -0.18, 0.02),
           "left_wrist": (-0.17, 0.0, 0.08), "right_wrist": (0.17, 0.0, 0.08),
           "left_hip": (-0.07, 0, 0), "right_hip": (0.07, 0, 0), "left_knee": (-0.08, 0.32, 0.02),
           "right_knee": (0.08, 0.32, 0.02), "left_ankle": (-0.08, 0.6, 0), "right_ankle": (0.08, 0.6, 0)}
    for n, v in put.items():
        x[BODY.index(KP[n])] = v
    return x


def _synthetic(n_pairs=8, motion=0.0, seed=0):
    """Kitalált 1:1 párok a 2. és a 4. feladattal. A HAM-D: kontroll 0–5, beteg 10–30. motion: a csukló lengésének
    amplitúdója a HAM-D-vel arányosan nő (a betegeken belül is) → súlyosság-jel a végtagmozgásban."""
    rng = np.random.default_rng(seed)
    base = _skeleton(rng)
    rows, X, R, OK, REL, off, alanyok = [], [], [], [], [], 0, []
    for p in range(n_pairs):
        for grp, pre in (("kontroll", "C"), ("beteg", "DEP")):
            alany = f"{pre}{900 + p + 1}"
            hamd = float(rng.uniform(0, 5) if grp == "kontroll" else rng.uniform(10, 30))
            alanyok.append({"alany": alany, "hamd": hamd})
            amp = 0.02 + motion * hamd / 30
            for t in NS.TASKS:
                T = int(rng.integers(220, 400))
                tt = np.arange(T)
                x = np.repeat((base + rng.normal(0, 0.01, (nn.N_POINTS, 3)))[None], T, 0)
                ph = 2 * np.pi * tt / rng.uniform(25, 35) + rng.uniform(0, 6)
                x[:, WRISTS, 2] += amp * rng.uniform(0.9, 1.1) * np.sin(ph)[:, None]
                x = x + rng.normal(0, 0.002, x.shape)
                r = np.ones((T, nn.N_POINTS), bool)
                ok = np.ones(T, bool)
                b = int(rng.integers(0, T - 40))
                ok[b:b + 15] = False
                r[b:b + 15] = False
                rel = ok & r.all(1)
                rows.append({"felvetel": f"{alany}_{t}", "alany": alany, "par": f"Pair{p + 1}", "csoport": grp,
                             "feladat": t, "kezdet": off, "hossz": T, "hossz_s": T / nn.FPS, "skala_m": 1.3,
                             "frame_ok_arany": ok.mean(), "interpolalt_arany": 0.0, "megbizhato_arany": rel.mean()})
                X.append(x.astype(np.float32))
                R.append(r)
                OK.append(ok)
                REL.append(rel)
                off += T
    data = {"X": np.concatenate(X), "R": np.concatenate(R), "ok": np.concatenate(OK), "rel": np.concatenate(REL),
            "recs": pd.DataFrame(rows)}
    return nn.prepare(data), pd.DataFrame(alanyok)


@pytest.fixture(scope="module")
def setup():
    nn.setup_device("cpu")
    data, al = _synthetic()
    return data, al, nn.device_data(data, "cpu")


def _targets(data, al):
    s = NS.subject_targets(data, al)
    return s, (s["csoport"] == "beteg").to_numpy(int), s["hamd"].to_numpy(float)


def test_cls_head_reproduces_angle_net(setup):
    data, al, dd = setup
    subj, y, h = _targets(data, al)
    specs = NS.cv_specs(subj, y, h, [0])
    mine = NS.train_eval(dd, data, "cls", specs, steps=4)
    ref = nn.train_eval(dd, data, subj, NS.INPUT_VARIANT, nn.cv_specs(subj, y, [0]), steps=4)
    for a, b in zip(mine, ref):
        assert a["subjects"] == b["subjects"] and np.array_equal(a["scores"], b["scores"])


def test_deterministic_split_and_no_leakage(setup):
    data, al, dd = setup
    subj, y, h = _targets(data, al)
    specs = NS.cv_specs(subj, y, h, [0, 100])
    a = NS.train_eval(dd, data, "mt", specs, steps=4)
    b = NS.train_eval(dd, data, "mt", specs, steps=4)
    assert all(np.array_equal(x["scores"], z["scores"]) and np.array_equal(x["reg"], z["reg"]) for x, z in zip(a, b))
    f = NS.train_eval(dd, data, "mt", [{**s, "flip_test": True} for s in specs], steps=4)
    assert NS.leakage_rows(a, f)["rendben"].all()
    nn.split_check_results(a, subj)
    # a standardizálás a tanító alanyokból: a teszt pár HAM-D-je nem számít bele
    for r in a:
        tr = subj["alany"].isin(r["train_subjects"]).to_numpy()
        assert np.isclose(r["mu"], h[tr].mean()) and np.isclose(r["sd"], h[tr].std())
        assert not set(r["subjects"]) & set(r["train_subjects"])


def test_permutation_schemes():
    y = np.array([0, 1] * 6)
    h = np.arange(12, dtype=float)
    pairs = np.repeat([f"P{i}" for i in range(6)], 2)
    lab, tg, _ = NS.joint_permutations(y, h, pairs, 20)
    for li, ti in zip(lab, tg):
        for g in set(pairs):
            m = pairs == g
            assert li[m].sum() == 1 and set(ti[m]) == set(h[m])
            assert ti[m][li[m] == 1][0] == h[m][y[m] == 1][0] or ti[m][li[m] == 1][0] == h[m][y[m] == 0][0]
            # a cimke és a célváltozó együtt mozog: a "beteg" címke mindig a beteg eredeti HAM-D-jét viszi
            assert ti[m][li[m] == 1][0] == h[m][y[m] == 1][0]
    assert (lab != y).any()
    lab2, tg2, _ = NS.patient_permutations(y, h, 20)
    assert (lab2 == y).all() and np.array_equal(tg2[:, y == 0], np.tile(h[y == 0], (20, 1)))
    assert all(sorted(t[y == 1]) == sorted(h[y == 1]) for t in tg2) and (tg2[:, y == 1] != h[y == 1]).any()


def test_learns_severity_from_motion_only_if_present():
    nn.setup_device("cpu")
    for motion, expect in ((0.0, False), (0.08, True)):
        data, al = _synthetic(n_pairs=12, motion=motion, seed=4)
        dd = nn.device_data(data, "cpu")
        subj, y, h = _targets(data, al)
        res = NS.train_eval(dd, data, "mt", NS.cv_specs(subj, y, h, [0]), steps=150)
        P, R, Z = NS.ensemble(NS.collect(res, subj), "mt", [0])
        from mozgas import sulyossag as S
        rho_pat = S.spearman(Z[y == 1], h[y == 1])
        assert (rho_pat > 0.6) == expect, (motion, rho_pat)
        assert (ml.auc(y, P) > 0.85) == expect, (motion, ml.auc(y, P))


def test_group_estimate_and_reading():
    y = np.array([0, 1, 0, 1, 0, 1])
    h = np.array([1.0, 20, 3, 10, 2, 30])
    pairs = np.array(["A", "A", "B", "B", "C", "C"])
    g, o, bp = NS.group_estimate(np.array([0.0, 1, 0, 1, 0, 1]), y, h, pairs)
    assert np.allclose(g, o) and np.isclose(o[1], 20.0) and np.isclose(o[0], 2.5) and np.isclose(bp[0], 20.0)
    assert NS.overall("a csoporton túli többlet (jelzés)", "becsülhető a betegeken belül (hipotézis)").startswith(
        "a háló szerint")
    assert NS.overall("csoport-elkülönítés", "nem kimutatható").startswith("a háló a csoportot")
    assert NS.overall("nem eredmény", "nem kimutatható") == "a súlyosság a hálóval nem becsülhető"


def test_run_blind_end_to_end(setup, tmp_path):
    data, al, _ = setup
    t = NS.run(data, al, "cpu", NS.HEAD_ORDER, n_seeds=2, n_seeds_var=2, n_perm=2, n_perm_quality=0, steps=2,
               max_models=1000, windows_bias=None, qc_inputs=None, ref_dir=tmp_path / "nincs",
               ref_szogek=tmp_path / "nincs", cache_dir=tmp_path / "_cache", n_boot=50, blind_seed=1,
               log=lambda *_: None)
    meta = {**t.pop("_meta"), "idopont": "teszt"}
    assert meta["vak"] and list(t["eredmenyek"]["fej"]) == list(NS.HEAD_ORDER)
    assert t["szivargas_ellenorzes"]["rendben"].all()
    assert len(t["null"]) == 2 * 2 and set(t["null"]["sema"]) == {"p1", "p2"}
    assert len(t["tobbfeladatos"]) == 3
    r = t["eredmenyek"].set_index("fej")
    assert np.isfinite(r.loc["mt", "perm_p_rho_beteg"]) and np.isnan(r.loc["cls"].get("rho_mind", np.nan))
    paths = NS.write_outputs(t, tmp_path / "out", meta, fig=True)
    names = {p.name for p in paths}
    assert {"eredmenyek.csv", "osszevetes.csv", "alanyok.csv", "tablazatos_osszefoglalo.md",
            "becsles_vs_valodi.png"} <= names
    txt = (tmp_path / "out" / "tablazatos_osszefoglalo.md").read_text(encoding="utf-8")
    assert "VAK" in txt and "Olvasat" in txt
    # a gyorsítótárból ugyanaz
    t2 = NS.run(data, al, "cpu", ("mt",), n_seeds=2, n_seeds_var=2, n_perm=2, n_perm_quality=0, steps=2,
                max_models=1000, cache_dir=tmp_path / "_cache", n_boot=50, blind_seed=1, log=lambda *_: None,
                ref_dir=tmp_path / "nincs", ref_szogek=tmp_path / "nincs")
    assert np.allclose(t2["null"]["rho_beteg"].to_numpy(float), t["null"]["rho_beteg"].to_numpy(float), equal_nan=True)
