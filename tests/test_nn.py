"""A neurális háló (mozgas/nn.py) tesztjei kitalált adaton, CPU-n.

Ellenőrizzük:
- az adat-előkészítést (testméret, áthidalás, ablakok, kitöltés, maszkok, a (b) ablakszűrője, a (d) középre igazítása);
- az augmentációt (a függőleges tengely és a kitöltés változatlan, az AR(1) zaj autokorrelációja);
- hogy a többmodelles háló modelljei függetlenek, és az önálló inicializálásukat kapják;
- a determinizmust, a felosztást és a szivárgás-próbát (a teszt címkék megfordítása nem változtat);
- az alanyszintű döntést (feladatonként egyforma súly);
- a permutációs gyorsítótárat (a bővítés újrahasznosít);
- hogy valódi jelet megtanul;
- a teljes vak futást a kimenetekkel.
"""
import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from mozgas import ml, nn  # noqa: E402
from mozgas.skeleton import TREE_NAMES  # noqa: E402

L = nn.win_len()


def _synthetic(n_pairs=6, signal=0.0, seed=0, short=True):
    """Kitalált adat: n_pairs párcsoport (az első 2 + 2 alanyos), alanyonként 4 feladat. signal: a betegeknél a
    felsőtest előre tolva (testtartás-jel). Egy felvétel rövidebb az ablaknál (kitöltés)."""
    rng = np.random.default_rng(seed)
    template = rng.normal(0, 0.3, (nn.N_POINTS, 3)).astype(np.float32)
    upper = np.arange(nn.N_POINTS) < 12
    rows, X, R, OK, REL, off = [], [], [], [], [], 0
    subjects = []
    for p in range(n_pairs):
        n = 2 if p == 0 else 1
        for grp, pre in (("kontroll", "C"), ("beteg", "DEP")):
            for j in range(n):
                subjects.append((f"P{p + 1}", f"{pre}{900 + p * 10 + j + 1}", grp))
    for par, alany, grp in subjects:
        offset = rng.normal(0, 0.02, (nn.N_POINTS, 3))
        for t in nn.TASKS:
            T = 120 if (short and alany == "C901" and t == "1") else int(rng.integers(220, 400))
            tt = np.arange(T)[:, None, None]
            x = template + offset + 0.05 * np.sin(2 * np.pi * tt / rng.uniform(20, 40) + rng.uniform(0, 6))
            x = x + rng.normal(0, 0.005, (T, nn.N_POINTS, 3))
            if grp == "beteg":
                x[:, upper, 2] += signal
            r = np.ones((T, nn.N_POINTS), bool)
            ok = np.ones(T, bool)
            a = int(rng.integers(0, T - 40))
            r[a:a + 5, 3] = False                       # rövid interpoláció
            b = int(rng.integers(0, T - 40))
            ok[b:b + 20] = False                        # hosszú kiesés
            r[b:b + 20, :] = False
            x[b:b + 20] += 0.5                          # nyers hiba a kiesésben
            rel = ok & r.all(1)
            rows.append({"felvetel": f"{alany}_{t}", "alany": alany, "par": par, "csoport": grp, "feladat": t,
                         "kezdet": off, "hossz": T, "hossz_s": T / nn.FPS, "skala_m": 1.3,
                         "frame_ok_arany": ok.mean(), "interpolalt_arany": (~r.all(1) & ok).mean(),
                         "megbizhato_arany": rel.mean()})
            X.append(x.astype(np.float32))
            R.append(r)
            OK.append(ok)
            REL.append(rel)
            off += T
    data = {"X": np.concatenate(X), "R": np.concatenate(R), "ok": np.concatenate(OK), "rel": np.concatenate(REL),
            "recs": pd.DataFrame(rows)}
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


# ------------------------------------------------------------------ adat
def test_subject_scale():
    b = np.zeros(len(TREE_NAMES))
    i = {n: k for k, n in enumerate(TREE_NAMES)}
    b[i["hip_mid–neck"]] = 0.5
    for s, (h, k) in {"left": (0.4, 0.4), "right": (0.42, 0.38)}.items():
        b[i[f"{s}_hip–{s}_knee"]] = h
        b[i[f"{s}_knee–{s}_ankle"]] = k
    assert nn.subject_scale(b) == pytest.approx(0.5 + 0.8)


def test_bridge_linear_and_edges():
    x = np.arange(10, dtype=float)[:, None] * 2
    good = np.ones(10, bool)
    good[[0, 4, 5, 9]] = False
    y = x.copy()
    y[~good] = 99
    out = nn.bridge(y, good)
    assert out[4, 0] == pytest.approx(8) and out[5, 0] == pytest.approx(10)    # lineáris áthidalás
    assert out[0, 0] == pytest.approx(2) and out[9, 0] == pytest.approx(16)    # a szélen a legközelebbi érték


def test_window_starts():
    assert list(nn.window_starts(100, 179, 90)) == [0]
    s = nn.window_starts(400, 179, 90)
    assert s[0] == 0 and s[-1] == 400 - 179 and np.all(np.diff(s) > 0)


def test_window_table_and_filter(data):
    W = data["windows"]
    assert {"alany", "par", "feladat", "frame_ok_arany", "interpolalt_arany", "megbizhato_arany", "b_ervenyes"} <= set(W)
    k = int(np.flatnonzero(data["recs"]["felvetel"] == "C901_1")[0])
    assert (W.loc[W["rec"] == k, "kitoltes"] == L - 120).all()                # rövid felvétel: egy kitöltött ablak
    assert (W["b_ervenyes"] == (W["megbizhato_arany"] >= nn.MIN_WIN_RELIABLE)).all()
    for k in range(len(data["recs"])):
        s = nn.eligible_starts(data, k, L, True)
        o = data["offs"][k]
        for st in s[:: max(1, len(s) // 5)]:
            assert data["rel"][o + st:o + st + L].mean() >= nn.MIN_WIN_RELIABLE - 1e-9


def test_gather_padding_masks_and_centering(data, dd):
    k = int(np.flatnonzero(data["recs"]["felvetel"] == "C901_1")[0])
    rec, st = torch.tensor([k]), torch.tensor([0])
    x, pm, r, present = nn.gather(dd, rec, st, "a")
    assert present[0, :120].all() and not present[0, 120:].any()
    assert torch.all(x[0, 120:] == 0) and torch.all(r[0, 120:] == 0)
    assert torch.equal(x[0, :120], torch.as_tensor(data["X"][data["offs"][k]:data["offs"][k] + 120]))
    _, pm_b, _, _ = nn.gather(dd, rec, st, "b")
    assert torch.equal(pm_b[0, :120].bool(), torch.as_tensor(data["rel"][data["offs"][k]:data["offs"][k] + 120]))
    xb, _, _, _ = nn.gather(dd, rec, st, "b")
    bad = ~data["rel"][data["offs"][k]:data["offs"][k] + 120]
    assert np.abs(xb[0, :120].numpy()[bad] - x[0, :120].numpy()[bad]).max() > 0.1   # a nyers hiba áthidalva
    _, _, r1, _ = nn.gather(dd, rec, st, "c", ones_mask=True)
    assert torch.all(r1[0, :120] == 1) and torch.all(r1[0, 120:] == 0)
    xd, pm_d, _, _ = nn.gather(dd, rec, st, "d")
    w = pm_d[0] / pm_d[0].sum()
    assert torch.allclose(torch.einsum("l,ljc->jc", w, xd[0]), torch.zeros(nn.N_POINTS, 3), atol=1e-5)


def test_augment_keeps_vertical_and_padding(data, dd):
    gen = torch.Generator().manual_seed(0)
    bank = torch.zeros(1000, nn.N_POINTS, 3)                                   # zaj nélkül
    x, _, _, present = nn.gather(dd, torch.tensor([0, 1]), torch.tensor([0, 0]), "a")
    present[1, 150:] = False
    x[1, 150:] = 0
    xa = nn.augment(x, present, dd["scale"][:2], dd["sigma"], gen, bank)
    s = xa[..., 1][present] / x[..., 1][present]
    assert torch.all((s > nn.SCALE_RANGE[0] - 1e-5) & (s < nn.SCALE_RANGE[1] + 1e-5))   # y csak skálázódik
    hx = torch.sqrt(xa[..., 0] ** 2 + xa[..., 2] ** 2)[present] / torch.sqrt(x[..., 0] ** 2 + x[..., 2] ** 2)[present]
    assert torch.allclose(hx, s, atol=1e-4)                                    # vízszintes hossz megmarad
    assert torch.all(xa[1, 150:] == 0)


def test_noise_bank_ar1():
    gen = torch.Generator().manual_seed(1)
    e = nn.noise_bank(gen, "cpu", 20000).reshape(20000, -1).numpy()
    assert e.std() == pytest.approx(1.0, abs=0.03)
    rho = np.mean([np.corrcoef(e[:-1, j], e[1:, j])[0, 1] for j in range(e.shape[1])])
    assert rho == pytest.approx(nn.NOISE_RHO, abs=0.03)


# ------------------------------------------------------------------ modell
def test_multi_models_independent_and_loaded():
    c_in = nn.n_inputs("c")
    singles = []
    for s in range(3):
        torch.manual_seed(s)
        singles.append(nn.build_model(c_in))
    multi = nn.build_multi(3, c_in)
    for m, sg in enumerate(singles):
        multi.load_single(m, sg)
    multi.eval()
    torch.manual_seed(5)
    B, Lx = 4, 60
    x = torch.randn(B, 3 * c_in, Lx)
    pm = torch.ones(B, 3, Lx)
    task = torch.randint(0, 4, (B, 3))
    out = multi(x, pm, task)
    for m, sg in enumerate(singles):                                           # egy modell önállóan ugyanazt adja
        one = nn.build_multi(1, c_in)
        one.load_single(0, sg)
        one.eval()
        o1 = one(x[:, m * c_in:(m + 1) * c_in], pm[:, m:m + 1], task[:, m:m + 1])
        assert torch.allclose(out[:, m], o1[:, 0], atol=1e-5)
    multi.train()
    multi(x, pm, task)[:, 0].sum().backward()                                  # csak a 0. modell vesztesége
    H = nn.HIDDEN
    assert multi.inp.weight.grad[H:].abs().max() == 0                          # a többi modellé nem kap gradienst
    assert multi.head_w.grad[1:].abs().max() == 0
    assert multi.inp.weight.grad[:H].abs().max() > 0


def test_masked_pooling_ignores_masked_frames():
    multi = nn.build_multi(1, 90)
    multi.eval()
    x = torch.randn(2, 90, 60)
    pm = torch.ones(2, 1, 60)
    pm[:, :, 20:] = 0
    task = torch.zeros(2, 1, dtype=torch.long)
    a = multi(x, pm, task)
    x2 = x.clone()
    x2[..., 59] += 100      # a megmaradt képkockák recepciós mezője legfeljebb a ~45. képkockáig ér
    b = multi(x2, pm, task)
    assert torch.allclose(a, b, atol=1e-5)


# ------------------------------------------------------------------ tanítás, ellenőrzések
def test_train_eval_deterministic_split_and_leakage(data, dd):
    subj, y = _labels(data)
    specs = nn.cv_specs(subj, y, [0, 100])
    r1 = nn.train_eval(dd, data, subj, "c", specs, steps=4, detail=True)
    r2 = nn.train_eval(dd, data, subj, "c", specs, steps=4)
    assert all(np.array_equal(a["scores"], b["scores"]) for a, b in zip(r1, r2))
    split = nn.split_check_results(r1, subj)
    assert split["atfedes_alany"].sum() == 0 and split["atfedes_par"].sum() == 0
    flipped = nn.train_eval(dd, data, subj, "c", [{**s, "flip_test": True} for s in specs], steps=4)
    leak = nn.leakage_rows(r1, flipped, tol=0.0)
    assert leak["rendben"].all()
    assert all(len(r["loss"]) == 1 for r in r1) and "p1" in r1[0]


def test_split_check_detects_overlap(data, dd):
    subj, y = _labels(data)
    res = nn.train_eval(dd, data, subj, "a", nn.cv_specs(subj, y, [0]), steps=2)
    bad = [dict(r) for r in res]
    bad[0]["train_subjects"] = bad[0]["train_subjects"] + bad[0]["subjects"][:1]
    with pytest.raises(AssertionError):
        nn.split_check_results(bad, subj)
    with pytest.raises(AssertionError):
        nn.split_check_results(res[1:], subj)                                  # egy alany sosem teszt


def test_subject_scores_equal_task_weight():
    W = pd.DataFrame({"alany": ["A"] * 11, "feladat": ["1"] * 10 + ["2"]})
    p = np.r_[np.ones(10), 0.0]
    assert nn.subject_scores(W, p, ["A", "B"])[0] == pytest.approx(0.5)
    assert np.isnan(nn.subject_scores(W, p, ["A", "B"])[1])


def test_permutation_cache_and_extension(data, dd, tmp_path):
    subj, y = _labels(data)
    groups = subj["par"].to_numpy()
    n_groups = len(set(groups))
    mm = 2 * n_groups                                                          # 2 permutáció menetenként, 1 mag
    p4, _ = ml.permutation_labels(y, groups, 4, 7)
    p6, _ = ml.permutation_labels(y, groups, 6, 7)
    assert np.array_equal(p4, p6[:4])                                          # a bővítés az első kiosztásokat megtartja
    a = nn.permutation_scores(dd, data, subj, p4, "c", [0], steps=2, max_models=mm, cache_dir=tmp_path, log=None)
    assert set(a) == {"c", nn.ONES} and a["c"].shape == (4, 1, len(subj))
    calls = []
    orig = nn.train_eval

    def spy(*args, **kw):
        calls.append(len(args[4]))
        return orig(*args, **kw)

    nn.train_eval = spy
    try:
        b = nn.permutation_scores(dd, data, subj, p6, "c", [0], steps=2, max_models=mm, cache_dir=tmp_path, log=None)
    finally:
        nn.train_eval = orig
    assert calls == [mm]                                                       # csak az új blokk tanult
    assert np.array_equal(a["c"], b["c"][:4])
    null = nn.null_auc(b["c"], p6, 1)
    assert null.shape == (6,) and np.all((null >= 0) & (null <= 1))


def test_balance_table(data):
    subj, _ = _labels(data)
    b = nn.balance_table(data, subj)
    assert list(b["feladat"]) == list(nn.TASKS)
    assert {"ervenyes_ablak_kontroll_pct", "ervenyes_ablak_beteg_pct", "jelzett"} <= set(b)


def test_learns_posture_signal():
    nn.setup_device("cpu")
    d = _synthetic(n_pairs=6, signal=0.15, seed=3, short=False)
    ddev = nn.device_data(d, "cpu")
    subj, y = _labels(d)
    res = nn.train_eval(ddev, d, subj, "b", nn.cv_specs(subj, y, [0]), steps=120)
    s = nn.ensemble(nn.collect(res, subj), "b", [0])
    assert ml.auc(y, s) > 0.85
    dres = nn.train_eval(ddev, d, subj, "d", nn.cv_specs(subj, y, [0]), steps=120)
    s_d = nn.ensemble(nn.collect(dres, subj), "d", [0])
    assert ml.auc(y, s_d) < 0.85                                               # a (d) a testtartás-jelet nem látja


def test_run_nn_blind_end_to_end(data, tmp_path):
    t = nn.run_nn(data, "cpu", ("a", "c"), n_seeds=2, n_seeds_var=2, n_perm=2, n_perm_quality=0, steps=2,
                  max_models=1000, ml_dir=tmp_path / "nincs", windows_bias=None, cache_dir=tmp_path / "c",
                  n_boot=50, blind_seed=1, log=lambda *_: None)
    meta = {**t.pop("_meta"), "idopont": "teszt"}
    assert meta["vak"] and set(t["eredmenyek"]["kiertekeles"]) == {"a", "c", nn.ONES}
    assert t["szivargas_ellenorzes"]["rendben"].all()
    assert len(t["maszk_tamaszkodas"]) == 1 and len(t["null"]) == 3 * 2
    paths = nn.write_outputs(t, tmp_path / "out", meta, fig=True)
    names = {p.name for p in paths}
    assert {"eredmenyek.csv", "osszevetes.csv", "tablazatos_osszefoglalo.md", "roc.png", "maszk_c_c1.png"} <= names
    assert "VAK" in (tmp_path / "out" / "tablazatos_osszefoglalo.md").read_text(encoding="utf-8")
