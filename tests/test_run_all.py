"""A teljes futtató (mozgas/pipeline.py, scripts/run_all.py) és a főpróba-adat (mozgas/foproba.py) tesztjei.

Az anomáliák (ismeretlen fájlnév, több személy, eltérő felbontás/FPS, hiányzó pár) leállítják a futást; a
leave-one-pair-out felosztásban egy pár sosem kerül egyszerre a tanító és a teszt halmazba.
Az adatgyökér csak olvasva; a módosított, kitalált nevű másolatok tmp-ben.
"""
import shutil

import numpy as np
import pandas as pd
import pytest

from mozgas import bias, foproba, io, pipeline
from mozgas.config import CleanConfig
from mozgas.features import BRANCH_CONFIGS
from mozgas.skeleton import tree_lengths

from _pelda import B, K, needs

needs_data = needs(f"{K}_1", f"{B}_1", f"{K}_3", f"{B}_3")
EXPECT = {"KEPMERETEK": ["1280x720", "1920x1080"], "FPS": 29.86, "FPS_TURES": 0.5, "SZEMELYEK": 1, "MIN_HOSSZ_S": 2.0}
PAIRS = [{"pair_group": "P01", "alany": "C901", "csoport": "kontroll"},
         {"pair_group": "P01", "alany": "DEP901", "csoport": "beteg"}]


def _source(name):
    # kitalált név -> a példaalany azonos feladatú felvétele
    return name.replace("DEP901", B).replace("C901", K)


def _inv(changes=None):
    # két ép leltársor (C901_1, DEP901_1); changes: {(sor, oszlop): érték}
    base = dict.fromkeys(io.INVENTORY_COLUMNS, "")
    base.update(kepkockak=300, hossz_s=10.0, fps=29.86, fps_forras="kézi", kepmeret="1280x720", valid_arany=1.0,
                nan_arany=0.0, frame_idx_folytonos=True, szemelyek=1, tobb_szemely_kepkocka=0, nevminta_ok=True)
    rows = [{**base, "fajlnev": "C901_1.npz", "alany": "C901", "csoport": "kontroll", "feladat": "1"},
            {**base, "fajlnev": "DEP901_1.npz", "alany": "DEP901", "csoport": "beteg", "feladat": "1"}]
    for (i, col), v in (changes or {}).items():
        rows[i][col] = v
    return pd.DataFrame(rows)


def test_check_inventory_ok():
    problems, warns = pipeline.check_inventory(_inv(), PAIRS, EXPECT)
    assert problems == [] and warns == []


@pytest.mark.parametrize("changes, text", [
    ({(0, "fajlnev"): "valami.npz", (0, "nevminta_ok"): False, (0, "alany"): ""}, "ismeretlen fájlnév"),
    ({(1, "feladat"): "7"}, "ismeretlen feladat"),
    ({(0, "szemelyek"): 2, (0, "tobb_szemely_kepkocka"): 40}, "több személy"),
    ({(1, "kepmeret"): "640x480"}, "eltérő felbontás"),
    ({(0, "fps"): 25.0}, "eltérő FPS"),
    ({(0, "nan_arany"): 0.01}, "NaN"),
    ({(0, "frame_idx_folytonos"): False}, "hiányzó képkockák"),
    ({(0, "hiba"): "BadZipFile: x"}, "nem olvasható"),
])
def test_check_inventory_anomalies(changes, text):
    problems, _ = pipeline.check_inventory(_inv(changes), PAIRS, EXPECT)
    assert any(text in p for p in problems), problems


def test_check_inventory_frame_gaps():
    # a MAX_GAP-nél nem hosszabb rés csak figyelmeztetés (pótolva), a hosszabb leállít
    inv = _inv({(0, "frame_idx_folytonos"): False, (0, "frame_idx_hianyzo"): 1, (0, "frame_idx_leghosszabb_res"): 1})
    problems, warns = pipeline.check_inventory(inv, PAIRS, EXPECT)
    assert problems == [] and any("rövid kiesésként pótolva: C901_1.npz" in w for w in warns)
    inv.loc[0, "frame_idx_leghosszabb_res"] = 20
    problems, _ = pipeline.check_inventory(inv, PAIRS, EXPECT, max_gap=10)
    assert any("leghosszabb rés: 20" in p for p in problems)


def test_check_inventory_missing_pair():
    inv = _inv({(1, "fajlnev"): "DEP905_1.npz", (1, "alany"): "DEP905"})
    problems, _ = pipeline.check_inventory(inv, PAIRS, EXPECT)
    assert any("nincsenek a pairs.csv-ben: DEP905" in p for p in problems)      # felvétel pár nélkül
    assert any("nincs felvétele: DEP901" in p for p in problems)               # pár felvétel nélkül
    two = PAIRS + [{"pair_group": "P02", "alany": "C901", "csoport": "kontroll"}]
    problems, _ = pipeline.check_inventory(_inv(), two, EXPECT)
    assert any("több párcsoportban" in p for p in problems)


def test_check_inventory_pair_groups():
    # a párcsoport összetételét nem ellenőrizzük (2 + 2, csak kontroll), csak a mappa és a pairs.csv egyezését
    inv = pd.concat([_inv(), _inv().assign(fajlnev=["C902_1.npz", "DEP916_1.npz"], alany=["C902", "DEP916"]),
                     _inv().iloc[[0]].assign(fajlnev="C925_1.npz", alany="C925")], ignore_index=True)
    inv["pair_group"] = ["P01", "P01", "P01", "P01", "P25"]
    pairs = PAIRS + [{"pair_group": "P01", "alany": "C902", "csoport": "kontroll"},
                     {"pair_group": "P01", "alany": "DEP916", "csoport": "beteg"},
                     {"pair_group": "P25", "alany": "C925", "csoport": "kontroll"}]
    assert pipeline.check_inventory(inv, pairs, EXPECT) == ([], [])
    assert io.complete_pair_groups(pairs) == ["P01"]
    inv.loc[4, "pair_group"] = "P01"
    problems, _ = pipeline.check_inventory(inv, pairs, EXPECT)
    assert any("mappa P01, pairs.csv P25" in p for p in problems)


def test_check_inventory_warnings():
    inv = pd.concat([_inv({(0, "fps_forras"): "feltételezett"}),
                     _inv().iloc[[0]].assign(fajlnev="C901_3.npz", feladat="3", hossz_s=1.0)], ignore_index=True)
    problems, warns = pipeline.check_inventory(inv, PAIRS, EXPECT)
    assert problems == []
    assert any("feltételezett" in w for w in warns) and any("rövidebb" in w for w in warns)
    assert any("feladatai eltérnek" in w and "3 (megvan: C901)" in w for w in warns)


def test_lopo_split_has_no_overlap():
    w = bias.synthetic_pairs(n_pairs=6, windows=3)
    split = bias.lopo_split_table(w["par"], w["alany"])
    assert len(split) == 6 and pipeline.check_lopo(split, sorted(w["par"].unique())) == []
    assert (split["atfedes_par"] == "").all() and (split["atfedes_alany"] == "").all()
    assert (split["tanito_alanyok_db"] == 10).all()
    # a felosztás valóban az, amit az osztályozó használ: a teszt maszk a pár összes sora, a tanító a többi
    pair = w["par"].to_numpy()
    for pid, train, test in bias.lopo_splits(pair):
        assert set(pair[test]) == {pid} and pid not in set(pair[train]) and (train ^ test).all()
    # az ellenőrzés észreveszi, ha egy alany mindkét halmazban van
    bad = split.copy()
    bad.loc[0, "atfedes_alany"] = "C901"
    assert any("átfedés" in p for p in pipeline.check_lopo(bad, sorted(w["par"].unique())))


def test_quality_classifier_returns_split():
    w = bias.synthetic_pairs(n_pairs=6, windows=4)
    rec = w.groupby(["par", "alany", "csoport", "feladat", "felvetel"], as_index=False)[bias.QC_FEATURES].mean()
    res = bias.quality_classifier(rec, n_perm=16)
    assert pipeline.check_lopo(res["felosztas"], sorted(rec["par"].unique())) == []


def test_bh_qvalues():
    q = pipeline.bh_qvalues([0.01, 0.04, 0.03, np.nan, 0.5])
    assert np.allclose(q[[0, 1, 2, 4]], [0.04, 0.0533333, 0.0533333, 0.5])
    assert np.isnan(q[3])


def test_paired_by_stratum_skips_instead_of_failing():
    w = bias.synthetic_pairs(n_pairs=6, windows=3, tasks=("1", "2"))
    subj = bias.subject_level(w, ["gyanus_arany"], by=("feladat",))
    subj = subj[~((subj["feladat"] == "2") & (subj["csoport"] == "beteg"))]      # a 2. feladatban nincs beteg
    res, skipped = pipeline.paired_by_stratum(subj, ["gyanus_arany"], "feladat", n_boot=50)
    assert list(res["feladat"]) == ["1"] and list(skipped["feladat"]) == ["2"]


def test_meter_records_intervals():
    m = pipeline.Meter()
    m.begin("x")
    big = np.ones((2000, 2000))                    # ~32 MB
    m.mark("a", 10)
    del big
    m.end()
    m.close()
    rows, steps = m.tables()
    assert list(rows["felvetel"]) == ["a", "(lépés többi része)"] and steps.loc[0, "allapot"] == "kész"
    assert rows.loc[0, "rss_csucs_mb"] >= rows.loc[0, "rss_kezdet_mb"] and (rows["ido_s"] >= 0).all()


# ------------------------------------------------------------------ főpróba-adat
@needs_data
def test_transform_recording_is_consistent():
    with np.load(io.recording_path(f"{K}_1")) as z:
        d = {k: z[k] for k in z.files}
    out = foproba.transform_recording(d, 1.05, 10.0, 1.0, -1.0, np.random.default_rng(0))
    # a 2D a módosított 3D visszavetítése (mint az eredeti fájlokban)
    kp = out["keypoints_3d"][:, 0].astype(float) + out["cam_t"][:, 0, None].astype(float)
    size = tuple(int(v) for v in d["bbox"][0, 0, 2:])
    proj = foproba.project(kp, out["focal_length"][:, 0], size)
    assert np.abs(proj - out["keypoints_2d"][:, 0]).max() < 0.01
    # a csonthosszak mediánja a skálával nő (a forgatás és a kis zaj ezt nem változtatja)
    ratio = np.median(tree_lengths(out["keypoints_3d"][:, 0]), axis=0) / np.median(tree_lengths(d["keypoints_3d"][:, 0]),
                                                                                  axis=0)
    assert np.median(ratio) == pytest.approx(1.05, abs=0.01)
    # az ujjpontok a csuklóval együtt mozognak: a kéz alakja (csuklóhoz viszonyítva) csak forog és skálázódik
    hand0 = d["keypoints_3d"][:, 0, 21:41] - d["keypoints_3d"][:, 0, [41]]
    hand1 = out["keypoints_3d"][:, 0, 21:41] - out["keypoints_3d"][:, 0, [41]]
    assert np.allclose(np.linalg.norm(hand1, axis=-1), 1.05 * np.linalg.norm(hand0, axis=-1), atol=1e-4)
    assert set(out) == set(d)


@needs_data
def test_make_rehearsal(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    for n in ("C951_1", "DEP951_1"):
        shutil.copy(io.recording_path(n.replace("DEP951", B).replace("C951", K)), src / f"{n}.npz")
    sources = {"kontroll": "C951", "beteg": "DEP951"}
    info = foproba.make_rehearsal(tmp_path / "fp", n_pairs=2, data_dir=src, sources=sources)
    pairs = io.load_pairs(tmp_path / "fp" / "pairs.csv")
    assert io.complete_pair_groups(pairs) == ["F01", "F02"]
    assert [(g["kontroll"], g["beteg"]) for g in io.pair_groups(pairs)] == [(["C901"], ["DEP901"]),
                                                                           (["C902"], ["DEP902"])]
    assert io.list_recordings(tmp_path / "fp" / "files") == ["C901_1", "C902_1", "DEP901_1", "DEP902_1"]
    assert sorted(p["forditott_forras"] for p in info["parok"]) == [False, True]       # a forrás páronként váltakozik
    with pytest.raises(ValueError):
        foproba.make_rehearsal(io.FILES_DIR / "x", n_pairs=1, data_dir=src, sources=sources)
    with pytest.raises(ValueError):
        foproba.make_rehearsal(tmp_path / "fp2", n_pairs=1, data_dir=src)               # forrásalanyok nélkül


# ------------------------------------------------------------------ teljes futás kis adaton
def _run(data, pairs, out, **kw):
    configs = {b: CleanConfig.from_json(p) for b, p in BRANCH_CONFIGS.items()}
    return pipeline.Run(data_dir=data, pairs_file=pairs, out_dir=out, configs=configs,
                        expect=pipeline.load_run_config(), figures=False, n_boot=50, log=lambda *a: None, **kw)


def _small_data(tmp_path, names=("C901_1", "DEP901_1", "C901_3", "DEP901_3")):
    # egy párcsoport-mappába, kitalált nevekkel; a pairs.csv csak a kis adat alanyaival
    data = tmp_path / "data"
    (data / "P01").mkdir(parents=True)
    for n in names:
        shutil.copy(io.recording_path(_source(n)), data / "P01" / f"{n}.npz")
    pairs = tmp_path / "pairs.csv"
    pairs.write_text("pair_group,alany,csoport\nP01,C901,kontroll\nP01,DEP901,beteg\n", encoding="utf-8")
    return data, pairs


@needs_data
def test_run_all_small(tmp_path):
    data, pairs = _small_data(tmp_path)
    run = _run(data, pairs, tmp_path / "out")
    status = pipeline.run_all(run)
    run.meter.close()
    assert all(v == "kész" for v in status.values()) and list(status) == list(pipeline.STEPS)
    out = tmp_path / "out"
    for rel in ("inventory.csv", "clean_finom/C901_3.npz", "clean_kinematikai/DEP901_1.npz", "qc/qc_metrics.csv",
                "bias/ablakok.csv", "features/features.csv", "osszevetes/leiro_parok.csv",
                "futasido_felvetelenkent.csv", "futasido_lepesenkent.csv"):
        assert (out / rel).exists(), rel
    per_rec = pd.read_csv(out / "futasido_felvetelenkent.csv")
    # tisztítás és jellemzők: felvételenként és áganként egy sor
    for step in ("tisztitas", "jellemzok"):
        r = per_rec[(per_rec["lepes"] == step) & ~per_rec["felvetel"].str.startswith("(")]
        assert sorted(r["felvetel"]) == sorted(2 * [n.stem for n in data.rglob("*.npz")])
    inv = pd.read_csv(out / "inventory.csv")
    assert set(inv["pair_group"]) == {"P01"}
    # 1 pár: a statisztika nem fut, csak az érvényességi és a leíró tábla (az elsődleges jellemzők a 3. feladatban)
    assert not (out / "bias" / "lopo_felosztas.csv").exists() and not (out / "osszevetes" / "eredmenyek.csv").exists()
    for rel in ("egyensuly.csv", "ervenyesseg.csv", "futas_adatai.json", "osszefoglalo.md"):
        assert (out / "osszevetes" / rel).exists(), rel
    leiro = pd.read_csv(out / "osszevetes" / "leiro_parok.csv")
    assert set(leiro["feladat"].astype(str)) == {"3"} and leiro["kulonbseg"].notna().all()
    md = pipeline.write_summary(run, out / "futas_osszefoglalo.md")
    assert "statisztika kihagyva" in md.read_text(encoding="utf-8")


def _stop(tmp_path, data, pairs, text):
    run = _run(data, pairs, tmp_path / "out")
    with pytest.raises(pipeline.Anomalia) as e:
        pipeline.run_all(run)
    run.meter.close()
    assert e.value.step == "leltar" and text in str(e.value), str(e.value)
    assert run.status == {"leltar": "leállt"} and not (tmp_path / "out" / "clean_finom").exists()
    return e.value


@needs_data
def test_run_all_stops_on_unknown_name(tmp_path):
    data, pairs = _small_data(tmp_path, ("C901_1", "DEP901_1"))
    shutil.copy(data / "P01" / "C901_1.npz", data / "P01" / "proba.npz")
    _stop(tmp_path, data, pairs, "ismeretlen fájlnév-minta")


@needs_data
def test_run_all_stops_on_missing_pair(tmp_path):
    data, pairs = _small_data(tmp_path, ("C901_1", "DEP901_1"))
    shutil.copy(data / "P01" / "DEP901_1.npz", data / "P01" / "DEP907_1.npz")
    err = _stop(tmp_path, data, pairs, "hiányzó pár")
    assert "DEP907" in str(err) and "Teendő" in str(err)


@needs_data
def test_run_all_stops_on_duplicate_names(tmp_path):
    # ugyanaz a felvételnév a gyökérben és a párcsoport-mappában is
    data, pairs = _small_data(tmp_path, ("C901_1", "DEP901_1"))
    shutil.copy(data / "P01" / "C901_1.npz", data / "C901_1.npz")
    _stop(tmp_path, data, pairs, "több helyen")


@needs_data
def test_run_all_stops_on_two_persons_and_resolution(tmp_path):
    data, pairs = _small_data(tmp_path, ("C901_1", "DEP901_1"))
    with np.load(data / "P01" / "C901_1.npz") as z:
        d = {k: z[k] for k in z.files}
    two = {k: (np.concatenate([v, v], axis=1) if v.ndim >= 2 and v.shape[:2] == d["valid"].shape else v)
           for k, v in d.items()}
    np.savez_compressed(data / "P01" / "C901_1.npz", **two)
    with np.load(data / "P01" / "DEP901_1.npz") as z:
        e = {k: z[k] for k in z.files}
    e["bbox"] = e["bbox"].copy()
    e["bbox"][..., 2:] = (640, 480)
    np.savez_compressed(data / "P01" / "DEP901_1.npz", **e)
    err = _stop(tmp_path, data, pairs, "több személy")
    assert "eltérő felbontás: DEP901_1.npz: 640x480" in str(err)


@needs_data
def test_run_all_refuses_output_inside_input(tmp_path):
    data, pairs = _small_data(tmp_path, ("C901_1", "DEP901_1"))
    run = _run(data, pairs, data / "ki")
    with pytest.raises(pipeline.Anomalia):
        pipeline.run_all(run)
    run.meter.close()
    assert not (data / "ki").exists() and not run.out_ok
