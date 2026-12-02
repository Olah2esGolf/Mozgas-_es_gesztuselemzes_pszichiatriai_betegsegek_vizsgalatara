"""Leltár, párcsoportok, FPS, T-pose-tartalék és QC-mutatók tesztjei (az adatgyökér csak olvasva, másolatok tmp-ben)."""
import csv
import importlib.util
import os
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mozgas import io, qc
from mozgas.cleaning import clean_recording, iter_clean, subject_reference, summarize
from mozgas.skeleton import BODY, MIN_TPOSE_FRAMES

from _pelda import K, needs

needs_data = needs(f"{K}_1")
MP4 = Path(os.environ.get("MOZGAS_PELDA_MP4", "nincs.mp4"))   # egy felvétel mp4-e (opcionális)


def _script(name):
    spec = importlib.util.spec_from_file_location(name, io.ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skipif(not MP4.is_file(), reason="nincs példa-mp4 (MOZGAS_PELDA_MP4)")
def test_mp4_fps_header():
    # az mp4 fejlécéből olvasott FPS (≈30)
    assert io.mp4_fps(MP4) == pytest.approx(29.86, abs=0.5)


@needs_data
def test_fps_sources(tmp_path):
    # a megerősített alapérték; más --fps alapérték már csak "feltételezett"
    name = f"{K}_1"
    assert io.recording_fps_info(name) == (29.86, "megerősített")
    assert io.recording_fps_info(name, default=25.0) == (25.0, "feltételezett")
    assert io.recording_fps_info(name, overrides={name: 25.0}) == (25.0, "kézi")
    if MP4.is_file():
        shutil.copy(io.recording_path(name), tmp_path / f"{name}.npz")
        shutil.copy(MP4, tmp_path / f"{name}.mp4")
        fps, source = io.recording_fps_info(name, tmp_path)
        assert source == "mp4" and fps == pytest.approx(io.mp4_fps(MP4))


@needs_data
def test_inventory_lists_unknown_names(tmp_path):
    (tmp_path / "PairX").mkdir()
    for target in ("PairX/C901_1.npz", "valami.npz", "PairX/X01_a.npz"):
        shutil.copy(io.recording_path(f"{K}_1"), tmp_path / target)
    out = tmp_path / "inventory.csv"
    _script("inventory").main(["--data", str(tmp_path), "--out", str(out)])
    rows = {r["fajlnev"]: r for r in csv.DictReader(open(out, encoding="utf-8"))}
    assert rows["C901_1.npz"]["alany"] == "C901" and rows["C901_1.npz"]["csoport"] == "kontroll"
    assert rows["C901_1.npz"]["pair_group"] == "PairX" and rows["C901_1.npz"]["utvonal"] == "PairX/C901_1.npz"
    assert rows["valami.npz"]["pair_group"] == ""
    assert int(rows["C901_1.npz"]["kepkockak"]) > 0 and re.fullmatch(r"\d+x\d+", rows["C901_1.npz"]["kepmeret"])
    assert rows["C901_1.npz"]["fps_forras"] == "megerősített" and rows["C901_1.npz"]["kepmeret_allando"] == "True"
    for unknown in ("valami.npz", "X01_a.npz"):
        assert rows[unknown]["nevminta_ok"] == "False"
        assert rows[unknown]["alany"] == rows[unknown]["csoport"] == rows[unknown]["feladat"] == ""
    anomalies = list(csv.DictReader(open(tmp_path / "inventory_anomaliak.csv", encoding="utf-8")))
    assert sorted(a["fajlnev"] for a in anomalies if a["tipus"] == "ismeretlen fájlnév-minta") == ["X01_a.npz",
                                                                                                    "valami.npz"]


@needs_data
def test_recursive_index_and_duplicates(tmp_path):
    for rel in ("Pair1/C901_1.npz", "Pair2/DEP901_1.npz", "C901_1/frame_000000.npz"):
        (tmp_path / rel).parent.mkdir(exist_ok=True)
        shutil.copy(io.recording_path(f"{K}_1"), tmp_path / rel)
    assert io.list_recordings(tmp_path) == ["C901_1", "DEP901_1"]          # a képkockánkénti mappa kimarad
    assert io.recording_path("DEP901_1", tmp_path) == (tmp_path / "Pair2" / "DEP901_1.npz").resolve()
    assert io.pair_group_of_path(io.recording_path("C901_1", tmp_path), tmp_path) == "Pair1"
    assert io.frame_dirs(tmp_path) == ["C901_1"]
    shutil.copy(io.recording_path(f"{K}_1"), tmp_path / "C901_1.npz")      # ugyanaz a név még egyszer
    with pytest.raises(ValueError, match="több helyen"):
        io.list_recordings(tmp_path)


@needs_data
def test_missing_frames_filled_as_short_gap(tmp_path):
    # kivett képkockák: a betöltés pótolja, a tisztítás rövid kiesésként interpolálja
    with np.load(io.recording_path(f"{K}_1")) as z:
        d = {k: z[k] for k in z.files}
    keep = np.ones(len(d["frame_idx"]), dtype=bool)
    keep[[40, 120, 121]] = False
    per_frame = [k for k, v in d.items() if v.ndim >= 1 and len(v) == len(keep) and k != "keypoint_names"]
    np.savez_compressed(tmp_path / "C901_1.npz", **{k: (v[keep] if k in per_frame else v) for k, v in d.items()})
    row = io.inventory_row(tmp_path / "C901_1.npz", data_dir=tmp_path)
    assert row["frame_idx_hianyzo"] == 3 and row["frame_idx_leghosszabb_res"] == 2
    rec = io.load("C901_1", 29.86, tmp_path)
    assert len(rec["t"]) == len(keep) and np.flatnonzero(rec["missing"]).tolist() == [40, 120, 121]
    assert np.array_equal(rec["frame"], d["frame_idx"]) and not rec["valid"][40]
    assert np.isfinite(rec["kp3d"]).all() and len(io.load_param("C901_1", "param_scale", tmp_path)) == len(keep)
    ref, _ = subject_reference(K)
    out = clean_recording(rec, ref, 29.86)
    assert out["mask"]["short"][[40, 120, 121]][:, BODY].all() and out["frame_ok"][[40, 120, 121]].all()
    assert out["mask"]["cam"][[40, 120, 121]].all()


def test_pairs(tmp_path):
    p = tmp_path / "pairs.csv"
    p.write_text("pair_group,alany,csoport\n"
                 "Pair1,C901,kontroll\nPair1,C904,kontroll\nPair1,DEP903,beteg\nPair1,DEP916,beteg\n"
                 "Pair2,C902,kontroll\nPair2,DEP902,beteg\n"
                 "Pair10,C910,kontroll\nPair10,DEP921,beteg\n"
                 "Pair25,C925,kontroll\n", encoding="utf-8")
    pairs = io.load_pairs(p)
    groups = {g["pair_group"]: g for g in io.pair_groups(pairs)}
    assert groups["Pair1"]["kontroll"] == ["C901", "C904"] and groups["Pair1"]["beteg"] == ["DEP903", "DEP916"]
    assert groups["Pair25"] == {"pair_group": "Pair25", "kontroll": ["C925"], "beteg": []}
    assert list(groups)[:3] == ["Pair1", "Pair2", "Pair10"]                # természetes sorrend
    assert "Pair25" not in io.complete_pair_groups(pairs)
    assert io.pair_of_subject(pairs)["DEP921"] == "Pair10"
    bad = tmp_path / "bad.csv"
    bad.write_text("pair_group,alany,csoport\nP01,DEP901,kontroll\n", encoding="utf-8")
    with pytest.raises(ValueError, match="csoportja"):
        io.load_pairs(bad)
    bad.write_text("pair_group,alany,csoport\nP01,C901,kontroll\nP02,C901,kontroll\n", encoding="utf-8")
    with pytest.raises(ValueError, match="többször"):
        io.load_pairs(bad)
    bad.write_text("pair_id,kontroll_alany,beteg_alany,megjegyzes\nP01,C901,DEP901,régi formátum\n", encoding="utf-8")
    with pytest.raises(ValueError, match="hiányzó oszlop"):
        io.load_pairs(bad)


@needs_data
def test_make_pairs_follows_folders(tmp_path):
    for rel in ("Pair1/C901_1.npz", "Pair1/C901_3.npz", "Pair1/DEP901_1.npz", "Pair25/C925_1.npz"):
        (tmp_path / rel).parent.mkdir(exist_ok=True)
        shutil.copy(io.recording_path(f"{K}_1"), tmp_path / rel)
    out = tmp_path / "pairs.csv"
    rows = _script("make_pairs").main(["--data", str(tmp_path), "--out", str(out)])
    assert [(r["pair_group"], r["alany"], r["csoport"]) for r in rows] == [
        ("Pair1", "C901", "kontroll"), ("Pair1", "DEP901", "beteg"), ("Pair25", "C925", "kontroll")]
    assert io.load_pairs(out) == rows


@needs_data
def test_tpose_reference_info():
    # a referencia forrása az alany egyik felvétele; a tartalék (teljes medián) jelölve van
    _, info = subject_reference(K)
    assert io.subject_of(info["recording"]) == K
    assert info["fallback"] == (info["tpose_frames"] < MIN_TPOSE_FRAMES)


@needs_data
def test_qc_metrics_consistent():
    name = f"{K}_1"
    rec = next(iter_clean([name]))
    row = qc.qc_metrics(rec, param_scale=io.load_param(name, "param_scale"))
    assert 0 <= row["pca1_magyarazott_var"] <= 1 and -1 <= row["pca1_param_scale_korr"] <= 1
    s = summarize(rec, rec["fps"])
    assert 100 * row["megbizhato_arany"] == pytest.approx(s["megbízható frame [%]"])
    assert 100 * row["interpolalt_arany"] == pytest.approx(s["interpolált [%]"])
    assert row["problemas"] == (row["megbizhato_arany"] < qc.MIN_RELIABLE)


def test_problem_tasks_rule():
    df = pd.DataFrame({"felvetel": list("abcde"), "feladat": ["2", "2", "5", "5", "sitting"],
                       "problemas": [True, True, True, False, True], "megbizhato_arany": [0.5, 0.6, 0.4, 0.9, 0.3]})
    t = qc.problem_tasks(df)
    assert t.loc["2", "rendszeresen_rossz"]
    assert not t.loc["5", "rendszeresen_rossz"]          # 2-ből 1: nem rendszeres
    assert not t.loc["sitting", "rendszeresen_rossz"]    # egyetlen felvétel: nem dönthető el


def _qc_table():
    # kitalált QC-tábla: a 2. feladatban 2 problémás kontroll és 1 problémás beteg, az 5.-ben egy 50% alatti
    rel = {"C1_2": 0.45, "C2_2": 0.65, "D1_2": 0.68, "D2_2": 0.9, "C1_3": 1.0, "D1_3": 0.98, "C1_5": 0.6,
           "D1_5": 0.4, "C1_4": 0.66}
    rows = []
    for n, r in rel.items():
        subj, task = n.split("_")
        rows.append({"felvetel": n, "alany": subj, "csoport": "kontroll" if subj[0] == "C" else "beteg",
                     "feladat": task, "par": "P1", "hossz_s": 20.0, "megbizhato_arany": r, "problemas": r < qc.MIN_RELIABLE})
    return pd.DataFrame(rows)


def test_group_task_summary():
    t = qc.group_task_summary(_qc_table()).set_index(["csoport", "feladat"])
    assert t.loc[("kontroll", "2"), "problemas"] == 2 and t.loc[("kontroll", "2"), "felvetelek"] == 2
    assert t.loc[("kontroll", "2"), "problemas_felvetelek"] == "C1_2, C2_2"      # a legrosszabb elöl
    assert t.loc[("beteg", "2"), "problemas_arany"] == pytest.approx(0.5)
    assert t.loc[("összes", "összes"), "felvetelek"] == 9 and t.loc[("összes", "összes"), "problemas"] == 6
    assert t.loc[("beteg", "összes"), "megbizhato_min"] == pytest.approx(0.4)


def test_threshold_balance_and_exclusion_proposal():
    df = _qc_table()
    b = qc.threshold_balance(df, thresholds=(0.5, 0.7)).set_index(["kuszob", "feladat"])
    assert b.loc[(0.5, "2"), "kontroll_kiesne"] == 1 and b.loc[(0.5, "2"), "beteg_kiesne"] == 0
    assert b.loc[(0.7, "2"), "kontroll_kiesne_arany"] == 1.0 and b.loc[(0.7, "2"), "beteg_kiesne_arany"] == 0.5
    p = qc.exclusion_proposal(df).set_index("felvetel")["javaslat"]
    # semmit nem töröl: csak a jelölt felvételek sorai, a többi felvétel érintetlen
    assert p.to_dict() == {"D1_5": "kizaras", "C1_2": "kizaras", "C1_5": "feltaro", "C1_4": "problemas",
                           "C2_2": "kovarians", "D1_2": "kovarians"}
    assert len(df) == 9
