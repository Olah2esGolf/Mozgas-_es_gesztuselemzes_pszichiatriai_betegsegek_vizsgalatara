"""Regressziós teszt: a tisztítás eredménye egyezik-e egy korábban rögzített referenciával.

A referenciafájlok (tests/reference/<felvétel>.npz) és a felvételek nincsenek a repóban; ha bármelyik hiányzik,
a tesztek kimaradnak. Tűrés: legnagyobb eltérés < 1e-6 m, a maszkok egyeznek.
"""
import json

import numpy as np
import pytest

from mozgas import io
from mozgas.cleaning import clean_recording, subject_reference
from mozgas.config import CleanConfig
from mozgas.skeleton import EDGE_GROUPS, EDGES, KP_NAMES, TREE_NAMES

REF_DIR = io.ROOT / "tests" / "reference"
NAMES = sorted(p.stem for p in REF_DIR.glob("*.npz")) if REF_DIR.is_dir() else []
TOL = 1e-6   # [m]
MASKS = ["bad", "len", "hampel", "frame", "short", "long", "cam"]


def _have_data():
    try:
        return bool(NAMES) and all(io.has_recording(n) for n in NAMES)
    except (OSError, ValueError):
        return False


needs_data = pytest.mark.skipif(not _have_data(), reason="nincs referencia (tests/reference/) vagy példafelvétel")


@pytest.fixture(scope="module", params=NAMES or ["-"])
def case(request):
    if not _have_data():
        pytest.skip("nincs referencia (tests/reference/) vagy példafelvétel")
    name = request.param
    ref = dict(np.load(REF_DIR / f"{name}.npz"))
    params = json.loads(str(ref["params"]))
    fps = params.pop("FPS")
    cfg = CleanConfig.from_dict(params)
    bone_ref, info = subject_reference(io.subject_of(name), cfg=cfg, fps_of=lambda n: fps)
    rec = clean_recording(io.load(name, fps), bone_ref, fps, cfg)
    return {"name": name, "ref": ref, "rec": rec, "bone_ref": bone_ref, "info": info, "cfg": cfg}


def max_diff(a, b):
    assert a.shape == b.shape
    return float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float))))


def test_default_config_matches_reference(case):
    # a csomag alapértelmezett paraméterei ugyanazok, mint amivel a referencia készült
    assert case["cfg"] == CleanConfig()


def test_bone_reference(case):
    assert list(case["ref"]["bone_names"]) == TREE_NAMES
    assert max_diff(case["bone_ref"], case["ref"]["bone_ref"]) < TOL


@pytest.mark.parametrize("key, ref_key", [("kp3d_clean", "kp3d_clean"), ("cam_t_clean", "cam_t_clean")])
def test_clean_coordinates(case, key, ref_key):
    d = max_diff(case["rec"][key], case["ref"][ref_key])
    assert d < TOL, f"{case['name']} {key}: legnagyobb eltérés {d:.3e} m"


@pytest.mark.parametrize("stage", ["filled", "smooth"])
def test_intermediate_stages(case, stage):
    d = max_diff(case["rec"]["stages"][stage], case["ref"][f"stage_{stage}"])
    assert d < TOL, f"{case['name']} {stage}: legnagyobb eltérés {d:.3e} m"


@pytest.mark.parametrize("mask", MASKS)
def test_masks(case, mask):
    got, exp = case["rec"]["mask"][mask], case["ref"][f"mask_{mask}"]
    assert got.shape == exp.shape
    assert np.array_equal(got, exp), f"{case['name']} {mask}: {int((got != exp).sum())} eltérő elem"


def test_frame_ok_and_shrink(case):
    assert np.array_equal(case["rec"]["frame_ok"], case["ref"]["frame_ok"])
    assert max_diff(case["rec"]["mask"]["shrink"], case["ref"]["mask_shrink"]) < TOL


@needs_data
def test_layout_matches_files():
    # a csomagba írt MHR70 elrendezés megegyezik a fájlokban tárolttal
    with np.load(io.recording_path(NAMES[0])) as d:
        assert [str(n) for n in d["keypoint_names"]] == KP_NAMES
        assert np.array_equal(d["skeleton_edges"], EDGES)
        assert np.array_equal(d["edge_groups"], EDGE_GROUPS)


def test_names_and_groups():
    assert io.parse_name("C901_sitting")[:2] == ("C901", "sitting")
    assert (io.subject_of("DEP901_3"), io.task_of("DEP901_3")) == ("DEP901", "3")
    assert io.group_of("C901_1") == "kontroll" and io.group_of("DEP901_1") == "beteg"
    with pytest.raises(ValueError):
        io.group_of("X001_1")


@needs_data
def test_clean_all_script(tmp_path):
    # a parancssori script ugyanazt menti, mint a referencia (float32-ben)
    import importlib.util
    spec = importlib.util.spec_from_file_location("clean_all", io.ROOT / "scripts" / "clean_all.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main(["--only", *NAMES, "--out", str(tmp_path)])
    for name in NAMES:
        ref = np.load(REF_DIR / f"{name}.npz")
        with np.load(tmp_path / f"{name}.npz") as out:
            assert {"frame_idx", "keypoints_3d", "cam_t", "frame_ok", "interpolated", "long_gap", "bone_ref",
                    "bone_names", "keypoint_names", "skeleton_edges", "edge_groups", "params"} <= set(out.files)
            assert max_diff(out["keypoints_3d"], ref["kp3d_clean"].astype(np.float32)) < TOL
            assert max_diff(out["cam_t"], ref["cam_t_clean"].astype(np.float32)) < TOL
            assert np.array_equal(out["frame_ok"], ref["frame_ok"])
            assert np.array_equal(out["interpolated"], ref["mask_short"])
            assert np.array_equal(out["long_gap"], ref["mask_long"])
