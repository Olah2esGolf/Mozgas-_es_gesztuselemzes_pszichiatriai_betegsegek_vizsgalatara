"""A szintetikus tesztkeret egységtesztjei (injektálás és mérés)."""
import numpy as np
import pytest

from mozgas import io, synthetic as syn
from mozgas.cleaning import subject_reference
from mozgas.skeleton import BODY, KP, tree_lengths, with_root

from _pelda import B, have, needs

needs_data = needs(f"{B}_3")


@pytest.fixture(scope="module")
def seg():
    if not have(f"{B}_3"):
        pytest.skip("nincs példaadat")
    rec = io.load(f"{B}_3", io.recording_fps(f"{B}_3"))
    return syn.segment_rec(rec, 300, 1200)


def test_subtree():
    assert set(syn.subtree("left_wrist")) == {KP["left_wrist"], *range(42, 62)}
    assert set(syn.subtree("nose")) == {KP[n] for n in ("nose", "left_eye", "right_eye", "left_ear", "right_ear")}
    assert set(syn.subtree("right_ankle")) == {KP[n] for n in ("right_ankle", "right_heel", "right_big_toe",
                                                                "right_small_toe")}
    assert syn.parent_of("left_wrist") == KP["left_elbow"] and syn.parent_of("nose") == KP["neck"]


@needs_data
@pytest.mark.parametrize("joint", ["left_wrist", "nose", "right_ankle"])
def test_rotation_keeps_bone_lengths_and_moves_joint(seg, joint):
    kp = seg["kp3d"].astype(float)
    disp = syn.sine_disp(len(kp), seg["fps"], 6.0, 0.02, 0.3)
    u0 = syn._unit(np.array([0.3, -0.5, 0.8]))
    out = syn.rotate_subtree(kp, joint, disp, u0)
    np.testing.assert_allclose(tree_lengths(out), tree_lengths(kp), atol=1e-9)        # egyetlen csont sem változik
    u = syn.motion_direction(kp, joint, u0)
    moved = np.sum((out[:, KP[joint]] - kp[:, KP[joint]]) * u, axis=-1)
    np.testing.assert_allclose(moved, disp, atol=1e-9)                                # a kért elmozdulás
    others = np.setdiff1d(np.arange(70), syn.subtree(joint))
    np.testing.assert_array_equal(out[:, others], kp[:, others])                      # a többi pont nem mozdul


def test_fit_sine():
    fps, t = 30.0, np.arange(900) / 30.0
    s = 0.007 * np.sin(2 * np.pi * 4 * t + 1.1) + 0.002
    amp, ph = syn.fit_sine(s, fps, 4.0)
    assert amp == pytest.approx(0.007, rel=1e-6) and ph == pytest.approx(1.1, abs=1e-6)


def test_jerk_shape():
    d = syn.jerk_disp(300, 30.0, 2.0, 0.2, 0.01)
    assert d.max() == pytest.approx(0.01, rel=0.05) and d[:59].max() == 0 and d[67:].max() == 0


@needs_data
def test_measurement_identity_and_passthrough(seg):
    # ha a "tisztítás" változatlanul átengedi a jelet, az arány 1, a fázis 0; ha eltünteti, az arány 0
    rng = np.random.default_rng(0)
    kp = seg["kp3d"].astype(float)
    u0 = syn._unit(rng.standard_normal(3))
    disp = syn.sine_disp(len(kp), seg["fps"], 8.0, 0.005, 0.7)
    kp_inj = syn.rotate_subtree(kp, "left_wrist", disp, u0)
    ok = np.ones(len(kp), dtype=bool)
    base = {"kp3d_clean": kp, "frame_ok": ok}
    for out_kp, expected in ((kp_inj, 1.0), (kp, 0.0)):
        out = {"kp3d_clean": out_kp, "frame_ok": ok}
        u = syn.motion_direction(kp, "left_wrist", u0)
        s_out = np.sum((out["kp3d_clean"][:, KP["left_wrist"]] - base["kp3d_clean"][:, KP["left_wrist"]]) * u, -1)
        amp, ph = syn.fit_sine(s_out, seg["fps"], 8.0)
        assert amp / 0.005 == pytest.approx(expected, abs=1e-6)
        if expected:
            assert np.degrees(ph - 0.7) == pytest.approx(0, abs=1e-4)


@needs_data
@pytest.mark.parametrize("kind", syn.ERROR_TYPES)
def test_inject_errors(seg, kind):
    kp = seg["kp3d"].astype(float)
    out, events, gt = syn.inject_errors(kp, kind, seg["fps"], np.random.default_rng(1), n_events=4)
    assert len(events) == 4
    changed = np.linalg.norm(out - kp, axis=-1) > 1e-9
    assert not changed[~gt].any()                                  # csak a jelölt (gt) pontok változnak
    for e in events:
        a, b = e["kezdet"], e["kezdet"] + e["hossz"]
        if kind == "ugras":
            assert e["hossz"] == 1 and 0.05 <= e["nagysag_m"] <= 0.30
        if kind == "csere":
            for l, r in syn.SWAP_SETS[e["izulet"]]:
                np.testing.assert_array_equal(out[a:b, l], kp[a:b, r])
        if kind == "osszemenes":
            hip = with_root(kp[a:b])[:, 70]
            ratio = np.linalg.norm(out[a:b, BODY] - hip[:, None], axis=-1) / \
                np.linalg.norm(kp[a:b, BODY] - hip[:, None], axis=-1)
            np.testing.assert_allclose(ratio[np.isfinite(ratio)], 1 - e["nagysag_m"], rtol=1e-6)


def test_pareto_front():
    import pandas as pd
    d = pd.DataFrame({"maradek_mm": [10, 20, 15, 30, 10], "megorzes_magas": [0.5, 1.0, 0.4, 0.9, 0.6]})
    assert list(syn.pareto_front(d)) == [False, True, False, False, True]


@needs_data
def test_paired_evaluation_is_deterministic_and_config_sensitive():
    # ugyanaz a config kétszer -> azonos eredmény; erős simítás -> a magas sáv elvész, a lassú megmarad
    from mozgas.config import CleanConfig
    seg = syn.load_or_select_segments().head(1)
    prep = syn.prepare_segments(seg)
    kw = dict(freqs=(1.0, 8.0), error_types=("ugras",), error_runs=1, n_events=3)
    a = syn.score_config(syn.evaluate_config(prep, CleanConfig(), **kw))
    b = syn.score_config(syn.evaluate_config(prep, CleanConfig(), **kw))
    assert a == b
    s = syn.score_config(syn.evaluate_config(prep, CleanConfig(SMOOTH_METHOD="butter", CUTOFF_HZ=4.0), **kw))
    assert s["megorzes_8hz"] < 0.1 < 0.9 < s["megorzes_1hz"]


@needs_data
def test_clean_chain_preserves_slow_large_motion(seg):
    # füstteszt a valódi láncon: 1 Hz, 10 mm a csuklón -> a megőrzött arány 1 közelében
    ref, _ = subject_reference(B)
    out_base = syn.clean_copy(seg, seg["kp3d"], ref)
    r = syn.run_sine(seg, out_base, ref, "left_wrist", 1.0, 10, np.random.default_rng(2))
    assert 0.8 < r["megorzott_arany"] < 1.2 and abs(r["fazis_fok"]) < 10
