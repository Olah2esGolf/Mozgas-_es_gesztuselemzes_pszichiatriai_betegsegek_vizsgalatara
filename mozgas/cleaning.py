"""A mozgás tisztítása: megbízhatóság -> pótlás -> (opcionális) simítás -> fix csonthossz.

1. Megbízhatósági maszk minden (frame, ízület) párra: csonthossz-eltérés a felvétel saját
   mediánjától, "összement" test (egész frame), Hampel-szűrő; a gyanús pont alatti lánc is gyanús.
2. A rövid kiesések (<= MAX_GAP frame) lineáris interpolációja; a hosszú kieséseket nem pótoljuk,
   hanem megbízhatatlannak jelöljük (frame_ok).
3. Simítás: alapból kikapcsolva (CUTOFF_HZ = None), hogy az apró mozgások (pl. remegés) megmaradjanak;
   választható módszerek: mozgas/smoothing.py (SMOOTH_METHOD).
4. Fix csonthossz (T-pose referencia) a tisztított vázon (FIX_BONE_LENGTHS).
5. A test pályája (cam_t) külön kiugrószűrést és 2 Hz-es simítást kap.
"""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter

from . import io
from .config import DEFAULT
from .smoothing import lowpass, method_of, smooth_points  # noqa: F401  (a lowpass innen is elérhető marad)
from .skeleton import (ATTACHED_IDX, BODY, EDGE_GROUPS, EDGES, HIP_MID, KP_NAMES, L_WRIST, MIN_TPOSE_FRAMES,
                       R_WRIST, TREE_IDX, TREE_NAMES, direction_step_deg, fix_bone_lengths, joint_speed,
                       reference_lengths, tpose_mask, tree_lengths)

# a "test összement" vizsgálathoz használt hosszú csontok
LIMB_BONES = [TREE_NAMES.index(n) for n in (
    "hip_mid–neck",
    "left_shoulder–left_elbow", "left_elbow–left_wrist", "right_shoulder–right_elbow", "right_elbow–right_wrist",
    "left_hip–left_knee", "left_knee–left_ankle", "right_hip–right_knee", "right_knee–right_ankle")]

ATTACH_PARENT = {c: p for c, p in ATTACHED_IDX if c in BODY}
IS_BODY = np.isin(np.arange(70), BODY)


# ------------------------------------------------------------------ megbízhatóság
def length_masks(kp, cfg=DEFAULT):
    L = tree_lengths(kp)
    ratio = L / np.median(L, axis=0)
    point = np.zeros(kp.shape[:2], dtype=bool)
    for k, (p, c) in enumerate(TREE_IDX):
        point[:, c] |= np.abs(ratio[:, k] - 1) > cfg.LEN_TOL
    shrink = 1 - np.median(ratio[:, LIMB_BONES], axis=1)     # > 0: a test "összement"
    return point, np.abs(shrink) > cfg.FRAME_TOL, shrink


def hampel_mask(x, min_dev, cfg=DEFAULT):
    # x: (T, ..., 3); az eltérés a futó mediántól, pontonként
    size = (cfg.HAMPEL_WIN,) + (1,) * (x.ndim - 1)
    dev = np.linalg.norm(x - median_filter(x, size=size, mode="nearest"), axis=-1)
    sigma = 1.4826 * np.median(dev, axis=0)
    return dev > np.maximum(cfg.HAMPEL_K * sigma, min_dev)


def reliability(kp, cfg=DEFAULT):
    p_len, f_len, shrink = length_masks(kp, cfg)
    p_ham = hampel_mask(kp, cfg.HAMPEL_MIN, cfg)
    bad = p_len | p_ham
    bad[f_len] = True
    for p, c in TREE_IDX:                 # a TREE sorrendje (gyökértől kifelé) miatt egy menet elég
        if p != HIP_MID:
            bad[:, c] |= bad[:, p]
    for c, p in ATTACH_PARENT.items():
        bad[:, c] |= bad[:, p]
    return {"bad": bad & IS_BODY, "len": p_len & IS_BODY, "hampel": p_ham & IS_BODY,
            "frame": f_len, "shrink": shrink}


# ------------------------------------------------------------------ kiesések
def runs(mask):
    # egymást követő True szakaszok (kezdet, vég) indexpárjai
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def split_gaps(bad, cfg=DEFAULT):
    short, long_ = np.zeros_like(bad), np.zeros_like(bad)
    for j in range(bad.shape[1]):
        for a, b in runs(bad[:, j]):
            (short if b - a <= cfg.MAX_GAP else long_)[a:b, j] = True
    return short, long_


def interpolate_gaps(x, gaps):
    # x: (T, J, D); a gaps-ben jelölt értékeket lineárisan pótoljuk a jó szomszédokból
    out = x.copy()
    t = np.arange(len(x))
    for j in np.where(gaps.any(axis=0))[0]:
        m = gaps[:, j]
        if (~m).sum() < 2:
            continue
        for c in range(x.shape[-1]):
            out[m, j, c] = np.interp(t[m], t[~m], x[~m, j, c])
    return out


# ------------------------------------------------------------------ simítás
def smooth_body(kp_filled, kp_raw, fps, cfg=DEFAULT):
    out = kp_filled.copy()
    method = method_of(cfg)
    if method != "none":
        out[:, BODY] = smooth_points(kp_filled[:, BODY], method, cfg, fps, BODY)
    # az ujjpontokat nem simítjuk külön, hanem a csuklóval együtt toljuk el
    for wrist, fingers in ((R_WRIST, list(range(21, 41))), (L_WRIST, list(range(42, 62)))):
        out[:, fingers] = kp_raw[:, fingers] + (out[:, [wrist]] - kp_raw[:, [wrist]])
    return out


def clean_cam_t(cam_t, fps, cfg=DEFAULT, missing=None):
    # a test pályája: kiugrók (Hampel) és a forrásból hiányzó képkockák -> interpoláció -> erősebb simítás
    bad = hampel_mask(cam_t, cfg.CAM_HAMPEL_MIN, cfg)
    if missing is not None:
        bad = bad | missing
    filled = interpolate_gaps(cam_t[:, None], bad[:, None])[:, 0]
    return lowpass(filled, cfg.CAM_CUTOFF_HZ, fps), bad


# ------------------------------------------------------------------ alanyonkénti referencia
def subject_reference(subject, data_dir=io.DATA_DIR, fps_of=None, cfg=DEFAULT):
    """Az alany referencia-csonthosszai az alany összes felvételéből.

    Az alany felvételei közül azt választjuk, amelyikben a legtöbb T-pose
    frame van (egyezésnél az ábécérendben elsőt), és annak T-pose frame-jeiből számolunk.
    A felvételeket egyenként töltjük be, csak a T-pose frame-ek számát tartjuk meg.
    fps_of: függvény név -> FPS (alapból mozgas.io.recording_fps).
    Visszaad: (ref, info), ahol info = {"recording", "tpose_frames", "counts", "fallback"};
    fallback = True, ha kevesebb mint MIN_TPOSE_FRAMES T-pose frame volt, és ezért a teljes felvétel
    mediánja lett a referencia.
    """
    fps_of = fps_of or (lambda n: io.recording_fps(n, data_dir))
    names = [n for n in io.list_recordings(data_dir) if io.subject_of(n) == subject]
    if not names:
        raise FileNotFoundError(f"nincs felvétel ehhez az alanyhoz: {subject} ({data_dir})")
    counts = {}
    for n in names:
        counts[n] = int(tpose_mask(io.load_kp3d(n, data_dir), fps_of(n), cfg).sum())
    best = max(names, key=lambda n: counts[n])
    ref, n_frames = reference_lengths(io.load_kp3d(best, data_dir), fps_of(best), cfg)
    return ref, {"recording": best, "tpose_frames": n_frames, "counts": counts,
                 "fallback": n_frames < MIN_TPOSE_FRAMES}


def subject_references(names, data_dir=io.DATA_DIR, fps_of=None, cfg=DEFAULT):
    # {alany: (ref, info)} a felvételek összes alanyára
    return {s: subject_reference(s, data_dir, fps_of, cfg) for s in sorted({io.subject_of(n) for n in names})}


def iter_clean(names, data_dir=io.DATA_DIR, cfg=DEFAULT, fps_info=None, refs=None):
    """Felvételenként betölt és tisztít (egyszerre csak egy felvétel van a memóriában).

    fps_info: függvény név -> (FPS, forrás), alapból mozgas.io.recording_fps_info.
    A visszaadott rec-ben a tisztítás eredménye mellett: "fps_source", "ref_info".
    """
    fps_info = fps_info or (lambda n: io.recording_fps_info(n, data_dir))
    if refs is None:
        refs = subject_references(names, data_dir, lambda n: fps_info(n)[0], cfg)
    for n in names:
        fps, source = fps_info(n)
        ref, info = refs[io.subject_of(n)]
        rec = clean_recording(io.load(n, fps, data_dir), ref, fps, cfg)
        rec.update({"fps_source": source, "ref_info": info})
        yield rec


# ------------------------------------------------------------------ teljes lánc
def clean_recording(rec, ref, fps, cfg=DEFAULT):
    # a rec szótárat kiegészíti a tisztított adatokkal (és vissza is adja)
    kp = rec["kp3d"]
    rel = reliability(kp, cfg)
    # a forrásból hiányzó (io.load által pótolt) képkockák minden testpontja kiesés
    missing = rec.get("missing")
    if missing is not None and missing.any():
        rel["bad"][missing] |= IS_BODY
        rel["missing"] = missing
    short, long_ = split_gaps(rel["bad"], cfg)
    filled = interpolate_gaps(kp, short)
    smooth = smooth_body(filled, kp, fps, cfg)
    clean = fix_bone_lengths(smooth, ref) if cfg.FIX_BONE_LENGTHS else smooth.copy()
    cam_clean, cam_bad = clean_cam_t(rec["cam_t"], fps, cfg, missing)
    rec.update({
        "kp3d_clean": clean,
        "cam_t_clean": cam_clean,
        "kp_cam_clean": clean + cam_clean[:, None, :],
        "bone_ref": ref,
        "stages": {"filled": filled, "smooth": smooth},
        "mask": {**rel, "short": short, "long": long_, "cam": cam_bad},
        "frame_ok": ~long_[:, BODY].any(axis=1),
    })
    return rec


def summarize(rec, fps):
    # összesítő sor; a hibamutatók csak a megbízható frame-eken
    M = rec["mask"]
    pair = rec["frame_ok"][1:] & rec["frame_ok"][:-1]           # mindkét frame megbízható
    v0, v1 = (joint_speed(k[:, BODY], fps)[pair] for k in (rec["kp3d"], rec["kp3d_clean"]))
    w0, w1 = (direction_step_deg(k, "left_elbow–left_wrist")[pair] for k in (rec["kp3d"], rec["kp3d_clean"]))
    c0, c1 = (np.linalg.norm(np.diff(c, axis=0), axis=-1) * fps for c in (rec["cam_t"], rec["cam_t_clean"]))
    return {
        "felvétel": rec["name"],
        "gyanús: csonthossz [%]": 100 * M["len"][:, BODY].mean(),
        "gyanús: Hampel [%]": 100 * M["hampel"][:, BODY].mean(),
        "test összement [% frame]": 100 * M["frame"].mean(),
        "interpolált [%]": 100 * M["short"][:, BODY].mean(),
        "hosszú kiesés [%]": 100 * M["long"][:, BODY].mean(),
        "megbízható frame [%]": 100 * rec["frame_ok"].mean(),
        "sebesség p99 [m/s]": f"{np.percentile(v0, 99):.2f} → {np.percentile(v1, 99):.2f}",
        "> 5 m/s [%]": f"{100 * np.mean(v0 > 5):.2f} → {100 * np.mean(v1 > 5):.2f}",
        "alkar irányváltozás p99 [°]": f"{np.percentile(w0, 99):.0f} → {np.percentile(w1, 99):.0f}",
        "cam_t sebesség p99 [m/s]": f"{np.percentile(c0, 99):.2f} → {np.percentile(c1, 99):.2f}",
    }


# ------------------------------------------------------------------ mentés
def clean_params(cfg, fps, ref_recording=None, ref_info=None, fps_source=None):
    # a tisztítási paraméterek, kiegészítve a T-pose paraméterekkel és a referencia forrásával
    params = {**cfg.to_dict(), "FPS": fps}
    if fps_source is not None:
        params["FPS_SOURCE"] = fps_source
    if ref_info is not None:
        ref_recording = ref_info["recording"]
        params["REF_TPOSE_FRAMES"] = ref_info["tpose_frames"]
        params["REF_FALLBACK"] = bool(ref_info["fallback"])
    if ref_recording is not None:
        params["REF_RECORDING"] = ref_recording
    return params


def save_clean(rec, out_dir, fps, cfg=DEFAULT, ref_recording=None, ref_info=None, fps_source=None):
    # kimeneti formátum: felvételenként egy .npz
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{rec['name']}.npz"
    np.savez_compressed(
        path,
        frame_idx=rec["frame"],
        keypoints_3d=rec["kp3d_clean"].astype(np.float32),
        cam_t=rec["cam_t_clean"].astype(np.float32),
        frame_ok=rec["frame_ok"],
        interpolated=rec["mask"]["short"],
        long_gap=rec["mask"]["long"],
        missing_frame=rec.get("missing", np.zeros(len(rec["frame"]), dtype=bool)),
        bone_ref=rec["bone_ref"],
        bone_names=np.array(TREE_NAMES),
        keypoint_names=np.array(KP_NAMES),
        skeleton_edges=EDGES,
        edge_groups=EDGE_GROUPS,
        params=np.array(json.dumps(clean_params(cfg, fps, ref_recording, ref_info, fps_source))),
    )
    return path
