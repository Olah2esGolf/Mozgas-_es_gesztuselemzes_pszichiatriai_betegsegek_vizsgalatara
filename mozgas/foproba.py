"""Főpróba-adatkészlet: kitalált párok a meglévő felvételek átnevezett, enyhén módosított másolataiból.

A teljes futtató (scripts/run_all.py) végigpróbálásához. Az "eredmények" semmit nem jelentenek: a kitalált
alanyok ugyanannak a két forrásalanynak (egy kontroll és egy beteg) a felvételeiből készülnek. A kitalált kontroll
és beteg forrása páronként váltakozik (a párok felében a kontroll a beteg forrásából készül), így a csoport nem
esik egybe a forrással.

Módosítások (az adatgyökér csak olvasva):
- testméret: alanyonként egy skálatényező a testhez rögzített pontokra (kp3d), a cam_t változatlan;
- elfordulás: felvételenként a test elforgatása a saját függőleges tengelye körül (a kp3d origója körül)
  és egy kis kameradőlés (pitch, roll; a kamera középpontja körül, a cam_t-re is);
- zaj: időben korrelált AR(1) zaj a mért zajszinttel (smoothing.NOISE_MM, ρ₁ = features.NOISE_RHO);
  az ujjpontok a csuklójuk zaját kapják (mint a tisztításnál, együtt mozognak vele);
- keypoints_2d: a módosított 3D pontok visszavetítése (f · X / Z + képközép), mint az eredeti fájlokban.
A többi kulcs (param_*, bbox, focal_length stb.) változatlan.
"""
import csv
import json
from pathlib import Path

import numpy as np

from . import io
from .config import RANDOM_SEED
from .features import NOISE_RHO, ar1_noise
from .skeleton import BODY, JOINT_GROUP, KP_NAMES, L_WRIST, R_WRIST
from .smoothing import NOISE_MM

SCALE_RANGE = (0.92, 1.08)    # testméret-szorzó (alanyonként)
YAW_DEG = 15.0                # a test elfordulása a függőleges tengely körül, ±[°] (felvételenként)
TILT_DEG = 2.0                # kameradőlés (pitch, roll), ±[°] (felvételenként)
FAKE_PREFIX = {"kontroll": "C", "beteg": "DEP"}
FAKE_NUMBER = 900             # a kitalált alanyok kódja: C901, DEP901, ...


def rotation(yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0):
    # forgatási mátrix kamera-tengelyekben (x jobbra, y le, z előre): yaw az y, pitch az x, roll a z körül
    a, b, c = np.radians([yaw_deg, pitch_deg, roll_deg])
    ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return rz @ rx @ ry


def point_noise_sigma():
    """A 70 pont zaja tengelyenként [m] (70, 3); a kézpontoké nulla (azok a csuklójuk zaját kapják)."""
    sig = np.zeros((70, 3))
    for i in BODY:
        sig[i] = np.array(NOISE_MM[JOINT_GROUP[KP_NAMES[i]]]) / 1000
    return sig


def project(kp_cam, focal, img_size):
    # visszavetítés a képre: u = f · X / Z + W / 2, v = f · Y / Z + H / 2 (a főpont a képközép)
    w, h = img_size
    f = focal[:, None]
    return np.stack([f * kp_cam[..., 0] / kp_cam[..., 2] + w / 2, f * kp_cam[..., 1] / kp_cam[..., 2] + h / 2], -1)


def transform_recording(d, scale, yaw_deg, pitch_deg, roll_deg, rng, rho=NOISE_RHO):
    """Egy .npz tartalma (dict) módosítva; minden személyre ugyanaz (most P = 1)."""
    out = dict(d)
    kp = d["keypoints_3d"].astype(float)                          # (T, P, 70, 3)
    cam = d["cam_t"].astype(float)                                # (T, P, 3)
    body = rotation(yaw_deg)                                      # a test elfordulása a saját tengelye körül
    tilt = rotation(0.0, pitch_deg, roll_deg)                     # kameradőlés
    kp = scale * kp @ body.T
    noise = ar1_noise(kp.shape, point_noise_sigma(), rho, rng)
    for wrist, fingers in ((R_WRIST, range(21, 41)), (L_WRIST, range(42, 62))):
        noise[:, :, list(fingers)] = noise[:, :, [wrist]]
    kp = (kp + noise) @ tilt.T
    cam = cam @ tilt.T
    W, H = np.round(np.nanmedian(d["bbox"][:, 0, 2:], axis=0))
    kp2d = np.stack([project(kp[:, p] + cam[:, p, None], d["focal_length"][:, p], (W, H))
                     for p in range(kp.shape[1])], axis=1)
    out.update(keypoints_3d=kp.astype(np.float32), cam_t=cam.astype(np.float32), keypoints_2d=kp2d.astype(np.float32))
    return out


def make_rehearsal(out_dir, n_pairs=8, data_dir=io.DATA_DIR, seed=RANDOM_SEED, sources=None):
    """n_pairs kitalált pár az out_dir/files/ mappába, a párok az out_dir/pairs.csv-be (pair_group, alany,
    csoport), a módosítások paraméterei az out_dir/foproba_leiras.json-ba. sources: a forrásalanyok kódja
    ({"kontroll": ..., "beteg": ...}, kötelező). Visszaad: a leírás (dict)."""
    data_dir, out_dir = Path(data_dir).resolve(), Path(out_dir).resolve()
    for protected in (data_dir, io.FILES_DIR.resolve()):
        if out_dir == protected or protected in out_dir.parents:
            raise ValueError("a főpróba-adat nem kerülhet a bemeneti (adat-) mappába")
    if not sources or not all(sources.get(g) for g in ("kontroll", "beteg")):
        raise ValueError('add meg a forrásalanyokat: sources={"kontroll": ..., "beteg": ...}')
    sources = dict(sources)
    recs = {s: [n for n in io.list_recordings(data_dir) if io.subject_of(n) == s] for s in sources.values()}
    empty = [s for s, r in recs.items() if not r]
    if empty:
        raise ValueError(f"nincs felvétele a forrásalanynak: {', '.join(empty)} ({data_dir})")
    files_dir = out_dir / "files"
    files_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    swapped = rng.permutation([k % 2 == 1 for k in range(n_pairs)])     # a párok felében fordított forrás
    info = {"forras": sources, "mag": seed, "zaj_rho": NOISE_RHO, "zaj_mm": NOISE_MM,
            "parok": [], "felvetelek": []}
    pair_rows = []
    for i in range(n_pairs):
        pid = f"F{i + 1:02d}"
        subjects = {}
        for grp in ("kontroll", "beteg"):
            src_grp = grp if not swapped[i] else ("beteg" if grp == "kontroll" else "kontroll")
            src = sources[src_grp]
            fake = f"{FAKE_PREFIX[grp]}{FAKE_NUMBER + i + 1}"
            subjects[grp] = fake
            scale = float(rng.uniform(*SCALE_RANGE))
            for name in recs[src]:
                task = io.task_of(name)
                yaw, pitch, roll = (float(v) for v in rng.uniform(-1, 1, 3) * [YAW_DEG, TILT_DEG, TILT_DEG])
                with np.load(io.recording_path(name, data_dir)) as z:
                    d = {k: z[k] for k in z.files}
                rec_rng = np.random.default_rng([seed, i, len(info["felvetelek"])])
                out = transform_recording(d, scale, yaw, pitch, roll, rec_rng)
                target = f"{fake}_{task}"
                np.savez_compressed(files_dir / f"{target}.npz", **out)
                info["felvetelek"].append({"felvetel": target, "forras": name, "skala": round(scale, 4),
                                           "yaw_fok": round(yaw, 2), "pitch_fok": round(pitch, 2),
                                           "roll_fok": round(roll, 2)})
        pair_rows += [{"pair_group": pid, "alany": subjects[grp], "csoport": grp} for grp in ("kontroll", "beteg")]
        info["parok"].append({"par": pid, **subjects, "forditott_forras": bool(swapped[i]),
                              "kontroll_forrasa": sources["beteg"] if swapped[i] else sources["kontroll"]})
    with open(out_dir / "pairs.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=io.PAIRS_COLUMNS)
        w.writeheader()
        w.writerows(pair_rows)
    (out_dir / "foproba_leiras.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    return info
