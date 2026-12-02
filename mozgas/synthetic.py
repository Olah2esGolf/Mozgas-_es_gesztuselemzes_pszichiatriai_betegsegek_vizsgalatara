"""Szintetikus teszt a tisztítási lánchoz: ismert jelek és ismert hibák valódi felvételekben.

A valós adatban nincs ismert igazság, ezért valódi (nyers) szakaszokhoz ismert mozgást vagy ismert hibát
adunk, mindkét változatot ugyanazzal a lánccal tisztítjuk, és a kettő különbségét mérjük:
    megőrzött jel = tisztítás(alap + injektált) − tisztítás(alap).
Ez kiejti az alapjelet, és megmutatja, mennyi maradt az injektált jelből.

- Apró mozgások (csukló, orr, boka): a pontot és a fában alatta lévő pontokat (ujjak; szemek, fülek;
  sarok, lábujjak) a szülő ízület körül forgatjuk, így egyetlen csonthossz sem változik. A pont elmozdulása
  a szülőcsontra merőleges, véletlen irányú: szinusz (0,5–12 Hz, 1–20 mm) vagy rövid rándulás (0,1–0,5 s,
  2–20 mm, oda-vissza).
- Hibák: egy képkockás ugrás, néhány képkockás eltolódás, bal–jobb csere, az egész test összemegy.

Szakaszok: outputs/synthetic/segments.csv (rögzített véletlenszám-maggal kiválasztva, minden futás ezt használja).
"""
import zlib

import numpy as np
import pandas as pd

from . import io
from .cleaning import clean_recording, iter_clean, runs, subject_reference
from .config import DEFAULT, RANDOM_SEED
from .skeleton import ATTACHED_IDX, BODY, HIP_MID, KP, KP_NAMES, TREE_IDX, with_root

OUT_DIR = io.OUT_DIR / "synthetic"
SEGMENTS_FILE = OUT_DIR / "segments.csv"

FREQS_HZ = (0.5, 1, 2, 4, 6, 8, 10, 12)
AMPS_MM = (1, 2, 5, 10, 20)
JERK_DUR_S = (0.1, 0.2, 0.3, 0.5)
JERK_AMP_MM = (2, 5, 10, 20)
TARGETS = {"csukló": ("left_wrist", "right_wrist"), "orr": ("nose",), "boka": ("left_ankle", "right_ankle")}

ERROR_TYPES = ("ugras", "eltolodas", "csere", "osszemenes")
ERROR_JOINTS = ("nose", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist",
                "right_wrist", "left_knee", "right_knee", "left_ankle", "right_ankle")
SWAP_SETS = {   # bal–jobb csere: (bal, jobb) pontpárok; a kéz- és lábfejpontok a végtaggal együtt cserélődnek
    "kar": [(KP["left_elbow"], KP["right_elbow"]), (KP["left_wrist"], KP["right_wrist"]),
            (KP["left_olecranon"], KP["right_olecranon"]), (KP["left_cubital_fossa"], KP["right_cubital_fossa"])]
           + [(42 + i, 21 + i) for i in range(20)],
    "lab": [(KP[f"left_{n}"], KP[f"right_{n}"]) for n in ("knee", "ankle", "big_toe", "small_toe", "heel")],
}
EVENT_MARGIN = 2      # [frame] a hibák körül ennyi képkockán belüli új jelölés még találatnak számít
EVENT_WIN = 5         # [frame] a maradék hiba környezete (a simítás szétkenheti a hibát a szomszédos képkockákra)

# a módszer-összevetés (evaluate_config) beállításai
EVAL_FREQS_HZ = (0.5, 1, 2, 3, 4, 6, 8, 10, 12)
LOW_BAND, HIGH_BAND = (0.5, 3.0), (4.0, 12.0)
EVAL_AMP_MM = 5


# ------------------------------------------------------------------ a fa
def parent_of(joint):
    j = KP[joint]
    return next(p for p, c in TREE_IDX if c == j)


def subtree(joint):
    """A pont és a fában alatta lévő pontok (a fához csatolt pontokkal együtt), indexlista."""
    out, frontier = [KP[joint]], [KP[joint]]
    while frontier:
        p = frontier.pop()
        kids = [c for pp, c in TREE_IDX if pp == p] + [c for c, pp in ATTACHED_IDX if pp == p]
        out += kids
        frontier += kids
    return out


# ------------------------------------------------------------------ szakaszok
def select_segments(names=None, data_dir=io.DATA_DIR, cfg=DEFAULT, fps_info=None, seed=RANDOM_SEED,
                    min_s=30.0, max_s=60.0, min_ok=0.9, per_recording=2):
    """30–60 s-os, nagyrészt megbízható (frame_ok >= min_ok) szakaszok a felvételekből, felvételenként
    legfeljebb per_recording darab, átfedés nélkül. A hossz és a kezdet véletlen, rögzített maggal."""
    names = names or [n for n in io.list_recordings(data_dir) if io.is_known_name(n)]
    rows = []
    for rec in iter_clean(names, data_dir, cfg, fps_info):
        rng = np.random.default_rng([seed, zlib.crc32(rec["name"].encode())])
        fps, ok, T = rec["fps"], rec["frame_ok"], len(rec["frame_ok"])
        taken = []
        for _ in range(per_recording):
            L = int(round(rng.uniform(min_s, max_s) * fps))
            L = min(L, T)
            if L < min_s * fps:
                break
            cum = np.r_[0, np.cumsum(ok)]
            starts = [a for a in range(0, T - L + 1)
                      if (cum[a + L] - cum[a]) / L >= min_ok and all(a + L <= s or a >= e for s, e in taken)]
            if not starts:
                break
            a = int(rng.choice(starts))
            taken.append((a, a + L))
            subject, task, _ = io.parse_name(rec["name"])
            rows.append({"szakasz": f"{rec['name']}_{len(taken)}", "felvetel": rec["name"], "alany": subject,
                         "csoport": io.group_of(rec["name"]), "feladat": task, "kezdet": a, "veg": a + L,
                         "kezdet_s": round(a / fps, 2), "hossz_s": round(L / fps, 2), "fps": fps,
                         "frame_ok_arany": round(float(ok[a:a + L].mean()), 4), "mag": seed})
    return pd.DataFrame(rows)


def load_or_select_segments(path=SEGMENTS_FILE, reselect=False, **kw):
    if path.exists() and not reselect:
        return pd.read_csv(path, dtype={"feladat": str})
    seg = select_segments(**kw)
    path.parent.mkdir(parents=True, exist_ok=True)
    seg.to_csv(path, index=False, encoding="utf-8")
    return seg


def segment_rec(rec, a, b):
    # egy betöltött felvétel szelete, a tisztítás bemenete (nyers kp3d, cam_t)
    keys = ("frame", "t", "valid", "kp3d", "cam_t", "kp_cam", "kp2d", "focal")
    return {**{k: rec[k][a:b] for k in keys}, "name": rec["name"], "fps": rec["fps"], "img_size": rec["img_size"]}


def clean_copy(seg, kp3d, ref, cfg=DEFAULT):
    # tisztítás egy (módosított) kp3d-vel; a szakasz szótára nem változik
    rec = {**seg, "kp3d": kp3d.astype(seg["kp3d"].dtype)}
    return clean_recording(rec, ref, seg["fps"], cfg)


# ------------------------------------------------------------------ apró mozgások injektálása
def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def motion_direction(kp, joint, u0):
    """Képkockánként a szülőcsontra merőleges egységvektor (u0 vetülete a csontra merőleges síkra)."""
    b = _unit(kp[:, KP[joint]] - kp[:, parent_of(joint)])
    return _unit(u0 - np.sum(u0 * b, axis=-1, keepdims=True) * b)


def rotate_subtree(kp, joint, disp_m, u0):
    """A pontot és a fában alatta lévő pontokat a szülő körül forgatja úgy, hogy a pont elmozdulása
    a csontra merőleges u irányban pontosan disp_m [m] legyen. Minden csonthossz megmarad."""
    kp = np.asarray(kp, dtype=float)
    p, j = parent_of(joint), KP[joint]
    b = _unit(kp[:, j] - kp[:, p])
    u = motion_direction(kp, joint, u0)
    n = _unit(np.cross(b, u))                           # forgástengely: b -> u irányba fordít
    L = np.linalg.norm(kp[:, j] - kp[:, p], axis=-1)
    theta = np.arcsin(np.clip(disp_m / L, -1, 1))       # L · sin θ = elmozdulás u irányban
    idx = subtree(joint)
    v = kp[:, idx] - kp[:, [p]]
    c, s = np.cos(theta)[:, None, None], np.sin(theta)[:, None, None]
    nn = n[:, None, :]
    v_rot = v * c + np.cross(nn, v) * s + nn * np.sum(nn * v, axis=-1, keepdims=True) * (1 - c)
    out = kp.copy()
    out[:, idx] = kp[:, [p]] + v_rot
    return out


def sine_disp(T, fps, f_hz, amp_m, phase):
    return amp_m * np.sin(2 * np.pi * f_hz * np.arange(T) / fps + phase)


def jerk_disp(T, fps, t0, dur_s, amp_m):
    # rövid rándulás: sin²-alakú kitérés és visszatérés, dur_s hosszú
    t = np.arange(T) / fps - t0
    inside = (t >= 0) & (t <= dur_s)
    return np.where(inside, amp_m * np.sin(np.pi * np.clip(t / dur_s, 0, 1)) ** 2, 0.0)


def fit_sine(s, fps, f_hz, w=None):
    """A ismert frekvenciájú szinusz amplitúdója és fázisa legkisebb négyzetekkel (konstanssal)."""
    t = np.arange(len(s)) / fps
    w = np.ones(len(s), dtype=bool) if w is None else w
    X = np.column_stack([np.sin(2 * np.pi * f_hz * t), np.cos(2 * np.pi * f_hz * t), np.ones(len(t))])
    beta, *_ = np.linalg.lstsq(X[w], s[w], rcond=None)
    return float(np.hypot(beta[0], beta[1])), float(np.arctan2(beta[1], beta[0]))


def _wrap_deg(a):
    return (np.degrees(a) + 180) % 360 - 180


def _new_flags(out_inj, out_base, points):
    # az injektálás miatt újonnan hibásnak jelölt (képkocka, pont) arány a megadott pontokon
    pts = [i for i in points if i in BODY]
    res = {}
    for key in ("bad", "hampel", "len"):
        new = out_inj["mask"][key][:, pts] & ~out_base["mask"][key][:, pts]
        res[f"teves_{key}"] = float(new.mean())
    res["teves_frame"] = float((out_inj["mask"]["frame"] & ~out_base["mask"]["frame"]).mean())
    res["frame_ok_vesztes"] = float((out_base["frame_ok"] & ~out_inj["frame_ok"]).mean())
    res["interpolalt_uj"] = float((out_inj["mask"]["short"][:, pts] & ~out_base["mask"]["short"][:, pts]).mean())
    return res


def measure_motion(seg, out_base, kp_inj, out_inj, joint, u0, disp):
    """A megőrzött mozgás: a kimenetek különbsége a pont mozgásirányára vetítve, az injektálthoz képest."""
    u = motion_direction(seg["kp3d"].astype(float), joint, u0)
    j = KP[joint]
    s_in = np.sum((kp_inj[:, j] - seg["kp3d"][:, j]) * u, axis=-1)
    s_out = np.sum((out_inj["kp3d_clean"][:, j] - out_base["kp3d_clean"][:, j]) * u, axis=-1)
    ok = out_base["frame_ok"] & out_inj["frame_ok"]
    return s_in, s_out, ok, _new_flags(out_inj, out_base, subtree(joint))


def run_sine(seg, out_base, ref, joint, f_hz, amp_mm, rng, cfg=DEFAULT):
    u0 = _unit(rng.standard_normal(3))
    phase = rng.uniform(0, 2 * np.pi)
    disp = sine_disp(len(seg["t"]), seg["fps"], f_hz, amp_mm / 1000, phase)
    kp_inj = rotate_subtree(seg["kp3d"], joint, disp, u0)
    out_inj = clean_copy(seg, kp_inj, ref, cfg)
    s_in, s_out, ok, flags = measure_motion(seg, out_base, kp_inj, out_inj, joint, u0, disp)
    # "_ep": csak azokon a képkockákon, amelyeket már az alap tisztítása sem interpolált (a lánc saját hatása);
    # a különbség az alapadat meglévő kieséseiből jön, ahol az injektált mozgás is kiinterpolálódik
    ep = ok & ~out_base["mask"]["short"][:, KP[joint]]
    res = {"alap_interpolalt": float(1 - ep[ok].mean())}
    for suffix, w in (("", ok), ("_ep", ep)):
        a_in, ph_in = fit_sine(s_in, seg["fps"], f_hz, w)
        a_out, ph_out = fit_sine(s_out, seg["fps"], f_hz, w)
        err = s_out[w] - s_in[w]
        res.update({f"megorzott_arany{suffix}": a_out / a_in, f"fazis_fok{suffix}": float(_wrap_deg(ph_out - ph_in)),
                    f"torzitas{suffix}": float(np.sqrt(np.mean(err ** 2)) / np.sqrt(np.mean(s_in[w] ** 2)))})
    return {**res, **flags}


def run_jerk(seg, out_base, ref, joint, dur_s, amp_mm, rng, cfg=DEFAULT):
    T, fps = len(seg["t"]), seg["fps"]
    u0 = _unit(rng.standard_normal(3))
    ok_frames = np.where(out_base["frame_ok"])[0]
    lo, hi = int(fps), T - int((1 + dur_s) * fps)
    t0 = rng.choice(ok_frames[(ok_frames > lo) & (ok_frames < hi)]) / fps
    disp = jerk_disp(T, fps, t0, dur_s, amp_mm / 1000)
    kp_inj = rotate_subtree(seg["kp3d"], joint, disp, u0)
    out_inj = clean_copy(seg, kp_inj, ref, cfg)
    s_in, s_out, ok, flags = measure_motion(seg, out_base, kp_inj, out_inj, joint, u0, disp)
    w = slice(max(int((t0 - 0.5) * fps), 0), min(int((t0 + dur_s + 0.5) * fps), T))
    peak_in, peak_out = np.max(np.abs(s_in[w])), s_out[w][np.argmax(np.abs(s_in[w]))]
    pts = [i for i in subtree(joint) if i in BODY]
    bump = disp > 0
    return {"t0_s": round(float(t0), 2), "csucs_arany": float(peak_out / peak_in),
            "erosites": float(np.sum(s_out[w] * s_in[w]) / np.sum(s_in[w] ** 2)),
            "torzitas": float(np.sqrt(np.mean((s_out[w] - s_in[w]) ** 2)) / np.sqrt(np.mean(s_in[w] ** 2))),
            "alap_interpolalt": float(out_base["mask"]["short"][bump, KP[joint]].mean()),
            **flags,
            "teves_bad_ablak": float((out_inj["mask"]["bad"][w][:, pts] & ~out_base["mask"]["bad"][w][:, pts]).mean()),
            "teves_hampel_ablak": float((out_inj["mask"]["hampel"][w][:, pts]
                                        & ~out_base["mask"]["hampel"][w][:, pts]).mean())}


# ------------------------------------------------------------------ hibák injektálása
def _event_starts(T, fps, n, max_len, rng, ok=None, min_gap_s=1.5, margin_s=1.0):
    # n esemény kezdete, egymástól legalább min_gap_s, a szakasz szélétől legalább margin_s távolságra
    lo, hi = int(margin_s * fps), T - int(margin_s * fps) - max_len
    starts = []
    cand = np.arange(lo, hi)
    if ok is not None:
        cand = cand[ok[cand]]
    for c in rng.permutation(cand):
        if all(abs(c - s) >= min_gap_s * fps for s in starts):
            starts.append(int(c))
        if len(starts) == n:
            break
    return sorted(starts)


def inject_errors(kp, kind, fps, rng, n_events=6, ok=None):
    """Ismert hibák a nyers kp3d-be [m]. Visszaad: (hibás kp, események listája, gt maszk (T, 70)).

    ugras:       egy képkocka, egy ízület, 5–30 cm véletlen irányban
    eltolodas:   2–10 képkocka, egy ízület, 5–20 cm állandó eltolás
    csere:       bal–jobb csere 1–5 képkockán át (kar: könyök, csukló és a hozzájuk tartozó pontok; láb: térd,
                 boka, lábfej)
    osszemenes:  az egész test a csípőközép felé zsugorodik 10–30%-kal, 5–40 képkockán át
    """
    kp = np.asarray(kp, dtype=float).copy()
    T = len(kp)
    gt = np.zeros(kp.shape[:2], dtype=bool)
    max_len = {"ugras": 1, "eltolodas": 10, "csere": 5, "osszemenes": 40}[kind]
    events = []
    for a in _event_starts(T, fps, n_events, max_len, rng, ok):
        if kind in ("ugras", "eltolodas"):
            joint = str(rng.choice(ERROR_JOINTS))
            L = 1 if kind == "ugras" else int(rng.integers(2, 11))
            mag = rng.uniform(0.05, 0.30) if kind == "ugras" else rng.uniform(0.05, 0.20)
            kp[a:a + L, KP[joint]] += mag * _unit(rng.standard_normal(3))
            pts, region = [KP[joint]], subtree(joint)
        elif kind == "csere":
            limb = str(rng.choice(list(SWAP_SETS)))
            L, mag = int(rng.integers(1, 6)), np.nan
            left, right = (list(x) for x in zip(*SWAP_SETS[limb]))
            kp[a:a + L, left], kp[a:a + L, right] = kp[a:a + L, right].copy(), kp[a:a + L, left].copy()
            joint, pts = limb, left + right
            region = pts
        else:
            L, mag = int(rng.integers(5, 41)), rng.uniform(0.10, 0.30)
            hip = with_root(kp[a:a + L])[:, [HIP_MID]]
            kp[a:a + L] = hip + (1 - mag) * (kp[a:a + L] - hip)
            joint, pts, region = "egesz_test", list(range(70)), list(BODY)   # a kézpontok is zsugorodnak
        gt[a:a + L, pts] = True
        events.append({"tipus": kind, "kezdet": a, "hossz": L, "izulet": joint, "nagysag_m": float(mag),
                       "pontok": pts, "regio": sorted(set(region))})
    return kp, events, gt


def score_errors(seg, out_base, kp_err, out_err, events, gt):
    """Eseményenként: találati arány (recall) a hibás pontokon, maradék hiba [mm]; futásonként: az új
    jelölések közül mennyi esik a hibák környezetébe (pontosság)."""
    body = np.isin(np.arange(70), BODY)
    bad_inj, bad_base = out_err["mask"]["bad"], out_base["mask"]["bad"]
    new = bad_inj & ~bad_base & body
    region = np.zeros_like(gt)
    rows = []
    for e in events:
        a, b = e["kezdet"], e["kezdet"] + e["hossz"]
        region[max(a - EVENT_MARGIN, 0):b + EVENT_MARGIN, e["regio"]] = True
        g = np.zeros_like(gt)
        g[a:b, e["pontok"]] = True
        g &= body
        raw = np.linalg.norm(kp_err - seg["kp3d"], axis=-1)[g]
        diff = np.linalg.norm(out_err["kp3d_clean"] - out_base["kp3d_clean"], axis=-1)
        res = diff[g]
        # a hiba környezete: ±EVENT_WIN képkocka a régió testpontjain (a simítás a hibát szétkenheti)
        w = slice(max(a - EVENT_WIN, 0), b + EVENT_WIN)
        env = diff[w][:, [i for i in e["regio"] if i in BODY]]
        env_ok = env[out_err["frame_ok"][w]]          # csak a megbízhatónak hagyott képkockák (ezeket elemezzük)
        rows.append({**{k: v for k, v in e.items() if k not in ("pontok", "regio")},
                     "recall": float(bad_inj[g].mean()), "eszlelt": bool(bad_inj[g].mean() >= 0.5),
                     "interpolalt": float(out_err["mask"]["short"][g].mean()),
                     "hosszu_kieses": float(out_err["mask"]["long"][g].mean()),
                     "frame_jelzes": float(out_err["mask"]["frame"][a:b].mean()),
                     "nyers_hiba_rms_mm": float(1000 * np.sqrt(np.mean(raw ** 2))),
                     "maradek_rms_mm": float(1000 * np.sqrt(np.mean(res ** 2))),
                     "maradek_kornyezet_rms_mm": float(1000 * np.sqrt(np.mean(env ** 2))),
                     "maradek_kornyezet_ok_rms_mm": float(1000 * np.sqrt(np.mean(env_ok ** 2))) if env_ok.size else np.nan,
                     "maradek_max_mm": float(1000 * res.max())})
    run = {"uj_jeloles": int(new.sum()), "uj_jeloles_regioban": int((new & region).sum()),
           "pontossag": float((new & region).sum() / new.sum()) if new.sum() else np.nan,
           "uj_jeloles_regioban_kivul": int((new & ~region).sum())}
    return rows, run


# ------------------------------------------------------------------ teljes teszt
def iter_segments(segments, data_dir=io.DATA_DIR, fps_info=None):
    """(sor, szakasz-szótár) párok; felvételenként egyszer tölt be."""
    fps_info = fps_info or (lambda n: io.recording_fps_info(n, data_dir))
    for name, group in segments.groupby("felvetel", sort=False):
        fps = fps_info(name)[0]
        rec = io.load(name, fps, data_dir)
        for row in group.itertuples(index=False):
            yield row, segment_rec(rec, row.kezdet, row.veg)


def run_all(segments, data_dir=io.DATA_DIR, cfg=DEFAULT, fps_info=None, seed=RANDOM_SEED,
            freqs=FREQS_HZ, amps=AMPS_MM, jerk_durs=JERK_DUR_S, jerk_amps=JERK_AMP_MM,
            error_types=ERROR_TYPES, error_runs=2, n_events=6, progress=None):
    """A teljes szintetikus teszt. Visszaad: {"szinusz", "randulas", "hiba_esemeny", "hiba_futas"} DataFrame-ek."""
    fps_info = fps_info or (lambda n: io.recording_fps_info(n, data_dir))
    refs = {}
    sines, jerks, ev_rows, run_rows = [], [], [], []
    for row, seg in iter_segments(segments, data_dir, fps_info):
        subj = row.alany
        if subj not in refs:
            refs[subj] = subject_reference(subj, data_dir, lambda n: fps_info(n)[0], cfg)[0]
        ref = refs[subj]
        rng = np.random.default_rng([seed, zlib.crc32(row.szakasz.encode())])
        out_base = clean_copy(seg, seg["kp3d"], ref, cfg)
        meta = {"szakasz": row.szakasz, "felvetel": row.felvetel, "alany": row.alany, "csoport": row.csoport,
                "feladat": row.feladat}
        for group, joints in TARGETS.items():
            for f_hz in freqs:
                for amp in amps:
                    joint = str(rng.choice(joints))
                    sines.append({**meta, "izulet_csoport": group, "izulet": joint, "frekvencia_hz": f_hz,
                                  "amplitudo_mm": amp, **run_sine(seg, out_base, ref, joint, f_hz, amp, rng, cfg)})
            for dur in jerk_durs:
                for amp in jerk_amps:
                    joint = str(rng.choice(joints))
                    jerks.append({**meta, "izulet_csoport": group, "izulet": joint, "hossz_s": dur,
                                  "amplitudo_mm": amp, **run_jerk(seg, out_base, ref, joint, dur, amp, rng, cfg)})
        for kind in error_types:
            for k in range(error_runs):
                kp_err, events, gt = inject_errors(seg["kp3d"], kind, seg["fps"], rng, n_events, out_base["frame_ok"])
                out_err = clean_copy(seg, kp_err, ref, cfg)
                ev, run = score_errors(seg, out_base, kp_err, out_err, events, gt)
                ev_rows += [{**meta, "futas": k, **e} for e in ev]
                run_rows.append({**meta, "tipus": kind, "futas": k, **run})
        if progress:
            progress(row.szakasz)
    return {"szinusz": pd.DataFrame(sines), "randulas": pd.DataFrame(jerks),
            "hiba_esemeny": pd.DataFrame(ev_rows), "hiba_futas": pd.DataFrame(run_rows)}


# ------------------------------------------------------------------ beállítások összevetése
def prepare_segments(segments, data_dir=io.DATA_DIR, fps_info=None):
    """A szakaszok előkészítése az összevetéshez (egyszer töltünk be). A hibák helyét és a nyugalmi
    képkockákat a JELENLEGI (alap) lánc alapján rögzítjük, hogy minden beállítás ugyanazokat kapja."""
    from .noise import ok_segments, pelvis_relative, quasi_static_mask, smooth_segments
    fps_info = fps_info or (lambda n: io.recording_fps_info(n, data_dir))
    refs, out = {}, []
    for row, seg in iter_segments(segments, data_dir, fps_info):
        if row.alany not in refs:
            refs[row.alany] = subject_reference(row.alany, data_dir, lambda n: fps_info(n)[0])[0]
        base = clean_copy(seg, seg["kp3d"], refs[row.alany], DEFAULT)
        x = pelvis_relative(seg["kp3d"])
        segs = ok_segments(base["frame_ok"])
        rest = quasi_static_mask(smooth_segments(x, segs, seg["fps"]), segs, seg["fps"])
        out.append({"row": row, "seg": seg, "ref": refs[row.alany], "ok_ref": base["frame_ok"], "rest": rest})
    return out


def _rest_derivative_rms(kp, rest, fps, order):
    # a nyugalmi képkockákon a medencéhez viszonyított pontok order-edik deriváltjának RMS-e, medián a pontokon
    from .noise import pelvis_relative
    x = pelvis_relative(kp) / 1000
    vals = []
    for j in range(x.shape[1]):
        parts = [np.diff(x[s:e, j], order, axis=0) for s, e in runs(rest[:, j]) if e - s > order]
        if parts:
            d = np.concatenate(parts) * fps ** order
            vals.append(np.sqrt(np.mean(np.sum(d ** 2, axis=-1))))
    return float(np.median(vals)) if vals else np.nan


def evaluate_config(prepared, cfg, seed=RANDOM_SEED, freqs=EVAL_FREQS_HZ, amp_mm=EVAL_AMP_MM,
                    error_types=ERROR_TYPES, error_runs=2, n_events=6):
    """Egy beállítás kiértékelése a szintetikus teszten, párosítva: a véletlen irányok, fázisok és hibák
    minden beállításnál ugyanazok. Visszaad: {"szinusz", "hiba_esemeny", "hiba_futas", "alap"} DataFrame-ek."""
    sines, ev_rows, run_rows, base_rows = [], [], [], []
    for p in prepared:
        row, seg, ref = p["row"], p["seg"], p["ref"]
        rng = np.random.default_rng([seed, zlib.crc32(row.szakasz.encode())])
        out_base = clean_copy(seg, seg["kp3d"], ref, cfg)
        meta = {"szakasz": row.szakasz, "felvetel": row.felvetel, "alany": row.alany, "feladat": row.feladat}
        fps = seg["fps"]
        base_rows.append({**meta, "frame_ok": float(out_base["frame_ok"].mean()),
                          "interpolalt": float(out_base["mask"]["short"][:, BODY].mean()),
                          "nyugalmi_seb_rms": _rest_derivative_rms(out_base["kp3d_clean"], p["rest"], fps, 1),
                          "nyugalmi_gyors_rms": _rest_derivative_rms(out_base["kp3d_clean"], p["rest"], fps, 2),
                          "nyugalmi_jerk_rms": _rest_derivative_rms(out_base["kp3d_clean"], p["rest"], fps, 3)})
        for group, joints in TARGETS.items():
            for f_hz in freqs:
                joint = str(rng.choice(joints))
                sines.append({**meta, "izulet_csoport": group, "izulet": joint, "frekvencia_hz": f_hz,
                              "amplitudo_mm": amp_mm, **run_sine(seg, out_base, ref, joint, f_hz, amp_mm, rng, cfg)})
        for kind in error_types:
            for k in range(error_runs):
                kp_err, events, gt = inject_errors(seg["kp3d"], kind, fps, rng, n_events, p["ok_ref"])
                out_err = clean_copy(seg, kp_err, ref, cfg)
                ev, run = score_errors(seg, out_base, kp_err, out_err, events, gt)
                ev_rows += [{**meta, "futas": k, **e} for e in ev]
                run_rows.append({**meta, "tipus": kind, "futas": k, **run})
    return {"szinusz": pd.DataFrame(sines), "hiba_esemeny": pd.DataFrame(ev_rows),
            "hiba_futas": pd.DataFrame(run_rows), "alap": pd.DataFrame(base_rows)}


def score_config(res):
    """Egy beállítás fő mérőszámai a kiértékelés eredményéből (egy sor):
    - maradek_mm: a hibák utáni maradék hiba, a hibák ±EVENT_WIN környezetében mért RMS-ek négyzetes átlaga
      eseményenként (minden esemény egyenlő súllyal);
    - megorzes_alacsony / _magas: a megőrzött amplitúdóarány mediánja 0,5–3 Hz-en, illetve 4–12 Hz-en;
    - ezek mellett: típusonkénti maradék és recall, pontosság, téves riasztás, nyugalmi derivált-zaj."""
    s, e, r, b = res["szinusz"], res["hiba_esemeny"], res["hiba_futas"], res["alap"]
    low = s["frekvencia_hz"].between(*LOW_BAND)
    high = s["frekvencia_hz"].between(*HIGH_BAND)
    out = {"maradek_mm": float(np.sqrt(np.mean(e["maradek_kornyezet_rms_mm"] ** 2))),
           "maradek_median_mm": float(e["maradek_kornyezet_rms_mm"].median()),
           # ugyanez csak a megbízhatónak hagyott (frame_ok) képkockákon: ami az elemzésbe ténylegesen bekerül
           "maradek_ok_mm": float(np.sqrt(np.nanmean(e["maradek_kornyezet_ok_rms_mm"] ** 2))),
           "megorzes_alacsony": float(s.loc[low, "megorzott_arany"].median()),
           "megorzes_magas": float(s.loc[high, "megorzott_arany"].median()),
           "megorzes_alacsony_p10": float(s.loc[low, "megorzott_arany"].quantile(0.1)),
           "megorzes_magas_p10": float(s.loc[high, "megorzott_arany"].quantile(0.1)),
           "fazis_magas_fok": float(s.loc[high, "fazis_fok"].abs().median()),
           "teves_riasztas": float(s["teves_bad"].mean()),
           "pontossag": float(r["uj_jeloles_regioban"].sum() / max(r["uj_jeloles"].sum(), 1)),
           "frame_ok": float(b["frame_ok"].mean()), "interpolalt": float(b["interpolalt"].mean()),
           "nyugalmi_seb_rms": float(b["nyugalmi_seb_rms"].median()),
           "nyugalmi_gyors_rms": float(b["nyugalmi_gyors_rms"].median()),
           "nyugalmi_jerk_rms": float(b["nyugalmi_jerk_rms"].median())}
    for kind, g in e.groupby("tipus"):
        out[f"maradek_{kind}_mm"] = float(np.sqrt(np.mean(g["maradek_kornyezet_rms_mm"] ** 2)))
        out[f"maradek_ok_{kind}_mm"] = float(np.sqrt(np.nanmean(g["maradek_kornyezet_ok_rms_mm"] ** 2)))
        out[f"recall_{kind}"] = float(g["recall"].mean())
    for f_hz, g in s.groupby("frekvencia_hz"):
        out[f"megorzes_{f_hz:g}hz"] = float(g["megorzott_arany"].median())
    return out


def pareto_front(df, x="maradek_mm", y="megorzes_magas"):
    """Nem dominált beállítások: nincs olyan másik, amelyik x-ben nem rosszabb (kisebb) és y-ban nem
    rosszabb (nagyobb), és legalább az egyikben jobb."""
    xs, ys = df[x].to_numpy(), df[y].to_numpy()
    keep = np.ones(len(df), dtype=bool)
    for i in range(len(df)):
        dominated = (xs <= xs[i]) & (ys >= ys[i]) & ((xs < xs[i]) | (ys > ys[i]))
        keep[i] = not dominated.any()
    return keep


# ------------------------------------------------------------------ összesítés
def transfer_table(sines, value="megorzott_arany", stat="median"):
    # ízületcsoport × amplitúdó (sorok) × frekvencia (oszlopok)
    return sines.pivot_table(index=["izulet_csoport", "amplitudo_mm"], columns="frekvencia_hz",
                             values=value, aggfunc=stat)


def preserved_region(sines, threshold=0.9, quantile=0.1, value="megorzott_arany"):
    """Ízületcsoportonként azok az (amplitúdó, frekvencia) párok, ahol a megőrzött arány a szakaszok
    legalább 90%-ában (alsó 10%-os kvantilis) eléri a threshold-ot. Egyoldalú: a felerősítést
    (arány > 1, a fix csonthossz skálázása) az amplification_table mutatja külön."""
    lo = sines.pivot_table(index=["izulet_csoport", "amplitudo_mm"], columns="frekvencia_hz",
                           values=value, aggfunc=lambda v: np.quantile(v, quantile))
    return lo >= threshold


def amplification_table(sines):
    """Szakaszonként és ízületcsoportonként az ép képkockákon mért arány mediánja: a fix csonthossz
    skálázása (≈ L_ref / L_nyers); 1-től való eltérése szisztematikus amplitúdótorzítás."""
    return sines.pivot_table(index="szakasz", columns="izulet_csoport", values="megorzott_arany_ep", aggfunc="median")


def error_summary(events, runs_df):
    ev = events.groupby("tipus").agg(esemenyek=("recall", "size"), recall=("recall", "mean"),
                                     eszlelt_arany=("eszlelt", "mean"), interpolalt=("interpolalt", "mean"),
                                     hosszu_kieses=("hosszu_kieses", "mean"),
                                     nyers_hiba_rms_mm=("nyers_hiba_rms_mm", "median"),
                                     maradek_rms_mm=("maradek_rms_mm", "median"),
                                     maradek_rms_p90_mm=("maradek_rms_mm", lambda v: np.quantile(v, 0.9)))
    r = runs_df.groupby("tipus")[["uj_jeloles", "uj_jeloles_regioban"]].sum()
    ev["pontossag"] = r["uj_jeloles_regioban"] / r["uj_jeloles"]
    return ev.reindex([t for t in ERROR_TYPES if t in ev.index])


INDEXED_TABLES = ("atvitel_median", "atvitel_median_ep", "hiba_osszesites", "megorzott_tartomany",
                  "erosites_szakaszonkent")


def summarize(res):
    # az összesítő táblák hozzáadása a run_all eredményéhez
    res["atvitel_median"] = transfer_table(res["szinusz"])
    res["atvitel_median_ep"] = transfer_table(res["szinusz"], "megorzott_arany_ep")
    res["megorzott_tartomany"] = preserved_region(res["szinusz"])
    res["erosites_szakaszonkent"] = amplification_table(res["szinusz"])
    res["hiba_osszesites"] = error_summary(res["hiba_esemeny"], res["hiba_futas"])
    return res


def write_results(res, out_dir=OUT_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    for key, df in res.items():
        df.to_csv(out_dir / f"{key}.csv", index=key in INDEXED_TABLES, encoding="utf-8")


def noise_level_mm(noise_floor_csv=io.OUT_DIR / "noise" / "noise_floor.csv"):
    """A 2. fázis zajszintje (kvazistat, nyers 3D, medián a felvételeken és tengelyeken) a célpontokra [mm]."""
    if not noise_floor_csv.exists():
        return {}
    f = pd.read_csv(noise_floor_csv)
    q = f[(f["modszer"] == "kvazistat") & (f["adat"] == "nyers3d")]
    return {g: float(q[q["izulet"].isin(j)]["ertek"].median()) for g, j in TARGETS.items()}
