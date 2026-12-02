"""A kamera dőlésének becslése felvételenként, csoportcímke nélkül, és a váz visszaforgatása a talajhoz igazított
koordináta-rendszerbe.

A testtartás-jellemzők függőlegese a kamera −y tengelye (features.UP). Ha a kamera dől, az egyenesen álló,
a kamera felé forduló ember előre dőlőnek látszik, és járás közben a tájolással változó oldaldőlés (a szórás) is nő.

Jelölés: u = a valódi függőleges (felfelé) a kamera-tengelyekben (x jobbra, y lefelé, z előre), egységvektor.
    bólintás (pitch) [°] = atan2(−u_z, −u_y); + = a kamera lefelé néz (a szemből álló ember előre dőlőnek látszik)
    oldaldőlés (roll) [°] = atan2(u_x, −u_y); + = a valódi függőleges a kép jobb oldala felé dől
Dőlés nélkül u = (0, −1, 0), mindkét szög 0.

Három módszer (a csoportcímkét egyik sem használja):
    a) talajsík (ground_plane): a 2. és a 4. feladatban a sarok és a lábujjak helye a kamera-koordinátákban
       (kp3d + cam_t) azokon a képkockákon, ahol a láb áll (kis sebesség); RANSAC + legkisebb négyzetek; u = a sík
       normálisa.
    b) csípőpálya (hip_path): a 4. feladatban a cam_t (a váz origója, a talp magasságában) y-ja a z (és ha van elég
       oldalirányú kiterjedés, az x) függvényében, robusztus (Huber) illesztéssel.
    c) dőlés a tájolás függvényében (lean_vs_yaw): a törzs oldalra dőlése (a kamera függőlegeséhez mérve) a test
       bal irányának (L_x, L_z) függvényében; a valódi függőleges vízszintes vetülete az illesztett együttható:
       oldaldőlés ≈ β + u_x·L_x + u_z·L_z. A terv szerinti c) a 2. feladat; az 1. és a 4. feladat kiegészítő ellenőrzés.

Az a) és a b) a cam_t-re épül, ezért a nem kalibrált fókusztávolság ugyanúgy torzítja őket: ha a feltételezett fókusz
k-szorosa a valódinak, a becsült mélység k-szoros, az x és az y változatlan, így tan(becsült bólintás) =
tan(valódi) / k (az oldaldőlés nem torzul). A c) a kp3d tájolásából jön, ettől független (lásd focal_bias).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from . import features, io
from .cleaning import iter_clean
from .config import RANDOM_SEED, CleanConfig
from .skeleton import KP

# ------------------------------------------------------------------ paraméterek
GROUND_TASKS = ("2", "4")       # a) talajsík
PATH_TASKS = ("4",)             # b) csípőpálya
LEAN_TASKS = ("2",)             # c) a kért becslés feladata
LEAN_AUX_TASKS = ("1", "4")     # c) kiegészítő ellenőrzésként (az 1. feladatban egy teljes kört fordulnak)
CORRECT_TASKS = ("1", "2", "3", "4")    # ezekben forgatunk vissza (az 5. feladat és a sitting más kameraállás)
FOOT_POINTS = ("heel", "big_toe", "small_toe")
STANCE_SPEED = 0.50             # [m/s] a láb áll, ha a lábközép sebessége a kamera-koordinátákban ennél kisebb
RANSAC_ITER = 500
RANSAC_TOL = 0.03               # [m] a síktól legfeljebb ennyire lévő pont illeszkedik
MIN_STANCE_FRAMES = 100         # a) legalább ennyi (láb, képkocka) pár
MIN_INLIER = 0.5                # a) az illeszkedő pontok legkisebb aránya
CELL_M = 0.25                   # [m] a helyenkénti összevonás cellamérete (x, z)
MIN_CELL_POINTS = 5             # egy cella legalább ennyi pontból
MIN_CELLS = 6                   # a) a síkhoz legalább ennyi cella
MIN_Z_RANGE = 1.0               # [m] a bólintáshoz szükséges mélységi kiterjedés (a cellák terjedelme)
MIN_X_RANGE = 0.5               # [m] az oldaldőléshez szükséges oldalirányú kiterjedés (a cellák terjedelme)
MAX_SE_DEG = 1.0                # [°] megbízható, ha a blokk-bootstrap standard hibája legfeljebb ennyi
BLOCK_S = 1.0                   # [s] a bootstrap blokkhossza (a pontok időben korreláltak)
N_BOOT = 200
HUBER_K = 1.345
MIN_DIR_SD = 0.3                # c) a test bal irányának (L_x, illetve L_z) legkisebb szórása a felhasznált képkockákon
MIN_LEAN_S = 5.0                # c) legalább ennyi felhasznált másodperc
DIFF_FLAG_DEG = 2.0             # [°] ennél nagyobb eltérés két módszer között: jelöljük
METHODS = ("a", "b", "c")
ANGLES = ("bolintas", "oldaldoles")
UP = features.UP


# ------------------------------------------------------------------ szögek, forgatás
def angles_of(u):
    """(bólintás, oldaldőlés) [°] a függőleges u egységvektorából (lásd a modul fejlécét)."""
    u = np.asarray(u, float)
    return float(np.degrees(np.arctan2(-u[2], -u[1]))), float(np.degrees(np.arctan2(u[0], -u[1])))


def up_from(pitch_deg, roll_deg):
    """A függőleges egységvektora a bólintásból és az oldaldőlésből [°] (az angles_of inverze)."""
    u = np.array([np.tan(np.radians(roll_deg)), -1.0, -np.tan(np.radians(pitch_deg))])
    return u / np.linalg.norm(u)


def rotation_to_up(u):
    """Az a legkisebb forgatás (3 × 3), amely az u függőlegest a kamera −y tengelyébe (features.UP) viszi:
    R @ u = UP. A pontok forgatása: x @ R.T."""
    u = np.asarray(u, float) / np.linalg.norm(u)
    v = np.cross(u, UP)
    s, c = np.linalg.norm(v), float(u @ UP)
    if s < 1e-12:
        return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / s ** 2)


def rotate_rec(rec, R):
    """A tisztított felvétel (iter_clean kimenete) másolata a talajhoz igazított koordináta-rendszerben: a kp3d_clean
    és a cam_t_clean R-rel forgatva (a csonthosszak és a frame_ok nem változnak)."""
    out = dict(rec)
    out["kp3d_clean"] = np.asarray(rec["kp3d_clean"], float) @ R.T
    out["cam_t_clean"] = np.asarray(rec["cam_t_clean"], float) @ R.T
    if "kp_cam_clean" in out:
        out["kp_cam_clean"] = out["kp3d_clean"] + out["cam_t_clean"][:, None, :]
    return out


def focal_bias(pitch_deg, k):
    """A cam_t-re épülő (a, b) módszer becsült bólintása [°], ha a valódi bólintás pitch_deg, és a feltételezett
    fókusztávolság a valódi k-szorosa: a mélység k-szoros, ezért tan(becsült) = tan(valódi) / k."""
    return float(np.degrees(np.arctan(np.tan(np.radians(pitch_deg)) / k)))


# ------------------------------------------------------------------ illesztések
def _lstsq(A, y, w=None):
    if w is not None:
        sw = np.sqrt(w)
        A, y = A * sw[:, None], y * sw
    return np.linalg.lstsq(A, y, rcond=None)[0]


def huber_fit(A, y, k=HUBER_K, iters=30):
    """Robusztus lineáris illesztés (Huber, iteratívan újrasúlyozott legkisebb négyzetek; skála: MAD)."""
    co = _lstsq(A, y)
    for _ in range(iters):
        r = y - A @ co
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-12
        w = np.minimum(1.0, k * s / np.maximum(np.abs(r), 1e-12))
        new = _lstsq(A, y, w)
        if np.allclose(new, co, atol=1e-10):
            co = new
            break
        co = new
    return co


def block_se(frames, fps, fit, n_boot=N_BOOT, block_s=BLOCK_S, seed=RANDOM_SEED):
    """Blokk-bootstrap standard hiba: a sorokat a képkocka-sorszámuk szerinti block_s hosszú blokkokban húzzuk
    újra (visszatevéssel). fit(sorindexek) -> vektor. Visszaad: a vektor elemenkénti szórása (NaN, ha < 2 blokk)."""
    block = (np.asarray(frames) // max(int(round(block_s * fps)), 1)).astype(int)
    ids = np.unique(block)
    if len(ids) < 2:
        return None
    rows = {b: np.flatnonzero(block == b) for b in ids}
    rng = np.random.default_rng(seed)
    est = []
    for _ in range(n_boot):
        pick = np.concatenate([rows[b] for b in rng.choice(ids, len(ids))])
        try:
            est.append(fit(pick))
        except np.linalg.LinAlgError:
            continue
    est = np.asarray(est, float)
    return np.nanstd(est, axis=0) if len(est) > 1 else None


def _plane_angles(co):
    # y = a·x + b·z + c  ->  u ∝ (a, −1, b); bólintás = atan(−b), oldaldőlés = atan(a)
    return np.degrees(np.arctan(-co[1])), np.degrees(np.arctan(co[0]))


def _empty(prefix, why):
    return {f"{prefix}_bolintas_fok": np.nan, f"{prefix}_oldaldoles_fok": np.nan, f"{prefix}_bolintas_se": np.nan,
            f"{prefix}_oldaldoles_se": np.nan, f"{prefix}_bolintas_ok": False, f"{prefix}_oldaldoles_ok": False,
            f"{prefix}_megjegyzes": why}


def _used(rec):
    return features.Context(rec, CleanConfig(), "kinematikai").used


# ------------------------------------------------------------------ a) talajsík
def stance_points(rec, speed=STANCE_SPEED):
    """Az álló láb helye a kamera-koordinátákban: (lábközéppontok (N, 3), képkocka-sorszám (N,)). A lábközép a sarok
    és a két lábujj átlaga (a három pont külön a lábfej saját dőlését is mérné). Áll a láb, ha a lábközép sebessége
    < speed; csak a felhasznált képkockákon."""
    kp = np.asarray(rec["kp3d_clean"], float)
    P = kp + np.asarray(rec["cam_t_clean"], float)[:, None, :]
    used, fps = _used(rec), float(rec["fps"])
    pts, frames = [], []
    for side in ("left", "right"):
        centre = P[:, [KP[f"{side}_{p}"] for p in FOOT_POINTS]].mean(axis=1)
        v = np.linalg.norm(np.gradient(centre, axis=0), axis=1) * fps
        m = np.flatnonzero(used & (v < speed))
        pts.append(centre[m])
        frames.append(m)
    return np.concatenate(pts), np.concatenate(frames)


def cell_medians(P, size=CELL_M, min_points=MIN_CELL_POINTS):
    """A pontok helyenkénti összevonása: size × size méteres (x, z) cellánként a pontok mediánja, a legalább
    min_points pontot tartalmazó cellákban. Így minden hely egyforma súlyú, akármeddig állt ott az alany (különben
    egy hosszú egy helyben állás uralná az illesztést). Visszaad: (C, 3)."""
    if not len(P):
        return np.zeros((0, 3))
    key = np.floor(P[:, [0, 2]] / size).astype(np.int64)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = np.asarray(inv).ravel()
    return np.array([np.median(P[inv == k], axis=0) for k in np.flatnonzero(cnt >= min_points)]).reshape(-1, 3)


def _cell_range(C, axis):
    return float(np.ptp(C[:, axis])) if len(C) else 0.0


def ransac_plane(P, tol=RANSAC_TOL, iters=RANSAC_ITER, seed=RANDOM_SEED):
    """RANSAC-síkillesztés: 3 véletlen pont síkja, a legtöbb (tol-on belüli) illeszkedő ponttal; visszaad: bool maszk."""
    rng = np.random.default_rng(seed)
    best, best_n = np.zeros(len(P), bool), -1
    for _ in range(iters):
        p = P[rng.choice(len(P), 3, replace=False)]
        nrm = np.cross(p[1] - p[0], p[2] - p[0])
        ln = np.linalg.norm(nrm)
        if ln < 1e-9:
            continue
        nrm /= ln
        if abs(nrm[1]) < 0.7:           # a talaj a kamera-tengelyekben közel vízszintes (45°-nál jobban nem dőlhet)
            continue
        inl = np.abs((P - p[0]) @ nrm) < tol
        if inl.sum() > best_n:
            best, best_n = inl, int(inl.sum())
    return best


def ground_plane(rec):
    """a) A talajsík dőlése egy felvételből. Az álló láb helyei → RANSAC (a kiugrók elhagyása) → az illeszkedő
    pontok helyenkénti (cellánkénti) mediánja → a sík: y = a·x + b·z + c a cellákon (legkisebb négyzetek).
    A kamera magassága a sík fölött: c / √(1 + a² + b²)."""
    P, frames = stance_points(rec)
    n = len(P)
    out = _empty("a", "")
    out.update({"a_allo_kepkocka": n, "a_illeszkedo_arany": np.nan, "a_cella": 0, "a_maradek_cm": np.nan,
                "a_z_terjedelem_m": np.nan, "a_x_terjedelem_m": np.nan, "a_kamera_magassag_m": np.nan})
    if n < MIN_STANCE_FRAMES:
        out["a_megjegyzes"] = f"kevés álló lábpont ({n} < {MIN_STANCE_FRAMES})"
        return out
    inl = ransac_plane(P)
    Q, fq = P[inl], frames[inl]

    def fit(rows):
        C = cell_medians(Q[rows])
        if len(C) < MIN_CELLS:
            return None, C
        return _lstsq(np.c_[C[:, 0], C[:, 2], np.ones(len(C))], C[:, 1]), C

    co, C = fit(np.arange(len(Q)))
    out["a_cella"], out["a_illeszkedo_arany"] = len(C), float(inl.mean())
    if co is None:
        out["a_megjegyzes"] = f"kevés hely ({len(C)} cella < {MIN_CELLS})"
        return out
    pitch, roll = _plane_angles(co)

    def boot(rows):
        c, _ = fit(rows)
        return (np.nan, np.nan) if c is None else _plane_angles(c)

    se = block_se(fq, rec["fps"], boot)
    se = (np.nan, np.nan) if se is None else se
    zr, xr, ratio = _cell_range(C, 2), _cell_range(C, 0), float(inl.mean())
    base = ratio >= MIN_INLIER
    res = C[:, 1] - np.c_[C[:, 0], C[:, 2], np.ones(len(C))] @ co
    out.update({"a_bolintas_fok": pitch, "a_oldaldoles_fok": roll, "a_bolintas_se": se[0], "a_oldaldoles_se": se[1],
                "a_maradek_cm": 100 * float(np.std(res)), "a_z_terjedelem_m": zr, "a_x_terjedelem_m": xr,
                "a_kamera_magassag_m": float(co[2] / np.sqrt(1 + co[0] ** 2 + co[1] ** 2)),
                "a_bolintas_ok": bool(base and zr >= MIN_Z_RANGE and se[0] <= MAX_SE_DEG),
                "a_oldaldoles_ok": bool(base and xr >= MIN_X_RANGE and se[1] <= MAX_SE_DEG)})
    why = []
    if not base:
        why.append(f"kevés illeszkedő pont ({ratio:.0%})")
    if zr < MIN_Z_RANGE:
        why.append(f"kis mélységi kiterjedés ({zr:.2f} m)")
    if xr < MIN_X_RANGE:
        why.append(f"kis oldalirányú kiterjedés ({xr:.2f} m)")
    out["a_megjegyzes"] = "; ".join(why)
    return out


# ------------------------------------------------------------------ b) csípőpálya
def hip_path(rec):
    """b) A váz origójának (cam_t; a csípőközép alatt, a talp magasságában) pályája: y a z függvényében, Huber-
    illesztéssel. Ha az oldalirányú kiterjedés legalább MIN_X_RANGE, az x is bekerül (y = a·x + b·z + c), és az
    oldaldőlés is becsülhető; különben csak a bólintás (y = b·z + c)."""
    used = _used(rec)
    c = np.asarray(rec["cam_t_clean"], float)[used]
    fr = np.flatnonzero(used)
    out = _empty("b", "")
    out.update({"b_z_terjedelem_m": np.nan, "b_x_terjedelem_m": np.nan, "b_maradek_cm": np.nan})
    if len(c) < MIN_STANCE_FRAMES:
        out["b_megjegyzes"] = "kevés felhasznált képkocka"
        return out
    cells = cell_medians(c)
    zr, xr = _cell_range(cells, 2), _cell_range(cells, 0)
    with_x = xr >= MIN_X_RANGE
    A = np.c_[c[:, 0], c[:, 2], np.ones(len(c))] if with_x else np.c_[c[:, 2], np.ones(len(c))]

    def fit(rows):
        co = huber_fit(A[rows], c[rows, 1])
        return _plane_angles(co) if with_x else (np.degrees(np.arctan(-co[0])), np.nan)

    pitch, roll = fit(np.arange(len(c)))
    se = block_se(fr, rec["fps"], fit)
    se = (np.nan, np.nan) if se is None else se
    co = huber_fit(A, c[:, 1])
    out.update({"b_bolintas_fok": float(pitch), "b_oldaldoles_fok": float(roll), "b_bolintas_se": se[0],
                "b_oldaldoles_se": se[1] if with_x else np.nan, "b_z_terjedelem_m": zr, "b_x_terjedelem_m": xr,
                "b_maradek_cm": 100 * float(np.std(c[:, 1] - A @ co)),
                "b_bolintas_ok": bool(zr >= MIN_Z_RANGE and se[0] <= MAX_SE_DEG),
                "b_oldaldoles_ok": bool(with_x and se[1] <= MAX_SE_DEG),
                "b_megjegyzes": "" if zr >= MIN_Z_RANGE else f"kis mélységi kiterjedés ({zr:.2f} m)"})
    return out


# ------------------------------------------------------------------ c) dőlés a tájolás függvényében
def lean_vs_yaw(rec, prefix="c"):
    """c) A törzs oldalra dőlése (a kamera függőlegeséhez mérve, features 'torzs_oldal') a test vízszintes bal
    irányának (L_x, L_z) függvényében, Huber-illesztéssel: oldaldőlés [rad] = β + u_x·L_x + u_z·L_z. A β a testhez
    kötött (tájolástól független) oldaldőlés; (u_x, u_z) a valódi függőleges vízszintes vetülete."""
    ctx = features.Context(rec, CleanConfig(), "kinematikai")
    out = _empty(prefix, "")
    out.update({f"{prefix}_masodperc": float(ctx.seconds), f"{prefix}_lx_szoras": np.nan, f"{prefix}_lz_szoras": np.nan,
                f"{prefix}_test_oldaldoles_fok": np.nan})
    if ctx.seconds < MIN_LEAN_S:
        out[f"{prefix}_megjegyzes"] = f"kevés felhasznált adat ({ctx.seconds:.1f} s)"
        return out
    s = np.radians(features._posture_series(ctx, "torzs_oldal"))[ctx.used]
    Lh = ctx.horizontal_frame()[0][ctx.used]
    A = np.c_[np.ones(len(s)), Lh[:, 0], Lh[:, 2]]

    def fit(rows):
        co = huber_fit(A[rows], s[rows])
        return np.degrees(np.arcsin(np.clip(-co[2], -1, 1))), np.degrees(np.arcsin(np.clip(co[1], -1, 1)))

    pitch, roll = fit(np.arange(len(s)))
    se = block_se(np.flatnonzero(ctx.used), rec["fps"], fit)
    se = (np.nan, np.nan) if se is None else se
    sx, sz = float(np.std(Lh[:, 0])), float(np.std(Lh[:, 2]))
    out.update({f"{prefix}_bolintas_fok": float(pitch), f"{prefix}_oldaldoles_fok": float(roll),
                f"{prefix}_bolintas_se": se[0], f"{prefix}_oldaldoles_se": se[1],
                f"{prefix}_lx_szoras": sx, f"{prefix}_lz_szoras": sz,
                f"{prefix}_test_oldaldoles_fok": float(np.degrees(huber_fit(A, s)[0])),
                f"{prefix}_bolintas_ok": bool(sz >= MIN_DIR_SD and se[0] <= MAX_SE_DEG),
                f"{prefix}_oldaldoles_ok": bool(sx >= MIN_DIR_SD and se[1] <= MAX_SE_DEG)})
    why = []
    if sz < MIN_DIR_SD:
        why.append(f"nincs elég oldalnézet (L_z szórása {sz:.2f})")
    if sx < MIN_DIR_SD:
        why.append(f"nincs elég szemből/háttal nézet (L_x szórása {sx:.2f})")
    out[f"{prefix}_megjegyzes"] = "; ".join(why)
    return out


# ------------------------------------------------------------------ felvételenkénti és alanyonkénti tábla
def estimate_recording(rec):
    """Egy tisztított felvétel (kinematikai ág) mindhárom becslése egy sorban. A csoportcímke nem szerepel."""
    name = rec["name"]
    subject, task, _ = io.parse_name(name)
    img = rec.get("img_size")
    used = _used(rec)
    hip = (np.asarray(rec["kp3d_clean"], float)[:, [KP["left_hip"], KP["right_hip"]]].mean(axis=1)
           + np.asarray(rec["cam_t_clean"], float))[used]
    row = {"felvetel": name, "alany": subject, "feladat": task,
           "felbontas": f"{int(img[0])}x{int(img[1])}" if img is not None else "",
           "felhasznalt_s": float(used.sum() / rec["fps"]),
           # a csípőközép látósugarának szöge az optikai tengely alatt (+ = a kép alsó felében) és a távolsága
           "csipo_sugar_fok": float(np.degrees(np.median(np.arctan2(hip[:, 1], hip[:, 2])))) if len(hip) else np.nan,
           "csipo_z_m": float(np.median(hip[:, 2])) if len(hip) else np.nan}
    row.update(ground_plane(rec) if task in GROUND_TASKS else _empty("a", "nem ebben a feladatban"))
    row.update(hip_path(rec) if task in PATH_TASKS else _empty("b", "nem ebben a feladatban"))
    row.update(lean_vs_yaw(rec) if task in LEAN_TASKS + LEAN_AUX_TASKS else _empty("c", "nem ebben a feladatban"))
    return row


def recording_table(names=None, data_dir=io.DATA_DIR, cfg=None, fps_info=None, log=None):
    """A dőlésbecslések felvételenként (az 1–4. feladat; a kinematikai ág tisztított adatán)."""
    names = names or [n for n in io.list_recordings(data_dir) if io.task_of(n) in CORRECT_TASKS]
    cfg = cfg or CleanConfig.from_json(features.BRANCH_CONFIGS["kinematikai"])
    rows = []
    for rec in iter_clean(names, data_dir, cfg, fps_info):
        rows.append(estimate_recording(rec))
        if log:
            log(rec["name"])
    return pd.DataFrame(rows)


def _combine(values, ses):
    """Megbízható becslések összevonása: a standard hibák négyzetének reciprokával súlyozott átlag (a súly felső
    korlátja: SE ≥ 0,2°, hogy egyetlen felvétel ne uralja). Visszaad: (érték, darab)."""
    values, ses = np.asarray(values, float), np.maximum(np.asarray(ses, float), 0.2)
    if not len(values):
        return np.nan, 0
    w = 1 / ses ** 2
    return float(np.sum(w * values) / np.sum(w)), len(values)


# melyik felvételekből jön az alanyszintű becslés módszerenként (prefix a felvételtáblában, feladatok)
SUBJECT_SOURCES = {"a": ("a", ("4",)), "b": ("b", PATH_TASKS), "c": ("c", LEAN_TASKS),
                   "a2": ("a", ("2",)), "c1": ("c", ("1",)), "c4": ("c", ("4",))}
MIN_CALIB = 5                   # a c) eltolásának becsléséhez legalább ennyi alany, akinél az a) és a c) is megbízható
VARIANTS = {"talaj": "talajhoz igazítva: a talajsík, ahol megbízható; különben a b) és az eltolással a talaj "
                     "skálájára hozott c) átlaga",
            "test": "a váz saját tájolásfüggése szerint: a c), ahol megbízható; különben a talaj-változat szöge "
                    "+ a c) és az a) közti eltolás (csak a bólintásban tér el a talaj-változattól)"}


def subject_estimates(recs):
    """Alanyonként a módszerek becslése (bólintás és oldaldőlés külön): módszerenként az alany megbízható
    felvételeinek súlyozott átlaga (SUBJECT_SOURCES): a) talajsík a 4. feladatból, b) csípőpálya a 4. feladatból,
    c) dőlés–tájolás a 2. feladatból; a2 (talajsík a 2. feladatból), c1 és c4 (dőlés–tájolás az 1. és a 4.
    feladatból) csak ellenőrzés. + a kamera magassága a talaj fölött (a 4. feladat talajsíkjából)."""
    rows = []
    for subject, d in recs.groupby("alany", sort=False):
        row = {"alany": subject}
        for key, (prefix, tasks) in SUBJECT_SOURCES.items():
            dd = d[d["feladat"].isin(tasks)]
            for ang in ANGLES:
                ok = dd[dd[f"{prefix}_{ang}_ok"].astype(bool)]
                row[f"{key}_{ang}_fok"], row[f"{key}_{ang}_n"] = _combine(ok[f"{prefix}_{ang}_fok"], ok[f"{prefix}_{ang}_se"])
        h = d.loc[d["feladat"].isin(SUBJECT_SOURCES["a"][1]), "a_kamera_magassag_m"].dropna()
        row["kamera_magassag_m"] = float(h.median()) if len(h) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def c_offset(est):
    """A c) módszer rendszeres eltolása az a)-hoz képest szögenként [°]: a (c − a) mediánja azokon az alanyokon,
    akiknél mindkettő megbízható (csoportcímke nélkül). MIN_CALIB-nál kevesebb alanynál 0.
    A két módszer más skálán mér (az a) a cam_t geometriájából, a c) a kp3d tájolásából; lásd a modul fejlécét),
    ezért pótlásként csak az eltolás levonása után keverhetők."""
    out = {}
    for ang in ANGLES:
        d = (est[f"c_{ang}_fok"] - est[f"a_{ang}_fok"]).dropna()
        out[ang] = float(d.median()) if len(d) >= MIN_CALIB else 0.0
    return out


def subject_table(recs):
    """Alanyonként a három módszer becslése, az eltérések jelölése és a korrekció szögei.

    'elter_*': az a) és a b), illetve az eltolással (c_offset) a talaj skálájára hozott c) és az a) / b) között
    DIFF_FLAG_DEG-nél nagyobb az eltérés (a c) nyers, rendszeres eltolását külön közöljük: 'c_eltolas_*').
    A korrekció szögei két, előre rögzített változatban (VARIANTS):
      korr_*  ('talaj', a fő változat): az a), ha megbízható; különben a megbízható b) és (c − eltolás) átlaga; ha
              egyik sincs: 0 (nincs korrekció), a forrás 'nincs';
      korrc_bolintas ('test'): a c), ha megbízható; különben a talaj-változat szöge + eltolás. Az oldaldőlés a két
              változatban azonos (a c) oldaldőlése ritkán megbízható, és a járás útvonala is befolyásolja)."""
    est = subject_estimates(recs)
    off = c_offset(est)
    rows = []
    for row in est.to_dict("records"):
        for ang in ANGLES:
            row[f"c_eltolas_{ang}_fok"] = off[ang]
            e = {m: row[f"{m}_{ang}_fok"] for m in METHODS if np.isfinite(row[f"{m}_{ang}_fok"])}
            if "c" in e:
                e["c"] = e["c"] - off[ang]              # a talaj skáláján
            diffs = {f"{p}-{q}": e[p] - e[q] for p in e for q in e if p < q}
            row[f"legnagyobb_elteres_{ang}_fok"] = max((abs(v) for v in diffs.values()), default=np.nan)
            row[f"elter_{ang}"] = "; ".join(f"{k}: {v:+.1f}°" for k, v in diffs.items() if abs(v) > DIFF_FLAG_DEG)
            if "a" in e:
                row[f"korr_{ang}_fok"], row[f"korr_{ang}_forras"] = e["a"], "a"
            elif "b" in e or "c" in e:
                use = [m for m in ("b", "c") if m in e]
                row[f"korr_{ang}_fok"], row[f"korr_{ang}_forras"] = float(np.mean([e[m] for m in use])), "+".join(use)
            else:
                row[f"korr_{ang}_fok"], row[f"korr_{ang}_forras"] = 0.0, "nincs"
        if np.isfinite(row["c_bolintas_fok"]):
            row["korrc_bolintas_fok"], row["korrc_bolintas_forras"] = row["c_bolintas_fok"], "c"
        elif row["korr_bolintas_forras"] != "nincs":
            row["korrc_bolintas_fok"] = row["korr_bolintas_fok"] + off["bolintas"]
            row["korrc_bolintas_forras"] = row["korr_bolintas_forras"] + " + eltolás"
        else:
            row["korrc_bolintas_fok"], row["korrc_bolintas_forras"] = 0.0, "nincs"
        rows.append(row)
    return pd.DataFrame(rows)


def method_agreement(subj, pairs=(("a", "b"), ("a", "c"), ("b", "c"), ("a", "a2"), ("c", "c1"), ("c", "c4"), ("a", "c1"),
                                  ("a", "c4"))):
    """A módszerek egyezése az alanyok között (csoportcímke nélkül): n, Pearson-r, a különbség (első − második)
    átlaga és szórása, a második az elsőre illesztett egyenes meredeksége (origón át nem kényszerítve), és az
    átlagos abszolút eltérés."""
    rows = []
    for ang in ANGLES:
        for p, q in pairs:
            x, y = subj[f"{p}_{ang}_fok"], subj[f"{q}_{ang}_fok"]
            m = x.notna() & y.notna()
            x, y = x[m].to_numpy(), y[m].to_numpy()
            row = {"szog": ang, "elso": p, "masodik": q, "n": int(m.sum())}
            if len(x) >= 3:
                slope, icpt = np.polyfit(x, y, 1)
                row.update({"r": float(np.corrcoef(x, y)[0, 1]), "kulonbseg_atlag": float(np.mean(x - y)),
                            "kulonbseg_szoras": float(np.std(x - y, ddof=1)), "meredekseg": float(slope),
                            "tengelymetszet": float(icpt), "atlagos_abs_elteres": float(np.mean(np.abs(x - y))),
                            "elso_atlag": float(x.mean()), "elso_szoras": float(x.std(ddof=1)),
                            "masodik_atlag": float(y.mean()), "masodik_szoras": float(y.std(ddof=1))})
            rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ korrekció: jellemzők a talajhoz igazítva
def subject_rotations(subj, variant="talaj"):
    """{alany: R} a korrekció szögeiből (subject_table 'korr_*', a 'test' változatban a bólintás 'korrc_*');
    R @ u = UP."""
    if variant not in VARIANTS:
        raise ValueError(f"ismeretlen változat: {variant}")
    pitch = "korr_bolintas_fok" if variant == "talaj" else "korrc_bolintas_fok"
    return {r["alany"]: rotation_to_up(up_from(r[pitch], r["korr_oldaldoles_fok"])) for r in subj.to_dict("records")}


def corrected_features(rotation_sets, names=None, data_dir=io.DATA_DIR, configs=None, fps_info=None, pairs=None,
                       only_branch=False, log=None):
    """A jellemzők újraszámolása forgatott koordinátákban. rotation_sets: {változat: {alany: R}}; minden felvételt
    ágonként egyszer tisztítunk, és változatonként a tisztított vázat és a cam_t-t az alany forgatásával elforgatva
    számoljuk a jellemzőket (features.recording_features). Csak a CORRECT_TASKS feladatai; akinek nincs forgatása,
    annál az egységmátrix. only_branch=False: mindkét ágon minden jellemző (a finom ági értékek az É5-höz kellenek).
    Visszaad: {változat: tidy tábla, mint a features.csv}."""
    names = names or [n for n in io.list_recordings(data_dir) if io.task_of(n) in CORRECT_TASKS]
    configs = configs or {b: CleanConfig.from_json(p) for b, p in features.BRANCH_CONFIGS.items()}
    pair_of = io.pair_of_subject(pairs if pairs is not None else io.load_pairs())
    rows = {v: [] for v in rotation_sets}
    for branch, cfg in configs.items():
        for rec in iter_clean(names, data_dir, cfg, fps_info):
            subject = io.subject_of(rec["name"])
            for v, rotations in rotation_sets.items():
                r, _ = features.recording_features(rotate_rec(rec, rotations.get(subject, np.eye(3))), cfg, branch,
                                                   pair_of.get(subject, ""), only_branch=only_branch)
                rows[v] += r
            if log:
                log(f"{branch}: {rec['name']}")
    return {v: pd.DataFrame(r) for v, r in rows.items()}


def replace_features(feat, corrected, which, branch="kinematikai"):
    """A features-tábla másolata, amelyben a 'which' (jellemző, ízületcsoport) párok sorai a korrigált értékre
    cserélődnek (felvétel, jellemző, ízületcsoport és ág szerint illesztve); which=None: minden, a korrigált táblában
    szereplő sor. A többi sor változatlan. Visszaad: (tábla, a kicserélt sorok száma)."""
    key = ["felvetel", "jellemzo", "izuletcsoport"]
    c = corrected[corrected["ag"] == branch]
    if which is not None:
        keep = pd.MultiIndex.from_frame(c[["jellemzo", "izuletcsoport"]]).isin(list(which))
        c = c[keep]
    c = c.set_index(key)[["ertek", "felhasznalt_s", "keves_adat", "nan_ok"]]
    out = feat.copy()
    hit = (out["ag"] == branch) if "ag" in out else pd.Series(True, index=out.index)
    idx = pd.MultiIndex.from_frame(out[key])
    hit &= idx.isin(c.index)
    new = c.loc[idx[hit.to_numpy()]]
    for col in ("ertek", "felhasznalt_s", "keves_adat", "nan_ok"):
        out.loc[hit, col] = new[col].to_numpy()
    return out, int(hit.sum())


def rotate_clean_dir(src, dst, rotations, tasks=CORRECT_TASKS):
    """A mentett tisztított felvételek (clean_all.py .npz-i) másolata a talajhoz igazított koordinátákban (a
    keypoints_3d és a cam_t forgatva, minden más változatlan) – a neurális háló bemenetéhez."""
    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in sorted(src.glob("*.npz")):
        if not io.is_known_name(p.stem) or io.task_of(p.stem) not in tasks:
            continue
        with np.load(p) as d:
            arrays = {k: d[k] for k in d.files}
        R = rotations.get(io.subject_of(p.stem), np.eye(3))
        arrays["keypoints_3d"] = (arrays["keypoints_3d"].astype(float) @ R.T).astype(np.float32)
        arrays["cam_t"] = (arrays["cam_t"].astype(float) @ R.T).astype(np.float32)
        np.savez_compressed(dst / p.name, **arrays)
        n += 1
    return n
