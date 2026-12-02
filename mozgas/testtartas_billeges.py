"""Testtartás a test saját koordináta-rendszerében, billegés a járásos felvételeken.

Kimenet: outputs/testtartas_billeges/.

A1 – testtartás (3. feladat; ellenőrzés: az 1. feladat nyugvó szakaszai): a törzs szöge a láb (csípőközép →
bokaközép) és a comb tengelyéhez a szagittális és a frontális síkban, ahol az oldalirányt a medence bal–jobb tengelye
adja; a fej (nyak → fülközép, illetve nyak → orr) a törzs-rendszer szagittális síkjában. Két szegmens egymáshoz
viszonyított szöge, ezért a kamera állására (a koordináta-rendszer állandó forgatására) érzéketlen.

A2 – billegés és járás (2., 4. feladat), csak az egyenes járásszakaszokon (features.straight_mask, knee_gait),
lépésciklusonként: a törzs oldalhajlása a medencéhez képest (csúcstól csúcsig), a csípőközép oldalkitérése a haladási
irányra merőlegesen a talajhoz igazított vízszintes síkban (az alany talaj-változatú függőlegese, kamera.py, 68.),
lépésciklus-idő és haladási sebesség. Azonos adatmennyiség: páronként K = min(lépésciklusok), sok véletlen húzás.
"""
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import bias, io
from . import features as F
from . import reliability as R
from .cleaning import iter_clean
from .config import RANDOM_SEED, CleanConfig
from .kamera import rotate_rec, rotation_to_up, up_from
from .skeleton import HIP_MID, KP

JELOLES = "testtartás kamerafüggetlenül, billegés járás közben"
OUT_DIR = io.OUT_DIR / "testtartas_billeges"
GROUND_FILE = io.OUT_DIR / "kamera" / "doles_alany.csv"
ALANYOK_FILE = io.OUT_DIR / "intake" / "alanyok.csv"       # ÉRZÉKENY (a kevert modell kovariánsai)

MIN_STRIDES = 3          # ennél kevesebb lépésciklusnál a billegés- és járásjellemző NaN
N_DRAWS = 200            # az azonos adatmennyiségű változat véletlen húzásai
REST_MIN_S = 0.5         # [s] az 1. feladat nyugvó szakaszának legkisebb hossza
REST_SPEED_CM_S = 20.0   # [cm/s] nyugvó: a 2 Hz-re simított átlagsebesség ez alatt
REST_CUTOFF_HZ = 2.0
CYCLE_S = (0.6, 2.5)     # [s] egy lépésciklus (kettős lépés) ideje
CYCLE_MIN_ANKLE_M = 0.20  # [m] a bokák előre irányú különbségének terjedelme a ciklusban legalább ennyi (valódi lépés)
MIN_RUN_S = 0.6          # [s] a ciklusokat legalább ilyen hosszú egyenes szakaszon keressük
MAX_HEADING_DEG = 30.0   # [°] a csípő oldalkitérése csak ott, ahol a haladás az optikai tengelytől legfeljebb ennyire tér
POOLED = "2+4"           # a két járásos feladat összevont ciklusai (az elsődleges A2-egység; 79.)
CAMERA_RHO_MAX = 0.3     # a kamerafüggetlenségi próba küszöbe (|ρ| a becsült kameradőléssel)
ROT_N, ROT_MAX_DEG, ROT_TOL = 3, 10.0, 0.01
POSTURE_TASK, CHECK_TASK, GAIT_TASKS = "3", "1", ("2", "4")
REGISTRY = []


def tb_feature(name, group, unit, tasks, parts, ground=False, test=True):
    """Jellemző a saját nyilvántartásban (a features.FEATURES és a features.csv változatlan). ground: a talajhoz
    igazított rendszerben mér (csak a függőleges körüli forgatásra invariáns); test=False: csak leíró."""
    def deco(func):
        func.ground, func.test = ground, test
        REGISTRY.append(F.Feature(name, group, unit, tasks, "kinematikai", tuple(parts), func, 0.0))
        return func
    return deco


# ------------------------------------------------------------------ a talajhoz igazított függőleges
_GROUND_UP = None


def set_ground_up(mapping):
    """{alany: a valódi függőleges egységvektora a kamera-tengelyekben}; None: a kamera-becslésből töltődik be."""
    global _GROUND_UP
    _GROUND_UP = None if mapping is None else {k: np.asarray(v, float) for k, v in mapping.items()}


def ground_up_table(path=GROUND_FILE):
    """{alany: u} a kamera talaj-változatú korrekciós szögeiből (korr_bolintas_fok, korr_oldaldoles_fok)."""
    d = pd.read_csv(path)
    return {r.alany: up_from(r.korr_bolintas_fok, r.korr_oldaldoles_fok) for r in d.itertuples()
            if np.isfinite(r.korr_bolintas_fok) and np.isfinite(r.korr_oldaldoles_fok)}


def ground_up(subject):
    global _GROUND_UP
    if _GROUND_UP is None:
        _GROUND_UP = ground_up_table() if GROUND_FILE.exists() else {}
    return _GROUND_UP.get(subject)


# ------------------------------------------------------------------ geometria
def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _perp(v, axis):
    return v - np.sum(v * axis, axis=-1, keepdims=True) * axis


def pelvis_axis(ctx):
    """A medence bal–jobb tengelye (bal csípő − jobb csípő), egységvektor képkockánként."""
    return ctx.cached("tb_Lp", lambda: _unit(ctx.kp[:, KP["left_hip"]] - ctx.kp[:, KP["right_hip"]]))


def _trunk(ctx):
    return ctx.kp[:, KP["neck"]] - ctx.kp[:, HIP_MID]


def _ankle_mid(ctx):
    return (ctx.kp[:, KP["left_ankle"]] + ctx.kp[:, KP["right_ankle"]]) / 2


def _segment_angles(ctx, up_vec):
    """(szagittális, frontális) szög [°] a törzs és a szegmens „felfelé” iránya (up_vec, a medence tengelyére
    merőleges részével) között: szagittális = atan2(T·F, T·U), frontális = atan2(T·L, T·U); U = up_vec ⟂ L_p,
    F = L_p × U."""
    L = pelvis_axis(ctx)
    U = _unit(_perp(up_vec, L))
    Fw = np.cross(L, U)
    T = _trunk(ctx)
    tu = np.sum(T * U, -1)
    return (np.degrees(np.arctan2(np.sum(T * Fw, -1), tu)), np.degrees(np.arctan2(np.sum(T * L, -1), tu)))


POSTURE_KINDS = ("torzs_lab_szag", "torzs_comb_szag", "torzs_lab_front", "torzs_comb_front", "fej_ful", "fej_orr")


def posture_series(ctx, kind):
    """A testtartás-szögek képkockánként [°] (POSTURE_KINDS; lásd a modul fejlécét és a jellemzők leírását)."""
    def make():
        if kind.startswith("torzs_lab"):
            sag, front = _segment_angles(ctx, ctx.kp[:, HIP_MID] - _ankle_mid(ctx))
            return sag if kind.endswith("szag") else front
        if kind.startswith("torzs_comb"):
            per = [_segment_angles(ctx, ctx.kp[:, KP[f"{s}_hip"]] - ctx.kp[:, KP[f"{s}_knee"]])
                   for s in ("left", "right")]
            k = 0 if kind.endswith("szag") else 1
            return (per[0][k] + per[1][k]) / 2
        L, U, Fw = ctx.trunk_frame()
        tip = (ctx.kp[:, KP["left_ear"]] + ctx.kp[:, KP["right_ear"]]) / 2 if kind == "fej_ful" else \
            ctx.kp[:, KP["nose"]]
        H = tip - ctx.kp[:, KP["neck"]]
        return np.degrees(np.arctan2(np.sum(H * Fw, -1), np.sum(H * U, -1)))
    return ctx.cached(("tb_post", kind), make)


REST_POINTS = [KP[n] for p in ("törzs", "fej", "bal láb", "jobb láb") for n in F.PARTS[p]]


def rest_mask(ctx):
    """Nyugvó képkockák: a törzs, a fej és a lábak pontjainak (a karok nélkül) átlagos sebessége a medencéhez
    képest, szakaszonként REST_CUTOFF_HZ-re simítva, REST_SPEED_CM_S alatt, legalább REST_MIN_S hosszan, a
    felhasznált szakaszokon belül (a zajmodell küszöbével az 1. feladat 95%-ában nem volt nyugvó szakasz)."""
    def make():
        from .smoothing import lowpass
        v = ctx.point_speed(REST_POINTS).mean(axis=1)
        out = np.zeros(len(v), bool)
        for a, b in ctx.segs:
            vv = v[a:b]
            if b - a > 3 * ctx.fps / REST_CUTOFF_HZ:
                vv = lowpass(vv, REST_CUTOFF_HZ, ctx.fps)
            for s, e in F.runs(vv < REST_SPEED_CM_S):
                if e - s >= REST_MIN_S * ctx.fps:
                    out[a + s:a + e] = True
        return out
    return ctx.cached("tb_rest", make)


def posture_mask(ctx):
    return rest_mask(ctx) if ctx.task == CHECK_TASK else ctx.used


def _posture_feature(name, kind, part, text):
    def func(ctx, part_):
        m = posture_mask(ctx)
        if not m.any():
            return F._nan(0.0, "nincs nyugvó szakasz" if ctx.task == CHECK_TASK else "nincs felhasznált adat")
        x = posture_series(ctx, kind)[m]
        x = x[np.isfinite(x)]
        return (float(np.median(x)) if len(x) else np.nan), m.sum() / ctx.fps
    func.__doc__ = (f"{text} [°]; a 3. feladatban a felhasznált képkockák mediánja, az 1. feladatban a nyugvó "
                    "szakaszoké (rest_mask). Két szegmens egymáshoz viszonyított szöge: a kamera állására érzéketlen.")
    func.__name__ = name
    return tb_feature(name, "testtartas", "°", "allo_helyben", (part,))(func)


for _n, _k, _p, _t in (
        ("torzs_lab_szagittalis_fok", "torzs_lab_szag", "törzs", "A törzs (csípőközép → nyak) szöge a láb tengelyéhez "
         "(csípőközép − bokaközép) képest a szagittális síkban (a medence bal–jobb tengelyére merőleges); + = előre"),
        ("torzs_comb_szagittalis_fok", "torzs_comb_szag", "törzs", "A törzs szöge a combhoz (csípő − térd) képest a "
         "szagittális síkban, oldalanként, a két oldal átlaga; + = előre"),
        ("torzs_lab_frontalis_fok", "torzs_lab_front", "törzs", "A törzs szöge a láb tengelyéhez képest a frontális "
         "síkban; + = a test bal oldala felé"),
        ("torzs_comb_frontalis_fok", "torzs_comb_front", "törzs", "A törzs szöge a combhoz képest a frontális síkban, a "
         "két oldal átlaga; + = bal felé"),
        ("fej_torzs_szagittalis_ful_fok", "fej_ful", "fej", "A fej (nyak → fülközép) szöge a törzs tengelyéhez a "
         "törzs-rendszer (features.trunk_frame) szagittális síkjában; + = előre hajlik"),
        ("fej_torzs_szagittalis_orr_fok", "fej_orr", "fej", "A nyak → orr irány szöge a törzs tengelyéhez a "
         "törzs-rendszer szagittális síkjában; + = előre")):
    _posture_feature(_n, _k, _p, _t)


# ------------------------------------------------------------------ lépésciklusok
def ankle_ap(ctx):
    """A bal és a jobb boka előre irányú különbsége a test saját rendszerében [m]: (bal boka − jobb boka) · F, ahol
    F = L_p × U (a medence bal–jobb tengelye és a törzs tengelye). Kettős lépésenként egy teljes periódus."""
    def make():
        _, U, _ = ctx.trunk_frame()
        Fw = _unit(np.cross(pelvis_axis(ctx), U))
        return np.sum((ctx.kp[:, KP["left_ankle"]] - ctx.kp[:, KP["right_ankle"]]) * Fw, -1)
    return ctx.cached("tb_ankle", make)


def gait_cycles(ctx):
    """Lépésciklusok az egyenes szakaszokon (a térdcsúcsos változat a 4. feladatban egyetlen ciklust sem
    talált). Az egyenes (features.straight_mask), felhasznált, legalább MIN_RUN_S hosszú szakaszokon az ankle_ap
    (mediánja levonva) nullátmenetei (lineáris interpolációval); egy ciklus egy nullátmenettől a második következőig
    tart (a szomszédos ciklusok fél ciklussal átfednek), ha az ideje CYCLE_S-en belül van, és a bokák különbségének
    terjedelme benne legalább CYCLE_MIN_ANKLE_M (valódi lépés, nem állás). Járásszakasz: egy egyenes szakasz első
    ciklusának kezdetétől az utolsó végéig.
    Visszaad: (ciklusok [(első képkocka, utolsó + 1, idő [s])], járásszakaszok [(kezdet, vég)])."""
    def make():
        d = ankle_ap(ctx)
        cycles, bouts = [], []
        for a, b in F.runs(F.straight_mask(ctx) & ctx.used):
            if b - a < MIN_RUN_S * ctx.fps:
                continue
            x = d[a:b]
            if not np.isfinite(x).all():
                continue
            x = x - np.median(x)
            pos = x >= 0
            idx = np.flatnonzero(pos[1:] != pos[:-1])
            tc = idx + x[idx] / (x[idx] - x[idx + 1])
            run = []
            for c0, c2 in zip(tc[:-2], tc[2:]):
                dur = (c2 - c0) / ctx.fps
                lo, hi = int(np.floor(c0)), min(int(np.ceil(c2)) + 1, b - a)
                if CYCLE_S[0] <= dur <= CYCLE_S[1] and np.ptp(x[lo:hi]) >= CYCLE_MIN_ANKLE_M:
                    run.append((a + lo, a + hi, float(dur)))
            if run:
                cycles += run
                bouts.append((run[0][0], run[-1][1]))
        return cycles, bouts
    return ctx.cached("tb_cycles", make)


def strides(ctx):
    """A lépésciklusok: [(első képkocka, utolsó + 1, idő [s])] (gait_cycles)."""
    return gait_cycles(ctx)[0]


def lateral_lean(ctx):
    """A törzs oldalhajlása a medencéhez képest [°]: asin(T̂ · L̂_p); + = a bal csípő felé."""
    return ctx.cached("tb_lean", lambda: np.degrees(np.arcsin(np.clip(
        np.sum(_unit(_trunk(ctx)) * pelvis_axis(ctx), -1), -1, 1))))


def hip_path(ctx):
    """A csípőközép oldalkitérése a talajhoz igazított vízszintes síkban, a gait_cycles járásszakaszain.

    A függőleges az alany talaj-változatú becslése (ground_up). Járásszakaszonként: a vízszintes pálya főtengelye a
    haladási irány; az oldalkitérés a rá merőleges vízszintes irányú vetület, a szakaszon belül lineárisan
    trendmentesítve [m]. Az oldalkitérés csak ott, ahol a haladás az optikai tengelytől legfeljebb MAX_HEADING_DEG-re
    tér (oldalirányú haladásnál a kitérés a monokuláris mélységbecslés irányába esik, és annak zaját méri).
    Visszaad: (oldalkitérés (T,), NaN máshol; szakaszok listája {kezdet, vég, hossz [s], sebesség [m/s], a haladás
    szöge a kamera optikai tengelyéhez [°]}); ha nincs függőleges: (None, [])."""
    def make():
        u = ground_up(io.subject_of(ctx.name))
        if u is None:
            return None, []
        u = u / np.linalg.norm(u)
        e1 = _unit(_perp(np.array([0.0, 0.0, 1.0]), u))     # a kamera optikai tengelyének vízszintes része
        e2 = np.cross(u, e1)
        P = ctx.kp[:, HIP_MID] + ctx.cam
        H = np.stack([P @ e1, P @ e2], axis=-1)
        lat = np.full(len(P), np.nan)
        bouts = []
        for a, b in gait_cycles(ctx)[1]:
            h = H[a:b]
            if len(h) < 3 or not np.isfinite(h).all():
                continue
            c = h - h.mean(axis=0)
            _, _, vt = np.linalg.svd(c, full_matrices=False)
            d = vt[0]
            n = np.array([-d[1], d[0]])
            t = np.arange(len(h)) / ctx.fps
            along, side = c @ d, c @ n
            side = side - np.polyval(np.polyfit(t, side, 1), t)
            heading = float(np.degrees(np.arccos(min(1.0, abs(d[0])))))
            if heading <= MAX_HEADING_DEG:
                lat[a:b] = side
            bouts.append({"kezdet": a, "veg": b, "hossz_s": len(h) / ctx.fps,
                          "sebesseg_m_s": abs(float(np.polyfit(t, along, 1)[0])), "kamera_szog_fok": heading})
        return lat, bouts
    return ctx.cached("tb_hip", make)


def stride_values(ctx):
    """Lépésciklusonként: a törzs–medence oldalhajlás terjedelme [°], a csípő oldalkitérésének terjedelme [cm]
    (csúcstól csúcsig) és a ciklus ideje [s]. DataFrame (üres, ha nincs lépésciklus)."""
    def make():
        lean = lateral_lean(ctx)
        lat, _ = hip_path(ctx)
        rows = []
        for k, (a, b, dur) in enumerate(strides(ctx)):
            x = lean[a:b]
            x = x[np.isfinite(x)]
            h = lat[a:b] if lat is not None else np.array([])
            h = h[np.isfinite(h)]
            rows.append({"ciklus": k, "kezdet": a, "veg": b, "ido_s": dur,
                         "torzs_amplitudo_fok": float(x.max() - x.min()) if len(x) >= 2 else np.nan,
                         "csipo_kiteres_cm": 100 * float(h.max() - h.min()) if len(h) >= 0.8 * (b - a) else np.nan})
        return pd.DataFrame(rows, columns=["ciklus", "kezdet", "veg", "ido_s", "torzs_amplitudo_fok",
                                           "csipo_kiteres_cm"])
    return ctx.cached("tb_strides_df", make)


def _stride_stat(ctx, col, how):
    s = stride_values(ctx)
    sec = float(sum(b - a for a, b, _ in strides(ctx)) / ctx.fps)
    x = s[col].dropna().to_numpy() if len(s) else np.array([])
    if len(x) < MIN_STRIDES:
        return F._nan(sec, f"kevés lépésciklus ({len(x)} < {MIN_STRIDES})")
    return (float(np.median(x)) if how == "median" else float(np.std(x, ddof=1))), sec


@tb_feature("torzs_medence_oldal_amplitudo_fok", "billeges", "°", "helyvaltoztatas", ("törzs",))
def b1(ctx, part):
    """A törzs oldalhajlása a medencéhez képest (asin(T̂·L̂_p), a test frontális síkjában): lépésciklusonként a
    csúcstól csúcsig mért terjedelem, a ciklusok mediánja [°]; csak az egyenes járásszakaszokon."""
    return _stride_stat(ctx, "torzs_amplitudo_fok", "median")


@tb_feature("torzs_medence_oldal_amplitudo_szoras_fok", "billeges", "°", "helyvaltoztatas", ("törzs",))
def b2(ctx, part):
    """A törzs–medence oldalhajlás ciklusonkénti terjedelmének szórása [°] (változékonyság)."""
    return _stride_stat(ctx, "torzs_amplitudo_fok", "sd")


@tb_feature("csipo_oldal_kiteres_cm", "billeges", "cm", "helyvaltoztatas", ("csípő",), ground=True)
def b3(ctx, part):
    """A csípőközép oldalkitérése a haladási irányra merőlegesen, a talajhoz igazított vízszintes síkban (hip_path):
    lépésciklusonként csúcstól csúcsig, a ciklusok mediánja [cm]."""
    return _stride_stat(ctx, "csipo_kiteres_cm", "median")


@tb_feature("csipo_oldal_kiteres_szoras_cm", "billeges", "cm", "helyvaltoztatas", ("csípő",), ground=True)
def b4(ctx, part):
    """A csípő ciklusonkénti oldalkitérésének szórása [cm]."""
    return _stride_stat(ctx, "csipo_kiteres_cm", "sd")


@tb_feature("lepesciklus_ido_s", "jaras", "s", "helyvaltoztatas", ("láb",))
def g1(ctx, part):
    """A lépésciklusok (kettős lépés) idejének mediánja az egyenes járásszakaszokon [s]."""
    return _stride_stat(ctx, "ido_s", "median")


def _bout_stat(ctx, key):
    _, bouts = hip_path(ctx)
    if not bouts:
        return F._nan(0.0, "nincs egyenes járásszakasz (vagy talaj-függőleges)")
    v = np.array([b[key] for b in bouts])
    w = np.array([b["hossz_s"] for b in bouts])
    o = np.argsort(v)
    cw = np.cumsum(w[o])
    return float(v[o][np.searchsorted(cw, 0.5 * cw[-1])]), float(w.sum())


@tb_feature("haladasi_sebesseg_m_s", "jaras", "m/s", "helyvaltoztatas", ("egész test",), ground=True)
def g2(ctx, part):
    """A haladási sebesség a talajhoz igazított vízszintes síkban, járásszakaszonként a haladási irányú vetület
    időbeli meredeksége; a szakaszok hosszával súlyozott medián [m/s]."""
    return _bout_stat(ctx, "sebesseg_m_s")


@tb_feature("lepesciklus_db", "jaras", "db", "helyvaltoztatas", ("láb",), test=False)
def d1(ctx, part):
    """Leíró: a lépésciklusok száma az egyenes járásszakaszokon."""
    n = len(strides(ctx))
    return float(n), float(sum(b - a for a, b, _ in strides(ctx)) / ctx.fps)


@tb_feature("haladas_kamera_szog_fok", "jaras", "°", "helyvaltoztatas", ("egész test",), ground=True, test=False)
def d2(ctx, part):
    """Leíró: a haladási irány szöge a kamera optikai tengelyének vízszintes részéhez [°] (0 = a kamera felé vagy
    tőle; 90 = oldalirányú); a csípő oldalkitérésének mélységzaja ettől függ. Súlyozott medián."""
    return _bout_stat(ctx, "kamera_szog_fok")


POSTURE = [f.name for f in REGISTRY if f.group == "testtartas"]
SWAY = ["torzs_medence_oldal_amplitudo_fok", "torzs_medence_oldal_amplitudo_szoras_fok", "csipo_oldal_kiteres_cm",
        "csipo_oldal_kiteres_szoras_cm"]
GAIT = ["lepesciklus_ido_s", "haladasi_sebesseg_m_s"]
DESCRIPTIVE = ["lepesciklus_db", "haladas_kamera_szog_fok"]
EQUAL = {"torzs_medence_oldal_amplitudo_fok": ("torzs_amplitudo_fok", "median"),
         "torzs_medence_oldal_amplitudo_szoras_fok": ("torzs_amplitudo_fok", "sd"),
         "csipo_oldal_kiteres_cm": ("csipo_kiteres_cm", "median"),
         "csipo_oldal_kiteres_szoras_cm": ("csipo_kiteres_cm", "sd"), "lepesciklus_ido_s": ("ido_s", "median")}
# a billegés és a járás elsődleges egysége a két járásos feladat összevont ciklusai; a feladatonkénti
# érték leíró (feladatonkent.csv)
FAMILIES = {"A1 testtartás": [(f, POSTURE_TASK) for f in POSTURE],
            "A2 billegés": [(f, POOLED) for f in SWAY],
            "járás (kiegészítő)": [(f, POOLED) for f in GAIT]}


def kin_config():
    return CleanConfig.from_json(F.BRANCH_CONFIGS["kinematikai"])


def _registry(names):
    return [f for f in REGISTRY if f.name in names]


# ------------------------------------------------------------------ 1. jellemzők
def compute(names=None, data_dir=io.DATA_DIR, fps_info=None, refs=None, par_of=None, log=None):
    """A jellemzők (tidy, mint a features.csv; 'par' = az 1:1 pár) és a lépésciklus-tábla, a kinematikai ágon, az
    1–4. feladat felvételein. Visszaad: (jellemzők, lépésciklusok, járásszakaszok)."""
    names = names or [n for n in io.list_recordings(data_dir) if io.task_of(n) in ("1", "2", "3", "4")]
    par_of = par_of or {}
    cfg = kin_config()
    rows, srows, brows = [], [], []
    for rec in iter_clean(names, data_dir, cfg, fps_info, refs):
        subj = io.subject_of(rec["name"])
        r, ctx = F.recording_features(rec, cfg, "kinematikai", par_of.get(subj, ""), registry=REGISTRY)
        rows += r
        if ctx.task in GAIT_TASKS:
            s = stride_values(ctx)
            if len(s):
                srows.append(s.assign(felvetel=rec["name"], alany=subj, feladat=ctx.task))
            brows += [{"felvetel": rec["name"], "alany": subj, "feladat": ctx.task, **b} for b in hip_path(ctx)[1]]
        if log:
            log(rec["name"])
        del rec
    cols = ["felvetel", "par", "alany", "csoport", "feladat", "jellemzo", "jellemzocsoport", "izuletcsoport",
            "ertek", "mertekegyseg", "felhasznalt_s", "keves_adat", "ag", "nan_ok"]
    st = pd.concat(srows, ignore_index=True) if srows else pd.DataFrame()
    bcols = ["felvetel", "alany", "feladat", "kezdet", "veg", "hossz_s", "sebesseg_m_s", "kamera_szog_fok"]
    return pd.DataFrame(rows, columns=cols), st, pd.DataFrame(brows, columns=bcols)


def _weighted_median(v, w):
    o = np.argsort(v)
    cw = np.cumsum(np.asarray(w, float)[o])
    return float(np.asarray(v, float)[o][np.searchsorted(cw, 0.5 * cw[-1])])


def pooled_values(stride_df, bout_df, excluded=(), min_strides=MIN_STRIDES, subjects=None):
    """Az A2 elsődleges értékei: alanyonként a 2. és a 4. feladat lépésciklusai (a K1-gyel kizárt
    felvételek nélkül) összevonva; a B1–B4 és a G1 a ciklusok mediánja / szórása (legalább min_strides érvényes
    ciklusból), a G2 a járásszakaszok hosszával súlyozott medián sebessége. subjects: minden alany, akinek van
    járásos felvétele (a ciklus nélküliek NaN-t kapnak). Visszaad: tidy tábla (feladat = POOLED)."""
    ex = set(excluded)
    s = stride_df[~stride_df["felvetel"].isin(ex)] if len(stride_df) else stride_df
    b = bout_df[~bout_df["felvetel"].isin(ex)] if len(bout_df) else bout_df
    found = (set(s["alany"]) if len(s) else set()) | (set(b["alany"]) if len(b) else set())
    subjects = sorted(found | set(subjects or ()), key=io.natural_key)
    rows = []
    for a in subjects:
        d = s[s["alany"] == a] if len(s) else s
        for feat_name, (col, how) in EQUAL.items():
            x = d[col].dropna().to_numpy() if len(d) else np.array([])
            ok = len(x) >= min_strides
            rows.append({"alany": a, "feladat": POOLED, "jellemzo": feat_name, "n_ciklus": len(x),
                         "ertek": float(_draw_stat(x, how)) if ok else np.nan,
                         "nan_ok": "" if ok else f"kevés lépésciklus ({len(x)} < {min_strides})"})
        db = b[b["alany"] == a] if len(b) else b
        ok = len(db) > 0
        rows.append({"alany": a, "feladat": POOLED, "jellemzo": "haladasi_sebesseg_m_s", "n_ciklus": len(db),
                     "ertek": _weighted_median(db["sebesseg_m_s"], db["hossz_s"]) if ok else np.nan,
                     "nan_ok": "" if ok else "nincs járásszakasz"})
        rows.append({"alany": a, "feladat": POOLED, "jellemzo": "lepesciklus_db", "n_ciklus": len(d),
                     "ertek": float(len(d)), "nan_ok": ""})
    return pd.DataFrame(rows, columns=["alany", "feladat", "jellemzo", "n_ciklus", "ertek", "nan_ok"])


def catalog():
    return pd.DataFrame([{"jellemzo": f.name, "jellemzocsoport": f.group, "mertekegyseg": f.unit,
                          "feladatok": ", ".join(sorted(F.task_set(f.tasks), key=io.natural_key)),
                          "izuletcsoport": ", ".join(f.parts), "talajhoz_igazitott": f.func.ground,
                          "proba": f.func.test, "definicio": f.definition} for f in REGISTRY])


# ------------------------------------------------------------------ 2. ellenőrzések (csoportcímke nélkül)
def rotation_about(axis, deg):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    a = np.radians(deg)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def rotation_checks(recs, n_rot=ROT_N, max_deg=ROT_MAX_DEG, seed=RANDOM_SEED, tol=ROT_TOL):
    """Ellenőrzés kóddal: (1) a testhez kötött jellemzők (nem ground) véletlen, 2–max_deg fokos állandó forgatás után;
    (2) a talajhoz igazított jellemzők (ground, a leírók nélkül) a valódi függőleges körüli véletlen (10–170°)
    forgatás után 1%-on belül változatlanok-e. Visszaad: a két összesítő egy táblában (vegtag.rotation_summary)."""
    from . import vegtag
    cfg = kin_config()
    rng = np.random.default_rng(seed)
    body = [f for f in REGISTRY if not f.func.ground and f.func.test]
    ground = [f for f in REGISTRY if f.func.ground and f.func.test]
    recs = list(recs)
    gen1 = ((r, [vegtag.rotate(r, vegtag.random_rotation(rng, max_deg)) for _ in range(n_rot)]) for r in recs)
    t1 = vegtag.rotation_summary(vegtag.rotation_long(gen1, cfg, body), tol).assign(proba="tetszőleges forgatás")

    def gen2():
        for r in recs:
            u = ground_up(io.subject_of(r["name"]))
            if u is None or io.task_of(r["name"]) not in GAIT_TASKS:
                continue
            yield r, [rotate_rec(r, rotation_about(u, rng.uniform(10, 170))) for _ in range(n_rot)]
    # a MAX_HEADING_DEG szűrő szándékosan a kamerához mér (melyik szakaszon mérhető a kitérés), ezért a geometria
    # invarianciáját nélküle vizsgáljuk; a szűrő adatválasztási szabály 
    global MAX_HEADING_DEG
    old, MAX_HEADING_DEG = MAX_HEADING_DEG, 90.0
    try:
        t2 = vegtag.rotation_summary(vegtag.rotation_long(gen2(), cfg, ground), tol).assign(
            proba="a függőleges körüli forgatás (a haladásiirány-szűrő nélkül)")
    finally:
        MAX_HEADING_DEG = old
    return pd.concat([t1, t2], ignore_index=True)


def camera_check(feat, plan_feat, cam, rho_max=CAMERA_RHO_MAX, task=POSTURE_TASK):
    """Kamerafüggetlenség (csoportcímke nélkül): alanyszinten Spearman-ρ a testtartás-szögek és a becsült kameradőlés
    (talaj-változat: korr_bolintas_fok; c) módszer: c_bolintas_fok) között; pozitív kontrollként ugyanez a kamera-
    koordinátás előre dőléssel (features.csv). 'atmegy': |ρ| < rho_max mindkét dőlésbecsléssel."""
    f = feat[feat["feladat"].astype(str) == task]
    old = plan_feat[(plan_feat["feladat"].astype(str) == task)
                    & plan_feat["jellemzo"].isin(["torzs_elore_fok", "fej_elore_fok"])
                    & (plan_feat.get("ag", "kinematikai") == "kinematikai")]
    vals = pd.concat([f[["alany", "jellemzo", "ertek"]],
                      old.assign(jellemzo=old["jellemzo"] + " (kamera-koordináták)")[["alany", "jellemzo",
                                                                                          "ertek"]]])
    w = vals.pivot_table(index="alany", columns="jellemzo", values="ertek", aggfunc="median")
    c = cam.set_index("alany")[["korr_bolintas_fok", "c_bolintas_fok"]]
    rows = []
    for j in w.columns:
        row = {"jellemzo": j, "kamera_koordinatas": "(kamera" in j}
        for k, lab in (("korr_bolintas_fok", "talaj"), ("c_bolintas_fok", "c")):
            d = pd.concat([w[j], c[k]], axis=1).dropna()
            r = stats.spearmanr(d.iloc[:, 0], d.iloc[:, 1]) if len(d) >= 8 else None
            row.update({f"rho_{lab}": float(r.statistic) if r else np.nan, f"p_{lab}": float(r.pvalue) if r else np.nan,
                        f"n_{lab}": len(d)})
        row["atmegy"] = bool(abs(row["rho_talaj"]) < rho_max and abs(row["rho_c"]) < rho_max)
        rows.append(row)
    corr = []
    for new in ("torzs_lab_szagittalis_fok", "torzs_comb_szagittalis_fok", "fej_torzs_szagittalis_ful_fok"):
        for o in [c_ for c_ in w.columns if "(kamera" in c_]:
            d = w[[new, o]].dropna() if new in w else pd.DataFrame()
            if len(d) >= 8:
                r = stats.spearmanr(d[new], d[o])
                corr.append({"uj": new, "kamera_koordinatas": o, "rho": float(r.statistic), "p": float(r.pvalue),
                             "n": len(d)})
    return pd.DataFrame(rows), pd.DataFrame(corr)


@contextmanager
def _halves_for_gait():
    # a 4. feladatban a billegés és a járás a két félen (mint a ritmus- és koordinációs jellemzők)
    old = R.RHYTHM_GROUPS
    R.RHYTHM_GROUPS = tuple(old) + ("billeges", "jaras")
    try:
        yield
    finally:
        R.RHYTHM_GROUPS = old


def reliability(names, feat, data_dir=io.DATA_DIR, fps_info=None, refs=None):
    """A megbízhatósági feltételek feladatonként, csoportcímke nélkül (reliability): ICC az alanyok között,
    tisztítás- és QC-érzékenység, NaN-arány. 'megbukott': valamelyik ÉRTÉKELHETŐ feltételen megbukik.
    Visszaad: (rangsor, ablakok, QC-ablakok, változatok)."""
    reg = [f for f in REGISTRY if f.func.test]
    with _halves_for_gait():
        win, qcw = R.window_features(names, data_dir, fps_info, {"kinematikai": kin_config()}, per_task=True,
                                     refs=refs, registry=reg)
    versions = R.cleaning_versions(names, data_dir, fps_info, refs=refs, registry=reg)
    f = feat.drop(columns=list(R.NO_LABEL_COLS), errors="ignore")
    f = f[f["jellemzo"].isin([x.name for x in reg])].assign(nan_ok=lambda d: d["nan_ok"].fillna(""))
    rank = R.ranking_by_task(R.stability_by_task(win), R.cleaning_sensitivity(versions, by=("feladat",), registry=reg),
                             R.qc_sensitivity(win, qcw, by=("feladat",)), R.nan_by_task(f), registry=reg)
    rank["megbukott"] = ((rank["stabil"] == 0) | (rank["tisztitas_robusztus"] == 0) | (rank["qc_robusztus"] == 0)
                         | rank["sok_nan"].astype(bool))
    return rank, win, qcw, versions


def pooled_reliability(rank, pooled, nan_max=R.NAN_MAX):
    """Az összevont (POOLED) A2-jellemzők megbízhatósága: megbukott,
    ha a 2. vagy a 4. feladatban valamelyik ÉRTÉKELHETŐ feltételen (ICC, tisztítás, QC) megbukik, vagy az összevont
    érték NaN-aránya (minden alanyon, címke nélkül) nan_max fölött van. pooled: a pooled_values táblája."""
    rows = []
    for f in SWAY + GAIT:
        r = rank[(rank["jellemzo"] == f) & rank["feladat"].astype(str).isin(GAIT_TASKS)]
        bad = [f"{t.feladat}. feladat: {txt}" for t in r.itertuples()
               for ok, txt in ((t.stabil, "ICC < 0,5"), (t.tisztitas_robusztus, "tisztításra érzékeny"),
                               (t.qc_robusztus, "QC-érzékeny")) if ok == 0]
        nan = float(pooled.loc[pooled["jellemzo"] == f, "ertek"].isna().mean()) if len(pooled) else np.nan
        if nan > nan_max:
            bad.append(f"sok NaN ({nan:.0%})")
        rows.append({"feladat": POOLED, "jellemzo": f, "nan_arany": nan, "megbukott": bool(bad),
                     "statusz": "; ".join(bad) if bad else "átmegy (az összevont ICC nem értékelhető)"})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 3. alanyszintű értékek, azonos adatmennyiség
def excluded_recordings(feat, qc_table, k1=0.5):
    """A K1-gyel kizárt felvételek (a megbízható arány < k1)."""
    rel = qc_table.set_index("felvetel")["megbizhato_arany"]
    names = pd.Series(feat["felvetel"].unique())
    return sorted(names[names.map(rel).lt(k1).fillna(False)])


def subject_values(feat, qc_table, par_of, stride_df=None, bout_df=None, k1=0.5):
    """Alany × jellemző × feladat értékek a K1-gyel (a felvétel kimarad, ha a megbízható arány < k1), és ha a
    lépésciklus- és a járásszakasz-tábla adott, az A2 összevont (POOLED) értékei (pooled_values)."""
    ex = excluded_recordings(feat, qc_table, k1)
    f = feat.assign(feladat=feat["feladat"].astype(str))
    f = f[~f["felvetel"].isin(ex)]
    cols = ["felvetel", "par", "alany", "csoport", "feladat", "jellemzo", "ertek", "felhasznalt_s", "nan_ok"]
    if stride_df is not None:
        walkers = f.loc[f["feladat"].isin(GAIT_TASKS), "alany"].unique()
        p = pooled_values(stride_df, bout_df, ex, subjects=walkers).assign(felvetel="", felhasznalt_s=np.nan)
        f = pd.concat([f, p], ignore_index=True)
    f = f.assign(par=f["alany"].map(par_of), csoport=f["alany"].map(io.group_of_subject))
    return f[cols + (["n_ciklus"] if "n_ciklus" in f else [])]


def _draw_stat(x, how):
    return np.median(x) if how == "median" else np.std(x, ddof=1)


def equal_data(stride_df, par_of, excluded=(), n_draws=N_DRAWS, seed=RANDOM_SEED, min_strides=MIN_STRIDES):
    """Azonos adatmennyiség: páronként (a két járásos feladat ciklusai összevonva, mint a pooled_values) K = min(a két
    alany érvényes lépésciklusainak száma), ha K ≥ min_strides; mindkét alanyból n_draws-szor K ciklus visszatevés
    nélkül, a statisztikák átlaga a húzásokon. A K a két tag adatmennyiségéből jön, a csoportcímkét nem használja (a
    pár két tagját a kódjuk különbözteti meg). Visszaad: tidy tábla (alany, par, feladat = POOLED, jellemzo, ertek, K)."""
    rng = np.random.default_rng(seed)
    s = stride_df[~stride_df["felvetel"].isin(set(excluded))].assign(par=lambda d: d["alany"].map(par_of),
                                                                      feladat=POOLED)
    rows = []
    for (par, task), d in s.groupby(["par", "feladat"]):
        subs = sorted(d["alany"].unique(), key=io.natural_key)
        if len(subs) != 2:
            continue
        per = {a: d[d["alany"] == a] for a in subs}
        for feat_name, (col, how) in EQUAL.items():
            xs = {a: per[a][col].dropna().to_numpy() for a in subs}
            K = min(len(x) for x in xs.values())
            for a in subs:
                if K < min_strides:
                    val = np.nan
                else:
                    x = xs[a]
                    val = float(np.mean([_draw_stat(x[rng.choice(len(x), K, replace=False)], how)
                                         for _ in range(n_draws)]))
                rows.append({"alany": a, "par": par, "feladat": str(task), "jellemzo": feat_name, "ertek": val, "K": K})
    return pd.DataFrame(rows, columns=["alany", "par", "feladat", "jellemzo", "ertek", "K"])


# ------------------------------------------------------------------ 4. páros összevetés
def _paired(vals, n_boot):
    d = vals.dropna(subset=["ertek"])
    w = d.pivot_table(index="par", columns="csoport", values="ertek", aggfunc="mean").dropna()
    if len(w) < bias.MIN_PAIRS:
        return {"n_par": len(w), "hiba": f"{len(w)} teljes pár < {bias.MIN_PAIRS}"}
    r = bias.paired_comparison(d.rename(columns={"ertek": "v"}), ["v"], n_boot=n_boot).iloc[0].to_dict()
    r.pop("mutato", None)
    r.pop("alternativa", None)
    return {**r, "hiba": ""}


def covariate_table(feat_vals, alanyok, tech, cam):
    """A kevert modell kovariánsai felvételenként: kor, nem, BMI (alanyok.csv), kamera-távolság (a felvétel
    kamera_z_median_m-je), kameradőlés (talaj-változat, az É-A3-hoz)."""
    a = alanyok.set_index("alany")
    t = tech.set_index("felvetel")["kamera_z_median_m"]
    c = cam.set_index("alany")["korr_bolintas_fok"]
    # az összevont (POOLED) soroknál az alany járásos felvételeinek átlagos kamera-távolsága
    walk = tech[tech["feladat"].astype(str).isin(GAIT_TASKS)].groupby("alany")["kamera_z_median_m"].mean()
    z = feat_vals["felvetel"].map(t)
    z = z.where(feat_vals["feladat"] != POOLED, feat_vals["alany"].map(walk))
    return feat_vals.assign(kor=feat_vals["alany"].map(a["kor"]), nem=feat_vals["alany"].map(a["nem"]),
                            bmi=feat_vals["alany"].map(a["bmi"]), kamera_z_m=z,
                            kamera_doles_fok=feat_vals["alany"].map(c))


def _mixed(d, extra=()):
    num = tuple(c for c in ("kor", "bmi", "kamera_z_m", *extra) if d[c].nunique() > 1)
    cat = tuple(c for c in ("nem",) if d[c].nunique() > 1)
    r = bias.mixed_model(d.dropna(subset=["ertek"]), "ertek", numeric=num, categorical=cat, subject_col="par",
                         reference={"nem": "nő"}, min_subjects=bias.MIN_PAIRS)
    co = r["egyutthatok"]
    g = co[co["tag"].str.startswith("csoport=")].iloc[0]
    return {"becsles": float(g["becsles"]), "ci_also": float(g["ci_also"]), "ci_felso": float(g["ci_felso"]),
            "p": float(g["p"]), "n": r["n"], "n_par": r["n_alany"], "kovariansok": ", ".join((*num, *cat))}


def group_tests(vals, eq, cov, rank, n_boot=bias.N_BOOT):
    """Családonként (FAMILIES): páros Wilcoxon + Cliff-féle δ, BH; É-A1 (kevert modell), É-A2 (azonos adatmennyiség),
    É-A3 (+ kameradőlés), K7-jelző, megbízhatóság, kategória (terv 4.7)."""
    rows = []
    for fam, items in FAMILIES.items():
        for feat_name, task in items:
            d = vals[(vals["jellemzo"] == feat_name) & (vals["feladat"] == task)]
            base = {"csalad": fam, "jellemzo": feat_name, "feladat": task}
            pr = _paired(d[d["par"].isin(_complete(d))], n_boot)
            row = {**base, **pr}
            nan = d.assign(na=d["ertek"].isna()).groupby("csoport")["na"].mean()
            row["nan_kontroll"], row["nan_beteg"] = nan.get("kontroll", np.nan), nan.get("beteg", np.nan)
            row["k7_szelekcio"] = bool(abs(row["nan_kontroll"] - row["nan_beteg"]) >= 0.10)
            dc = cov[(cov["jellemzo"] == feat_name) & (cov["feladat"] == task)]
            for tag, extra in (("e1", ()), ("e3", ("kamera_doles_fok",))):
                try:
                    m = _mixed(dc, extra)
                    row.update({f"{tag}_{k}": v for k, v in m.items()})
                except (ValueError, IndexError, np.linalg.LinAlgError) as e:
                    row[f"{tag}_hiba"] = str(e)
            if feat_name in EQUAL:
                de = eq[(eq["jellemzo"] == feat_name) & (eq["feladat"] == task)].assign(
                    csoport=lambda x: x["alany"].map(io.group_of_subject))
                pe = _paired(de, n_boot)
                row.update({f"e2_{k}": v for k, v in pe.items() if k in ("n_par", "kulonbseg_median", "wilcoxon_p",
                                                                         "cliff_delta", "cliff_also", "cliff_felso",
                                                                         "hiba")})
                row["e2_K_median"] = float(de["K"].median()) if len(de) else np.nan
            rr = rank[(rank["jellemzo"] == feat_name) & (rank["feladat"].astype(str) == task)]
            row["megbizhatosag"] = rr["statusz"].iloc[0] if len(rr) else "nincs"
            row["megbizhatosag_megbukott"] = bool(rr["megbukott"].iloc[0]) if len(rr) else False
            rows.append(row)
    t = pd.DataFrame(rows)
    t["q_bh"] = np.nan
    for _, idx in t.groupby("csalad").groups.items():
        t.loc[idx, "q_bh"] = bias.bh_qvalues(t.loc[idx, "wilcoxon_p"].fillna(1.0))
    t["kategoria"] = [category(r) for r in t.to_dict("records")]
    return t


def _complete(d):
    g = d.dropna(subset=["ertek"]).groupby("par")["csoport"].nunique()
    return set(g.index[g == 2])


def _same_sign_sig(p, est, ref):
    return np.isfinite(p) and p < 0.05 and np.isfinite(est) and np.sign(est) == np.sign(ref)


def category(r, alpha=0.05):
    """Az eredménykategóriák (leíró)."""
    p, q = r.get("wilcoxon_p", np.nan), r.get("q_bh", np.nan)
    if r.get("hiba"):
        return "nem értékelhető"
    if not (np.isfinite(p) and p < alpha):
        return "nem kimutatható"
    if not q < alpha:
        return "névleges"
    ref = r.get("kulonbseg_median", np.nan)
    ok = _same_sign_sig(r.get("e1_p", np.nan), r.get("e1_becsles", np.nan), ref)
    if r["jellemzo"] in EQUAL:
        ok &= _same_sign_sig(r.get("e2_wilcoxon_p", np.nan), r.get("e2_kulonbseg_median", np.nan), ref)
    ok &= not r.get("k7_szelekcio", False)
    if not ok:
        return "nem robusztus"
    return "névleges (megbízhatósága nem igazolt)" if r.get("megbizhatosag_megbukott") else "különbség"


def check_task(vals, n_boot=bias.N_BOOT):
    """Az 1. feladat nyugvó szakaszai (A1 ellenőrzés): a P1–P6 páros összevetése, leíró."""
    rows = []
    for f in POSTURE:
        d = vals[(vals["jellemzo"] == f) & (vals["feladat"] == CHECK_TASK)]
        rows.append({"jellemzo": f, "feladat": CHECK_TASK, **_paired(d[d["par"].isin(_complete(d))], n_boot)})
    return pd.DataFrame(rows)


def per_task(vals, n_boot=bias.N_BOOT):
    """Leíró: a billegés- és a járásjellemzők feladatonként (2., 4.) is, páros próbával, korrekció nélkül."""
    rows = []
    for t in GAIT_TASKS:
        for f in SWAY + GAIT + ["lepesciklus_db"]:
            d = vals[(vals["jellemzo"] == f) & (vals["feladat"] == t)]
            nan = d.assign(na=d["ertek"].isna()).groupby("csoport")["na"].mean()
            rows.append({"jellemzo": f, "feladat": t, "nan_kontroll": nan.get("kontroll", np.nan),
                         "nan_beteg": nan.get("beteg", np.nan), **_paired(d[d["par"].isin(_complete(d))], n_boot)})
    return pd.DataFrame(rows)


def partial_camera(vals, cam, task=POSTURE_TASK):
    """Kiegészítés a kamerafüggetlenségi próbához: a testtartás-szög és a kameradőlés
    Spearman-ρ-ja a csoportokon belül, valamint a csoporttal illesztett parciális ρ (rangokon)."""
    c = cam.set_index("alany")[["korr_bolintas_fok", "c_bolintas_fok"]]
    rows = []
    for f in POSTURE:
        d = vals[(vals["jellemzo"] == f) & (vals["feladat"] == task)].set_index("alany")
        for k in c.columns:
            x = pd.concat([d[["ertek", "csoport"]], c[k]], axis=1).dropna()
            row = {"jellemzo": f, "doles": k, "n": len(x)}
            for g in ("kontroll", "beteg"):
                xg = x[x["csoport"] == g]
                row[f"rho_{g}"] = float(stats.spearmanr(xg["ertek"], xg[k]).statistic) if len(xg) >= 6 else np.nan
            rk = x[["ertek", k]].rank()
            grp = (x["csoport"] == "beteg").astype(float).to_numpy()
            A = np.column_stack([np.ones(len(x)), grp])
            res = [v - A @ np.linalg.lstsq(A, v, rcond=None)[0] for v in (rk["ertek"].to_numpy(), rk[k].to_numpy())]
            row["rho_parcialis"] = float(np.corrcoef(*res)[0, 1]) if len(x) >= 8 else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 5. modell (csak a járásos felvételekből)
ML_MODELS = ("logreg", "rf")


def ml_matrix(vals, subjects, feats=tuple(SWAY + GAIT), tasks=(POOLED,)):
    w = vals[vals["feladat"].isin(tasks)].assign(col=lambda d: d["jellemzo"] + " @" + d["feladat"])
    cols = [f"{f} @{t}" for t in tasks for f in feats]
    X = w.pivot_table(index="alany", columns="col", values="ertek", aggfunc="median").reindex(
        index=subjects["alany"], columns=cols)
    return X.to_numpy(float), cols


def run_model(vals, eq, windows, par_of, n_perm, n_boot, n_jobs, cache_dir, rf_perm=True, log=print):
    """A modell (terv 4.8): L2 logisztikus regresszió és random forest a járásos felvételek billegés- és
    járásjellemzőiből, leave-one-pair-out, 1000 páron belüli permutáció, pár-bootstrap, a csak-minőség modellhez
    mérve (a 2. és a 4. feladat QC-mutatói). Érzékenység: az azonos adatmennyiségű bemenet (logisztikus regresszió).
    Visszaad: táblák szótára."""
    from . import ml
    from .vegtag import _null_cached
    subj = vals.loc[vals["feladat"] == POOLED, ["par", "alany", "csoport"]].drop_duplicates()
    subjects = ml.subject_frame(subj)
    y = (subjects["csoport"] == "beteg").to_numpy(int)
    groups = subjects["par"].astype(str).to_numpy()
    X, names = ml_matrix(vals, subjects)
    eqv = eq.assign(csoport=eq["alany"].map(io.group_of_subject))
    Xe_part, names_e = ml_matrix(eqv, subjects, feats=tuple(EQUAL))
    g2 = ml_matrix(vals, subjects, feats=("haladasi_sebesseg_m_s",))
    Xe, names_e = np.hstack([Xe_part, g2[0]]), names_e + g2[1]
    w = windows.assign(par=windows["alany"].map(par_of))
    split = ml.split_check(groups, subjects["alany"], y)
    leak = ml.leakage_check(X, y, groups, "logreg")
    rows, subj_rows, imp, comp, res_all = [], [], [], [], {}

    def go(bemenet, valtozat, model, Xm, nm, perm):
        t0 = time.perf_counter()
        res = ml.analyze(Xm, y, groups, model, n_perm=0, n_boot=n_boot, keep=nm is not None)
        if perm and n_perm:
            res["null"], res["perm_egzakt"], _ = _null_cached(Xm, y, groups, model, n_perm, n_jobs, cache_dir)
            res["perm_p"] = ml.perm_p(res["null"], res["auc"], res["perm_egzakt"])
        res["ido_s"] = time.perf_counter() - t0
        res_all[(bemenet, valtozat, model)] = res
        rows.append(ml._result_row(res, model, bemenet, valtozat, Xm.shape[1], perm and n_perm, subjects))
        subj_rows.append(subjects.assign(bemenet=bemenet, valtozat=valtozat, modell=model, pontszam=res["scores"]))
        if nm is not None:
            imp.extend({"bemenet": bemenet, "valtozat": valtozat, **r}
                       for r in ml.importance(res["fitted"], Xm, y, nm, model, res["auc"]))
        log(f"  ML {bemenet}, {valtozat}, {model}: AUC {res['auc']:.2f}"
            + (f", perm. p = {res['perm_p']:.3g}" if perm and n_perm else "") + f" ({res['ido_s']:.0f} s)")
        return res

    for m in ML_MODELS:
        go("járás (billegés + járás)", "teljes adat", m, X, names, m == "logreg" or rf_perm)
    go("járás (billegés + járás)", "azonos adatmennyiség", "logreg", Xe, names_e, True)
    for v in ("nyers", "illesztett"):
        Xq, _ = ml.qc_matrix(w, subjects, v, GAIT_TASKS)
        for m in ML_MODELS:
            go("csak-minőség", v, m, Xq, None, m == "logreg")
    for m, valtozat in (("logreg", "teljes adat"), ("rf", "teljes adat"), ("logreg", "azonos adatmennyiség")):
        main = res_all[("járás (billegés + járás)", valtozat, m)]
        v, best = max(((v, res_all[("csak-minőség", v, m)]) for v in ("nyers", "illesztett")),
                      key=lambda x: x[1]["auc"])
        thr = ml.THRESHOLD.get(m, 0.5)
        boot = ml.bootstrap_metrics(y, [main["scores"], best["scores"]], groups, [thr, thr], n_boot)
        lo, hi = np.percentile(boot[:, 0, 0] - boot[:, 1, 0], [2.5, 97.5])
        comp.append({"modell": m, "modell_nev": ml.MODELS[m]["nev"], "szerep": ml.MODELS[m]["szerep"],
                     "valtozat": valtozat, "n_alany": len(y), "n_par": len(set(groups)), "auc": main["auc"],
                     "auc_also": main["auc_also"], "auc_felso": main["auc_felso"], "perm_p": main["perm_p"],
                     "null_auc_p95": float(np.percentile(main["null"], 95)) if len(main["null"]) else np.nan,
                     "auc_minoseg": best["auc"], "minoseg_valtozat": v, "minoseg_perm_p": best["perm_p"],
                     "delta_auc": main["auc"] - best["auc"], "delta_also": float(lo), "delta_felso": float(hi),
                     "kategoria": ml.ml_category(main["perm_p"], float(lo)) if len(main["null"]) else
                     "nincs permutáció"})
    return {"ml_eredmenyek": pd.DataFrame(rows), "ml_osszevetes": pd.DataFrame(comp),
            "ml_alanyok": pd.concat(subj_rows, ignore_index=True), "ml_fontossag": pd.DataFrame(imp),
            "ml_felosztas": split, "ml_szivargas": leak,
            "ml_bemenet": pd.concat([subjects, pd.DataFrame(X, columns=names)], axis=1)}
