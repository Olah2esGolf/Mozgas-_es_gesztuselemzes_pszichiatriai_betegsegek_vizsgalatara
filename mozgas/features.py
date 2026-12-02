"""Mozgásjellemzők a tisztított adatból.

Minden jellemző csak a frame_ok szakaszokon számolódik (a szakaszok széléről EDGE_TRIM_S-ot levágva, hogy a
simítás ne hozzon át semmit a megbízhatatlan részből), a medencéhez (csípőközéphez) viszonyított
koordinátákon. Két tisztítási ág:
- kinematikai (configs/kinematikai.json: Butterworth 6 Hz + fix csonthossz): sebesség, út, aktív idő,
  simaság, testtartás, fej, szimmetria, globális mozgás, ritmus, koordináció;
- finom (configs/finom.json: nincs simítás, nincs fix csonthossz): mikromozgás és spektrális jellemzők.

Ízületcsoportok (PARTS): fej, törzs, bal kar, jobb kar, bal láb, jobb láb; a szimmetria a "kar" és "láb",
a globális jellemzők az "egész test" csoportra vonatkoznak, a testtartás és a fej a saját csoportjukra; a ritmus-
és koordinációs jellemzők a saját jelpárjukra ("láb", "két kar", "kar–láb", "kar", "fej–törzs").

Minden jellemző egy függvény a @feature dekorátorral; a docstring a definíció, a dekorátor adja a mértékegységet,
a jellemzőcsoportot, az ágat és hogy mely feladatoknál értelmes (TASK_SETS; a többinél nem számoljuk).
A függvény (érték, felhasznált másodpercek) párt vagy (érték, másodpercek, NaN-ok) hármast ad vissza; ha a
jellemző nem számolható megbízhatóan, az érték NaN (nem 0), és az ok a táblában a 'nan_ok' oszlopba kerül.
A 'keves_adat' jelző a jellemző min_s küszöbéből (alapból MIN_RELIABLE_S); a ritmus- és koordinációs
jellemzőknél a küszöb 0, mert ezek saját elégségességi szabállyal (lépésszám, ciklusszám, fordulás) adnak NaN-t.
A katalógus: feature_catalog().

A becslési zaj mért érték (smoothing.NOISE_MM, ρ₁ ≈ 0,4): ebből számoljuk az aktív idő küszöbét
(szimulációval) és a spektrális zajpadlót (AR(1) modell).
"""
import inspect
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.signal import detrend, find_peaks, hilbert, lfilter, welch

from . import io
from .cleaning import iter_clean, runs
from .config import RANDOM_SEED, CleanConfig
from .skeleton import HIP_MID, JOINT_GROUP, KP, KP_NAMES, with_root
from .smoothing import NOISE_MM, lowpass, method_of

BRANCH_CONFIGS = {"kinematikai": io.ROOT / "configs" / "kinematikai.json",
                  "finom": io.ROOT / "configs" / "finom.json"}

# ------------------------------------------------------------------ feladatok
# A feladatok leírása és jellege.
# Ha változik, csak ezt a táblát kell átírni (a TASK_SETS ebből adódik).
#   helyvaltoztatas: a test elmozdul a térben (cam_t); ules: ülő feladat;
#   nyugalmi: nincs szándékos nagy mozgás (mikromozgás, remegés értelmes); szandekos: szándékos mozdulatok
FELADATOK = {
    "1": {"leiras": "T-pose és karmozgatás, állva",
          "helyvaltoztatas": False, "ules": False, "nyugalmi": False, "szandekos": True},
    "2": {"leiras": "járás oda-vissza, fordulással",
          "helyvaltoztatas": True, "ules": False, "nyugalmi": False, "szandekos": True},
    "3": {"leiras": "nyugodt állás",
          "helyvaltoztatas": False, "ules": False, "nyugalmi": True, "szandekos": False},
    "4": {"leiras": "közeledés–távolodás a kamerához",
          "helyvaltoztatas": True, "ules": False, "nyugalmi": False, "szandekos": True},
    "5": {"leiras": "álló feladat kevés mozgással",
          "helyvaltoztatas": False, "ules": False, "nyugalmi": True, "szandekos": False},
    "sitting": {"leiras": "ülés interjú közben",
                "helyvaltoztatas": False, "ules": True, "nyugalmi": True, "szandekos": False},
}


def task_set(kind):
    """A feladatok halmaza, amelyeknél egy jellemzőfajta értelmes.

    mind: minden ismert feladat; nyugalmi: nincs szándékos nagy mozgás; szandekos: szándékos mozdulatok;
    helyvaltoztatas: a test elmozdul; allo_helyben: álló feladat helyváltoztatás nélkül; szandekos_helyben:
    szándékos mozdulatok helyváltoztatás nélkül (az 1. feladat karmozgatása).
    """
    rules = {"mind": lambda d: True, "nyugalmi": lambda d: d["nyugalmi"], "szandekos": lambda d: d["szandekos"],
             "helyvaltoztatas": lambda d: d["helyvaltoztatas"],
             "allo_helyben": lambda d: not d["helyvaltoztatas"] and not d["ules"],
             "szandekos_helyben": lambda d: d["szandekos"] and not d["helyvaltoztatas"]}
    return {t for t, d in FELADATOK.items() if rules[kind](d)}


TASK_SETS = ("mind", "nyugalmi", "szandekos", "helyvaltoztatas", "allo_helyben", "szandekos_helyben")

# ------------------------------------------------------------------ ízületcsoportok
PARTS = {
    "fej": ["nose", "left_eye", "right_eye", "left_ear", "right_ear"],
    "törzs": ["neck", "left_shoulder", "right_shoulder", "left_acromion", "right_acromion", "left_hip", "right_hip"],
    "bal kar": ["left_elbow", "left_wrist", "left_olecranon", "left_cubital_fossa"],
    "jobb kar": ["right_elbow", "right_wrist", "right_olecranon", "right_cubital_fossa"],
    "bal láb": ["left_knee", "left_ankle", "left_heel", "left_big_toe", "left_small_toe"],
    "jobb láb": ["right_knee", "right_ankle", "right_heel", "right_big_toe", "right_small_toe"],
}
PART_IDX = {p: [KP[n] for n in names] for p, names in PARTS.items()}
# a simasághoz a csoport végpontja (a mozdulat "eszköze")
END_POINT = {"fej": "nose", "törzs": "neck", "bal kar": "left_wrist", "jobb kar": "right_wrist",
             "bal láb": "left_ankle", "jobb láb": "right_ankle"}
BODY_PARTS = tuple(PARTS)
SIDES = {"kar": ("bal kar", "jobb kar"), "láb": ("bal láb", "jobb láb")}
# a testközéppont közelítése az imbolygáshoz: törzs és fej (a karok mozgása ne számítson bele)
COM_POINTS = [KP[n] for n in PARTS["törzs"] + PARTS["fej"]]

# ------------------------------------------------------------------ paraméterek
EDGE_TRIM_S = 0.2       # [s] a frame_ok szakaszok széléről levágva (a 6 Hz-es filtfilt átnyúlása)
MIN_SEG_S = 0.5         # [s] ennél rövidebb (levágás utáni) szakasz kimarad
MIN_RELIABLE_S = 10.0   # [s] ennél kevesebb felhasznált adatnál a 'keves_adat' jelző igaz
NOISE_RHO = 0.4         # a becslési zaj 1 képkockás autokorrelációja (mérve: ρ₁ ≈ 0,3–0,5)
ACTIVE_Q = 0.99         # aktív, ha a sebesség a zaj okozta látszólagos sebesség 99. percentilisét meghaladja
NOISE_SIM_S = 600.0     # [s] a küszöb szimulációjának hossza
BANDS = ((0.2, 1.0), (1.0, 3.0), (3.0, 6.0), (6.0, 12.0))   # [Hz] mikromozgás-sávok
NPERSEG = 256           # Welch-ablak [képkocka] (~8,6 s, felbontás ~0,12 Hz); rövidebb szakasz kimarad
TREMOR_BAND = (4.0, 12.0)   # [Hz] remegéscsúcs keresése
PEAK_SNR = 3.0          # a csúcs PSD-je legalább ennyiszerese a zajpadlónak (mint a zajmérés kimutathatósági küszöbe)
PEAK_PROM = 2.0         # és a környező spektrum mediánjának legalább ennyiszerese
LOCAL_INNER, LOCAL_OUTER = 0.35, 1.5   # [Hz] a "környező spektrum" távolsága a csúcstól (a csúcs szélességén túl)
MIN_MOVE_S = 1.0        # [s] simaság: legrövidebb mozgásszakasz
MERGE_GAP_S = 0.1       # [s] a küszöb alatti, ennél rövidebb megszakítások egy mozgásszakasznak számítanak
SPARC_FC = 10.0         # [Hz] SPARC: legnagyobb vizsgált frekvencia
SPARC_AMP_TH = 0.05     # SPARC: adaptív levágási küszöb a normált spektrumon
SPARC_PAD = 4           # SPARC: nullákkal kitöltés (2^PAD-szoros)
GLOBAL_CUTOFF_HZ = 1.0  # [Hz] a cam_t további simítása a globális sebességhez (a mélységzaj miatt)
SWAY_CUTOFF_HZ = 2.0    # [Hz] az imbolygás simítása
UP = np.array([0.0, -1.0, 0.0])   # függőleges felfelé a kamera-tengelyekben (y lefelé mutat)
# ritmus és koordináció (a küszöbök a valódi adat csoportcímke nélküli feltárásából)
STEP_PROM_M = 0.10      # [m] a lépésjel (bal − jobb boka előre irányban) szélsőértékeinek legkisebb kiemelkedése
STEP_S = (0.25, 1.5)    # [s] egy lépés ideje: ennél rövidebb vagy hosszabb intervallum nem lépés (megállás, fordulás)
MIN_STEPS = 6           # ennyi lépés kell a kadenciához és a lépésidő-változékonysághoz
MIN_SIDE_STEPS = 3      # oldalanként ennyi lépés kell a szimmetriához
MIN_BOUT_STEPS = 3      # járásszakasz: legalább ennyi egymáshoz csatlakozó lépés
STRIDE_LAG_S = (0.6, 2.5)   # [s] a kettős lépés (stride) keresési tartománya az autokorrelációban
MIN_GAIT_S = 3.0        # [s] ennyi járásszakasz kell az autokorrelációhoz és a fázisjellemzőkhöz
MIN_AC_PAIRS_S = 1.5    # [s] az autokorreláció-csúcsnál legalább ennyi átfedő minta kell
AC_PROM = 0.05          # az autokorreláció-csúcs legkisebb kiemelkedése
ARM_LAG_S = (0.3, 4.0)  # [s] az ismétlődő karmozdulat periódusának keresési tartománya
ARM_PROM_DEG = 20.0     # [°] egy karmozdulat-ciklus: a karemelés legalább ekkora kiemelkedésű csúcsa
MIN_ARM_CYCLES = 3      # ennyi ciklus kell a karmozgás ritmusához
MIN_ARM_RANGE_DEG = 30.0    # [°] a két kar korrelációjához karonként legalább ekkora karemelés-tartomány (p95 − p5)
MIN_SWING_M = 0.01      # [m] a karlendítés legkisebb RMS-e (a becslési zaj többszöröse) a járásszakaszokban
HILBERT_EDGE_S = 0.25   # [s] a Hilbert-fázis széleiről levágva járásszakaszonként
TURN_RATE_DEG_S = 30.0  # [°/s] fordulás: a törzs elfordulási sebessége legalább ennyi
TURN_MARGIN_S = 0.5     # [s] a fordulás körül megtartott környezet (a késleltetés becsléséhez)
MIN_TURN_S, MIN_TURN_DEG = 1.0, 90.0   # legalább ennyi fordulási idő és összesen ennyi elfordulás kell
MAX_HEAD_LAG_S = 0.5    # [s] a fej–törzs késleltetés keresési tartománya (±)


# ------------------------------------------------------------------ jellemző-nyilvántartás
@dataclass(frozen=True)
class Feature:
    name: str
    group: str          # jellemzőcsoport
    unit: str
    tasks: str          # TASK_SETS egyike
    branch: str         # "kinematikai" vagy "finom"
    parts: tuple        # ízületcsoportok
    func: object
    min_s: float = MIN_RELIABLE_S   # a 'keves_adat' küszöbe [s]

    @property
    def definition(self):
        return inspect.getdoc(self.func) or ""


FEATURES = []


def feature(name, group, unit, tasks, branch, parts=BODY_PARTS, min_s=MIN_RELIABLE_S):
    def deco(func):
        FEATURES.append(Feature(name, group, unit, tasks, branch, tuple(parts), func, min_s))
        return func
    return deco


def feature_catalog(registry=None):
    """A jellemzők leírása: név, csoport, mértékegység, ág, ízületcsoportok, feladatok, a 'keves_adat' küszöbe
    és a definíció. registry: a jellemzők listája (alap: FEATURES; a végtagjellemzőké: VEGTAG_FEATURES)."""
    return pd.DataFrame([{"jellemzo": f.name, "jellemzocsoport": f.group, "mertekegyseg": f.unit, "ag": f.branch,
                          "izuletcsoportok": ", ".join(f.parts), "feladatok": ", ".join(sorted(task_set(f.tasks))),
                          "feladat_tipus": f.tasks, "keves_adat_kuszob_s": f.min_s,
                          "definicio": " ".join(f.definition.split())}
                         for f in (FEATURES if registry is None else registry)])


# ------------------------------------------------------------------ zajmodell
def _point_sigma_m(idx):
    # egy pont (70-es index) zaja tengelyenként [m], a zajmérés ízületcsoportja szerint
    return np.array(NOISE_MM[JOINT_GROUP[KP_NAMES[idx]]]) / 1000


def _hip_sigma_m():
    # a csípőközép zaja: két csípőpont átlaga (függetlennek tekintve)
    return np.array(NOISE_MM["törzs"]) / 1000 / np.sqrt(2)


def ar1_noise(shape, sigma, rho, rng):
    # időben korrelált (AR(1)) zaj: e_t = ρ e_(t−1) + √(1 − ρ²) σ w_t; shape[0] az idő
    w = rng.standard_normal(shape)
    return lfilter([np.sqrt(1 - rho ** 2)], [1, -rho], w, axis=0) * sigma


@lru_cache(maxsize=None)
def noise_speed_threshold(points, fps, cutoff_hz, q=ACTIVE_Q, rho=NOISE_RHO):
    """Aktivitási küszöb [cm/s]: a csak zajból álló pontcsoport sebességének q-kvantilise.

    A pontokra és a csípőközépre a mért zajszintjével (NOISE_MM) és ρ₁ = NOISE_RHO autokorrelációval
    AR(1) zajt szimulálunk, ugyanúgy simítjuk, mint a tisztítás (cutoff_hz: Butterworth, None: nincs), és a
    csoport sebességét ugyanúgy számoljuk, mint a valódi adaton (a pontok sebességének átlaga).
    """
    rng = np.random.default_rng([RANDOM_SEED, len(points), int(round(fps * 100))])
    T = int(NOISE_SIM_S * fps)
    sig = np.stack([_point_sigma_m(i) for i in points])                       # (P, 3)
    x = ar1_noise((T, len(points), 3), sig, rho, rng) - ar1_noise((T, 1, 3), _hip_sigma_m(), rho, rng)
    if cutoff_hz is not None:
        x = lowpass(x, cutoff_hz, fps)
    v = np.linalg.norm(np.gradient(x, axis=0), axis=-1).mean(axis=1) * fps * 100
    return float(np.quantile(v, q))


def ar1_psd(f, var, fps, rho=NOISE_RHO):
    # egyoldalas PSD egy var varianciájú AR(1) folyamatra; ∫₀^(fps/2) PSD df = var
    w = 2 * np.pi * np.asarray(f) / fps
    return 2 * var * (1 - rho ** 2) / fps / (1 - 2 * rho * np.cos(w) + rho ** 2)


def noise_floor_psd(points, f, fps, rho=NOISE_RHO):
    """A becslési zaj PSD-je [mm²/Hz] egy pontcsoportra, ugyanúgy összegezve, mint a mért PSD
    (pontonként x + y + z összeg, majd a pontok átlaga); a csípőközéphez viszonyítás zaja is benne van."""
    var = np.mean([np.sum((1000 * _point_sigma_m(i)) ** 2 + (1000 * _hip_sigma_m()) ** 2) for i in points])
    return ar1_psd(f, var, fps, rho)


# ------------------------------------------------------------------ jelfeldolgozó segédek
def sparc(speed, fps, fc=SPARC_FC, amp_th=SPARC_AMP_TH, padlevel=SPARC_PAD):
    """Spectral arc length (Balasubramanian és mtsai, 2015): a sebességprofil normált Fourier-amplitúdó-
    spektrumának ívhossza 0-tól az adaptív levágási frekvenciáig, negatív előjellel. Dimenzió nélküli; minél
    közelebb van a 0-hoz, annál simább (egy minimum-jerk mozdulat ≈ −1,6)."""
    speed = np.asarray(speed, dtype=float)
    nfft = int(2 ** (np.ceil(np.log2(len(speed))) + padlevel))
    f = np.arange(nfft) * fps / nfft
    mag = np.abs(np.fft.fft(speed, nfft))
    mag = mag / mag.max()
    sel = f <= fc
    f, mag = f[sel], mag[sel]
    above = np.nonzero(mag >= amp_th)[0]
    f, mag = f[above[0]:above[-1] + 1], mag[above[0]:above[-1] + 1]
    if len(f) < 2:
        return np.nan
    return float(-np.sum(np.sqrt((np.diff(f) / (f[-1] - f[0])) ** 2 + np.diff(mag) ** 2)))


def ldlj(pos, fps):
    """Log dimenzió nélküli jerk (Balasubramanian és mtsai, 2015; Hogan és Sternad, 2009):
    −ln( T⁵ / v_csúcs² · ∫ |jerk(t)|² dt ), ahol T a mozdulat hossza, pos a végpont pályája (T, 3).
    Dimenzió nélküli; nagyobb (kevésbé negatív) = simább; egy minimum-jerk mozdulat ≈ −5,3."""
    pos = np.asarray(pos, dtype=float)
    dt = 1.0 / fps
    vel = np.gradient(pos, dt, axis=0)
    jerk = np.gradient(np.gradient(vel, dt, axis=0), dt, axis=0)
    dur = (len(pos) - 1) * dt
    vpeak = np.linalg.norm(vel, axis=1).max()
    if vpeak <= 0:
        return np.nan
    dlj = dur ** 5 / vpeak ** 2 * np.sum(np.linalg.norm(jerk, axis=1) ** 2) * dt
    return float(-np.log(dlj))


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _signed_angle(v, axis, up=UP):
    # a v vektor dőlése az up-hoz képest az (axis, up) síkban [°]; + = az axis irányába
    return np.degrees(np.arctan2(np.sum(v * axis, axis=-1), np.sum(v * up, axis=-1)))


# ------------------------------------------------------------------ egy felvétel jellemzőinek környezete
class Context:
    """Egy tisztított felvétel (iter_clean kimenete) egy ágon; a közös számításokat gyorsítótárazza."""

    def __init__(self, rec, cfg, branch):
        self.name, self.fps, self.cfg, self.branch = rec["name"], float(rec["fps"]), cfg, branch
        self.task = io.task_of(self.name)
        self.kp = with_root(np.asarray(rec["kp3d_clean"], dtype=float))         # (T, 71, 3) [m]
        self.rel = self.kp - self.kp[:, [HIP_MID]]                               # medencéhez viszonyítva
        self.cam = np.asarray(rec["cam_t_clean"], dtype=float)
        self.frame_ok = np.asarray(rec["frame_ok"], dtype=bool)
        trim, min_len = int(round(EDGE_TRIM_S * self.fps)), int(round(MIN_SEG_S * self.fps))
        self.segs = [(a + trim, b - trim) for a, b in runs(self.frame_ok) if b - a - 2 * trim >= min_len]
        self.used = np.zeros(len(self.kp), dtype=bool)
        for a, b in self.segs:
            self.used[a:b] = True
        self.seconds = self.used.sum() / self.fps
        self._cache = {}

    def cached(self, key, fn):
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]

    @property
    def cutoff(self):
        return self.cfg.CUTOFF_HZ if method_of(self.cfg) == "butter" else None

    # -------- sebességek
    def derivative(self, x):
        # szakaszonként np.gradient · fps; a felhasznált szakaszokon kívül NaN
        out = np.full(x.shape, np.nan)
        for a, b in self.segs:
            out[a:b] = np.gradient(x[a:b], axis=0) * self.fps
        return out

    def point_speed(self, idx):
        # pontonkénti 3D sebesség a medencéhez képest [cm/s], (T, P)
        idx = list(idx)
        return self.cached(("v", tuple(idx)), lambda: 100 * np.linalg.norm(self.derivative(self.rel[:, idx]), axis=-1))

    def part_speed(self, part):
        # a csoport sebessége: a pontok sebességének átlaga [cm/s], (T,)
        return self.point_speed(PART_IDX[part]).mean(axis=1)

    def threshold(self, idx):
        return noise_speed_threshold(tuple(idx), self.fps, self.cutoff)

    def part_threshold(self, part):
        return self.threshold(PART_IDX[part])

    # -------- törzs-koordinátarendszer
    def trunk_frame(self):
        """(L, U, F) egységvektorok képkockánként: U = csípőközép → nyak, L = a váll- és csípővonal (bal felé)
        U-ra merőleges része, F = L × U (előre)."""
        def make():
            U = _unit(self.kp[:, KP["neck"]] - self.kp[:, HIP_MID])
            L0 = (self.kp[:, KP["left_shoulder"]] - self.kp[:, KP["right_shoulder"]]) + \
                 (self.kp[:, KP["left_hip"]] - self.kp[:, KP["right_hip"]])
            L = _unit(L0 - np.sum(L0 * U, axis=-1, keepdims=True) * U)
            return L, U, np.cross(L, U)
        return self.cached("trunk", make)

    def horizontal_frame(self):
        """(L_h, F_h): a test bal és előre iránya a vízszintes síkban (a függőleges a kamera −y tengelye)."""
        def make():
            L0 = (self.kp[:, KP["left_shoulder"]] - self.kp[:, KP["right_shoulder"]]) + \
                 (self.kp[:, KP["left_hip"]] - self.kp[:, KP["right_hip"]])
            Lh = _unit(L0 - np.outer(L0 @ UP, UP))
            return Lh, np.cross(Lh, UP)
        return self.cached("horiz", make)

    # -------- spektrum (finom ág)
    def part_psd(self, part):
        """A csoport PSD-je [mm²/Hz]: Welch (NPERSEG, Hann, lineáris trendszűrés) a legalább NPERSEG hosszú
        szakaszokon, pontonként x + y + z összeg, a pontok átlaga, a szakaszok hosszával súlyozva.
        Visszaad: (f, psd, felhasznált másodpercek); ha nincs elég hosszú szakasz, psd = None."""
        def make():
            idx = PART_IDX[part]
            acc, wsum, f = 0.0, 0, None
            for a, b in self.segs:
                if b - a < NPERSEG:
                    continue
                f, p = welch(1000 * self.rel[a:b, idx], fs=self.fps, nperseg=NPERSEG, detrend="linear", axis=0)
                acc = acc + (b - a) * p.sum(axis=2).mean(axis=1)
                wsum += b - a
            if not wsum:
                return None, None, 0.0
            return f, acc / wsum, wsum / self.fps
        return self.cached(("psd", part), make)

    # -------- mozgásszakaszok (simaság)
    def movement_segments(self, idx):
        """A végpont mozgásszakaszai: a sebesség az aktivitási küszöb fölött, a MERGE_GAP_S-nál rövidebb
        megszakításokat összevonva, legalább MIN_MOVE_S hosszan; csak a felhasznált szakaszokon belül."""
        return self.runs_above(self.point_speed([idx])[:, 0], self.threshold([idx]))

    def runs_above(self, v, threshold):
        """Mozgásszakaszok egy sebességjelből: v a küszöb fölött, a MERGE_GAP_S-nál rövidebb megszakításokat
        összevonva, legalább MIN_MOVE_S hosszan; a felhasznált szakaszokon kívül v NaN (ott nincs mozgásszakasz)."""
        active = np.nan_to_num(v, nan=-1) > threshold
        gap = int(round(MERGE_GAP_S * self.fps))
        for a, b in runs(~active):
            if b - a <= gap and a > 0 and b < len(v) and active[a - 1] and active[b] and self.used[a:b].all():
                active[a:b] = True
        return [(a, b) for a, b in runs(active) if b - a >= MIN_MOVE_S * self.fps]


def _nan(seconds=0.0, reason="nincs felhasznált adat"):
    # nem számolható érték: NaN (nem 0), a felhasznált másodpercek és az ok
    return np.nan, seconds, reason


# ================================================================== 1. mozgásmennyiség (kinematikai)
@feature("sebesseg_median", "mozgasmennyiseg", "cm/s", "mind", "kinematikai")
def sebesseg_median(ctx, part):
    """A csoport sebességének mediánja a felhasznált képkockákon. A csoport sebessége a csoport pontjai
    medencéhez viszonyított 3D sebességének átlaga (a kinematikai ágon, 6 Hz-es simítás után)."""
    v = ctx.part_speed(part)[ctx.used]
    return (float(np.median(v)), ctx.seconds) if len(v) else _nan()


@feature("sebesseg_p90", "mozgasmennyiseg", "cm/s", "mind", "kinematikai")
def sebesseg_p90(ctx, part):
    """A csoport sebességének 90. percentilise (a gyorsabb mozdulatok jellemző sebessége)."""
    v = ctx.part_speed(part)[ctx.used]
    return (float(np.percentile(v, 90)), ctx.seconds) if len(v) else _nan()


@feature("ut_per_s", "mozgasmennyiseg", "cm/s", "mind", "kinematikai")
def ut_per_s(ctx, part):
    """Bejárt út másodpercenként: a csoport pontjai által a medencéhez képest bejárt út (a pontok átlaga),
    osztva a felhasznált idővel. Megegyezik az átlagsebességgel; a zaj is növeli (lásd aktiv_arany)."""
    v = ctx.part_speed(part)[ctx.used]
    return (float(v.sum() / ctx.fps / ctx.seconds), ctx.seconds) if len(v) else _nan()


@feature("aktiv_arany", "mozgasmennyiseg", "–", "mind", "kinematikai")
def aktiv_arany(ctx, part):
    """Aktív idő aránya: a felhasznált képkockák hányadában haladja meg a csoport sebessége a zajküszöböt.
    A küszöb a csak becslési zajból (mérve: σ ízületcsoportonként, ρ₁ = 0,4) ugyanígy számolt sebesség
    99. percentilise (noise_speed_threshold); így egy mozdulatlan alanynál az arány ~0,01."""
    v = ctx.part_speed(part)[ctx.used]
    return (float(np.mean(v > ctx.part_threshold(part))), ctx.seconds) if len(v) else _nan()


# ================================================================== 2. mikromozgás (finom)
def _band_feature(lo, hi, kind):
    name = f"mikro_{'teljesitmeny' if kind == 'power' else 'jel_zaj_arany'}_{lo:g}_{hi:g}Hz"
    unit = "mm²" if kind == "power" else "–"

    def func(ctx, part):
        f, psd, sec = ctx.part_psd(part)
        if psd is None:
            return _nan(reason=f"nincs {NPERSEG} képkockás szakasz")
        m = (f >= lo) & (f < hi)
        df = f[1] - f[0]
        p = psd[m].sum() * df
        n = noise_floor_psd(PART_IDX[part], f[m], ctx.fps).sum() * df
        return (float(max(p - n, 0.0)) if kind == "power" else float(p / n)), sec

    if kind == "power":
        func.__doc__ = f"""Mikromozgás-teljesítmény a {lo:g}–{hi:g} Hz-es sávban a zajpadló felett [mm²]:
        max(0, P − N), ahol P a csoport mért PSD-jének (part_psd: Welch a ≥ {NPERSEG} képkockás szakaszokon,
        x + y + z, a pontok átlaga) sávintegrálja, N ugyanez a becslési zaj AR(1) modelljéből
        (noise_floor_psd: mért σ, ρ₁ = 0,4). A finom ágon (nincs simítás, nincs fix csonthossz)."""
    else:
        func.__doc__ = f"""Jel/zaj arány a {lo:g}–{hi:g} Hz-es sávban: P / N (lásd a mikro_teljesitmeny
        jellemzőt). 1 körül: a sávban a becslési zajnál nem több a mozgás; a közeli kamerájú felvételeken
        (pl. ülés) a valódi zaj a modellnél kisebb, ezért ott az arány 1 alá is eshet."""
    func.__name__ = name
    return feature(name, "mikromozgas", unit, "nyugalmi", "finom")(func)


for _lo, _hi in BANDS:
    _band_feature(_lo, _hi, "power")
    _band_feature(_lo, _hi, "snr")


def tremor_peak(f, psd, noise, band=TREMOR_BAND, snr=PEAK_SNR, prom=PEAK_PROM):
    """Remegéscsúcs a sávban: a PSD helyi maximuma, amely
    (1) legalább snr-szerese a becslési zaj modelljének (noise), és
    (2) legalább prom-szorosa a környező spektrumnak: a PSD mediánjának a csúcstól LOCAL_INNER–LOCAL_OUTER Hz-re
        (mindkét oldalon). Ez kiszűri, ha a teljes sáv egyenletesen a zajmodell fölött van (a felvétel valódi
        zaja nagyobb a modellnél), és csak egy kis hullámzás a "csúcs".
    Több jelölt közül a legnagyobb kiemelkedésű. Visszaad: (frekvencia [Hz], kiemelkedés a környező spektrum
    fölött [dB]); ha nincs csúcs: (NaN, NaN)."""
    m = (f >= band[0]) & (f <= band[1])
    if m.sum() < 3:
        return np.nan, np.nan
    best, best_prom = None, 0.0
    for p in find_peaks(psd)[0]:
        if not m[p] or psd[p] < snr * noise[p]:
            continue
        d = np.abs(f - f[p])
        local = np.median(psd[(d >= LOCAL_INNER) & (d <= LOCAL_OUTER)])
        ratio = psd[p] / local
        if ratio >= prom and ratio > best_prom:
            best, best_prom = p, ratio
    if best is None:
        return np.nan, np.nan
    return float(f[best]), float(10 * np.log10(best_prom))


@feature("remeges_frekvencia", "mikromozgas", "Hz", "nyugalmi", "finom")
def remeges_frekvencia(ctx, part):
    """A remegéscsúcs frekvenciája a 4–12 Hz-es sávban (tremor_peak: helyi maximum, legalább 3× a
    becslési zaj modellje felett és 2× a ±0,35–1,5 Hz-es környezet mediánja felett), a csoport PSD-jén
    (part_psd). Ha nincs csúcs: NaN (nem 0)."""
    f, psd, sec = ctx.part_psd(part)
    if psd is None:
        return _nan(reason=f"nincs {NPERSEG} képkockás szakasz")
    return tremor_peak(f, psd, noise_floor_psd(PART_IDX[part], f, ctx.fps))[0], sec, "nincs remegéscsúcs"


@feature("remeges_kiemelkedes", "mikromozgas", "dB", "nyugalmi", "finom")
def remeges_kiemelkedes(ctx, part):
    """A remegéscsúcs kiemelkedése: 10 · log10(PSD_csúcs / a ±0,35–1,5 Hz-es környezet PSD-mediánja) [dB]
    (≥ 3 dB a definíció szerint). A környezethez és nem a zajmodellhez mérjük, mert a felvételek valódi zaja a
    modelltől többszörösen is eltérhet (pl. közeli vs távoli kamera). Ha nincs csúcs: NaN."""
    f, psd, sec = ctx.part_psd(part)
    if psd is None:
        return _nan(reason=f"nincs {NPERSEG} képkockás szakasz")
    return tremor_peak(f, psd, noise_floor_psd(PART_IDX[part], f, ctx.fps))[1], sec, "nincs remegéscsúcs"


# ================================================================== 3. simaság (kinematikai)
def _smoothness(ctx, part, metric):
    idx = KP[END_POINT[part]]
    segs = ctx.movement_segments(idx)
    if not segs:
        return _nan(reason=f"nincs legalább {MIN_MOVE_S:g} s-os mozgásszakasz")
    sec = sum(b - a for a, b in segs) / ctx.fps
    if metric == "sparc":
        v = ctx.point_speed([idx])[:, 0]
        vals = [sparc(v[a:b], ctx.fps) for a, b in segs]
    else:
        vals = [ldlj(ctx.rel[a:b, idx], ctx.fps) for a, b in segs]
    return float(np.nanmedian(vals)), sec


@feature("sparc", "simasag", "–", "szandekos", "kinematikai")
def sparc_feature(ctx, part):
    """SPARC (spectral arc length) a csoport végpontjának (orr, nyak, csukló, boka) medencéhez viszonyított
    sebességprofilján, mozgásszakaszonként (a sebesség az aktivitási küszöb fölött legalább 1 s-ig), a
    szakaszok mediánja. Negatív; a 0-hoz közelebb = simább. Csak a kinematikai ágon."""
    return _smoothness(ctx, part, "sparc")


@feature("ldlj", "simasag", "–", "szandekos", "kinematikai")
def ldlj_feature(ctx, part):
    """Log dimenzió nélküli jerk (LDLJ) a csoport végpontjának pályáján, ugyanazokon a mozgásszakaszokon,
    mint a SPARC; a szakaszok mediánja. Negatív; nagyobb (kevésbé negatív) = simább."""
    return _smoothness(ctx, part, "ldlj")


# ================================================================== 4. testtartás (kinematikai)
def _posture_series(ctx, kind):
    kp = ctx.kp
    if kind in ("torzs", "torzs_elore", "torzs_oldal"):
        v = kp[:, KP["neck"]] - kp[:, HIP_MID]
    else:
        v = (kp[:, KP["left_ear"]] + kp[:, KP["right_ear"]]) / 2 - kp[:, KP["neck"]]
    Lh, Fh = ctx.horizontal_frame()
    if kind in ("torzs", "fej"):
        return np.degrees(np.arccos(np.clip(np.sum(_unit(v) * UP, axis=-1), -1, 1)))
    if kind.endswith("elore"):
        return _signed_angle(v, Fh)
    return _signed_angle(v, Lh)


def _stat(ctx, series, how):
    x = series[ctx.used]
    if not len(x):
        return _nan()
    return (float(np.median(x)) if how == "median" else float(np.std(x))), ctx.seconds


_POSTURE_DOC = {
    "torzs": ("torzsdoles", "törzs", "a csípőközép → nyak vektor és a függőleges (a kamera −y tengelye) szöge"),
    "torzs_elore": ("torzs_elore", "törzs", "a törzs dőlése előre (+) / hátra (−) a test szagittális síkjában "
                    "(a vízszintes előre irány a váll- és csípővonalra merőleges)"),
    "torzs_oldal": ("torzs_oldal", "törzs", "a törzs oldalra dőlése a frontális síkban, + = a test bal oldala felé"),
    "fej": ("fejdoles", "fej", "a nyak → fülközép vektor és a függőleges szöge"),
    "fej_elore": ("fej_elore", "fej", "a fej (nyak → fülközép) dőlése előre (+) / hátra (−) a szagittális síkban"),
}


def _posture_feature(kind, how):
    base, part, text = _POSTURE_DOC[kind]
    name = base + ("_fok" if how == "median" else "_szoras_fok")

    def func(ctx, part_):
        return _stat(ctx, _posture_series(ctx, kind), how)

    func.__doc__ = (f"{'Medián' if how == 'median' else 'Szórás (változékonyság)'}: {text} [°], a felhasznált "
                    "képkockákon. A függőleges a kamera −y tengelye, így a kamera dőlése állandó eltolást okoz "
                    "(kamerabeállításonként azonos).")
    func.__name__ = name
    return feature(name, "testtartas", "°", "mind", "kinematikai", parts=(part,))(func)


for _kind in _POSTURE_DOC:
    for _how in ("median", "szoras"):
        _posture_feature(_kind, _how)


def _shoulder_asym(ctx):
    # a bal váll magassága mínusz a jobbé [cm] (y lefelé mutat)
    return 100 * (ctx.kp[:, KP["right_shoulder"], 1] - ctx.kp[:, KP["left_shoulder"], 1])


@feature("vall_aszimmetria_cm", "testtartas", "cm", "mind", "kinematikai", parts=("törzs",))
def vall_aszimmetria(ctx, part):
    """Vállmagasság-aszimmetria: a bal váll magassága mínusz a jobb vállé (függőlegesen, a kamera −y
    tengelye mentén), medián [cm]; + = a bal váll van magasabban."""
    return _stat(ctx, _shoulder_asym(ctx), "median")


@feature("vall_aszimmetria_szoras_cm", "testtartas", "cm", "mind", "kinematikai", parts=("törzs",))
def vall_aszimmetria_szoras(ctx, part):
    """A vállmagasság-aszimmetria szórása a felhasznált képkockákon [cm]."""
    return _stat(ctx, _shoulder_asym(ctx), "szoras")


# ================================================================== 5. fej (kinematikai)
def _head_in_trunk(ctx):
    # a fülközép a nyakhoz képest, a törzs koordináta-rendszerében (L, U, F) [m]
    L, U, F = ctx.trunk_frame()
    h = (ctx.kp[:, KP["left_ear"]] + ctx.kp[:, KP["right_ear"]]) / 2 - ctx.kp[:, KP["neck"]]
    return np.stack([np.sum(h * L, -1), np.sum(h * U, -1), np.sum(h * F, -1)], axis=-1)


def _head_speed(ctx):
    return ctx.cached("head_speed", lambda: 100 * np.linalg.norm(ctx.derivative(_head_in_trunk(ctx)), axis=-1))


def _head_yaw(ctx):
    """A fej elfordulása a törzshöz képest [°]: a fülvonal (bal fül − jobb fül) iránya a törzs vízszintes
    (L–F) síkjában; + = balra fordulás."""
    L, U, F = ctx.trunk_frame()
    e = ctx.kp[:, KP["left_ear"]] - ctx.kp[:, KP["right_ear"]]
    return np.degrees(np.arctan2(-np.sum(e * F, -1), np.sum(e * L, -1)))


@feature("fej_torzshoz_sebesseg_median", "fej", "cm/s", "mind", "kinematikai", parts=("fej",))
def fej_torzshoz_sebesseg_median(ctx, part):
    """A fej mozgása a törzshöz képest: a fülközép nyakhoz viszonyított helyzete a törzs koordináta-
    rendszerében (U: csípőközép → nyak, L: váll- és csípővonal, F = L × U); ennek sebessége, medián [cm/s]."""
    v = _head_speed(ctx)[ctx.used]
    return (float(np.median(v)), ctx.seconds) if len(v) else _nan()


@feature("fej_torzshoz_sebesseg_p90", "fej", "cm/s", "mind", "kinematikai", parts=("fej",))
def fej_torzshoz_sebesseg_p90(ctx, part):
    """A fej törzshöz viszonyított sebességének 90. percentilise [cm/s] (lásd fej_torzshoz_sebesseg_median)."""
    v = _head_speed(ctx)[ctx.used]
    return (float(np.percentile(v, 90)), ctx.seconds) if len(v) else _nan()


@feature("fejforgas_abs_median_fok", "fej", "°", "mind", "kinematikai", parts=("fej",))
def fejforgas_abs_median(ctx, part):
    """A fejforgás szöge: a fej törzshöz viszonyított elfordulásának (fülvonal a törzs vízszintes síkjában)
    abszolút értéke, medián [°]; 0 = a fej a törzzsel egy irányba néz."""
    y = np.abs(_head_yaw(ctx))
    return _stat(ctx, y, "median")


@feature("fejforgas_szoras_fok", "fej", "°", "mind", "kinematikai", parts=("fej",))
def fejforgas_szoras(ctx, part):
    """A fej törzshöz viszonyított elfordulásának (előjeles) szórása [°]: mennyit forog a fej."""
    return _stat(ctx, _head_yaw(ctx), "szoras")


# ================================================================== 6. szimmetria (kinematikai)
def _excess(ctx, part):
    # a zajküszöb feletti átlagos sebesség [cm/s]: E[max(v − küszöb, 0)]
    v = ctx.part_speed(part)[ctx.used]
    return float(np.mean(np.clip(v - ctx.part_threshold(part), 0, None))) if len(v) else np.nan


def _symmetry(ctx, part, kind):
    left, right = (_excess(ctx, p) for p in SIDES[part])
    if not np.isfinite(left + right) or left + right <= 0:
        return _nan(ctx.seconds, "egyik oldal sem mozog a zajküszöb fölött")
    if kind == "arany":
        return (float(left / right) if right > 0 else np.nan), ctx.seconds, "a jobb oldal nem mozog a zajküszöb fölött"
    return float((left - right) / (left + right)), ctx.seconds


@feature("szimmetria_arany", "szimmetria", "–", "mind", "kinematikai", parts=("kar", "láb"))
def szimmetria_arany(ctx, part):
    """Bal / jobb mozgásmennyiség aránya karokra és lábakra. A mozgásmennyiség a zajküszöb feletti átlagos
    sebesség, E[max(v − küszöb, 0)], így a zaj nem húzza 1 felé; 1 = szimmetrikus. NaN, ha egyik oldal sem
    mozog a küszöb fölött (vagy csak a bal)."""
    return _symmetry(ctx, part, "arany")


@feature("szimmetria_index", "szimmetria", "–", "mind", "kinematikai", parts=("kar", "láb"))
def szimmetria_index(ctx, part):
    """Szimmetria-index: (bal − jobb) / (bal + jobb), ugyanabból a mozgásmennyiségből, mint a
    szimmetria_arany; −1 … 1, 0 = szimmetrikus (statisztikához kezelhetőbb, mint az arány)."""
    return _symmetry(ctx, part, "index")


# ================================================================== 7. globális (kinematikai)
def _global_velocity(ctx):
    # a cam_t vízszintes (x, z) sebessége [m/s], 1 Hz-en tovább simítva (a mélységzaj miatt)
    def make():
        cam = ctx.cam.copy()
        if len(cam) > 15:
            cam = lowpass(cam, GLOBAL_CUTOFF_HZ, ctx.fps)
        v = ctx.derivative(cam)
        return np.hypot(v[:, 0], v[:, 2])
    return ctx.cached("gvel", make)


@feature("globalis_sebesseg_median", "globalis", "m/s", "helyvaltoztatas", "kinematikai", parts=("egész test",))
def globalis_sebesseg_median(ctx, part):
    """A test helyváltoztatásának sebessége: a tisztított cam_t vízszintes (x, z) összetevőjének sebessége,
    1 Hz-en simítva, medián [m/s]. A mélység kalibrálatlan, ezért csak közelítő."""
    v = _global_velocity(ctx)[ctx.used]
    return (float(np.median(v)), ctx.seconds) if len(v) else _nan()


@feature("globalis_sebesseg_p90", "globalis", "m/s", "helyvaltoztatas", "kinematikai", parts=("egész test",))
def globalis_sebesseg_p90(ctx, part):
    """A helyváltoztatás sebességének 90. percentilise [m/s] (lásd globalis_sebesseg_median)."""
    v = _global_velocity(ctx)[ctx.used]
    return (float(np.percentile(v, 90)), ctx.seconds) if len(v) else _nan()


@feature("globalis_ut", "globalis", "m", "helyvaltoztatas", "kinematikai", parts=("egész test",))
def globalis_ut(ctx, part):
    """A felhasznált szakaszokon vízszintesen bejárt út [m] (a globális sebesség integrálja)."""
    v = _global_velocity(ctx)[ctx.used]
    return (float(v.sum() / ctx.fps), ctx.seconds) if len(v) else _nan()


@feature("globalis_kiterjedes", "globalis", "m", "helyvaltoztatas", "kinematikai", parts=("egész test",))
def globalis_kiterjedes(ctx, part):
    """A bejárt terület kiterjedése: √(Δx² + Δz²), ahol Δ a cam_t 2. és 98. percentilisének különbsége a
    felhasznált képkockákon [m]."""
    c = ctx.cam[ctx.used]
    if not len(c):
        return _nan()
    dx, dz = (np.subtract(*np.percentile(c[:, k], [98, 2])) for k in (0, 2))
    return float(np.hypot(dx, dz)), ctx.seconds


def _sway(ctx):
    """A testközéppont (törzs- és fejpontok átlaga) vízszintes elmozdulása a bokák közepéhez képest, a test
    előre (AP) és oldalra (ML) irányában [mm], 2 Hz-en simítva, szakaszonként a középértéket levonva."""
    def make():
        com = ctx.kp[:, COM_POINTS].mean(axis=1)
        base = (ctx.kp[:, KP["left_ankle"]] + ctx.kp[:, KP["right_ankle"]]) / 2
        d = 1000 * (com - base)
        out = np.full((len(d), 2), np.nan)
        if not ctx.used.any():
            return out
        Lh, Fh = ctx.horizontal_frame()
        lmed, fmed = _unit(np.median(Lh[ctx.used], axis=0)), _unit(np.median(Fh[ctx.used], axis=0))
        for a, b in ctx.segs:
            s = d[a:b]
            if b - a > 15:
                s = lowpass(s, SWAY_CUTOFF_HZ, ctx.fps)
            s = s - s.mean(axis=0)
            out[a:b] = np.stack([s @ fmed, s @ lmed], axis=-1)
        return out
    return ctx.cached("sway", make)


@feature("imbolygas_rms_ap", "globalis", "mm", "allo_helyben", "kinematikai", parts=("egész test",))
def imbolygas_rms_ap(ctx, part):
    """A testközéppont imbolygása előre–hátra (AP): az _sway elmozdulás AP összetevőjének RMS-e [mm].
    Szemből nézve ez nagyrészt mélységirány, ahol a becslési zaj a legnagyobb (~3–5 mm)."""
    s = _sway(ctx)[ctx.used]
    return (float(np.sqrt(np.mean(s[:, 0] ** 2))), ctx.seconds) if len(s) else _nan()


@feature("imbolygas_rms_ml", "globalis", "mm", "allo_helyben", "kinematikai", parts=("egész test",))
def imbolygas_rms_ml(ctx, part):
    """A testközéppont imbolygása oldalirányban (ML): az _sway elmozdulás ML összetevőjének RMS-e [mm]."""
    s = _sway(ctx)[ctx.used]
    return (float(np.sqrt(np.mean(s[:, 1] ** 2))), ctx.seconds) if len(s) else _nan()


@feature("imbolygas_sebesseg", "globalis", "mm/s", "allo_helyben", "kinematikai", parts=("egész test",))
def imbolygas_sebesseg(ctx, part):
    """Az imbolygás átlagos sebessége: a testközéppont vízszintes (AP, ML) pályájának hossza a bokákhoz
    képest, osztva a felhasznált idővel [mm/s]."""
    s = _sway(ctx)
    v = np.linalg.norm(ctx.derivative(s), axis=-1)[ctx.used]
    return (float(np.mean(v)), ctx.seconds) if len(v) else _nan()


# ================================================================== 8. ritmus (kinematikai)
def _horizontal_ap(ctx, idx):
    # egy pont előre–hátra (AP) helyzete a csípőközéphez képest, a test vízszintes előre iránya (F_h) mentén [m]
    Lh, Fh = ctx.horizontal_frame()
    return np.sum(ctx.rel[:, idx] * Fh, axis=-1)


def gait_events(ctx):
    """Lépések és járásszakaszok a bokák jeléből (gyorsítótárazva).

    A lépésjel d(t) = (bal boka − jobb boka) · F_h [m]: a két boka távolsága a test vízszintes előre irányában
    (a váll- és csípővonalra merőleges; nem a haladás irányában, mert a 4. feladatban a test gyakran alig halad).
    A bal sarok letételekor (a bal láb elöl) d-nek maximuma, a jobbnál minimuma van. A felhasznált (frame_ok)
    szakaszonként a legalább STEP_PROM_M kiemelkedésű maximumok és minimumok az események; az esemény idejét
    a szélsőérték körüli parabolával képkockán belül finomítjuk (30 fps-en a képkocka 33 ms, ez a lépésidő
    ~6%-a, a változékonyságot különben a kvantálás uralná). Egy lépés két egymást követő, ellentétes esemény
    STEP_S tartományba eső idővel (a hosszabb szünet megállás vagy fordulás). Oldal: +1 = bal lépés (a végén a
    bal láb elöl), −1 = jobb lépés. Járásszakasz: legalább MIN_BOUT_STEPS, egymáshoz csatlakozó lépés az első
    lépés elejétől az utolsó végéig.
    Visszaad: (d, lépések [(kezdet, vég, oldal, lépésidő [s])], járásszakaszok [(kezdet, vég)]), képkockában.
    """
    def refine(x, p):
        # parabolikus csúcshely-finomítás: a szélsőérték eltolása [képkocka] a p körüli három pontból
        if 0 < p < len(x) - 1:
            den = x[p - 1] - 2 * x[p] + x[p + 1]
            if den != 0:
                return float(np.clip(0.5 * (x[p - 1] - x[p + 1]) / den, -0.5, 0.5))
        return 0.0

    def make():
        Lh, Fh = ctx.horizontal_frame()
        d = np.sum((ctx.kp[:, KP["left_ankle"]] - ctx.kp[:, KP["right_ankle"]]) * Fh, axis=-1)
        dist = max(1, int(round(STEP_S[0] * ctx.fps)))
        steps = []
        for a, b in ctx.segs:
            x = d[a:b]
            ev = sorted([(p, 1) for p in find_peaks(x, prominence=STEP_PROM_M, distance=dist)[0]] +
                        [(p, -1) for p in find_peaks(-x, prominence=STEP_PROM_M, distance=dist)[0]])
            for (p0, s0), (p1, s1) in zip(ev[:-1], ev[1:]):
                dt = (p1 + refine(x, p1) - p0 - refine(x, p0)) / ctx.fps
                if s0 != s1 and STEP_S[0] <= dt <= STEP_S[1]:
                    steps.append((a + p0, a + p1, s1, dt))
        bouts, cur = [], []
        for s in steps + [None]:
            if s is not None and cur and cur[-1][1] == s[0]:
                cur.append(s)
                continue
            if len(cur) >= MIN_BOUT_STEPS:
                bouts.append((cur[0][0], cur[-1][1]))
            cur = [s]
        return d, steps, bouts
    return ctx.cached("gait", make)


def _step_times(steps, fps, side=None):
    # lépésidők [s] (képkockán belül finomítva); side: +1 csak a bal, −1 csak a jobb lépések
    return np.array([dt for a, b, s, dt in steps if side is None or s == side])


def bout_autocorr(x, bouts, max_lag):
    """Normált autokorreláció szakaszokon összegezve: r(k) = Σ u·v / √(Σ u² · Σ v²), ahol u = s(t), v = s(t + k)
    a szakaszonként átlagolt (az átlagot levonva) jel átfedő részei, az összeg minden szakaszra fut. n(k): az
    átfedő minták száma. Rövid szakaszoknál a torzítatlan (nem csökkenő burkolójú) normálás kell."""
    num, e1, e2, n = (np.zeros(max_lag + 1) for _ in range(4))
    for a, b in bouts:
        s = x[a:b] - np.mean(x[a:b])
        for k in range(min(max_lag, len(s) - 1) + 1):
            u, v = s[:len(s) - k], s[k:]
            num[k] += u @ v
            e1[k] += u @ u
            e2[k] += v @ v
            n[k] += len(u)
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / np.sqrt(e1 * e2), n


def first_ac_peak(r, n, fps, lag_range, min_pairs, prominence=AC_PROM):
    """Az autokorreláció első csúcsa a lag_range [s] tartományban: helyi maximum legalább `prominence`
    kiemelkedéssel, pozitív értékkel és legalább min_pairs átfedő mintával.
    Visszaad: (késleltetés [s], r a csúcsban), ha nincs ilyen: (NaN, NaN)."""
    r = np.nan_to_num(r, nan=-1.0)
    for k in find_peaks(r, prominence=prominence)[0]:
        if lag_range[0] * fps <= k <= lag_range[1] * fps and r[k] > 0 and n[k] >= min_pairs:
            return k / fps, float(r[k])
    return np.nan, np.nan


@feature("kadencia", "ritmus", "lépés/perc", "helyvaltoztatas", "kinematikai", parts=("láb",), min_s=0.0)
def kadencia(ctx, part):
    """Lépésfrekvencia (kadencia): 60 / a lépésidők mediánja [lépés/perc]. A lépések a bokák lépésjeléből
    (gait_events: a két boka távolsága a test előre irányában, váltakozó szélsőértékek 0,25–1,5 s-onként).
    Értelmes a 2. (járás) és a 4. (közeledés–távolodás) feladatban. NaN, ha MIN_STEPS-nél kevesebb lépés van.
    A felhasznált idő a lépések összideje."""
    steps = gait_events(ctx)[1]
    dt = _step_times(steps, ctx.fps)
    if len(dt) < MIN_STEPS:
        return _nan(dt.sum(), f"kevés lépés ({len(dt)} < {MIN_STEPS})")
    return 60.0 / float(np.median(dt)), float(dt.sum())


@feature("lepesido_cv", "ritmus", "–", "helyvaltoztatas", "kinematikai", parts=("láb",), min_s=0.0)
def lepesido_cv(ctx, part):
    """A lépésidő változékonysága: a lépésidők variációs együtthatója, szórás (ddof = 1) / átlag, a kadencia
    lépésein (gait_events). Dimenzió nélküli; nagyobb = szabálytalanabb lépésritmus. A 2. és a 4. feladatban.
    NaN, ha MIN_STEPS-nél kevesebb lépés van. A gyorsítás, a lassítás és a fordulás előtti lépések is benne
    vannak, mert a felvételek járásszakaszai rövidek."""
    dt = _step_times(gait_events(ctx)[1], ctx.fps)
    if len(dt) < MIN_STEPS:
        return _nan(dt.sum(), f"kevés lépés ({len(dt)} < {MIN_STEPS})")
    return float(np.std(dt, ddof=1) / np.mean(dt)), float(dt.sum())


@feature("lepes_szabalyossag", "ritmus", "–", "helyvaltoztatas", "kinematikai", parts=("láb",), min_s=0.0)
def lepes_szabalyossag(ctx, part):
    """A lépésjel szabályossága: a lépésjel (gait_events, d) járásszakaszokon összegzett, normált
    autokorrelációjának (bout_autocorr) első csúcsa a 0,6–2,5 s-os késleltetési tartományban (first_ac_peak).
    A lépésjel kettős lépésenként (stride) periodikus, ezért ez a kettős lépés szabályossága (Moe-Nilssen és
    Helbostad 2004 szerinti „stride regularity”); 1 = tökéletesen ismétlődő. A 2. és a 4. feladatban. NaN, ha
    a járásszakaszok együtt MIN_GAIT_S-nél rövidebbek, vagy nincs csúcs."""
    d, steps, bouts = gait_events(ctx)
    sec = sum(b - a for a, b in bouts) / ctx.fps
    if sec < MIN_GAIT_S:
        return _nan(sec, f"rövid járásszakaszok ({sec:.1f} s < {MIN_GAIT_S:g} s)")
    r, n = bout_autocorr(d, bouts, int(round(STRIDE_LAG_S[1] * ctx.fps)) + 1)
    lag, val = first_ac_peak(r, n, ctx.fps, STRIDE_LAG_S, MIN_AC_PAIRS_S * ctx.fps)
    if not np.isfinite(val):
        return _nan(sec, "nincs autokorreláció-csúcs 0,6–2,5 s-nál")
    return val, sec


@feature("lepesido_aszimmetria", "ritmus", "%", "helyvaltoztatas", "kinematikai", parts=("láb",), min_s=0.0)
def lepesido_aszimmetria(ctx, part):
    """A bal és a jobb lépések szimmetriája: 100 · |T_bal − T_jobb| / ((T_bal + T_jobb) / 2) [%], ahol T a bal,
    illetve a jobb lépések (gait_events: a lépés végén elöl lévő láb szerint) átlagos ideje (Robinson-féle
    szimmetria-index). 0 = szimmetrikus. A 2. és a 4. feladatban. NaN, ha valamelyik oldalon MIN_SIDE_STEPS-nél
    kevesebb lépés van. A képkockán belüli eseményidő-finomítás az aszimmetriát kissé alulbecsülheti, ha a
    szélsőérték két oldalán eltér a görbület (szintetikus jelen ~20%-kal)."""
    steps = gait_events(ctx)[1]
    left, right = _step_times(steps, ctx.fps, 1), _step_times(steps, ctx.fps, -1)
    sec = float(left.sum() + right.sum())
    if min(len(left), len(right)) < MIN_SIDE_STEPS:
        return _nan(sec, f"kevés bal vagy jobb lépés ({len(left)} / {len(right)} < {MIN_SIDE_STEPS})")
    ml, mr = left.mean(), right.mean()
    return float(100 * abs(ml - mr) / ((ml + mr) / 2)), sec


def _arm_elevation(ctx, side):
    # a kar (váll → csukló) szöge a törzs lefelé irányától [°]: 0 = a kar a test mellett lóg, 90 = vízszintes
    L, U, F = ctx.trunk_frame()
    arm = ctx.kp[:, KP[f"{side}_wrist"]] - ctx.kp[:, KP[f"{side}_shoulder"]]
    return np.degrees(np.arccos(np.clip(np.sum(_unit(arm) * -U, axis=-1), -1, 1)))


def _arm_rhythm(ctx):
    """Az ismétlődő karmozdulatok ritmusa a két kar átlagos emelési szögén (_arm_elevation), a felhasznált
    szakaszokon. Ciklus: a szög legalább ARM_PROM_DEG kiemelkedésű csúcsa. Ha MIN_ARM_CYCLES-nál kevesebb van,
    nincs ritmus. Különben a szakaszokon összegzett autokorreláció első csúcsa ARM_LAG_S-ben: a periódus és a
    csúcs értéke. Visszaad: (frekvencia [Hz], szabályosság, felhasznált s, NaN-ok)."""
    def make():
        e = (_arm_elevation(ctx, "left") + _arm_elevation(ctx, "right")) / 2
        cycles = sum(len(find_peaks(e[a:b], prominence=ARM_PROM_DEG)[0]) for a, b in ctx.segs)
        if cycles < MIN_ARM_CYCLES:
            return np.nan, np.nan, ctx.seconds, f"nincs ismétlődő karmozdulat ({cycles} ciklus < {MIN_ARM_CYCLES})"
        r, n = bout_autocorr(e, ctx.segs, int(round(ARM_LAG_S[1] * ctx.fps)) + 1)
        lag, val = first_ac_peak(r, n, ctx.fps, ARM_LAG_S, MIN_AC_PAIRS_S * ctx.fps)
        if not np.isfinite(val):
            return np.nan, np.nan, ctx.seconds, "nincs autokorreláció-csúcs 0,3–4 s-nál"
        return 1.0 / lag, val, ctx.seconds, ""
    return ctx.cached("arm_rhythm", make)


@feature("karmozgas_frekvencia", "ritmus", "Hz", "szandekos_helyben", "kinematikai", parts=("két kar",), min_s=0.0)
def karmozgas_frekvencia(ctx, part):
    """Az ismétlődő karmozdulatok fő frekvenciája [Hz]: 1 / a két kar átlagos emelési szögének (váll → csukló a
    törzs lefelé irányához képest) autokorrelációs periódusa (_arm_rhythm). Az 1. feladatban (karmozgatás).
    NaN, ha legalább 20°-os ciklusból 3-nál kevesebb van, vagy nincs autokorreláció-csúcs 0,3–4 s-nál."""
    f, _, sec, why = _arm_rhythm(ctx)
    return f, sec, why


@feature("karmozgas_szabalyossag", "ritmus", "–", "szandekos_helyben", "kinematikai", parts=("két kar",), min_s=0.0)
def karmozgas_szabalyossag(ctx, part):
    """Az ismétlődő karmozdulatok szabályossága: a két kar átlagos emelési szögének autokorrelációja az első
    csúcsnál (_arm_rhythm); 1 = tökéletesen ismétlődő. Az 1. feladatban; NaN, mint a karmozgas_frekvencia."""
    _, reg, sec, why = _arm_rhythm(ctx)
    return reg, sec, why


# ================================================================== 9. koordináció (kinematikai)
def _swing_check(ctx, bouts, wrists=("left_wrist", "right_wrist")):
    # a karlendítés nagysága: a csukló AP-jelének RMS-e a járásszakaszokban (szakaszonként trendmentesítve) [m]
    rms = []
    for w in wrists:
        x = _horizontal_ap(ctx, KP[w])
        parts = [detrend(x[a:b]) for a, b in bouts if b - a > 2]
        rms.append(float(np.sqrt(np.mean(np.concatenate(parts) ** 2))) if parts else 0.0)
    return min(rms)


def _gait_coordination(ctx):
    """Kar–láb és kar–kar koordináció járás közben, a járásszakaszokon (gait_events).
    Jelek: a csuklók és a bokák AP-helyzete a csípőközéphez képest a test előre irányában (_horizontal_ap),
    szakaszonként lineárisan trendmentesítve. Visszaad: (PLV, |átlagos relatív fázis| [°], karlendítés-
    korreláció, felhasznált s, NaN-ok)."""
    def make():
        _, _, bouts = gait_events(ctx)
        sec = sum(b - a for a, b in bouts) / ctx.fps
        if sec < MIN_GAIT_S:
            return np.nan, np.nan, np.nan, sec, f"rövid járásszakaszok ({sec:.1f} s < {MIN_GAIT_S:g} s)"
        swing = _swing_check(ctx, bouts)
        if swing < MIN_SWING_M:
            return np.nan, np.nan, np.nan, sec, f"nincs mérhető karlendítés (RMS {100 * swing:.1f} cm < " \
                                                f"{100 * MIN_SWING_M:g} cm)"
        edge = int(round(HILBERT_EDGE_S * ctx.fps))
        z = []
        # ellentétes kar–láb párok: a bal kar a jobb lábbal együtt lendül előre (normál járásban azonos fázis)
        for w, a in (("left_wrist", "right_ankle"), ("right_wrist", "left_ankle")):
            W, A = _horizontal_ap(ctx, KP[w]), _horizontal_ap(ctx, KP[a])
            for s, e in bouts:
                if e - s <= 2 * edge + 2:
                    continue
                pw = np.angle(hilbert(detrend(W[s:e])))[edge:e - s - edge]
                pa = np.angle(hilbert(detrend(A[s:e])))[edge:e - s - edge]
                z.append(np.exp(1j * (pw - pa)))
        L, R = (_horizontal_ap(ctx, KP[w]) for w in ("left_wrist", "right_wrist"))
        lw = np.concatenate([detrend(L[a:b]) for a, b in bouts])
        rw = np.concatenate([detrend(R[a:b]) for a, b in bouts])
        corr = float(np.corrcoef(lw, rw)[0, 1])
        if not z:
            return np.nan, np.nan, corr, sec, "a járásszakaszok a fázishoz túl rövidek"
        m = np.concatenate(z).mean()
        return float(np.abs(m)), float(np.degrees(np.abs(np.angle(m)))), corr, sec, ""
    return ctx.cached("gait_coord", make)


@feature("kar_lab_fazis_csatolas", "koordinacio", "–", "helyvaltoztatas", "kinematikai", parts=("kar–láb",),
         min_s=0.0)
def kar_lab_fazis_csatolas(ctx, part):
    """A karlendítés és a lábmozgás fáziskapcsolata járás közben: az ellentétes kar–láb párok (bal csukló – jobb
    boka, jobb csukló – bal boka) AP-jelének Hilbert-fáziskülönbségéből a fázisszinkronizációs index (phase
    locking value, PLV = |átlag e^(iΔφ)|), a két pár és a járásszakaszok összes képkockáján (a szakaszok széléről
    0,25 s-ot levágva). 0–1; 1 = állandó fáziskülönbség. A 2. és a 4. feladatban. NaN, ha a járásszakaszok
    együtt 3 s-nál rövidebbek, vagy a karlendítés RMS-e 1 cm alatti."""
    plv, _, _, sec, why = _gait_coordination(ctx)
    return plv, sec, why


@feature("kar_lab_fazis_elteres_fok", "koordinacio", "°", "helyvaltoztatas", "kinematikai", parts=("kar–láb",),
         min_s=0.0)
def kar_lab_fazis_elteres_fok(ctx, part):
    """Az ellentétes kar–láb párok átlagos relatív fázisa abszolút értékben [°] (lásd kar_lab_fazis_csatolas;
    a körkörös átlag szöge). 0° = a kar pontosan az ellentétes lábbal együtt lendül (a szokásos járásminta),
    180° = ellenfázis. A 2. és a 4. feladatban; NaN, mint a kar_lab_fazis_csatolas."""
    _, ang, _, sec, why = _gait_coordination(ctx)
    return ang, sec, why


@feature("karlendites_korrelacio", "koordinacio", "–", "helyvaltoztatas", "kinematikai", parts=("kar",), min_s=0.0)
def karlendites_korrelacio(ctx, part):
    """A két kar közötti korreláció járás közben: a bal és a jobb csukló AP-jelének (a test előre irányában, a
    csípőközéphez képest, járásszakaszonként trendmentesítve) Pearson-korrelációja a járásszakaszokon. Normál
    járásban a két kar ellenfázisban lendül: ≈ −1. A 2. és a 4. feladatban; NaN, mint a kar_lab_fazis_csatolas."""
    _, _, corr, sec, why = _gait_coordination(ctx)
    return corr, sec, why


@feature("ket_kar_korrelacio", "koordinacio", "–", "szandekos_helyben", "kinematikai", parts=("kar",), min_s=0.0)
def ket_kar_korrelacio(ctx, part):
    """A két kar közötti korreláció a karmozgatásnál: a bal és a jobb kar emelési szögének (_arm_elevation)
    Pearson-korrelációja a felhasznált képkockákon (szakaszonként az átlagot levonva). 1 = a két kar együtt
    mozog. Az 1. feladatban. NaN, ha valamelyik kar emelési tartománya (p95 − p5) MIN_ARM_RANGE_DEG alatti
    (nincs karemelés)."""
    el = [_arm_elevation(ctx, s) for s in ("left", "right")]
    if not ctx.segs:
        return _nan()
    rng = [np.subtract(*np.percentile(e[ctx.used], [95, 5])) for e in el]
    if min(rng) < MIN_ARM_RANGE_DEG:
        return _nan(ctx.seconds, f"nincs karemelés (tartomány {min(rng):.0f}° < {MIN_ARM_RANGE_DEG:g}°)")
    x, y = (np.concatenate([e[a:b] - e[a:b].mean() for a, b in ctx.segs]) for e in el)
    return float(np.corrcoef(x, y)[0, 1]), ctx.seconds


def _yaw_deg(v):
    # egy (bal felé mutató) vektor elfordulása a vízszintes síkban [°], kitekerve
    h = v - np.outer(v @ UP, UP)
    return np.degrees(np.unwrap(np.arctan2(h[:, 0], h[:, 2])))


def _head_trunk_turning(ctx):
    """A fej és a törzs elfordulási sebessége fordulás közben. A törzs iránya a váll- és csípővonal (bal felé),
    a fejé a fülvonal (bal fül − jobb fül), mindkettő a vízszintes síkban, a kamerához képest; a sebesség
    szakaszonként [°/s]. Fordulás: a felhasznált képkockák, ahol a törzs elfordulási sebessége legalább
    TURN_RATE_DEG_S; a fordulások körül TURN_MARGIN_S környezettel (a szakaszon belül).
    Visszaad: (korreláció, késleltetés [s], felhasznált s, NaN-ok)."""
    def make():
        L0 = (ctx.kp[:, KP["left_shoulder"]] - ctx.kp[:, KP["right_shoulder"]]) + \
             (ctx.kp[:, KP["left_hip"]] - ctx.kp[:, KP["right_hip"]])
        trunk = ctx.derivative(_yaw_deg(L0))
        head = ctx.derivative(_yaw_deg(ctx.kp[:, KP["left_ear"]] - ctx.kp[:, KP["right_ear"]]))
        turning = np.nan_to_num(np.abs(trunk)) >= TURN_RATE_DEG_S
        turned = float(np.nansum(np.abs(trunk[turning])) / ctx.fps)
        sec = turning.sum() / ctx.fps
        if sec < MIN_TURN_S or turned < MIN_TURN_DEG:
            return np.nan, np.nan, sec, f"nincs elég fordulás ({sec:.1f} s, {turned:.0f}° < {MIN_TURN_DEG:g}°)"
        margin = int(round(TURN_MARGIN_S * ctx.fps))
        keep = np.zeros(len(trunk), dtype=bool)
        for a, b in runs(turning):
            keep[max(a - margin, 0):b + margin] = True
        spans = [(max(a, s), min(b, e)) for a, b in runs(keep) for s, e in ctx.segs if min(b, e) - max(a, s) > 2]
        h = np.concatenate([head[a:b] - head[a:b].mean() for a, b in spans])
        t = np.concatenate([trunk[a:b] - trunk[a:b].mean() for a, b in spans])
        corr = float(np.corrcoef(h, t)[0, 1])
        K = int(round(MAX_HEAD_LAG_S * ctx.fps))
        cc = []
        for k in range(-K, K + 1):          # k > 0: a fej k képkockával a törzs előtt jár
            num = e1 = e2 = 0.0
            for a, b in spans:
                hh, tt = head[a:b] - head[a:b].mean(), trunk[a:b] - trunk[a:b].mean()
                u, v = (hh[:len(hh) - k], tt[k:]) if k >= 0 else (hh[-k:], tt[:len(tt) + k])
                num, e1, e2 = num + u @ v, e1 + u @ u, e2 + v @ v
            cc.append(num / np.sqrt(e1 * e2) if e1 * e2 > 0 else np.nan)
        lag = (int(np.nanargmax(cc)) - K) / ctx.fps
        return corr, float(lag), float(keep[ctx.used].sum() / ctx.fps), ""
    return ctx.cached("head_trunk", make)


@feature("fej_torzs_fordulas_korrelacio", "koordinacio", "–", "szandekos", "kinematikai", parts=("fej–törzs",),
         min_s=0.0)
def fej_torzs_fordulas_korrelacio(ctx, part):
    """A fej és a törzs összehangoltsága fordulás közben: a fej (fülvonal) és a törzs (váll- és csípővonal)
    vízszintes elfordulási sebességének Pearson-korrelációja a fordulásokon (a törzs legalább 30°/s-mal fordul,
    ±0,5 s környezettel). 1 = a fej és a törzs együtt fordul. Az 1., 2. és 4. feladatban (ezekben van fordulás).
    NaN, ha a fordulás 1 s-nál rövidebb vagy összesen 90°-nál kisebb."""
    corr, _, sec, why = _head_trunk_turning(ctx)
    return corr, sec, why


@feature("fej_torzs_fordulas_keses_s", "koordinacio", "s", "szandekos", "kinematikai", parts=("fej–törzs",),
         min_s=0.0)
def fej_torzs_fordulas_keses_s(ctx, part):
    """A fej és a törzs fordulásának időbeli eltolódása [s]: a két elfordulási sebesség keresztkorrelációjának
    maximumhelye ±0,5 s-on belül, a fordulásokon (lásd fej_torzs_fordulas_korrelacio). Pozitív: a fej előbb
    fordul, mint a törzs (a szokásos fordulási minta). Felbontás 1 képkocka (~33 ms). NaN, mint a korrelációnál."""
    _, lag, sec, why = _head_trunk_turning(ctx)
    return lag, sec, why


# ================================================================== 10. végtagjellemzők ízületi szögekből
# FELTÁRÓ blokk: sebesség, simaság,
# ritmikusság és koordináció a végtagok mozgásából. Minden jellemző két testszegmens egymáshoz viszonyított
# szögéből vagy a medencéhez viszonyított mozgás NAGYSÁGÁBÓL készül: egyik sem használja a kamera függőlegesét
# (UP), a vízszintes síkot vagy a cam_t-t, ezért a koordináta-rendszer állandó forgatása (a kamera dőlése, a
# nézőpont) nem változtat rajtuk (ellenőrzés: vegtag.rotation_check, tests/test_vegtag.py).
# Külön nyilvántartásban vannak (VEGTAG_FEATURES), a features.csv 53 jellemzőjétől függetlenül. Mind a kinematikai ágon, csak a frame_ok szakaszokon.
JOINTS = ("könyök", "térd", "váll", "csípő")
ENDPOINTS = {"csukló": "wrist", "boka": "ankle"}
SIDE_EN = {"bal": "left", "jobb": "right"}
VT_GROUPS = ("sebesseg", "simasag", "ritmus", "koordinacio", "mozgastartomany")
# a zajküszöb szimulációjához: névleges szegmenshosszak [m] (a technikai tábla mediánjai kerekítve) és
# névleges ízületi szög [°] (nyugodt állás; 0°-nál a bezárt szög zaja egyenirányítódna)
VT_SEG_M = {"felkar": 0.27, "alkar": 0.25, "comb": 0.43, "labszar": 0.38, "torzs": 0.55}
VT_NOMINAL_DEG = {"könyök": 20.0, "térd": 10.0, "váll": 15.0, "csípő": 10.0}
VT_TURN_WIN_S = 1.0     # [s] forduló: a törzs hossztengely körüli elfordulása ekkora ablakban ...
VT_TURN_DEG = 30.0      # [°] ... legalább ennyi (átlagosan 30°/s, mint a TURN_RATE_DEG_S; a lépésenkénti
#                         törzsrotáció, ±5–10° 1 Hz körül, 1 s-os ablakban kiátlagolódik)
VT_KNEE_PROM_DEG = 20.0     # [°] lépésesemény: a térdhajlítás (lendítőfázis) legalább ekkora kiemelkedésű csúcsa
VT_MIN_BOUT_STEPS = 2        # egyenes járásszakasz: legalább ennyi egymáshoz csatlakozó lépés (3 váltakozó térdcsúcs)
VT_TURNS = " (fordulókkal)"  # az ízületcsoport-név toldaléka: ugyanaz a jellemző a fordulók kivágása NÉLKÜL (leíró)
VT_KNEE_MIN_DIST_S = 0.5    # [s] ugyanazon térd két csúcsa között legalább ennyi (a kettős lépés ≥ 0,6 s)
VT_PHASE_CUTOFF_HZ = 2.0    # [Hz] a Hilbert-fázis előtt aluláteresztő szűrés (a térdszög erős 2. felharmonikusa miatt)
VT_MAX_LAG_S = 0.5      # [s] a váll–térd keresztkorreláció keresési tartománya (±; kb. fél kettős lépés)
VT_MIN_SWING_DEG = 2.0  # [°] a karlendítés (szagittális vállszög) legkisebb RMS-e a járásszakaszokban
VT_MIN_ROM_DEG = 5.0    # [°] a bal–jobb tartomány-szimmetriához a két oldal átlagos tartománya legalább ennyi
VEGTAG_FEATURES = []


def vegtag_feature(name, group, unit, tasks, parts, min_s=MIN_RELIABLE_S):
    def deco(func):
        VEGTAG_FEATURES.append(Feature(name, group, unit, tasks, "kinematikai", tuple(parts), func, min_s))
        return func
    return deco


def _vt_parts(names):
    # ("térd", ...) -> ("bal térd", "jobb térd", "térd", ...); az oldal nélküli név a két oldal átlaga
    return tuple(p for n in names for p in (f"bal {n}", f"jobb {n}", n))


JOINT_PARTS, ENDPOINT_PARTS = _vt_parts(JOINTS), _vt_parts(ENDPOINTS)
VT_LEG_PARTS, VT_ARM_LEG_PARTS = ("láb", "láb" + VT_TURNS), ("kar–láb", "kar–láb" + VT_TURNS)


def _straight(part):
    # a ritmus- és fázisjellemzők alapból csak az egyenes szakaszokon; a VT_TURNS toldalékú rész fordulókkal együtt
    return not part.endswith(VT_TURNS)


def _vt_sides(part):
    w = part.split(" ")
    return [(w[1], w[0])] if len(w) == 2 else [(part, "bal"), (part, "jobb")]


def _two_sided(part, one):
    """Egy oldalra ('bal térd') az one(név, oldal) értéke; oldal nélküli részre ('térd') a két oldal átlaga (NaN,
    ha bármelyik oldal hiányzik; a felhasznált idő a kisebbik)."""
    res = [(*one(n, s), "")[:3] for n, s in _vt_sides(part)]
    if len(res) == 1:
        return res[0]
    vals, sec = [r[0] for r in res], min(r[1] for r in res)
    if not np.all(np.isfinite(vals)):
        return np.nan, sec, next(r[2] for r in res if not np.isfinite(r[0])) or "valamelyik oldal hiányzik"
    return float(np.mean(vals)), sec, ""


def _angle_between(u, v):
    c = np.sum(u * v, -1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1))
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def joint_angle(ctx, joint, side):
    """Ízületi szögjel képkockánként [°]: két testszegmens egymáshoz viszonyított szöge.
    - könyök: hajlítás = 180° − a (váll–könyök–csukló) bezárt szög; 0° = nyújtott kar;
    - térd: hajlítás = 180° − a (csípő–térd–boka) bezárt szög; 0° = nyújtott láb;
    - váll: a felkar (váll → könyök) és a törzs lefelé mutató tengelye (nyak → csípőközép) közti szög;
      0° = a kar a törzs mentén lóg, 90° = a törzsre merőleges (pl. T-pose);
    - csípő: a comb (csípő → térd) és a törzs lefelé mutató tengelye közti szög; 0° = a comb a törzs vonalában.
    Csak pontok különbségeiből és azok szögéből áll, ezért a koordináta-rendszer forgatására érzéketlen."""
    def make():
        kp, s = ctx.kp, SIDE_EN[side]
        if joint == "könyök":
            a, b, c = (kp[:, KP[f"{s}_{n}"]] for n in ("shoulder", "elbow", "wrist"))
            return 180.0 - _angle_between(a - b, c - b)
        if joint == "térd":
            a, b, c = (kp[:, KP[f"{s}_{n}"]] for n in ("hip", "knee", "ankle"))
            return 180.0 - _angle_between(a - b, c - b)
        down = kp[:, HIP_MID] - kp[:, KP["neck"]]
        root, dist = ("shoulder", "elbow") if joint == "váll" else ("hip", "knee")
        return _angle_between(kp[:, KP[f"{s}_{dist}"]] - kp[:, KP[f"{s}_{root}"]], down)
    return ctx.cached(("vt_angle", joint, side), make)


def sagittal_angle(ctx, joint, side):
    """Előjeles szagittális szög a törzs saját koordináta-rendszerében [°] (váll vagy csípő): a felkar, illetve a
    comb iránya a törzs előre (F) és lefelé (−U) tengelyének síkjában, atan2(v·F, v·(−U)); + = előre lendül.
    A törzs-rendszer (trunk_frame) a váz pontjaiból épül, ezért ez is két szegmens viszonya, forgatásra érzéketlen.
    A karlendítéshez kell: a bezárt (előjel nélküli) vállszög a függőlegesen áthaladó lengést egyenirányítaná."""
    def make():
        L, U, F = ctx.trunk_frame()
        s = SIDE_EN[side]
        root, dist = ("shoulder", "elbow") if joint == "váll" else ("hip", "knee")
        v = ctx.kp[:, KP[f"{s}_{dist}"]] - ctx.kp[:, KP[f"{s}_{root}"]]
        return np.degrees(np.arctan2(np.sum(v * F, -1), -np.sum(v * U, -1)))
    return ctx.cached(("vt_sag", joint, side), make)


def _angle_speed(ctx, joint, side):
    # az ízületi szög változási sebességének nagysága [°/s]; a felhasznált szakaszokon kívül NaN
    return ctx.cached(("vt_w", joint, side), lambda: np.abs(ctx.derivative(joint_angle(ctx, joint, side))))


@lru_cache(maxsize=None)
def noise_angle_speed_threshold(joint, fps, cutoff_hz, q=ACTIVE_Q, rho=NOISE_RHO):
    """Zajküszöb az ízületi szögsebességre [°/s]: a csak becslési zajból álló szögjel sebességének q-kvantilise.
    Mint a noise_speed_threshold: az ízület pontjaira a mért zajszintjével (NOISE_MM, ρ₁ = NOISE_RHO) AR(1)
    zajt szimulálunk egy névleges testhelyzetben (VT_SEG_M, VT_NOMINAL_DEG), ugyanúgy simítjuk, mint a tisztítás,
    és a szöget ugyanúgy számoljuk, mint a valódi adaton."""
    rng = np.random.default_rng([RANDOM_SEED, 7, JOINTS.index(joint), int(round(fps * 100))])
    T = int(NOISE_SIM_S * fps)
    a = np.radians(VT_NOMINAL_DEG[joint])
    down, bent = np.array([0.0, 1.0, 0.0]), np.array([0.0, np.cos(a), -np.sin(a)])
    sig = lambda g: np.array(NOISE_MM[g]) / 1000   # noqa: E731
    if joint in ("könyök", "térd"):
        l1, l2, g = ((VT_SEG_M["felkar"], VT_SEG_M["alkar"], ("törzs", "könyök", "csukló")) if joint == "könyök"
                     else (VT_SEG_M["comb"], VT_SEG_M["labszar"], ("törzs", "térd", "boka")))
        pts, sigma = np.stack([0 * down, l1 * down, l1 * down + l2 * bent]), np.stack([sig(x) for x in g])
    else:
        l1, g = (VT_SEG_M["felkar"], "könyök") if joint == "váll" else (VT_SEG_M["comb"], "térd")
        root = np.array([0.15, 0.03 if joint == "váll" else VT_SEG_M["torzs"], 0.0])
        # nyak, csípőközép (két csípőpont átlaga), az ízület töve, a távoli pont
        pts = np.stack([0 * down, VT_SEG_M["torzs"] * down, root, root + l1 * bent])
        sigma = np.stack([sig("törzs"), sig("törzs") / np.sqrt(2), sig("törzs"), sig(g)])
    x = pts + ar1_noise((T, len(pts), 3), sigma, rho, rng)
    if cutoff_hz is not None:
        x = lowpass(x, cutoff_hz, fps)
    if joint in ("könyök", "térd"):
        th = 180.0 - _angle_between(x[:, 0] - x[:, 1], x[:, 2] - x[:, 1])
    else:
        th = _angle_between(x[:, 3] - x[:, 2], x[:, 1] - x[:, 0])
    return float(np.quantile(np.abs(np.gradient(th)) * fps, q))


def _quantile_stat(ctx, x, how):
    v = x[ctx.used]
    if not len(v):
        return _nan()
    return float(np.median(v) if how == "median" else np.percentile(v, 90)), ctx.seconds, ""


def _endpoint_idx(name, side):
    return KP[f"{SIDE_EN[side]}_{ENDPOINTS[name]}"]


def _endpoint_accel(ctx, idx):
    # a pont medencéhez viszonyított gyorsulásának nagysága [m/s²] (szakaszonként kétszer deriválva)
    return ctx.cached(("vt_acc", idx),
                      lambda: np.linalg.norm(ctx.derivative(ctx.derivative(ctx.rel[:, idx])), axis=-1))


# ---------------------------------------------------------------- sebesség
def _vt_stat_feature(name, how, kind):
    label = "mediánja" if how == "median" else "90. percentilise"
    if kind == "szog":
        def func(ctx, part):
            return _two_sided(part, lambda j, s: _quantile_stat(ctx, _angle_speed(ctx, j, s), how))
        func.__doc__ = (f"Az ízületi szögsebesség nagyságának {label} [°/s] a felhasznált képkockákon: |dθ/dt|, ahol θ "
                        "az ízületi szögjel (joint_angle: könyök- és térdhajlítás, a felkar, illetve a comb szöge a "
                        "törzs tengelyéhez), a kinematikai ágon (6 Hz). Oldal nélküli ízületnél a két oldal átlaga. "
                        "Nyugalomban zajdominált (zajküszöb: noise_angle_speed_threshold).")
        return vegtag_feature(name, "sebesseg", "°/s", "mind", JOINT_PARTS)(func)
    if kind == "vegpont":
        def func(ctx, part):
            return _two_sided(part, lambda n, s: _quantile_stat(
                ctx, ctx.point_speed([_endpoint_idx(n, s)])[:, 0], how))
        func.__doc__ = (f"A végpont (csukló, boka) medencéhez (csípőközéphez) viszonyított 3D sebessége nagyságának "
                        f"{label} [cm/s] a felhasznált képkockákon. Oldal nélkül a két oldal átlaga.")
        return vegtag_feature(name, "sebesseg", "cm/s", "mind", ENDPOINT_PARTS)(func)

    def func(ctx, part):
        return _two_sided(part, lambda n, s: _quantile_stat(ctx, _endpoint_accel(ctx, _endpoint_idx(n, s)), how))
    func.__doc__ = (f"A végpont (csukló, boka) medencéhez viszonyított gyorsulása nagyságának {label} [m/s²] a "
                    "felhasznált képkockákon (a helyzet második deriváltja szakaszonként, a kinematikai ágon). "
                    "Simasági mutató: azonos sebesség mellett a nagyobb gyorsulás szaggatottabb mozgást jelent; a "
                    "mozgás mennyiségével is nő. Oldal nélkül a két oldal átlaga.")
    return vegtag_feature(name, "simasag", "m/s²", "mind", ENDPOINT_PARTS)(func)


for _how, _suffix in (("median", "median"), ("p90", "p90")):
    _vt_stat_feature(f"szogsebesseg_{_suffix}", _how, "szog")
    _vt_stat_feature(f"vegpont_sebesseg_{_suffix}", _how, "vegpont")


# ---------------------------------------------------------------- simaság
@vegtag_feature("szog_ldlj", "simasag", "–", "szandekos", JOINT_PARTS)
def szog_ldlj(ctx, part):
    """Log dimenzió nélküli jerk (LDLJ) az ízületi szög pályáján (a szögsebesség-profilon): mozgásszakaszonként
    (a szögsebesség a zajküszöb, noise_angle_speed_threshold fölött legalább 1 s-ig, a 0,1 s-nál rövidebb
    megszakításokat összevonva) −ln(T⁵ / ω_csúcs² · ∫ (d³θ/dt³)² dt), a szakaszok mediánja. Negatív; nagyobb
    (kevésbé negatív) = simább. NaN, ha nincs mozgásszakasz. Oldal nélkül a két oldal átlaga."""
    def one(j, s):
        th = joint_angle(ctx, j, s)
        segs = ctx.runs_above(_angle_speed(ctx, j, s), noise_angle_speed_threshold(j, ctx.fps, ctx.cutoff))
        if not segs:
            return _nan(reason=f"nincs legalább {MIN_MOVE_S:g} s-os mozgásszakasz")
        vals = [ldlj(th[a:b, None], ctx.fps) for a, b in segs]
        return float(np.nanmedian(vals)), sum(b - a for a, b in segs) / ctx.fps, ""
    return _two_sided(part, one)


for _how, _suffix in (("median", "median"), ("p90", "p90")):
    _vt_stat_feature(f"vegpont_gyorsulas_{_suffix}", _how, "gyorsulas")


# ---------------------------------------------------------------- mozgástartomány
def _rom(ctx, joint, side):
    x = joint_angle(ctx, joint, side)[ctx.used]
    if not len(x):
        return _nan()
    return float(np.subtract(*np.percentile(x, [95, 5]))), ctx.seconds, ""


@vegtag_feature("mozgastartomany_fok", "mozgastartomany", "°", "mind", JOINT_PARTS)
def mozgastartomany_fok(ctx, part):
    """Mozgástartomány: az ízületi szögjel (joint_angle) 95. és 5. percentilisének különbsége a felhasznált
    képkockákon [°]. Oldal nélkül a két oldal átlaga. A becslési zaj néhány fokkal növeli."""
    return _two_sided(part, lambda j, s: _rom(ctx, j, s))


# ---------------------------------------------------------------- egyenes járásszakaszok a térdszögből
def _refine_peak(x, p):
    # parabolikus csúcshely-finomítás: a szélsőérték eltolása [képkocka] a p körüli három pontból
    if 0 < p < len(x) - 1:
        den = x[p - 1] - 2 * x[p] + x[p + 1]
        if den != 0 and np.isfinite(den):
            return float(np.clip(0.5 * (x[p - 1] - x[p + 1]) / den, -0.5, 0.5))
    return 0.0


def straight_mask(ctx):
    """Egyenes (nem forduló) képkockák a felhasznált szakaszokon. A tájolás változása a törzs saját
    hossztengelye (U) körüli elfordulási sebességéből: ω = (dL/dt) · F [°/s], ahol (L, U, F) a törzs-rendszer
    (trunk_frame). Ez nem a kamera függőlegeséhez mért tájolás, ezért a kamera dőlésétől független. Forduló: a
    VT_TURN_WIN_S hosszú, a képkocka köré központosított ablakban (a szakasz szélén csonkolva) a törzs
    összesen legalább VT_TURN_DEG fokot fordul."""
    def make():
        L, U, F = ctx.trunk_frame()
        w = np.degrees(np.sum(ctx.derivative(L) * F, axis=-1))
        h = max(1, int(round(VT_TURN_WIN_S * ctx.fps / 2)))
        straight = np.zeros(len(w), dtype=bool)
        for a, b in ctx.segs:
            th = np.cumsum(w[a:b]) / ctx.fps
            i = np.arange(b - a)
            straight[a:b] = np.abs(th[np.minimum(i + h, b - a - 1)] - th[np.maximum(i - h, 0)]) < VT_TURN_DEG
        return straight
    return ctx.cached("vt_straight", make)


def knee_gait(ctx, straight_only=True):
    """Lépések és egyenes járásszakaszok a két térd hajlítási szögjeléből (gyorsítótárazva).

    Esemény: a térdhajlítás (joint_angle) legalább VT_KNEE_PROM_DEG kiemelkedésű csúcsa (a lendítőfázis legnagyobb
    hajlítása), térdenként legalább VT_KNEE_MIN_DIST_S távolságra, csak az egyenes szakaszokon (straight_mask: a
    fordulók kivágva); az idő parabolával képkockán belül finomítva. Lépés: két egymást követő, ellentétes oldali
    esemény STEP_S tartományba eső idővel. Járásszakasz: legalább VT_MIN_BOUT_STEPS egymáshoz csatlakozó lépés, az
    első esemény előtt és az utolsó után fél-fél lépésidővel (az egyenes szakaszon belül).
    straight_only=False: a fordulók kivágása nélkül, minden felhasznált szakaszon (leíró kiegészítés).
    Visszaad: ({oldal: hajlítás}, lépések [(kezdet, vég, oldal, lépésidő [s])], járásszakaszok [(kezdet, vég)])."""
    def make():
        flex = {s: joint_angle(ctx, "térd", s) for s in ("bal", "jobb")}
        dist = max(1, int(round(VT_KNEE_MIN_DIST_S * ctx.fps)))
        steps, bouts = [], []
        for a, b in runs(straight_mask(ctx) & ctx.used if straight_only else ctx.used):
            ev = []
            for s, sign in (("bal", 1), ("jobb", -1)):
                x = flex[s][a:b]
                ev += [(p + _refine_peak(x, p), sign) for p in find_peaks(x, prominence=VT_KNEE_PROM_DEG,
                                                                         distance=dist)[0]]
            ev.sort()
            cur = []
            for (p0, s0), (p1, s1) in zip(ev[:-1], ev[1:]):
                dt = (p1 - p0) / ctx.fps
                ok = s0 != s1 and STEP_S[0] <= dt <= STEP_S[1]
                if ok:
                    cur.append((a + p0, a + p1, s1, dt))
                if (not ok or (p1, s1) == ev[-1]) and cur:
                    if len(cur) >= VT_MIN_BOUT_STEPS:
                        half = 0.5 * np.mean([c[3] for c in cur]) * ctx.fps
                        bouts.append((max(a, int(np.floor(cur[0][0] - half))),
                                      min(b, int(np.ceil(cur[-1][1] + half)) + 1)))
                    steps += cur
                    cur = []
        return flex, steps, bouts
    return ctx.cached(("vt_gait", straight_only), make)


def _knee_rhythm(ctx, straight=True):
    """A térdszögjel ritmusa az egyenes járásszakaszokon: a két térd hajlítási jelének szakaszokon összegzett,
    normált autokorrelációja (bout_autocorr; a két térd átlaga), első csúcsa a STRIDE_LAG_S tartományban
    (first_ac_peak), a helye parabolával finomítva. Visszaad: (fő frekvencia [Hz] = 1 / periódus, a csúcs értéke,
    felhasznált s, NaN-ok)."""
    def make():
        flex, steps, bouts = knee_gait(ctx, straight)
        sec = sum(b - a for a, b in bouts) / ctx.fps
        if sec < MIN_GAIT_S:
            return np.nan, np.nan, sec, f"rövid {'egyenes ' if straight else ''}járásszakaszok ({sec:.1f} s < {MIN_GAIT_S:g} s)"
        max_lag = int(round(STRIDE_LAG_S[1] * ctx.fps)) + 1
        (r1, n), (r2, _) = (bout_autocorr(flex[s], bouts, max_lag) for s in ("bal", "jobb"))
        r = np.where(np.isfinite(r1) & np.isfinite(r2), (r1 + r2) / 2, np.nan)
        lag, val = first_ac_peak(r, n, ctx.fps, STRIDE_LAG_S, MIN_AC_PAIRS_S * ctx.fps)
        if not np.isfinite(val):
            return np.nan, np.nan, sec, "nincs autokorreláció-csúcs 0,6–2,5 s-nál"
        k = int(round(lag * ctx.fps))
        return ctx.fps / (k + _refine_peak(r, k)), val, sec, ""
    return ctx.cached(("vt_rhythm", straight), make)


@vegtag_feature("terd_kadencia", "ritmus", "lépés/perc", "helyvaltoztatas", VT_LEG_PARTS, min_s=0.0)
def terd_kadencia(ctx, part):
    """Kadencia a térdszögjel fő frekvenciájából [lépés/perc]: 120 · f, ahol f a térdhajlítás fő frekvenciája
    (1 / az autokorreláció első csúcsának helye; _knee_rhythm) az egyenes járásszakaszokon (knee_gait: a
    fordulók a törzs elfordulásából kivágva). A térdszög kettős lépésenként periodikus, egy kettős lépés két
    lépés. A 2. és a 4. feladatban. NaN, ha az egyenes járásszakaszok együtt MIN_GAIT_S-nél rövidebbek, vagy
    nincs autokorreláció-csúcs. A „… (fordulókkal)” ízületcsoport (itt és a többi ritmus- és fázisjellemzőnél)
    ugyanez a fordulók kivágása nélkül: leíró kiegészítés, mert a felvételek egyenes szakaszai rövidek."""
    f, _, sec, why = _knee_rhythm(ctx, _straight(part))
    return 120.0 * f, sec, why


@vegtag_feature("terd_lepesido_cv", "ritmus", "–", "helyvaltoztatas", VT_LEG_PARTS, min_s=0.0)
def terd_lepesido_cv(ctx, part):
    """A lépésidő változékonysága a térdszögjelből: a lépésidők (két egymást követő, ellentétes oldali
    térdhajlítás-csúcs közti idő az egyenes szakaszokon; knee_gait) variációs együtthatója, szórás (ddof = 1) /
    átlag. Nagyobb = szabálytalanabb. NaN, ha MIN_STEPS-nél kevesebb lépés van."""
    dt = _step_times(knee_gait(ctx, _straight(part))[1], ctx.fps)
    if len(dt) < MIN_STEPS:
        return _nan(float(dt.sum()), f"kevés lépés ({len(dt)} < {MIN_STEPS})")
    return float(np.std(dt, ddof=1) / np.mean(dt)), float(dt.sum())


@vegtag_feature("terd_szabalyossag", "ritmus", "–", "helyvaltoztatas", VT_LEG_PARTS, min_s=0.0)
def terd_szabalyossag(ctx, part):
    """A járás szabályossága a térdszögjelből: a térdhajlítás normált autokorrelációjának első csúcsa a
    kettős lépés tartományában (0,6–2,5 s), az egyenes járásszakaszokon, a két térd átlaga (_knee_rhythm);
    1 = a kettős lépések pontosan ismétlődnek. NaN, mint a terd_kadencia."""
    _, reg, sec, why = _knee_rhythm(ctx, _straight(part))
    return reg, sec, why


# ---------------------------------------------------------------- koordináció
def _bout_phase(x, fps):
    # a jel pillanatnyi fázisa egy járásszakaszon: aluláteresztő szűrés (a felharmonikusok ellen) → trend le → Hilbert
    if len(x) > 18:
        x = lowpass(x, VT_PHASE_CUTOFF_HZ, fps)
    return np.angle(hilbert(detrend(x)))


def _phase_pairs(ctx, pairs, bouts):
    # e^(iΔφ) a jelpárokra, a járásszakaszok szélét (HILBERT_EDGE_S) levágva, összefűzve
    edge = int(round(HILBERT_EDGE_S * ctx.fps))
    z = [np.exp(1j * (_bout_phase(x[a:b], ctx.fps) - _bout_phase(y[a:b], ctx.fps)))[edge:b - a - edge]
         for x, y in pairs for a, b in bouts if b - a > 2 * edge + 2]
    return np.concatenate(z) if z else np.array([])


def _knee_phase(ctx, straight=True):
    def make():
        flex, _, bouts = knee_gait(ctx, straight)
        sec = sum(b - a for a, b in bouts) / ctx.fps
        if sec < MIN_GAIT_S:
            return np.nan, np.nan, sec, f"rövid {'egyenes ' if straight else ''}járásszakaszok ({sec:.1f} s < {MIN_GAIT_S:g} s)"
        z = _phase_pairs(ctx, [(flex["bal"], flex["jobb"])], bouts)
        if not len(z):
            return np.nan, np.nan, sec, "a járásszakaszok a fázishoz túl rövidek"
        m = z.mean()
        return float(np.abs(m)), float(180.0 - np.degrees(np.abs(np.angle(m)))), sec, ""
    return ctx.cached(("vt_knee_phase", straight), make)


@vegtag_feature("terd_fazis_csatolas", "koordinacio", "–", "helyvaltoztatas", VT_LEG_PARTS, min_s=0.0)
def terd_fazis_csatolas(ctx, part):
    """A két térd fáziskapcsolatának erőssége járás közben: a bal és a jobb térdhajlítás Hilbert-fázisának
    különbségéből a fázisszinkronizációs index (PLV = |átlag e^(iΔφ)|) az egyenes járásszakaszokon (knee_gait;
    a jelek 2 Hz-en szűrve, szakaszonként trendmentesítve, a szélekről 0,25 s levágva). 0–1; 1 = állandó
    fáziskülönbség. NaN, ha az egyenes járásszakaszok együtt MIN_GAIT_S-nél rövidebbek."""
    plv, _, sec, why = _knee_phase(ctx, _straight(part))
    return plv, sec, why


@vegtag_feature("terd_fazis_elteres_fok", "koordinacio", "°", "helyvaltoztatas", VT_LEG_PARTS, min_s=0.0)
def terd_fazis_elteres_fok(ctx, part):
    """A két térd fázisviszonyának eltérése az ellenfázistól [°]: 180° − |a bal és a jobb térdhajlítás átlagos
    relatív fázisa| (körkörös átlag; lásd terd_fazis_csatolas). 0° = pontos ellenfázis (a szokásos járásminta),
    180° = a két térd együtt hajlik. NaN, mint a terd_fazis_csatolas."""
    _, dev, sec, why = _knee_phase(ctx, _straight(part))
    return dev, sec, why


def _arm_leg(ctx, straight=True):
    """Az ellentétes kar–láb párok (bal váll – jobb térd, jobb váll – bal térd) koordinációja az egyenes
    járásszakaszokon: a váll előjeles szagittális szöge (sagittal_angle) és a térdhajlítás (joint_angle).
    Visszaad: (PLV, keresztkorrelációs késleltetés [s], felhasznált s, NaN-ok)."""
    def make():
        flex, _, bouts = knee_gait(ctx, straight)
        sec = sum(b - a for a, b in bouts) / ctx.fps
        if sec < MIN_GAIT_S:
            return np.nan, np.nan, sec, f"rövid {'egyenes ' if straight else ''}járásszakaszok ({sec:.1f} s < {MIN_GAIT_S:g} s)"
        sh = {s: sagittal_angle(ctx, "váll", s) for s in ("bal", "jobb")}
        swing = min(float(np.sqrt(np.mean(np.concatenate([detrend(sh[s][a:b]) for a, b in bouts]) ** 2)))
                    for s in sh)
        if swing < VT_MIN_SWING_DEG:
            return np.nan, np.nan, sec, f"nincs mérhető karlendítés (RMS {swing:.1f}° < {VT_MIN_SWING_DEG:g}°)"
        pairs = [(sh["bal"], flex["jobb"]), (sh["jobb"], flex["bal"])]
        z = _phase_pairs(ctx, pairs, bouts)
        plv = float(np.abs(z.mean())) if len(z) else np.nan
        K = int(round(VT_MAX_LAG_S * ctx.fps))
        cc = []
        for k in range(-K, K + 1):      # k > 0: a váll jele k képkockával a térdé előtt jár
            num = e1 = e2 = 0.0
            for x, y in pairs:
                for a, b in bouts:
                    u, v = x[a:b] - x[a:b].mean(), y[a:b] - y[a:b].mean()
                    u, v = (u[:len(u) - k], v[k:]) if k >= 0 else (u[-k:], v[:len(v) + k])
                    num, e1, e2 = num + u @ v, e1 + u @ u, e2 + v @ v
            cc.append(num / np.sqrt(e1 * e2) if e1 * e2 > 0 else np.nan)
        cc = np.array(cc)
        if not np.isfinite(cc).any():
            return plv, np.nan, sec, "a keresztkorreláció nem számolható"
        j = int(np.nanargmax(cc))
        return plv, float((j + _refine_peak(cc, j) - K) / ctx.fps), sec, "" if np.isfinite(plv) else \
            "a járásszakaszok a fázishoz túl rövidek"
    return ctx.cached(("vt_arm_leg", straight), make)


@vegtag_feature("vall_terd_fazis_csatolas", "koordinacio", "–", "helyvaltoztatas", VT_ARM_LEG_PARTS, min_s=0.0)
def vall_terd_fazis_csatolas(ctx, part):
    """Az ellentétes kar–láb pár fáziscsatolása járás közben: a váll előjeles szagittális szöge (a felkar a törzs
    saját rendszerében) és az ellenoldali térd hajlítása közti Hilbert-fáziskülönbség fázisszinkronizációs
    indexe (PLV), a két páron (bal váll – jobb térd, jobb váll – bal térd) és az egyenes járásszakaszokon
    együtt (mint a terd_fazis_csatolas). 0–1. NaN, ha az egyenes járásszakaszok MIN_GAIT_S-nél rövidebbek, vagy
    a karlendítés RMS-e VT_MIN_SWING_DEG alatti."""
    plv, _, sec, why = _arm_leg(ctx, _straight(part))
    return plv, sec, why


@vegtag_feature("vall_terd_keses_s", "koordinacio", "s", "helyvaltoztatas", VT_ARM_LEG_PARTS, min_s=0.0)
def vall_terd_keses_s(ctx, part):
    """Az ellentétes kar–láb pár keresztkorrelációs késleltetése [s]: a váll szagittális szöge és az ellenoldali
    térdhajlítás keresztkorrelációjának maximumhelye ±VT_MAX_LAG_S-on belül (a két páron és az egyenes
    járásszakaszokon összegezve, szakaszonként az átlagot levonva; a hely parabolával finomítva). Pozitív: a
    váll jele jár előbb. NaN, mint a vall_terd_fazis_csatolas."""
    _, lag, sec, why = _arm_leg(ctx, _straight(part))
    return lag, sec, why


@vegtag_feature("tartomany_aszimmetria", "koordinacio", "%", "helyvaltoztatas", JOINTS)
def tartomany_aszimmetria(ctx, part):
    """A bal–jobb mozgástartomány szimmetriája: 100 · |R_bal − R_jobb| / ((R_bal + R_jobb) / 2) [%], ahol R az
    ízület mozgástartománya (mozgastartomany_fok: p95 − p5) a felhasznált képkockákon. 0 = szimmetrikus. A 2. és
    a 4. feladatban. NaN, ha a két oldal átlagos tartománya VT_MIN_ROM_DEG alatti (nincs érdemi mozgás)."""
    (l, sec, _), (r, _, _) = (_rom(ctx, part, s) for s in ("bal", "jobb"))
    if not np.isfinite(l + r):
        return _nan()
    if (l + r) / 2 < VT_MIN_ROM_DEG:
        return _nan(sec, f"nincs érdemi mozgás (tartomány {(l + r) / 2:.1f}° < {VT_MIN_ROM_DEG:g}°)")
    return float(100 * abs(l - r) / ((l + r) / 2)), sec, ""


# ------------------------------------------------------------------ számítás
def recording_features(rec, cfg, branch, pair_id="", only_branch=True, registry=None):
    """Egy tisztított felvétel jellemzői az adott ágon (hosszú/tidy sorok). Csak a feladatnál értelmes
    jellemzők; ismeretlen feladatnál semmi (a hívó figyelmeztet). only_branch=False: minden jellemzőt
    kiszámol ezen az adaton, a saját ágától függetlenül (a tisztítás-érzékenység vizsgálatához).
    registry: a jellemzők listája (alap: FEATURES; a végtagjellemzőké: VEGTAG_FEATURES)."""
    ctx = Context(rec, cfg, branch)
    subject, task, _ = io.parse_name(rec["name"])
    meta = {"felvetel": rec["name"], "par": pair_id, "alany": subject, "csoport": io.group_of(rec["name"]),
            "feladat": task}
    rows = []
    for f in (FEATURES if registry is None else registry):
        if (only_branch and f.branch != branch) or task not in task_set(f.tasks):
            continue
        for part in f.parts:
            value, sec, *why = f.func(ctx, part)
            ok = np.isfinite(value)
            rows.append({**meta, "jellemzo": f.name, "jellemzocsoport": f.group, "izuletcsoport": part,
                         "ertek": value, "mertekegyseg": f.unit, "felhasznalt_s": round(float(sec), 2),
                         "keves_adat": bool(sec < f.min_s), "ag": branch,
                         "nan_ok": "" if ok else (why[0] if why and why[0] else "nincs érték")})
    return rows, ctx


def feature_table(names=None, data_dir=io.DATA_DIR, fps_info=None, pairs=None, configs=None, on_record=None,
                  refs=None, registry=None):
    """Az összes felvétel jellemzői tidy táblában; ágonként egyszer tisztít (egyszerre egy felvétel).

    configs: {ág: CleanConfig}; alapból a configs/kinematikai.json és configs/finom.json.
    refs: kész alanyonkénti referencia (a T-pose paraméterek a két ágban azonosak); None: ágonként itt számolódik.
    registry: a jellemzők listája (alap: FEATURES).
    Visszaad: (DataFrame, figyelmeztetések listája).
    """
    names = names or io.list_recordings(data_dir)
    configs = configs or {b: CleanConfig.from_json(p) for b, p in BRANCH_CONFIGS.items()}
    pair_of = io.pair_of_subject(pairs) if pairs else {}
    warnings = [f"{n}: ismeretlen feladat ({io.task_of(n)!r}), nincs a FELADATOK táblában – kihagyva"
                for n in names if io.task_of(n) not in FELADATOK]
    rows, ok_masks = [], {}
    for branch, cfg in configs.items():
        for rec in iter_clean(names, data_dir, cfg, fps_info, refs):
            r, ctx = recording_features(rec, cfg, branch, pair_of.get(io.subject_of(rec["name"]), ""),
                                        registry=registry)
            rows += r
            prev = ok_masks.setdefault(rec["name"], ctx.frame_ok)
            if not np.array_equal(prev, ctx.frame_ok):
                warnings.append(f"{rec['name']}: a két ág frame_ok-ja eltér")
            if on_record is not None:
                on_record(rec, branch)
            del rec
    cols = ["felvetel", "par", "alany", "csoport", "feladat", "jellemzo", "jellemzocsoport", "izuletcsoport",
            "ertek", "mertekegyseg", "felhasznalt_s", "keves_adat", "ag", "nan_ok"]
    return pd.DataFrame(rows, columns=cols), warnings
