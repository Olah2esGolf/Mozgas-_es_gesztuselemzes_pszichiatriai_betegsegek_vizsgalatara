"""A tisztítás paraméterei.

Az alapértékek. Az FPS nem része a confignak:
felvételenként érkezik (lásd mozgas.io.recording_fps), mert a felvételek képkockasebessége
eltérhet egymástól.
"""
import json
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

DEFAULT_FPS = 29.86    # a mellékelt mp4-ek fejlécéből (≈30 fps); akkor használjuk, ha a felvételhez nincs megadva
# a DEFAULT_FPS forrásának jelölése (minden felvétel 29,86 fps-es)
DEFAULT_FPS_SOURCE = "megerősített"
RANDOM_SEED = 0       # minden véletlent használó lépés ezt a magot kapja


@dataclass(frozen=True)
class CleanConfig:
    LEN_TOL: float = 0.15          # a csont hossza a felvétel saját mediánjától ±15%-nál jobban eltér -> a csont vége gyanús
    FRAME_TOL: float = 0.10        # a hosszú csontok medián rövidülése >10% -> az egész frame gyanús (a test "összement")
    HAMPEL_WIN: int = 7            # futó medián ablak [frame] (~0,23 s)
    HAMPEL_K: float = 4.0          # kiugró, ha az eltérés > k · robusztus szórás ...
    HAMPEL_MIN: float = 0.04       # ... és legalább ennyi [m]
    MAX_GAP: int = 10              # [frame] (~0,33 s) ennél nem hosszabb kiesést interpolálunk
    CUTOFF_HZ: float | None = None  # testpontok simítása: None = kikapcsolva (a remegés-sáv megmarad); pl. 6.0 = Butterworth 6 Hz
    CAM_HAMPEL_MIN: float = 0.10   # [m] a cam_t kiugróihoz
    CAM_CUTOFF_HZ: float = 2.0     # Butterworth vágási frekvencia a cam_t-re
    TPOSE_MAX_DEG: float = 25.0    # T-pose: a karok legnagyobb eltérése a vízszintestől / nyújtottól [°]
    TPOSE_MAX_SPEED: float = 2.0   # m/s, csuklósebesség (a nyers adat zajos, ezért nem túl szigorú)
    # simítás a maszk és az interpoláció után (mozgas/smoothing.py); None: a CUTOFF_HZ dönt
    # (None -> nincs simítás, szám -> Butterworth), különben "none", "butter", "savgol", "median", "oneeuro", "kalman"
    SMOOTH_METHOD: str | None = None
    SG_WINDOW: int = 7             # Savitzky–Golay ablak [frame] (páratlan)
    SG_ORDER: int = 2              # Savitzky–Golay polinomfok
    MEDIAN_WIN: int = 3            # mediánszűrő ablak [frame]
    ONEEURO_MIN_CUTOFF: float = 1.0  # One Euro: vágási frekvencia nyugalomban [Hz]
    ONEEURO_BETA: float = 10.0     # One Euro: a vágási frekvencia növekedése a sebességgel [Hz / (m/s)]
    ONEEURO_D_CUTOFF: float = 1.0  # One Euro: a sebességbecslés simítása [Hz]
    KALMAN_Q: float = 10.0         # Kalman/RTS: a gyorsulás fehérzaj-sűrűsége [m²/s³] (állandó sebességű modell)
    KALMAN_R_SCALE: float = 1.0    # Kalman/RTS: a mérési zaj szorzója a mért zajszintjéhez képest
    FIX_BONE_LENGTHS: bool = True  # a tisztított vázra fix (T-pose) csonthossz kerül

    def to_dict(self):
        return asdict(self)

    def updated(self, **changes):
        return replace(self, **changes)

    @classmethod
    def from_dict(cls, d):
        # az aláhúzással kezdődő kulcsok megjegyzések (pl. "_indoklas" a configs/*.json fájlokban)
        d = {k: v for k, v in d.items() if not k.startswith("_")}
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"ismeretlen paraméter(ek): {', '.join(sorted(unknown))}")
        return cls(**d)

    @classmethod
    def from_json(cls, path):
        # a JSON-ban elég a felülírandó paramétereket megadni, a többi az alapérték marad
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


DEFAULT = CleanConfig()
