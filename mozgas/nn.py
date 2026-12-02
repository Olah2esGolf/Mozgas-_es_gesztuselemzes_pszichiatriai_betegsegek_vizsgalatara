"""Neurális háló a mozgásidősorokon: elkülöníti-e a csoportokat jobban, mint a jellemzőalapú modell, és segít-e a
megbízhatósági maszk? Feltáró elemzés; a kategóriák itt csak leírók.

ADAT (build_dataset, prepare; kimenet: outputs/nn/felvetelek.csv, ablakok.csv; tömb-gyorsítótár: outputs/nn/_adat.npz)
- Forrás: a finom ágú tisztított adat (outputs/clean_finom: nincs simítás, nincs fix csonthossz), az 1–4. feladat.
  Az 5. feladat és a sitting csak feltáró (K4). Csak a teljes párcsoportok alanyai (az egycsoportos párcsoport kimarad).
- Bemenet: a 30 BODY pont a csípőközéphez viszonyítva, alanyonként a testméretre normálva (subject_scale: a
  tisztítás referencia-csonthosszaiból), INPUT_GAIN-nel szorozva.
- Maszk: frame_ok (képkockánként), interpolated és long_gap (pontonként). Megbízható képkocka (frame_reliable): frame_ok,
  és egyetlen BODY pontja sem interpolált.
- Ablakok: WINDOW_S hosszúak. Kiértékeléskor EVAL_STEP_S lépésközzel, tanításkor véletlen kivágással. A WINDOW_S-nál
  rövidebb felvétel egyetlen, nullákkal kitöltött ablak; a kitöltés sehol nem számít bele az átlagolásba.

MODELL (TCN; build_model: egy modell, MultiTCN: M modell egyszerre)
- Rétegek: pontonkénti (1 × 1) konvolúció → időbeli konvolúció 2-es lépésközzel → két reziduális, tágított
  konvolúciós blokk → maszkolt átlagolás időben → a feladat one-hot kódja mellé → lineáris kimenet (logit).
  Kb. 12–13 ezer paraméter modellenként.
- Sok modell egyszerre (GPU-n): a MultiTCN M független modell, csoportosított konvolúcióval (groups = M). A modellek
  paraméterei diszjunktak, a veszteség a modellenkénti átlagok összege, az AdamW elemenként frissít. Így minden modell
  pontosan úgy tanul, mintha egyedül tanulna. Minden modell a saját magjából inicializálódik (fold_seed). A
  mintavétel és a dropout véletlenszámai a menet közös, a menet összetételéből rögzített generátorából jönnek.
- Augmentáció (csak tanításkor):
  - véletlen forgatás a függőleges (kamera y) tengely körül (egyenletes ±YAW_DEG);
  - skálázás (SCALE_RANGE);
  - a mért zajszintnek (smoothing.NOISE_MM, ρ₁ = features.NOISE_RHO) megfelelő AR(1) zaj.
- Tanítás: STEPS lépés; minden lépésben modellenként BATCH ablak, a tanító felvételek közül egyenletesen húzva
  (minden felvétel egyforma súlyú). Osztálysúlyozott BCE, AdamW, koszinuszos tanulási ráta.
- A hiperparaméterek rögzítettek, rácskeresés nincs.

VÁLTOZATOK (VARIANTS)
- a: maszk nélkül. A tisztított adat úgy, ahogy van; a hosszú kiesésekben a nyers becslés.
- b: a megbízhatatlan képkockák kizárva.
  - Az értékük a szomszédos megbízható képkockák közti lineáris áthidalás, hogy a háló se a nyers hibát, se egy
    felismerhető nullamintát ne lásson.
  - Kimaradnak az időbeli átlagolásból (maszkolt összegzés).
  - Csak a legalább MIN_WIN_RELIABLE arányban megbízható ablakok kerülnek be.
- c: a maszk bemeneti csatornaként (pontonként 1 = mért és megbízható, 0 = interpolált vagy hosszú kiesés). Tesztkor
  csupa egyes maszkkal is kiértékeljük (c1): ha ott legalább MASK_RELIANCE_DROP-pal romlik, a háló a maszkra
  támaszkodik, ami becslő-artefaktumra utal.
- d (kiegészítő): mint a b, de az ablak időbeli átlagát (a testtartást) kivonjuk, így csak a mozgás marad. A 7.6
  szerint a jel a kameradőlésre gyanús testtartás-jellemzőkből jön; a d ezt választja le, de csak részben (a dőlés a
  mozgás irányát is torzítja).

ALANYSZINTŰ DÖNTÉS: feladatonként az ablakok valószínűségeinek átlaga, majd ezek átlaga a feladatokon. Így a hosszabb
felvétel (pl. a betegek lassabb járása) nem kap nagyobb súlyt.

KERESZTVALIDÁCIÓ ÉS METRIKÁK: mint a 7.6-ban.
- Külső kör: leave-one-pair-group-out. Belső kör nincs, mert nincs mit választani.
- A metrikák, a bootstrap és a párcsoporton belüli permutáció a mozgas.ml függvényei.
- Az elsődleges pontszám N_SEEDS mag átlaga (együttes). A permutációs teszt ugyanígy, N_SEEDS maggal fut,
  permutációnként a teljes keresztvalidációval.
- A modellillesztés változékonyságát N_SEEDS_VAR maggal írjuk le (az első N_SEEDS ugyanaz).
- Összehasonlítás: a 7.6 jellemzőalapú modelljei (outputs/ml/alanyok.csv) és a csak-minőség modell. Ez utóbbi
  ugyanazokban a feladatokban (1–4.), ugyanazokon az alanyokon fut, a 7.6 módszerével (matched_quality). ΔAUC
  páros bootstrappal.
"""
import hashlib
import json
import math
import os
import textwrap
import time
import warnings
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from . import io, ml
from .config import RANDOM_SEED
from .features import NOISE_RHO
from .skeleton import BODY, JOINT_GROUP, KP, KP_NAMES, TREE_NAMES
from .smoothing import NOISE_MM

CLEAN_DIR = io.OUT_DIR / "clean_finom"
OUT_DIR = io.OUT_DIR / "nn"
DATA_FILE = "_adat.npz"
TASKS = ("1", "2", "3", "4")
FPS = 29.86
WINDOW_S = 6.0                 # [s] ablakhossz (a kért 4–8 s közepe; járásban ~5 lépésciklus)
EVAL_STEP_S = 3.0              # [s] a kiértékelő ablakok lépésköze (50% átfedés)
MIN_WIN_RELIABLE = 0.5         # (b), (d): az ablak képkockáinak legalább ennyi része megbízható
N_POINTS = len(BODY)

# modell (előre rögzítve)
HIDDEN = 24
DOWN_KERNEL = 7
KERNEL = 5
DILATIONS = (2, 4)
DROPOUT = 0.3
INPUT_GAIN = 4.0               # a testméretre normált koordináták szorzója (gyorsabb kezdeti tanulás)
# tanítás
STEPS = 600                    # optimalizálási lépés modellenként (~30 epoch: 148 felvétel × 4 ablak / 32)
BATCH = 32                     # ablak lépésenként, modellenként
LOSS_BLOCK = 20                # a tanító veszteséget ennyi lépésenként átlagolva mentjük
LR = 3e-3
WEIGHT_DECAY = 1e-2
# augmentáció
YAW_DEG = 180.0                # [°] forgatás a függőleges tengely körül: egyenletes ±YAW_DEG
SCALE_RANGE = (0.9, 1.1)
NOISE_FIR = 16                 # az AR(1) zaj impulzusválaszának hossza (ρ^16 ≈ 4·10⁻⁷)
NOISE_BANK = 20000             # [képkocka] a menetenként generált zajtár hossza
# ismétlések és döntési szabályok (előre rögzítve)
N_SEEDS = 3                    # az elsődleges (együttes) pontszám és a permutációs teszt magjai
N_SEEDS_VAR = 10               # a modellillesztés változékonyságának leírása (az első N_SEEDS ugyanaz)
SEED_STEP = 100
N_PERM = 100                   # a futásidő miatt (RTX 3060: ~25 perc / 100 permutáció / változat); bővíthető
N_PERM_QUALITY = ml.N_PERM     # a csak-minőség modell permutációi (gyors, mint a 7.6-ban)
N_BOOT = ml.N_BOOT
MASK_RELIANCE_DROP = 0.05      # (c): ha a csupa egyes maszkkal az AUC legalább ennyivel kisebb → a maszkra támaszkodik
BALANCE_PP = 10.0              # (b): az ablak-kizárás csoportkülönbsége ennyi százalékponttól jelzett (mint a K6)
MAX_MODELS = 204               # ennyi modell tanul egyszerre (GPU-memória; 4 permutáció × 3 mag × 17 fold)
AMP = True                     # GPU-n bf16 vegyes pontosság a háló számításaiban (~1,9× gyorsabb; a veszteség fp32)
EVAL_BATCH = 16                # kiértékeléskor ennyi ablak modellenként egy lépésben
CACHE_VERSION = 1

VARIANTS = {
    "a": {"nev": "(a) maszk nélkül", "bemenet": "nyers", "atlagolas": "mind", "maszk_csatorna": False,
          "ablak_szuro": False, "kozepre": False},
    "b": {"nev": "(b) megbízhatatlan képkockák kizárva", "bemenet": "athidalt", "atlagolas": "megbizhato",
          "maszk_csatorna": False, "ablak_szuro": True, "kozepre": False},
    "c": {"nev": "(c) maszk bemeneti csatornaként", "bemenet": "nyers", "atlagolas": "mind", "maszk_csatorna": True,
          "ablak_szuro": False, "kozepre": False},
    "d": {"nev": "(d) kiegészítő: mint a (b), testtartás nélkül (ablakátlag kivonva)", "bemenet": "athidalt",
          "atlagolas": "megbizhato", "maszk_csatorna": False, "ablak_szuro": True, "kozepre": True},
}
VARIANT_ORDER = ("a", "b", "c", "d")
ONES = "c1"                    # a (c) kiértékelése csupa egyes maszkkal
EVAL_LABELS = {**{v: s["nev"] for v, s in VARIANTS.items()}, ONES: "(c) tesztkor csupa egyes maszkkal"}
# a 7.6 összehasonlítási modelljei (outputs/ml/alanyok.csv: elemzés, modell)
REFERENCE_MODELS = (("A", "logreg", "a terv elsődleges modellje (10 jellemző az elsődleges feladatban)"),
                    ("A", "rf", "a legjobb A-modell (random forest)"),
                    ("B", "logreg", "minden feladat, logisztikus regresszió"),
                    ("B", "rf", "a 7.6 legjobb modellje (B, random forest)"),
                    ("A3", "logreg", "a terv modellje a 4 kameradőlés-gyanús jellemző nélkül"))
REFERENCE_QUALITY = (("Q[2. és 3. feladat; nyers]", "logreg", "7.6: a terv csak-minőség alapja (2–3. feladat, nyers)"),
                     ("Q[2. és 3. feladat; illesztett]", "logreg", "7.6: 2–3. feladat, illesztett"),
                     ("Q[minden feladat; nyers]", "logreg", "7.6: minden feladat (1–5.), nyers"),
                     ("Q[minden feladat; illesztett]", "logreg", "7.6: minden feladat (1–5.), illesztett"))
PAIRWISE = (("b", "a", "segít-e a megbízhatatlan képkockák kizárása?"),
            ("c", "a", "segít-e a maszk bemenetként?"),
            ("c", "b", "maszk bemenetként vagy kizárás?"),
            ("d", "b", "mennyit ad a testtartás (a (b)-hez képest)?"))
PRIMARY_REFERENCE = ("A", "logreg")
BEST_REFERENCE = ("B", "rf")
# Más bemenetű változatok (pl. mozgas/nn_szogek.py: ízületi szögek). Az ottani modul
# tölti fel: EXTRA_VARIANTS {név: spec, benne "jel": a bemenet típusa}, SIGNALS {jel: objektum make_input(dd, rec,
# start, spec, M, aug, ones_mask) → (bemenet, pm) és n_inputs(spec)}, EXTRA_CONFIG (a gyorsítótár kulcsába). Üresen a
# VARIANTS és a gyorsítótár kulcsa változatlanok.
EXTRA_VARIANTS = {}
SIGNALS = {}
EXTRA_CONFIG = {}


def variant_spec(variant):
    return VARIANTS[variant] if variant in VARIANTS else EXTRA_VARIANTS[variant]


def eval_label(name):
    return EVAL_LABELS[name] if name in EVAL_LABELS else EXTRA_VARIANTS[name]["nev"]


def win_len(fps=FPS):
    return int(round(WINDOW_S * fps))


def seeds(n, base=RANDOM_SEED):
    return [base + i * SEED_STEP for i in range(n)]


def config_dict():
    """A futás minden, az eredményt befolyásoló beállítása (a gyorsítótár kulcsához és a futas_adatai.json-hoz)."""
    keys = ("TASKS", "FPS", "WINDOW_S", "EVAL_STEP_S", "MIN_WIN_RELIABLE", "HIDDEN", "DOWN_KERNEL", "KERNEL",
            "DILATIONS", "DROPOUT", "INPUT_GAIN", "STEPS", "BATCH", "LR", "WEIGHT_DECAY", "YAW_DEG", "SCALE_RANGE",
            "NOISE_FIR", "NOISE_BANK", "N_SEEDS", "SEED_STEP", "MASK_RELIANCE_DROP", "MAX_MODELS", "AMP",
            "CACHE_VERSION")
    g = globals()
    out = {k: (list(g[k]) if isinstance(g[k], tuple) else g[k]) for k in keys} | {"VARIANTS": VARIANTS}
    if EXTRA_VARIANTS:
        out |= {"EXTRA_VARIANTS": EXTRA_VARIANTS, **EXTRA_CONFIG}
    return out


# ------------------------------------------------------------------ adat
def subject_scale(bone_ref):
    """Az alany testmérete [m]: csípőközép–nyak + a két láb (csípő–térd + térd–boka) átlaga, a tisztítás
    referencia-csonthosszaiból (alanyonként azonos; T-pose, ennek hiányában a teljes felvétel mediánja)."""
    i = {n: k for k, n in enumerate(TREE_NAMES)}
    b = np.asarray(bone_ref, float)
    leg = lambda s: b[i[f"{s}_hip–{s}_knee"]] + b[i[f"{s}_knee–{s}_ankle"]]   # noqa: E731
    return float(b[i["hip_mid–neck"]] + 0.5 * (leg("left") + leg("right")))


def frame_reliable(frame_ok, interpolated):
    """Megbízható képkocka: frame_ok, és egyik BODY pontja sem interpolált."""
    return np.asarray(frame_ok, bool) & ~np.asarray(interpolated, bool).any(axis=1)


def bridge(x, good):
    """A nem megbízható képkockák értéke a szomszédos megbízható képkockák közti lineáris áthidalás (a széleken a
    legközelebbi megbízható érték). x: (T, ...); good: (T,) bool. Megbízható képkocka nélkül x változatlan."""
    good = np.asarray(good, bool)
    if good.all() or not good.any():
        return x.copy()
    t = np.arange(len(x))
    flat = x.reshape(len(x), -1)
    out = np.empty_like(flat)
    for j in range(flat.shape[1]):
        out[:, j] = np.interp(t, t[good], flat[good, j])
    return out.reshape(x.shape)


def noise_sigma():
    """(30, 3): a becslési zaj szórása [m] a BODY pontokra (smoothing.NOISE_MM, ízületcsoportonként és tengelyenként)."""
    return np.array([NOISE_MM[JOINT_GROUP[KP_NAMES[i]]] for i in BODY], float) / 1000


def recording_arrays(d):
    """Egy tisztított .npz (dict-szerű) → (x (T, 30, 3) a csípőközéphez viszonyítva, testméretre normálva,
    pontonként megbízható (T, 30) bool, frame_ok (T,), interpolált (T, 30), testméret [m])."""
    kp = np.asarray(d["keypoints_3d"], float)
    hip = kp[:, [KP["left_hip"], KP["right_hip"]]].mean(axis=1, keepdims=True)
    scale = subject_scale(d["bone_ref"])
    x = ((kp[:, BODY] - hip) / scale).astype(np.float32)
    interp = np.asarray(d["interpolated"], bool)[:, BODY]
    long_ = np.asarray(d["long_gap"], bool)[:, BODY]
    ok = np.asarray(d["frame_ok"], bool)
    return x, ~(interp | long_), ok, interp, scale


def build_dataset(clean_dir=CLEAN_DIR, pairs=None, tasks=TASKS, complete_only=True):
    """A felvételek tömbjei egymás után fűzve és a felvételtábla.

    Visszaad: dict(X (N, 30, 3) float32; R (N, 30) bool, pontonként megbízható; ok (N,) frame_ok; rel (N,)
    megbízható képkocka; recs: felvetel, alany, par, csoport, feladat, kezdet (eltolás N-ben), hossz, skala_m,
    frame_ok_arany, interpolalt_arany, megbizhato_arany)."""
    clean_dir = Path(clean_dir)
    pairs = io.load_pairs() if pairs is None else pairs
    pair_of = {p["alany"]: str(p["pair_group"]) for p in pairs}
    keep = set(io.complete_pair_groups(pairs)) if complete_only else {str(p["pair_group"]) for p in pairs}
    names = sorted((p.stem for p in clean_dir.glob("*.npz")), key=io.natural_key)
    names = [n for n in names if io.task_of(n) in tasks and pair_of.get(io.subject_of(n)) in keep]
    if not names:
        raise FileNotFoundError(f"nincs tisztított felvétel: {clean_dir}")
    X, R, OK, REL, rows, off = [], [], [], [], [], 0
    for n in names:
        with np.load(clean_dir / f"{n}.npz") as d:
            x, r, ok, interp, scale = recording_arrays(d)
        rel = frame_reliable(ok, interp)
        subj = io.subject_of(n)
        rows.append({"felvetel": n, "alany": subj, "par": pair_of[subj], "csoport": io.group_of(n),
                     "feladat": io.task_of(n), "kezdet": off, "hossz": len(x), "hossz_s": len(x) / FPS,
                     "skala_m": scale, "frame_ok_arany": float(ok.mean()),
                     "interpolalt_arany": float(interp.any(1).mean()), "megbizhato_arany": float(rel.mean())})
        X.append(x)
        R.append(r)
        OK.append(ok)
        REL.append(rel)
        off += len(x)
    return {"X": np.concatenate(X), "R": np.concatenate(R), "ok": np.concatenate(OK), "rel": np.concatenate(REL),
            "recs": pd.DataFrame(rows)}


def save_dataset(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, X=data["X"], R=data["R"], ok=data["ok"], rel=data["rel"],
             recs=np.array(data["recs"].drop(columns=[c for c in data["recs"] if c.startswith("_")])
                           .to_json(orient="records", force_ascii=False)))
    return path


def load_dataset(path):
    with np.load(path) as d:
        data = {k: d[k] for k in ("X", "R", "ok", "rel")}
        recs = pd.DataFrame(json.loads(str(d["recs"])))
    for c in ("felvetel", "alany", "par", "csoport", "feladat"):
        recs[c] = recs[c].astype(str)
    data["recs"] = recs
    return data


def data_checksum(data):
    h = hashlib.sha256()
    for k in ("X", "R", "ok", "rel") + (("Xr",) if "Xr" in data else ()):   # Xr: a tisztítatlan adat (nn_szogek)
        h.update(np.ascontiguousarray(data[k]).tobytes())
    h.update(data["recs"][["felvetel", "alany", "par", "csoport", "feladat", "kezdet", "hossz"]]
             .to_csv(index=False).encode())
    return h.hexdigest()[:16]


def prepare(data):
    """Származtatott tömbök: az áthidalt bemenet (b, d), a felvételenkénti eltolás, hossz, testméret, feladat-index és
    a kiértékelő ablakok táblája."""
    recs = data["recs"]
    data["offs"] = recs["kezdet"].to_numpy(np.int64)
    data["lens"] = recs["hossz"].to_numpy(np.int64)
    Xb = np.empty_like(data["X"])
    for o, T in zip(data["offs"], data["lens"]):
        Xb[o:o + T] = bridge(data["X"][o:o + T], data["rel"][o:o + T])
    data["Xb"] = Xb
    data["task_idx"] = np.array([TASKS.index(str(t)) for t in recs["feladat"]], np.int64)
    data["scale"] = recs["skala_m"].to_numpy(np.float32)
    data["windows"] = window_table(data)
    return data


def window_starts(T, L, step):
    """A kiértékelő ablakok kezdetei: 0, step, …; az utolsó ablak a felvétel végéhez igazítva (hogy a vége is
    benne legyen); T ≤ L esetén egyetlen, kitöltött ablak."""
    if T <= L:
        return np.array([0])
    s = list(range(0, T - L + 1, step))
    if s[-1] != T - L:
        s.append(T - L)
    return np.array(s)


def window_table(data, fps=FPS):
    """A kiértékelő ablakok: felvételenként WINDOW_S hosszú, EVAL_STEP_S lépésközű ablakok a maszk-arányokkal és a
    metaadatokkal. b_ervenyes: a (b) és a (d) változatban használható (megbízható arány ≥ MIN_WIN_RELIABLE)."""
    L, step = win_len(fps), int(round(EVAL_STEP_S * fps))
    rows = []
    for k, r in enumerate(data["recs"].itertuples(index=False)):
        o, T = int(r.kezdet), int(r.hossz)
        for s in window_starts(T, L, step):
            e = min(T, s + L)
            ok = data["ok"][o + s:o + e]
            rel = data["rel"][o + s:o + e]
            rows.append({"rec": k, "felvetel": r.felvetel, "alany": r.alany, "par": r.par, "csoport": r.csoport,
                         "feladat": r.feladat, "kezdet": int(s), "veg": int(e), "kezdet_s": s / fps,
                         "kitoltes": int(L - (e - s)), "frame_ok_arany": float(ok.mean()),
                         "interpolalt_arany": float((ok & ~rel).mean()), "megbizhato_arany": float(rel.mean())})
    w = pd.DataFrame(rows)
    w["b_ervenyes"] = w["megbizhato_arany"] >= MIN_WIN_RELIABLE - 1e-12
    return w


def eligible_starts(data, k, L, filtered):
    """A tanító kivágások lehetséges kezdetei egy felvételen; filtered (b, d): csak a legalább MIN_WIN_RELIABLE
    arányban megbízható ablakok."""
    o, T = int(data["offs"][k]), int(data["lens"][k])
    if T <= L:
        s = np.array([0])
        frac = np.array([data["rel"][o:o + T].mean()])
    else:
        s = np.arange(T - L + 1)
        c = np.concatenate([[0], np.cumsum(data["rel"][o:o + T])])
        frac = (c[s + L] - c[s]) / L
    return s[frac >= MIN_WIN_RELIABLE - 1e-12] if filtered else s


# ------------------------------------------------------------------ eszköz
def _torch():
    import torch
    return torch


def setup_device(device="auto"):
    """Az eszköz kiválasztása és a determinisztikus beállítások (azonos parancs → azonos eredmény ugyanazon a gépen)."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch = _torch()
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("a CUDA nem érhető el (CPU-s torch, vagy nincs GPU); --device cpu")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    if device == "cpu":
        torch.set_num_threads(max(1, os.cpu_count() // 2))
    return device


def device_info(device):
    torch = _torch()
    info = {"eszkoz": device, "torch": torch.__version__, "cuda": torch.version.cuda}
    if device == "cuda":
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


def device_data(data, device):
    """Az adat az eszközön (GPU-n a teljes adat ~170 MB) és a tanító kivágások kezdőpont-táblái."""
    torch = _torch()
    L = win_len()
    t = lambda a, dt=None: torch.as_tensor(np.array(a, copy=True), dtype=dt, device=device)   # noqa: E731
    tabs = {}
    for filt in (False, True):
        rows = [eligible_starts(data, k, L, filt) for k in range(len(data["lens"]))]
        tab = np.zeros((len(rows), max(1, max(len(r) for r in rows))), np.int64)
        for k, r in enumerate(rows):
            tab[k, :len(r)] = r
        tabs[filt] = (t(tab), t(np.array([len(r) for r in rows], np.int64)))
    out = {"X": t(data["X"]), "Xb": t(data["Xb"]), "R": t(data["R"]), "rel": t(data["rel"]),
           "offs": t(data["offs"]), "lens": t(data["lens"]), "task": t(data["task_idx"]),
           "scale": t(data["scale"], torch.float32), "sigma": t(noise_sigma(), torch.float32), "tabs": tabs,
           "device": device}
    if "Xr" in data:                     # a tisztítatlan (nyers) adat, ha van (nn_szogek)
        out["Xr"] = t(data["Xr"])
    return out


# ------------------------------------------------------------------ bemenet
def gather(dd, rec, start, variant, ones_mask=False):
    """Ablakok az eszközön. rec, start: (N,) long tenzorok. Visszaad: x (N, L, 30, 3), átlagolási maszk pm (N, L),
    pontonkénti megbízhatóság r (N, L, 30), valódi (nem kitöltött) képkockák present (N, L).
    ones_mask: r csupa egyes a valódi képkockákon. (d): az ablak pm-mel súlyozott időbeli átlaga kivonva."""
    torch = _torch()
    spec = variant_spec(variant)
    L = win_len()
    T = dd["lens"][rec]
    pos = start[:, None] + torch.arange(L, device=rec.device)[None]
    present = pos < T[:, None]
    idx = dd["offs"][rec][:, None] + torch.minimum(pos, T[:, None] - 1)
    src = dd["Xb"] if spec["bemenet"] == "athidalt" else dd["X"]
    pres = present.float()
    x = src[idx] * pres[..., None, None]
    pm = (dd["rel"][idx] & present).float() if spec["atlagolas"] == "megbizhato" else pres
    r = pres[..., None].expand(-1, -1, N_POINTS) if ones_mask else (dd["R"][idx] & present[..., None]).float()
    if spec["kozepre"]:
        w = pm / pm.sum(1, keepdim=True).clamp(min=1.0)
        x = (x - torch.einsum("nl,nljc->njc", w, x)[:, None]) * pres[..., None, None]
    return x, pm, r, present


def noise_bank(gen, device, n=None):
    """Egységnyi szórású AR(1) zaj (ρ₁ = NOISE_RHO), (n, 30, 3); menetenként egyszer generálva, a kötegek véletlen
    kezdőpontú szeleteket kapnak belőle."""
    torch = _torch()
    n = n or NOISE_BANK
    K = NOISE_FIR
    h = math.sqrt(1 - NOISE_RHO ** 2) * NOISE_RHO ** torch.arange(K, dtype=torch.float32, device=device)
    w = torch.randn(N_POINTS * 3, 1, n + K - 1, generator=gen, device=device)
    e = torch.nn.functional.conv1d(w, h.flip(0).view(1, 1, K))[:, 0]          # (90, n)
    return e.T.reshape(n, N_POINTS, 3).contiguous()


def augment(x, present, scale_m, sigma, gen, bank):
    """Augmentáció ((N, L, 30, 3)): forgatás a függőleges (y) tengely körül (egyenletes ±YAW_DEG), skálázás
    (SCALE_RANGE), AR(1) becslési zaj (sigma: NOISE_MM [m], a testméretre normálva; a noise_bank véletlen
    szeletei). A kitöltés nulla marad."""
    torch = _torch()
    N, L = x.shape[:2]
    dev = x.device
    th = (torch.rand(N, generator=gen, device=dev) * 2 - 1) * math.radians(YAW_DEG)
    c, s = torch.cos(th)[:, None, None], torch.sin(th)[:, None, None]
    x = torch.stack([c * x[..., 0] + s * x[..., 2], x[..., 1], -s * x[..., 0] + c * x[..., 2]], dim=-1)
    lo, hi = SCALE_RANGE
    x = x * (lo + (hi - lo) * torch.rand(N, 1, 1, 1, generator=gen, device=dev))
    st = torch.randint(0, len(bank) - L + 1, (N,), generator=gen, device=dev)
    e = bank[st[:, None] + torch.arange(L, device=dev)[None]]                     # (N, L, 30, 3)
    sig = sigma[None] / scale_m[:, None, None]                                     # (N, 30, 3)
    return x + e * sig[:, None] * present.float()[:, :, None, None]


def n_inputs(variant):
    spec = variant_spec(variant)
    if spec.get("jel"):
        return SIGNALS[spec["jel"]].n_inputs(spec)
    return 3 * N_POINTS + (N_POINTS if spec["maszk_csatorna"] else 0)


def to_input(x, r, variant, M):
    """(M·B, L, 30, 3) koordináták [+ (M·B, L, 30) maszk], modellenként B ablak (modell-főrendben) →
    (B, M·C, L) a csoportosított konvolúcióhoz."""
    MB, L = x.shape[:2]
    feats = (x * INPUT_GAIN).reshape(MB, L, 3 * N_POINTS)
    if variant_spec(variant)["maszk_csatorna"]:
        feats = _torch().cat([feats, r], dim=2)
    return to_model_layout(feats, M)


def to_model_layout(feats, M):
    """(M·B, L, C) csatornák, modellenként B ablak (modell-főrendben) → (B, M·C, L) a csoportosított konvolúcióhoz."""
    MB, L, C = feats.shape
    return feats.view(M, MB // M, L, C).permute(1, 0, 3, 2).reshape(MB // M, M * C, L).contiguous()


def make_input(dd, rec, start, variant, M, aug=None, ones_mask=False):
    """A háló bemenete és az átlagolási maszk egy ablak-kötegre. aug: (gen, bank) tanításkor (augmentáció), None
    kiértékeléskor. A koordináta-bemenet: gather → augment → to_input. Más bemenet-típus (spec["jel"]) a
    SIGNALS regiszterből. Visszaad: (bemenet (B, M·C, L), pm (M·B, L))."""
    spec = variant_spec(variant)
    if spec.get("jel"):
        return SIGNALS[spec["jel"]].make_input(dd, rec, start, spec, M, aug, ones_mask)
    x, pm, r, present = gather(dd, rec, start, variant, ones_mask=ones_mask)
    if aug is not None:
        x = augment(x, present, dd["scale"][rec], dd["sigma"], *aug)
    return to_input(x, r, variant, M), pm


# ------------------------------------------------------------------ modell
def build_model(c_in, n_tasks=len(TASKS)):
    """Egyetlen modell (a paraméterszámhoz és a MultiTCN modellenkénti inicializálásához)."""
    torch = _torch()
    nn = torch.nn

    class TCN(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Conv1d(c_in, HIDDEN, 1)
            self.down = nn.Conv1d(HIDDEN, HIDDEN, DOWN_KERNEL, stride=2, padding=DOWN_KERNEL // 2)
            self.blocks = nn.ModuleList([nn.Conv1d(HIDDEN, HIDDEN, KERNEL, dilation=d, padding=d * (KERNEL - 1) // 2)
                                         for d in DILATIONS])
            self.head = nn.Linear(HIDDEN + n_tasks, 1)

    return TCN()


def n_params(c_in):
    return int(sum(p.numel() for p in build_model(c_in).parameters()))


def build_multi(M, c_in, n_tasks=len(TASKS)):
    """M független TCN egy modulban (csoportosított konvolúció, groups = M)."""
    torch = _torch()
    nn = torch.nn

    class MultiTCN(nn.Module):
        def __init__(self):
            super().__init__()
            self.M, self.c_in, self.n_tasks = M, c_in, n_tasks
            self.inp = nn.Conv1d(M * c_in, M * HIDDEN, 1, groups=M)
            self.down = nn.Conv1d(M * HIDDEN, M * HIDDEN, DOWN_KERNEL, stride=2, padding=DOWN_KERNEL // 2, groups=M)
            self.blocks = nn.ModuleList([nn.Conv1d(M * HIDDEN, M * HIDDEN, KERNEL, dilation=d,
                                                   padding=d * (KERNEL - 1) // 2, groups=M) for d in DILATIONS])
            self.drop = nn.Dropout(DROPOUT)
            self.head_w = nn.Parameter(torch.zeros(M, HIDDEN + n_tasks))
            self.head_b = nn.Parameter(torch.zeros(M))

        @torch.no_grad()
        def load_single(self, m, single):
            # az m-edik modell paraméterei egy önálló TCN-ből
            sl = slice(m * HIDDEN, (m + 1) * HIDDEN)
            for name in ("inp", "down"):
                getattr(self, name).weight[sl] = getattr(single, name).weight
                getattr(self, name).bias[sl] = getattr(single, name).bias
            for mine, theirs in zip(self.blocks, single.blocks):
                mine.weight[sl] = theirs.weight
                mine.bias[sl] = theirs.bias
            self.head_w[m] = single.head.weight[0]
            self.head_b[m] = single.head.bias[0]

        def forward(self, x, pool_mask, task):
            # x: (B, M·C, L); pool_mask: (B, M, L); task: (B, M) → logit (B, M)
            act = nn.functional.gelu
            h = act(self.down(act(self.inp(x))))
            for conv in self.blocks:
                h = h + act(conv(self.drop(h)))
            B, _, L2 = h.shape
            h = h.view(B, self.M, HIDDEN, L2)
            m = pool_mask[:, :, ::2][..., :L2]
            pooled = (h * m[:, :, None]).sum(-1) / m.sum(-1, keepdim=True).clamp(min=1.0)
            feat = torch.cat([self.drop(pooled), nn.functional.one_hot(task, self.n_tasks).float()], -1)
            return torch.einsum("bmf,mf->bm", feat, self.head_w) + self.head_b

    return MultiTCN()


def fold_seed(seed, k):
    return int(np.random.SeedSequence([int(seed), int(k)]).generate_state(1)[0] % (2 ** 31))


def _autocast(device):
    torch = _torch()
    if AMP and device == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    import contextlib
    return contextlib.nullcontext()


def chunk_seed(variant, specs):
    """A menet véletlenszám-magja a menet összetételéből (változat, mag, fold, permutáció; a címke-megfordítás nem
    számít bele, hogy a szivárgás-próba ugyanazt a véletlen sorozatot kapja)."""
    key = json.dumps([variant, [(int(s["seed"]), int(s["k"]), s.get("tag")) for s in specs]], default=str)
    return int(np.random.SeedSequence([RANDOM_SEED, zlib.crc32(key.encode())]).generate_state(1)[0] % (2 ** 31))


# ------------------------------------------------------------------ tanítás és kiértékelés egy menetben
def train_eval(dd, data, subjects, variant, specs, steps=STEPS, detail=False):
    """M = len(specs) modell tanítása egyszerre, majd a kiértékelésük a saját teszt párcsoportjukon.

    specs elemei: dict(seed, k, group, labels {alany: 0/1}, tag, flip_test). Visszaad: modellenként egy dict
    (variant, seed, k, group, tag, subjects, scores, [scores_ones], train_subjects, train_groups; detail: windows,
    p, [p1], loss)."""
    torch = _torch()
    dev = dd["device"]
    M = len(specs)
    spec = variant_spec(variant)
    recs = data["recs"]
    tab, cnt = dd["tabs"][spec["ablak_szuro"]]
    cnt_np = cnt.cpu().numpy()
    par = recs["par"].astype(str).to_numpy()
    lab_rec = np.zeros((M, len(recs)), np.float32)
    lists, tests = [], []
    for m, sp in enumerate(specs):
        lab = dict(sp["labels"])
        test = par == str(sp["group"])
        if sp.get("flip_test"):
            lab.update({a: 1 - lab[a] for a in set(recs.loc[test, "alany"])})
        lab_rec[m] = recs["alany"].map(lab).to_numpy(np.float32)
        lists.append(np.flatnonzero(~test & (cnt_np > 0)))
        tests.append(test)
    nR = np.array([len(x) for x in lists])
    train_list = np.zeros((M, nR.max()), np.int64)
    for m, x in enumerate(lists):
        train_list[m, :len(x)] = x
    pos = np.array([lab_rec[m, lists[m]].sum() for m in range(M)])
    pw = (nR - pos) / np.maximum(pos, 1.0)

    seed_c = chunk_seed(variant, specs)
    torch.manual_seed(seed_c)
    gen = torch.Generator(device=dev).manual_seed(seed_c)
    c_in = n_inputs(variant)
    model = build_multi(M, c_in)
    for m, sp in enumerate(specs):
        torch.manual_seed(fold_seed(sp["seed"], sp["k"]))
        model.load_single(m, build_model(c_in))
    torch.manual_seed(seed_c)
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(steps, 1))
    bank = noise_bank(gen, dev)
    t_list, t_nR = torch.as_tensor(train_list, device=dev), torch.as_tensor(nR, device=dev)
    t_y = torch.as_tensor(lab_rec, device=dev)
    t_pw = torch.as_tensor(pw, dtype=torch.float32, device=dev)
    sp_ = torch.nn.functional.softplus
    model.train()
    hist, acc = [], torch.zeros(M, device=dev)
    for step in range(steps):
        ri = (torch.rand(M, BATCH, generator=gen, device=dev) * t_nR[:, None]).long()
        rec = t_list.gather(1, torch.minimum(ri, t_nR[:, None] - 1))                     # (M, B)
        si = (torch.rand(M, BATCH, generator=gen, device=dev) * cnt[rec]).long()
        start = tab[rec, torch.minimum(si, cnt[rec] - 1)]
        inp, pm = make_input(dd, rec.reshape(-1), start.reshape(-1), variant, M, aug=(gen, bank))
        with _autocast(dev):
            logit = model(inp, pm.view(M, BATCH, -1).transpose(0, 1), dd["task"][rec].T)
        logit = logit.float()
        y = t_y.gather(1, rec).T                                                          # (B, M)
        loss_bm = t_pw * y * sp_(-logit) + (1 - y) * sp_(logit)
        loss_m = loss_bm.mean(0)
        opt.zero_grad(set_to_none=True)
        loss_m.sum().backward()
        opt.step()
        sched.step()
        acc += loss_m.detach()
        if (step + 1) % LOSS_BLOCK == 0 or step + 1 == steps:
            n_in = (step % LOSS_BLOCK) + 1
            hist.append((acc / n_in).cpu().numpy())
            acc.zero_()
    model.eval()

    # kiértékelés: modellenként a saját teszt párcsoportjának ablakai
    W = data["windows"]
    valid_w = W["b_ervenyes"].to_numpy() if spec["ablak_szuro"] else np.ones(len(W), bool)
    win_rec = W["rec"].to_numpy()
    per_model = [np.flatnonzero(np.isin(win_rec, np.flatnonzero(t)) & valid_w) for t in tests]
    evals = [False, True] if spec["maszk_csatorna"] else [False]
    probs = {o: [np.empty(len(w)) for w in per_model] for o in evals}
    Wmax = max(1, max(len(w) for w in per_model))
    w_rec = torch.as_tensor(np.array(W["rec"], np.int64), device=dev)
    w_start = torch.as_tensor(np.array(W["kezdet"], np.int64), device=dev)
    with torch.no_grad():
        for b in range(0, Wmax, EVAL_BATCH):
            ids = np.zeros((M, EVAL_BATCH), np.int64)
            ok = np.zeros((M, EVAL_BATCH), bool)
            for m, w in enumerate(per_model):
                part = w[b:b + EVAL_BATCH]
                ids[m, :len(part)] = part if len(part) else 0
                ok[m, :len(part)] = True
            t_ids = torch.as_tensor(ids.reshape(-1), device=dev)
            for ones in evals:
                inp, pm = make_input(dd, w_rec[t_ids], w_start[t_ids], variant, M, ones_mask=ones)
                task = dd["task"][w_rec[t_ids]].view(M, EVAL_BATCH).T
                with _autocast(dev):
                    logit = model(inp, pm.view(M, EVAL_BATCH, -1).transpose(0, 1), task)
                p = torch.sigmoid(logit.float()).T.cpu().numpy()                           # (M, EVAL_BATCH)
                for m in range(M):
                    n = ok[m].sum()
                    if n:
                        probs[ones][m][b:b + n] = p[m, :n]
    hist = np.array(hist) if hist else np.zeros((0, M))
    out = []
    for m, sp in enumerate(specs):
        test_subj = sorted(set(recs.loc[tests[m], "alany"]), key=io.natural_key)
        Wm = W.iloc[per_model[m]]
        res = {"variant": variant, "seed": sp["seed"], "k": sp["k"], "group": str(sp["group"]), "tag": sp.get("tag"),
               "flip_test": bool(sp.get("flip_test")), "subjects": test_subj,
               "scores": subject_scores(Wm, probs[False][m], test_subj),
               "train_subjects": sorted(set(recs.loc[lists[m], "alany"])),
               "train_groups": sorted(set(recs.loc[lists[m], "par"].astype(str)))}
        if spec["maszk_csatorna"]:
            res["scores_ones"] = subject_scores(Wm, probs[True][m], test_subj)
        if detail:
            res.update({"windows": Wm.index.to_numpy(), "p": probs[False][m], "loss": hist[:, m]})
            if spec["maszk_csatorna"]:
                res["p1"] = probs[True][m]
        out.append(res)
    return out


def subject_scores(windows, p, subjects):
    """Alanyszintű pontszám: feladatonként az ablak-valószínűségek átlaga, majd ezek átlaga a feladatokon
    (ablak nélküli alany: NaN)."""
    w = windows[["alany", "feladat"]].assign(p=np.asarray(p, float))
    per_task = w.groupby(["alany", "feladat"])["p"].mean()
    return per_task.groupby(level=0).mean().reindex(list(subjects)).to_numpy(float)


def run_specs(dd, data, subjects, variant, specs, max_models=MAX_MODELS, steps=STEPS, detail=False, log=print,
              label=""):
    """A modellek menetekben (legfeljebb max_models egyszerre). A menetek összetétele a specs sorrendjéből
    rögzített, így az eredmény ugyanazzal a paranccsal reprodukálható. Generátor: menetenként az eredmények listája."""
    t0 = time.perf_counter()
    chunks = [specs[i:i + max_models] for i in range(0, len(specs), max_models)]
    for j, ch in enumerate(chunks, 1):
        res = train_eval(dd, data, subjects, variant, ch, steps, detail)
        if log is not None:
            el = time.perf_counter() - t0
            log(f"    {label}{variant}: {j}/{len(chunks)} menet ({sum(len(c) for c in chunks[:j])} modell, "
                f"{el / 60:.1f} perc, hátra ~{el / j * (len(chunks) - j) / 60:.1f} perc)")
        yield res


# ------------------------------------------------------------------ keresztvalidáció
def subject_table(data):
    """Az alanyok (par, alany, csoport) a 7.6 rögzített sorrendjében (ml.subject_frame)."""
    return ml.subject_frame(data["recs"][["par", "alany", "csoport"]])


def outer_groups(subjects):
    return ml._sorted_groups(subjects["par"].astype(str))


def cv_specs(subjects, labels, seed_list, tag=None, flip_test=False):
    """Egy teljes LOPO-kör modelljei magonként (mag-főrendben)."""
    lab = tuple(zip(subjects["alany"], (int(v) for v in labels)))
    return [dict(seed=s, k=k, group=g, labels=lab, tag=tag, flip_test=flip_test)
            for s in seed_list for k, g in enumerate(outer_groups(subjects))]


def collect(results, subjects):
    """Modell-eredmények → {(kiértékelés, mag): alanyszintű pontszám-vektor}; a (c)-nél a csupa egyes maszkkal
    kapott is (ONES kulcs)."""
    idx = {a: i for i, a in enumerate(subjects["alany"])}
    out = {}
    for r in results:
        keys = [(r["variant"], r["scores"])]
        if "scores_ones" in r:
            keys.append((ONES, r["scores_ones"]))
        for v, sc in keys:
            vec = out.setdefault((v, r["seed"]), np.full(len(subjects), np.nan))
            for a, val in zip(r["subjects"], sc):
                vec[idx[a]] = val
    return out


def ensemble(scores, name, seed_list):
    """A magok alanyszintű pontszámainak átlaga (az ablak nélküli alany 0,5: semleges)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m = np.nanmean(np.vstack([scores[(name, s)] for s in seed_list]), axis=0)
    return np.where(np.isfinite(m), m, 0.5)


def eval_names(variants):
    out = []
    for v in variants:
        out.append(v)
        if variant_spec(v)["maszk_csatorna"]:
            out.append(ONES)
    return out


# ------------------------------------------------------------------ ellenőrzések
def split_check_results(results, subjects):
    """A ténylegesen használt felosztás ellenőrzése a modell-eredményekből: a teszt párcsoport alanyai nincsenek a
    tanító felvételek alanyai között, a teszt párcsoport nincs a tanító párcsoportok között, és minden alany
    változatonként és magonként pontosan egyszer teszt. Hiba esetén AssertionError."""
    rows, problems, seen = [], [], {}
    for r in results:
        ov_s = set(r["subjects"]) & set(r["train_subjects"])
        ov_g = {r["group"]} & set(r["train_groups"])
        rows.append({"valtozat": r["variant"], "mag": r["seed"], "teszt_par": r["group"],
                     "teszt_alanyok": ", ".join(r["subjects"]), "n_tanito_alany": len(r["train_subjects"]),
                     "n_tanito_par": len(r["train_groups"]), "atfedes_alany": len(ov_s), "atfedes_par": len(ov_g)})
        for a in r["subjects"]:
            seen[(r["variant"], r["seed"], a)] = seen.get((r["variant"], r["seed"], a), 0) + 1
        if ov_s or ov_g:
            problems.append(f"{r['variant']}/{r['seed']}/{r['group']}")
    for v, s in {(r["variant"], r["seed"]) for r in results}:
        for a in subjects["alany"]:
            if seen.get((v, s, a), 0) != 1:
                problems.append(f"{v}/{s}/{a}: {seen.get((v, s, a), 0)}-szor teszt")
    if problems:
        raise AssertionError(f"átfedés a keresztvalidáció felosztásában: {problems[:10]}")
    return pd.DataFrame(rows)


def leakage_rows(base, flipped, tol=1e-6):
    """Szivárgás-próba: ugyanaz a menet (azonos összetétel és véletlen sorozat), de minden modellben a saját teszt
    alanyainak címkéje megfordítva → a tesztpontszám nem változhat. Egyben a modellek függetlenségét is ellenőrzi:
    a megfordított címkék a többi modell tanító alanyai, de azoknál a saját (változatlan) címkéjük érvényes."""
    fb = {(r["variant"], r["seed"], r["group"]): r for r in base}
    rows = []
    for r in flipped:
        b = fb[(r["variant"], r["seed"], r["group"])]
        d = float(np.nanmax(np.abs(np.asarray(b["scores"]) - np.asarray(r["scores"]))))
        rows.append({"valtozat": r["variant"], "mag": r["seed"], "teszt_par": r["group"], "max_elteres": d,
                     "rendben": bool(d <= tol)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ permutációs teszt
def _cache_dir(cache_dir, data, steps, seed_list):
    # a beállítások, az adat és a magok kulcsa; a permutációs címkék blokkonként a fájlnévben vannak, így több
    # permutációra bővítve (azonos maggal az első n kiosztás ugyanaz) a kész blokkok újra felhasználódnak
    h = hashlib.sha256()
    h.update(json.dumps({**config_dict(), "STEPS": steps, "magok": list(seed_list)}, sort_keys=True,
                        default=str).encode())
    h.update(data_checksum(data).encode())
    d = Path(cache_dir) / h.hexdigest()[:16]
    d.mkdir(parents=True, exist_ok=True)
    return d


def _block_file(cdir, variant, labels_block):
    if cdir is None:
        return None
    return cdir / f"{variant}_{hashlib.sha256(np.ascontiguousarray(labels_block).tobytes()).hexdigest()[:16]}.npz"


def perms_per_chunk(n_seeds, n_groups, max_models=MAX_MODELS):
    return max(1, max_models // max(1, n_seeds * n_groups))


def permutation_scores(dd, data, subjects, perm_labels, variant, seed_list, steps=STEPS, max_models=MAX_MODELS,
                       cache_dir=None, log=print):
    """Minden permutált címkézésre és magra a teljes keresztvalidáció. Egy menet néhány permutáció összes modellje
    (permutáció × mag × fold); a kész menetek a cache_dir-be kerülnek, így a megszakított futás ugyanazzal a
    paranccsal folytatható. Visszaad: {kiértékelés: (n_perm, n_mag, n_alany) pontszám-tömb}."""
    groups = outer_groups(subjects)
    P = perms_per_chunk(len(seed_list), len(groups), max_models)
    cdir = _cache_dir(cache_dir, data, steps, seed_list) if cache_dir is not None else None
    names = eval_names([variant])
    out = {n: np.full((len(perm_labels), len(seed_list), len(subjects)), np.nan) for n in names}
    blocks = [list(range(i, min(i + P, len(perm_labels)))) for i in range(0, len(perm_labels), P)]
    files = [_block_file(cdir, variant, perm_labels[b]) for b in blocks]
    t0, done_new = time.perf_counter(), 0
    for j, (block, f) in enumerate(zip(blocks, files), 1):
        if f is not None and f.exists():
            with np.load(f) as z:
                for n in names:
                    out[n][block] = z[n]
            continue
        specs = []
        for i in block:
            specs += cv_specs(subjects, perm_labels[i], seed_list, tag=int(i))
        res = train_eval(dd, data, subjects, variant, specs, steps)
        sc = collect([{**r, "seed": (r["tag"], r["seed"])} for r in res], subjects)
        part = {n: np.stack([np.stack([sc[(n, (i, s))] for s in seed_list]) for i in block]) for n in names}
        for n in names:
            out[n][block] = part[n]
        if f is not None:
            np.savez(f, **part)
        done_new += 1
        if log is not None:
            el = time.perf_counter() - t0
            left = sum(1 for ff in files[j:] if ff is None or not ff.exists())
            log(f"    permutáció {variant}: {block[-1] + 1}/{len(perm_labels)} ({el / 60:.1f} perc, "
                f"hátra ~{el / done_new * left / 60:.1f} perc)")
    return out


def null_auc(perm_scores, perm_labels, n_seeds):
    """A null-eloszlás: permutációnként az első n_seeds mag együttes pontszámának AUC-ja a permutált címkékkel."""
    out = []
    for i in range(len(perm_labels)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            s = np.nanmean(perm_scores[i, :n_seeds], axis=0)
        out.append(ml.auc(perm_labels[i], np.where(np.isfinite(s), s, 0.5)))
    return np.array(out)


# ------------------------------------------------------------------ kiértékelés
def evaluate(y, s, groups, n_boot=N_BOOT, seed=RANDOM_SEED):
    """A 7.6 metrikái (ml.evaluate; küszöb: 0,5 valószínűség)."""
    return ml.evaluate(y, s, groups, "logreg", n_boot, seed)


def delta_auc(y, s1, s2, groups, n_boot=N_BOOT, seed=RANDOM_SEED):
    """ΔAUC = AUC(s1) − AUC(s2) páros bootstrappal (ugyanazok a párcsoport-minták; ml.bootstrap_metrics)."""
    boot = ml.bootstrap_metrics(y, [s1, s2], groups, [0.5, 0.5], n_boot, seed)
    d = boot[:, 0, 0] - boot[:, 1, 0]
    d = d[np.isfinite(d)]
    lo, hi = np.percentile(d, [2.5, 97.5])
    return ml.auc(y, s1) - ml.auc(y, s2), float(lo), float(hi)


def nn_category(perm_p, delta_lo):
    """A terv 5.2 kategóriái, itt csak leíró címkeként (a neurális háló nem alapja következtetésnek)."""
    if not np.isfinite(perm_p):
        return "– (nincs permutációs teszt)"
    return ml.ml_category(perm_p, delta_lo) + " (leíró)"


def reference_scores(ml_dir, subjects):
    """A 7.6 kiegészítő gépi tanulásának alanyszintű pontszámai (outputs/ml/alanyok.csv) az alanyok sorrendjében:
    {(elemzés, modell): vektor}; csak a teljes (minden alanyra meglévő) pontszám-vektorok."""
    p = Path(ml_dir) / "alanyok.csv"
    if not p.exists():
        return {}
    a = pd.read_csv(p, dtype={"par": str, "alany": str})
    out = {}
    for (e, m), g in a.groupby(["elemzes", "modell"]):
        v = g.drop_duplicates("alany").set_index("alany")["pontszam"].reindex(subjects["alany"]).to_numpy(float)
        if np.isfinite(v).all():
            out[(e, m)] = v
    return out


def reference_perm_p(ml_dir):
    """A 7.6 permutációs p-értékei (outputs/ml/eredmenyek.csv; a csak-minőség modelleké az
    osszevetes_minoseggel.csv-ből): {(elemzés, modell): p}."""
    out = {}
    p = Path(ml_dir) / "eredmenyek.csv"
    if p.exists():
        e = pd.read_csv(p)
        out.update({(r.elemzes, r.modell): r.perm_p for r in e.itertuples()})
    p = Path(ml_dir) / "osszevetes_minoseggel.csv"
    if p.exists():
        o = pd.read_csv(p)
        for r in o.itertuples():
            if r.modell == "logreg" and np.isfinite(r.minoseg_perm_p):
                out.setdefault((r.minoseg_elemzes, "logreg"), r.minoseg_perm_p)
    return out


def matched_quality(windows_bias, subjects, y, groups, n_perm=N_PERM_QUALITY, n_boot=N_BOOT, n_jobs=1, tasks=TASKS):
    """A csak-minőség modell ugyanazokban a feladatokban (1–4.), ugyanazokon az alanyokon, a 7.6 módszerével:
    L2 logisztikus regresszió, beágyazott LOPO, a QC-mutatók nyersen és a körülményekre illesztve
    (ml.qc_matrix). Visszaad: {változat: ml.analyze eredménye + n_bemenet}."""
    out = {}
    for variant in ("nyers", "illesztett"):
        Xq, names = ml.qc_matrix(windows_bias, subjects, variant, tasks=tasks)
        out[variant] = ml.analyze(Xq, y, groups, "logreg", RANDOM_SEED, None, n_perm, n_boot, n_jobs)
        out[variant]["n_bemenet"] = len(names)
    return out


def balance_table(data, subjects):
    """(b), (d): az ablak-kizárás feladatonként és csoportonként (darabszámok; mint a K6): az érvényes ablakok
    aránya, és hány alanynak nincs egyetlen érvényes ablaka sem. jelzett: a csoportok közti különbség ≥ BALANCE_PP."""
    W = data["windows"]
    W = W[W["alany"].isin(set(subjects["alany"]))]
    rows = []
    for t in TASKS:
        row = {"feladat": t}
        for grp in ("kontroll", "beteg"):
            w = W[(W["feladat"] == t) & (W["csoport"] == grp)]
            per = w.groupby("alany")["b_ervenyes"].any()
            n_subj = int((subjects["csoport"] == grp).sum())
            row.update({f"ablak_{grp}": len(w), f"ervenyes_ablak_{grp}_pct": 100 * w["b_ervenyes"].mean(),
                        f"alany_ablak_nelkul_{grp}": int(n_subj - per.sum()),
                        f"alany_ablak_nelkul_{grp}_pct": 100 * (n_subj - per.sum()) / n_subj})
        row["ablak_kulonbseg_pp"] = row["ervenyes_ablak_kontroll_pct"] - row["ervenyes_ablak_beteg_pct"]
        row["alany_kulonbseg_pp"] = row["alany_ablak_nelkul_kontroll_pct"] - row["alany_ablak_nelkul_beteg_pct"]
        row["jelzett"] = bool(max(abs(row["ablak_kulonbseg_pp"]), abs(row["alany_kulonbseg_pp"])) >= BALANCE_PP)
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ a teljes elemzés
def run_nn(data, device="cuda", variants=VARIANT_ORDER, n_seeds=N_SEEDS, n_seeds_var=N_SEEDS_VAR, n_perm=N_PERM,
           n_perm_quality=N_PERM_QUALITY, steps=STEPS, max_models=MAX_MODELS, ml_dir=io.OUT_DIR / "ml",
           windows_bias=None, cache_dir=None, n_jobs=1, n_boot=N_BOOT, blind_seed=None, log=print,
           pairwise=PAIRWISE, extra_refs=None):
    """A teljes elemzés. data: a prepare() kimenete. blind_seed: vak próbafutás. Ekkor a címkék egy rögzített,
    párcsoporton belüli permutációja szerepel a valódiak helyett, így a kimenet nem eredmény, csak a kód
    ellenőrzése. pairwise: a változatok páros összevetései; extra_refs: függvény (alanytábla → további összehasonlító
    modellek listája, summarize). Visszaad: táblák (dict)."""
    t_all = time.perf_counter()
    timing = {}
    subjects = subject_table(data)
    groups = subjects["par"].astype(str).to_numpy()
    y_true = (subjects["csoport"] == "beteg").to_numpy(int)
    y = ml.permutation_labels(y_true, groups, 1, blind_seed)[0][0] if blind_seed is not None else y_true
    subjects = subjects.assign(cimke=y)
    seed_var = seeds(max(n_seeds_var, n_seeds))
    seed_main = seed_var[:n_seeds]
    dd = device_data(data, device)
    names = eval_names(variants)
    log(f"neurális háló: {len(subjects)} alany, {len(set(groups))} párcsoport, {len(data['recs'])} felvétel, "
        f"{len(data['windows'])} ablak; eszköz: {device}; változatok: {', '.join(variants)}; magok: {len(seed_var)} "
        f"(együttes: {n_seeds}); permutáció: {n_perm}" + ("; VAK PRÓBAFUTÁS" if blind_seed is not None else ""))

    # 1. megfigyelt keresztvalidáció, minden maggal
    t0 = time.perf_counter()
    results = {}
    for v in variants:
        res = []
        for part in run_specs(dd, data, subjects, v, cv_specs(subjects, y, seed_var), max_models, steps, True, log):
            res += part
        results[v] = res
    timing["megfigyelt_s"] = time.perf_counter() - t0
    all_res = [r for v in variants for r in results[v]]
    split = split_check_results(all_res, subjects)
    scores = {}
    for v in variants:
        scores.update(collect(results[v], subjects))

    # 2. szivárgás-próba: a (c) (vagy az első) változat első menete a teszt címkék megfordításával
    t0 = time.perf_counter()
    lv = "c" if "c" in variants else variants[0]
    first = cv_specs(subjects, y, seed_var)[:max_models]
    flipped = train_eval(dd, data, subjects, lv, [{**s, "flip_test": True} for s in first], steps)
    leak = leakage_rows(results[lv][:len(first)], flipped)
    timing["szivargas_s"] = time.perf_counter() - t0
    log(f"  felosztás: átfedés 0 ({len(split)} modell); szivárgás-próba: {int(leak['rendben'].sum())}/{len(leak)} "
        f"rendben (legnagyobb eltérés {leak['max_elteres'].max():.2g})")

    # 3. permutációs teszt
    t0 = time.perf_counter()
    perm_labels, exact = ml.permutation_labels(y, groups, n_perm, RANDOM_SEED) if n_perm else (np.zeros((0, len(y))), False)
    nulls = {}
    if n_perm:
        for v in variants:
            ps = permutation_scores(dd, data, subjects, perm_labels, v, seed_main, steps, max_models, cache_dir, log)
            for n, arr in ps.items():
                nulls[n] = null_auc(arr, perm_labels, n_seeds)
    timing["permutacio_s"] = time.perf_counter() - t0

    # 4. csak-minőség modell ugyanazokban a feladatokban
    t0 = time.perf_counter()
    quality = matched_quality(windows_bias, subjects, y, groups, n_perm_quality, n_boot, n_jobs) \
        if windows_bias is not None else {}
    timing["minoseg_s"] = time.perf_counter() - t0

    # 5. táblák
    t0 = time.perf_counter()
    tables = summarize(data, subjects, y, groups, variants, names, results, scores, nulls, exact, quality, seed_main,
                       seed_var, ml_dir, n_boot, blind_seed is not None, pairwise,
                       extra_refs(subjects) if extra_refs is not None else ())
    tables["felosztas_ellenorzes"] = split
    tables["szivargas_ellenorzes"] = leak
    timing["tablak_s"] = time.perf_counter() - t0
    timing["osszesen_s"] = time.perf_counter() - t_all
    tables["_meta"] = {"ido": timing, "vak": blind_seed is not None, "vak_mag": blind_seed, "n_perm": n_perm,
                       "n_perm_minoseg": n_perm_quality if quality else 0, "perm_egzakt": bool(exact),
                       "n_seeds": n_seeds, "n_seeds_var": len(seed_var), "magok": seed_var, "steps": steps,
                       "max_models": max_models, "valtozatok": list(variants),
                       "parameterek": {v: n_params(n_inputs(v)) for v in variants}, **device_info(device)}
    return tables


def summarize(data, subjects, y, groups, variants, names, results, scores, nulls, exact, quality, seed_main,
              seed_var, ml_dir, n_boot, blind, pairwise=PAIRWISE, extra_comp=()):
    """Az összes kimeneti tábla a megfigyelt pontszámokból, a null-eloszlásokból és a referencia-modellekből.
    extra_comp: további összehasonlító modellek (dict: csoport_tipus, modell, leiras, scores, perm_p)."""
    ens = {n: ensemble(scores, n, seed_main) for n in names}
    ens_all = {n: ensemble(scores, n, seed_var) for n in names}
    refs = reference_scores(ml_dir, subjects)
    ref_p = {} if blind else reference_perm_p(ml_dir)

    # csak-minőség alap: a két illesztett változat közül a nagyobb AUC-jú (terv 3.5)
    q_rows, q_best = [], None
    for qv, r in quality.items():
        if q_best is None or r["auc"] > quality[q_best]["auc"]:
            q_best = qv
    for qv, r in quality.items():
        q_rows.append({"csoport_tipus": "csak-minőség",
                       "modell": f"csak-minőség, 1–4. feladat ({qv})" + (" — az összehasonlítás alapja" if qv == q_best
                                                                         else ""),
                       "leiras": f"QC-mutatók az 1–4. feladatban, {qv}; L2 logisztikus regresszió, beágyazott LOPO "
                                 f"(ugyanazok az alanyok és feladatok, mint a hálónál)",
                       "scores": r["scores"], "perm_p": r["perm_p"], "n_perm": len(r["null"]),
                       "null_p95": float(np.percentile(r["null"], 95)) if len(r["null"]) else np.nan})
    s_q = quality[q_best]["scores"] if q_best else None
    s_ref = refs.get(PRIMARY_REFERENCE)
    s_best = refs.get(BEST_REFERENCE)

    rows, seed_rows, roc_rows, null_rows = [], [], [], []
    for n in names:
        ev = evaluate(y, ens[n], groups, n_boot)
        single = [ml.auc(y, np.where(np.isfinite(scores[(n, s)]), scores[(n, s)], 0.5)) for s in seed_var]
        for s, a in zip(seed_var, single):
            sc = np.where(np.isfinite(scores[(n, s)]), scores[(n, s)], 0.5)
            seed_rows.append({"kiertekeles": n, "mag": s, "egyuttesben": s in seed_main, "auc": a,
                              "kiegyensulyozott_pontossag": ml.metrics(y, sc, groups, 0.5)[1]})
        null = nulls.get(n, np.array([]))
        row = {"kiertekeles": n, "nev": eval_label(n), "n_alany": len(y), "n_par": len(set(groups)),
               "n_modell": len(seed_main) * len(set(groups)),
               **{k: v for k, v in ev.items() if k != "folds"},
               "perm_p": ml.perm_p(null, ev["auc"], exact) if len(null) else np.nan, "n_perm": len(null),
               "null_auc_median": float(np.median(null)) if len(null) else np.nan,
               "null_auc_p95": float(np.percentile(null, 95)) if len(null) else np.nan,
               "mag_auc_atlag": float(np.mean(single)), "mag_auc_szoras": float(np.std(single, ddof=1)),
               "mag_auc_min": float(np.min(single)), "mag_auc_max": float(np.max(single)),
               "egyuttes_auc_minden_mag": ml.auc(y, ens_all[n])}
        if s_q is not None:
            d, lo, hi = delta_auc(y, ens[n], s_q, groups, n_boot)
            row.update({"minoseg_alap": f"1–4. feladat ({q_best})", "auc_minoseg": quality[q_best]["auc"],
                        "delta_minoseg": d, "delta_minoseg_also": lo, "delta_minoseg_felso": hi})
        for key, s_r in (("terv", s_ref), ("legjobb_7_6", s_best)):
            if s_r is not None:
                d, lo, hi = delta_auc(y, ens[n], s_r, groups, n_boot)
                row.update({f"delta_{key}": d, f"delta_{key}_also": lo, f"delta_{key}_felso": hi})
        row["kategoria_leiro"] = nn_category(row["perm_p"], row.get("delta_minoseg_also", np.nan))
        rows.append(row)
        roc_rows.append(ml.roc_points(y, ens[n]).assign(kiertekeles=n))
        null_rows += [{"kiertekeles": n, "permutacio": i, "null_auc": a} for i, a in enumerate(null)]
    res_t = pd.DataFrame(rows)

    # egységes összevetés: háló, 7.6 jellemzőalapú, csak-minőség
    comp = []
    for n in names:
        r = res_t.set_index("kiertekeles").loc[n]
        comp.append({"csoport_tipus": "neurális háló", "modell": eval_label(n),
                     "leiras": f"TCN, {len(seed_main)} mag együttese, ablak-valószínűségek feladatonkénti átlaga",
                     "scores": ens[n], "perm_p": r["perm_p"], "n_perm": r["n_perm"], "null_p95": r["null_auc_p95"]})
    for key, model, desc in REFERENCE_MODELS:
        if (key, model) in refs:
            comp.append({"csoport_tipus": "jellemzőalapú (7.6)", "modell": f"{key}: {ml.MODELS[model]['nev']}",
                         "leiras": desc, "scores": refs[(key, model)], "perm_p": ref_p.get((key, model), np.nan),
                         "n_perm": np.nan, "null_p95": np.nan})
    comp += list(extra_comp)
    comp += q_rows
    for key, model, desc in REFERENCE_QUALITY:
        if (key, model) in refs:
            comp.append({"csoport_tipus": "csak-minőség", "modell": key, "leiras": desc, "scores": refs[(key, model)],
                         "perm_p": ref_p.get((key, model), np.nan), "n_perm": np.nan, "null_p95": np.nan})
    comp_rows, subj_rows = [], []
    for c in comp:
        ev = evaluate(y, c["scores"], groups, n_boot)
        row = {k: v for k, v in c.items() if k != "scores"}
        row.update({"auc": ev["auc"], "auc_also": ev["auc_also"], "auc_felso": ev["auc_felso"],
                    "kiegyensulyozott_pontossag": ev["kiegyensulyozott_pontossag"],
                    "erzekenyseg": ev["erzekenyseg"], "specificitas": ev["specificitas"],
                    "paros_helyes_arany": ev["paros_helyes_arany"]})
        if s_q is not None:
            d, lo, hi = delta_auc(y, c["scores"], s_q, groups, n_boot)
            row.update({"delta_minoseg": d, "delta_minoseg_also": lo, "delta_minoseg_felso": hi})
        if s_ref is not None:
            d, lo, hi = delta_auc(y, c["scores"], s_ref, groups, n_boot)
            row.update({"delta_terv": d, "delta_terv_also": lo, "delta_terv_felso": hi})
        comp_rows.append(row)
        subj_rows.append(subjects.assign(modell=c["modell"], csoport_tipus=c["csoport_tipus"], pontszam=c["scores"]))
    comp_t = pd.DataFrame(comp_rows)

    # a változatok egymáshoz képest (páros bootstrap): segít-e a maszk, és mit ad a testtartás
    pair_rows = []
    for n1, n2, desc in pairwise:
        if n1 in ens and n2 in ens:
            d, lo, hi = delta_auc(y, ens[n1], ens[n2], groups, n_boot)
            pair_rows.append({"valtozat": n1, "viszonyitas": n2, "kerdes": desc, "auc_valtozat": ml.auc(y, ens[n1]),
                              "auc_viszonyitas": ml.auc(y, ens[n2]), "delta_auc": d, "delta_also": lo,
                              "delta_felso": hi})

    # a maszkra támaszkodás: (c) valódi maszkkal vs csupa egyessel
    mask_t = pd.DataFrame()
    if ONES in names:
        d, lo, hi = delta_auc(y, ens["c"], ens[ONES], groups, n_boot)
        p_all = np.concatenate([r["p"] for r in results["c"]])
        p1_all = np.concatenate([r["p1"] for r in results["c"]])
        from scipy.stats import spearmanr
        mask_t = pd.DataFrame([{
            "auc_c": ml.auc(y, ens["c"]), "auc_c1": ml.auc(y, ens[ONES]), "auc_csokkenes": d,
            "csokkenes_also": lo, "csokkenes_felso": hi, "kuszob": MASK_RELIANCE_DROP,
            "tamaszkodik": bool(d >= MASK_RELIANCE_DROP),
            "ablak_abs_valtozas_atlag": float(np.mean(np.abs(p_all - p1_all))),
            "ablak_abs_valtozas_p95": float(np.percentile(np.abs(p_all - p1_all), 95)),
            "alany_spearman_rho": float(spearmanr(ens["c"], ens[ONES])[0]),
            "alany_atlag_valtozas": float(np.mean(ens[ONES] - ens["c"]))}])

    # feladatonként (leíró): ugyanazokból a modellekből, az alany × feladat ablak-átlagok
    W = data["windows"]
    task_rows, win_rows, loss_rows = [], [], []
    for v in variants:
        for key_p, n in (("p", v), ("p1", ONES)):
            if key_p not in results[v][0]:
                continue
            per = {}
            for r in results[v]:
                Wm = W.loc[r["windows"], ["alany", "feladat"]]
                ts = Wm.assign(p=r[key_p]).groupby(["alany", "feladat"])["p"].mean()
                for (a, t), val in ts.items():
                    per.setdefault((a, t), {})[r["seed"]] = val
                win_rows.append(pd.DataFrame({"ablak": r["windows"], "kiertekeles": n, "mag": r["seed"],
                                              "p": r[key_p]}))
            for t in TASKS:
                vals = np.array([np.mean([per[(a, t)][s] for s in seed_main if s in per.get((a, t), {})])
                                 if (a, t) in per and any(s in per[(a, t)] for s in seed_main) else np.nan
                                 for a in subjects["alany"]])
                m = np.isfinite(vals)
                yy, gg = y[m], groups[m]
                ok = 0 < yy.sum() < len(yy)
                task_rows.append({"kiertekeles": n, "feladat": t, "n_alany": int(m.sum()), "n_beteg": int(yy.sum()),
                                  "auc": ml.auc(yy, vals[m]) if ok else np.nan,
                                  "paros_helyes_arany": ml.metrics(yy, vals[m], gg, 0.5)[2] if ok else np.nan})
        for r in results[v]:
            for i, l in enumerate(r["loss"]):
                loss_rows.append({"valtozat": v, "mag": r["seed"], "teszt_par": r["group"],
                                  "lepes": (i + 1) * LOSS_BLOCK, "veszteseg": float(l)})

    subj_long = []
    for n in names:
        subj_long.append(subjects.assign(kiertekeles=n, mag="együttes", pontszam=ens[n]))
        for s in seed_var:
            subj_long.append(subjects.assign(kiertekeles=n, mag=str(s), pontszam=scores[(n, s)]))
    return {"eredmenyek": res_t, "osszevetes": comp_t, "magok": pd.DataFrame(seed_rows),
            "alanyok": pd.concat(subj_long, ignore_index=True),
            "osszevetes_alanyok": pd.concat(subj_rows, ignore_index=True),
            "feladatonkent": pd.DataFrame(task_rows), "maszk_tamaszkodas": mask_t,
            "valtozatok_kozott": pd.DataFrame(pair_rows),
            "ablak_predikciok": pd.concat(win_rows, ignore_index=True) if win_rows else pd.DataFrame(),
            "null": pd.DataFrame(null_rows), "roc": pd.concat(roc_rows, ignore_index=True),
            "tanitas_veszteseg": pd.DataFrame(loss_rows), "b_egyensuly": balance_table(data, subjects),
            "felvetelek": data["recs"], "ablakok": data["windows"]}


# ------------------------------------------------------------------ kimenet
def _f(v, d=2, sign=False):
    if v is None or not np.isfinite(v):
        return "–"
    s = f"{v:+.{d}f}" if sign else f"{v:.{d}f}"
    return s.replace(".", ",").replace("-", "−")


def _fp(p):
    if p is None or not np.isfinite(p):
        return "–"
    return "< 0,001" if p < 0.001 else _f(p, 3)


def verdict(lo, hi):
    """Egy ΔAUC 95%-os intervallumának olvasata (előre rögzítve): a 0 fölött → jobb, alatta → rosszabb, különben nem
    különíthető el."""
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "nincs adat"
    return "jobb" if lo > 0 else "rosszabb" if hi < 0 else "nem különíthető el"


def short_summary(t):
    """Röviden: az előre rögzített olvasati szabályok alkalmazása a táblákra, sablonmondatokkal."""
    r = t["eredmenyek"].set_index("kiertekeles")
    L = ["## Röviden (automatikusan, az előre rögzített szabályokból)", ""]
    for n in [v for v in ("a", "b", "c") if v in r.index]:
        x = r.loc[n]
        line = (f"- **{eval_label(n)}:** AUC {_f(x.auc)} [{_f(x.auc_also)}; {_f(x.auc_felso)}], perm. p = "
                f"{_fp(x.perm_p)}; {x.kategoria_leiro}.")
        if "delta_terv_also" in r:
            line += (f" A terv jellemzőalapú modelljéhez képest {verdict(x.delta_terv_also, x.delta_terv_felso)} "
                     f"(ΔAUC {_f(x.delta_terv, sign=True)} [{_f(x.delta_terv_also, sign=True)}; "
                     f"{_f(x.delta_terv_felso, sign=True)}]).")
        if "delta_minoseg_also" in r:
            line += (f" A csak-minőség modellhez képest {verdict(x.delta_minoseg_also, x.delta_minoseg_felso)} "
                     f"(ΔAUC {_f(x.delta_minoseg, sign=True)} [{_f(x.delta_minoseg_also, sign=True)}; "
                     f"{_f(x.delta_minoseg_felso, sign=True)}]).")
        L.append(line)
    pw = t.get("valtozatok_kozott", pd.DataFrame())
    for x in pw.itertuples():
        L.append(f"- **{x.kerdes}** {eval_label(x.valtozat)} vs {eval_label(x.viszonyitas)}: "
                 f"{verdict(x.delta_also, x.delta_felso)} (ΔAUC {_f(x.delta_auc, sign=True)} "
                 f"[{_f(x.delta_also, sign=True)}; {_f(x.delta_felso, sign=True)}]).")
    m = t.get("maszk_tamaszkodas", pd.DataFrame())
    if len(m):
        x = m.iloc[0]
        L.append(f"- **A (c) háló {'támaszkodik' if x.tamaszkodik else 'nem támaszkodik'} a maszkra:** csupa egyes "
                 f"maszkkal az AUC {_f(x.auc_c)} → {_f(x.auc_c1)} (küszöb: legalább {_f(x.kuszob)} csökkenés).")
    if "d" in r.index:
        x = r.loc["d"]
        L.append(f"- **Testtartás nélkül (d, kiegészítő):** AUC {_f(x.auc)} [{_f(x.auc_also)}; {_f(x.auc_felso)}], "
                 f"perm. p = {_fp(x.perm_p)}"
                 + (f"; a csak-minőség modellhez képest {verdict(x.delta_minoseg_also, x.delta_minoseg_felso)}"
                    if "delta_minoseg_also" in r else "") + ".")
    b = t.get("b_egyensuly", pd.DataFrame())
    if len(b) and b["jelzett"].any():
        f = ", ".join(f"{x.feladat}." for x in b.itertuples() if x.jelzett)
        L.append(f"- **A (b) és a (d) ablak-kizárása csoportfüggő** ({f} feladat; ≥ {_f(BALANCE_PP, 0)} százalékpont): "
                 f"ott a két csoport pontszáma eltérő arányban épül az adott feladatra.")
    L += ["- A neurális háló a terv 5.2 szerint nem alapja következtetésnek; minden kategória leíró.", ""]
    return L


def summary_md(t, meta, title="Neurális háló", note="", short=short_summary):
    """Generált, táblás összefoglaló (tablazatos_osszefoglalo.md); a szöveges értelmezés kézzel írandó."""
    L = [f"# {title}: generált, táblás összefoglaló", ""]
    if meta.get("vak"):
        L += ["> **VAK PRÓBAFUTÁS**: a címkék párcsoporton belül össze vannak keverve; a számok NEM eredmények, csak a "
              "kód működését mutatják.", ""]
    L += [f"*Utólagos, feltáró elemzés ({note}); a terv 5.2 szerint a neurális háló nem alapja "
          f"következtetésnek. · futás: {meta.get('idopont', '')} · eszköz: {meta.get('eszkoz')} "
          f"({meta.get('gpu', 'CPU')}) · {meta.get('n_seeds')} mag együttese ({meta.get('n_seeds_var')} mag a "
          f"változékonysághoz) · {meta.get('n_perm')} permutáció · {meta.get('steps')} lépés modellenként*", ""]
    L += short(t)
    r = t["eredmenyek"]
    L += ["## A változatok", "",
          "| változat | AUC [95%] | kiegy. pontosság | érz. / spec. | párcsoporton belüli sorrend | perm. p | "
          "null p95 | AUC a magokon (min–max) | ΔAUC vs csak-minőség [95%] | ΔAUC vs a terv modellje [95%] | "
          "kategória (leíró) |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in r.itertuples():
        L.append(f"| {x.nev} | {_f(x.auc)} [{_f(x.auc_also)}; {_f(x.auc_felso)}] | "
                 f"{_f(x.kiegyensulyozott_pontossag)} | {_f(x.erzekenyseg)} / {_f(x.specificitas)} | "
                 f"{_f(x.paros_helyes_arany)} | {_fp(x.perm_p)} | {_f(x.null_auc_p95)} | "
                 f"{_f(x.mag_auc_min)}–{_f(x.mag_auc_max)} | "
                 f"{_f(getattr(x, 'delta_minoseg', np.nan), sign=True)} [{_f(getattr(x, 'delta_minoseg_also', np.nan), sign=True)}; "
                 f"{_f(getattr(x, 'delta_minoseg_felso', np.nan), sign=True)}] | "
                 f"{_f(getattr(x, 'delta_terv', np.nan), sign=True)} [{_f(getattr(x, 'delta_terv_also', np.nan), sign=True)}; "
                 f"{_f(getattr(x, 'delta_terv_felso', np.nan), sign=True)}] | {x.kategoria_leiro} |")
    c = t["osszevetes"]
    L += ["", "## Összevetés a 7.6 modelljeivel és a csak-minőség modellel", "",
          "| típus | modell | AUC [95%] | kiegy. pontosság | érz. / spec. | perm. p | ΔAUC vs csak-minőség (1–4.) [95%] |",
          "|---|---|---|---|---|---|---|"]
    for x in c.itertuples():
        L.append(f"| {x.csoport_tipus} | {x.modell} | {_f(x.auc)} [{_f(x.auc_also)}; {_f(x.auc_felso)}] | "
                 f"{_f(x.kiegyensulyozott_pontossag)} | {_f(x.erzekenyseg)} / {_f(x.specificitas)} | {_fp(x.perm_p)} | "
                 f"{_f(getattr(x, 'delta_minoseg', np.nan), sign=True)} [{_f(getattr(x, 'delta_minoseg_also', np.nan), sign=True)}; "
                 f"{_f(getattr(x, 'delta_minoseg_felso', np.nan), sign=True)}] |")
    pw = t.get("valtozatok_kozott", pd.DataFrame())
    if len(pw):
        L += ["", "## A változatok egymáshoz képest (páros bootstrap)", "",
              "| kérdés | változat | viszonyítás | ΔAUC [95%] |", "|---|---|---|---|"]
        for x in pw.itertuples():
            L.append(f"| {x.kerdes} | {eval_label(x.valtozat)} ({_f(x.auc_valtozat)}) | "
                     f"{eval_label(x.viszonyitas)} ({_f(x.auc_viszonyitas)}) | {_f(x.delta_auc, sign=True)} "
                     f"[{_f(x.delta_also, sign=True)}; {_f(x.delta_felso, sign=True)}] |")
    m = t["maszk_tamaszkodas"]
    if len(m):
        x = m.iloc[0]
        L += ["", "## Támaszkodik-e a (c) háló a maszkra?", "",
              f"- AUC a valódi maszkkal {_f(x.auc_c)}, csupa egyes maszkkal {_f(x.auc_c1)}; a csökkenés "
              f"{_f(x.auc_csokkenes, sign=True)} [{_f(x.csokkenes_also, sign=True)}; {_f(x.csokkenes_felso, sign=True)}] "
              f"(küszöb: {_f(x.kuszob)}) → **{'támaszkodik' if x.tamaszkodik else 'nem támaszkodik'}**.",
              f"- Ablakonként a valószínűség átlagos abszolút változása {_f(x.ablak_abs_valtozas_atlag, 3)} "
              f"(95. percentilis {_f(x.ablak_abs_valtozas_p95, 3)}); az alanyszintű pontszámok Spearman-ρ-ja "
              f"{_f(x.alany_spearman_rho)}."]
    f = t["feladatonkent"]
    if len(f):
        piv = f.pivot(index="kiertekeles", columns="feladat", values="auc")
        L += ["", "## Feladatonként (leíró; ugyanazok a modellek, az alany × feladat ablak-átlagából)", "",
              "| változat | " + " | ".join(f"{k}. feladat" for k in piv.columns) + " |",
              "|---|" + "---|" * len(piv.columns)]
        for k, row in piv.iterrows():
            L.append(f"| {EVAL_LABELS.get(k, k)} | " + " | ".join(_f(v) for v in row) + " |")
    b = t["b_egyensuly"]
    L += ["", "## A (b) és a (d) ablak-kizárása csoportonként", "",
          "| feladat | érvényes ablak: kontroll / beteg | különbség [pp] | alany érvényes ablak nélkül: kontroll / beteg | jelzett (≥ 10 pp) |",
          "|---|---|---|---|---|"]
    for x in b.itertuples():
        L.append(f"| {x.feladat}. | {_f(x.ervenyes_ablak_kontroll_pct, 0)}% / {_f(x.ervenyes_ablak_beteg_pct, 0)}% | "
                 f"{_f(x.ablak_kulonbseg_pp, 0, True)} | {x.alany_ablak_nelkul_kontroll} / {x.alany_ablak_nelkul_beteg} | "
                 f"{'igen' if x.jelzett else 'nem'} |")
    s, lk = t["felosztas_ellenorzes"], t["szivargas_ellenorzes"]
    L += ["", "## Ellenőrzés", "",
          f"- Felosztás: {len(s)} modell, alany-átfedés {int(s['atfedes_alany'].sum())}, párcsoport-átfedés "
          f"{int(s['atfedes_par'].sum())}.",
          f"- Szivárgás-próba (a teszt alanyok címkéje megfordítva, azonos véletlen sorozattal): "
          f"{int(lk['rendben'].sum())}/{len(lk)} modell rendben (legnagyobb eltérés {lk['max_elteres'].max():.2g}).",
          f"- Futásidő: {_f(meta['ido']['osszesen_s'] / 60, 1)} perc (permutáció "
          f"{_f(meta['ido']['permutacio_s'] / 60, 1)} perc)."]
    return "\n".join(L) + "\n"


def figures(t, fig_dir, show=False):
    """Ábrák: ROC, null-eloszlás, AUC a magokon, feladatonkénti AUC, (c) vs csupa egyes maszk, tanító veszteség."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    names = list(t["eredmenyek"]["kiertekeles"])

    def save(fig, name):
        p = fig_dir / name
        fig.savefig(p, dpi=130, bbox_inches="tight")
        paths.append(p)
        if not show:
            plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    for n in names:
        r = t["roc"][t["roc"]["kiertekeles"] == n]
        auc = t["eredmenyek"].set_index("kiertekeles").loc[n, "auc"]
        ax.plot(r["fpr"], r["tpr"], label=f"{eval_label(n)} ({_f(auc)})")
    ax.plot([0, 1], [0, 1], ":", color="0.5")
    ax.set(xlabel="1 − specificitás", ylabel="érzékenység", title="ROC (alanyszint, a magok együttese)")
    ax.legend(fontsize=7, loc="lower right")
    save(fig, "roc.png")

    nl = t["null"]
    if len(nl):
        fig, axes = plt.subplots(1, len(names), figsize=(3.2 * len(names), 2.8), sharey=True, squeeze=False)
        for ax, n in zip(axes[0], names):
            v = nl.loc[nl["kiertekeles"] == n, "null_auc"]
            ax.hist(v, bins=30, color="0.75")
            ax.axvline(0.5, ls=":", color="0.5")
            ax.axvline(t["eredmenyek"].set_index("kiertekeles").loc[n, "auc"], color="tab:red")
            ax.set(title=textwrap.fill(eval_label(n), 30), xlabel="AUC (permutált címkék)")
            ax.title.set_fontsize(8)
        save(fig, "null.png")

    m = t["magok"]
    fig, ax = plt.subplots(figsize=(6, 3))
    for i, n in enumerate(names):
        v = m[m["kiertekeles"] == n]
        ax.scatter(np.full(len(v), i) + np.linspace(-0.15, 0.15, len(v)), v["auc"],
                   c=np.where(v["egyuttesben"], "tab:blue", "0.6"), s=14)
        ax.scatter([i], [t["eredmenyek"].set_index("kiertekeles").loc[n, "auc"]], marker="_", s=400, color="tab:red")
    ax.axhline(0.5, ls=":", color="0.5")
    ax.set_xticks(range(len(names)), [n for n in names])
    ax.set(ylabel="AUC", title="AUC magonként (kék: az együttes magjai; piros: együttes)")
    save(fig, "magok.png")

    f = t["feladatonkent"]
    if len(f):
        piv = f.pivot(index="feladat", columns="kiertekeles", values="auc")[names]
        fig, ax = plt.subplots(figsize=(6, 3))
        piv.plot.bar(ax=ax, rot=0)
        ax.axhline(0.5, ls=":", color="0.5")
        ax.set(xlabel="feladat", ylabel="AUC", title="Feladatonként (leíró)")
        ax.legend(fontsize=7)
        save(fig, "feladatonkent.png")

    a = t["alanyok"]
    if ONES in names:
        e = a[a["mag"] == "együttes"]
        c = e[e["kiertekeles"] == "c"].set_index("alany")["pontszam"]
        c1 = e[e["kiertekeles"] == ONES].set_index("alany")["pontszam"].reindex(c.index)
        grp = e[e["kiertekeles"] == "c"].set_index("alany")["csoport"]
        fig, ax = plt.subplots(figsize=(4.5, 4.5))
        for g, col in (("kontroll", "tab:blue"), ("beteg", "tab:orange")):
            ix = grp[grp == g].index
            ax.scatter(c[ix], c1[ix], label=g, color=col, s=18)
        ax.plot([0, 1], [0, 1], ":", color="0.5")
        ax.set(xlabel="pontszám, valódi maszk", ylabel="pontszám, csupa egyes maszk", title="(c): a maszk szerepe")
        ax.legend()
        save(fig, "maszk_c_c1.png")

    lo = t["tanitas_veszteseg"]
    if len(lo):
        fig, ax = plt.subplots(figsize=(6, 3))
        for v, g in lo.groupby("valtozat"):
            s = g.groupby("lepes")["veszteseg"]
            ax.plot(s.mean().index, s.mean(), label=variant_spec(v)["nev"])
            ax.fill_between(s.mean().index, s.quantile(0.1), s.quantile(0.9), alpha=0.2)
        ax.set(xlabel="lépés", ylabel="tanító veszteség (BCE)", title="Tanítás (átlag, 10–90%)")
        ax.legend(fontsize=7)
        save(fig, "tanitas_veszteseg.png")
    return paths


def write_outputs(t, out_dir, meta, fig=True, summary_name="tablazatos_osszefoglalo.md", summary_kw=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for k, v in t.items():
        if k.startswith("_") or not isinstance(v, pd.DataFrame):
            continue
        p = out_dir / f"{k}.csv"
        v.to_csv(p, index=k == "ablakok", index_label="ablak" if k == "ablakok" else None)
        paths.append(p)
    p = out_dir / "futas_adatai.json"
    p.write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    paths.append(p)
    p = out_dir / summary_name
    p.write_text(summary_md(t, meta, **(summary_kw or {})), encoding="utf-8")
    paths.append(p)
    if fig:
        paths += figures(t, out_dir / "abrak")
    return paths
