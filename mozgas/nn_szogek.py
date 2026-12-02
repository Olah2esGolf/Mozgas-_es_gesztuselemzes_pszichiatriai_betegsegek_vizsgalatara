"""Neurális háló ízületi szögeken: a 7.7 hálója a végtagok mozgására építve, a testtartás és a kamera dőlése nélkül.
Feltáró elemzés; minden kategória leíró.

KÉRDÉS
- Elkülöníti-e a 7.7 hálója a csoportokat, ha a bemenet csak a végtagok mozgása (ízületi szögek és szögsebességek,
  az ablak időbeli átlaga nélkül), vagyis sem a testtartás, sem a kamera dőlése nem lehet benne?
- Számít-e a tisztítás: a finom ág és a tisztítatlan, nyers becslés összevetése.

BEMENET (AngleSignal; képkockánként 16 csatorna)
- 8 ízületi szög (radián): könyök- és térdhajlítás, váll (felkar – a törzs lefelé mutató tengelye), csípő (comb –
  ugyanez a tengely), mindkét oldalon. A definíció a 7.6c szögjeleié (features.joint_angle), a számolás itt
  atan2(|u × v|, u · v), ami ugyanaz a szög, de 0° és 180° közelében is pontos.
- 8 szögsebesség: a szög időbeli központi differenciája az ablakon belül [rad/s], 2π · VEL_REF_HZ-cel osztva (így
  egy 1 Hz-es lengésnél a szög és a sebesség csatornája azonos nagyságú).
- Mindkettő ANGLE_GAIN-nel szorozva, majd az ablak időbeli átlaga kivonva (a változat átlagolási maszkjával
  súlyozva, mint a 7.7 (d)-jében). Így az állandó testhelyzet (pl. a könyök átlagos hajlítása) sincs a bemenetben.
- A szögek csak pontok különbségeiből és azok szögéből állnak: a koordináta-rendszer bármely állandó forgatása
  (kamera dőlése, nézőpont) és a skála (testméret) a bemenetet nem változtatja (ellenőrzés kóddal: rotation_check).

VÁLTOZATOK (VARIANTS; a 7.7 változatainak megfelelői)
- finom:  (a) a finom ág (nyilvánvaló hibák javítva, simítás és fix csonthossz nélkül), a megbízhatatlan képkockák
          kizárva, mint a 7.7 (b)-jében és (d)-jében: áthidalás, maszkolt átlagolás, a legalább 50%-ban megbízható
          ablakok.
- nyers:  (b) a nyers becslés, tisztítás nélkül: sem javítás, sem kizárás; minden képkocka és minden ablak.
- finom0: (a0) kiegészítő: a finom ág értékei kizárás nélkül (mint a 7.7 (a)-ja). A (b) és az (a) különbségét
          kettéosztja: az értékek javítása (a0 − b) és a megbízhatatlan képkockák kizárása (a − a0).

MINDEN MÁS A 7.7 SZERINT (mozgas/nn.py): ugyanaz a háló (TCN), ablakok, tanítás, magok, keresztvalidáció
(leave-one-pair-group-out), metrikák, 100 permutáció, csak-minőség modell az 1–4. feladatban. Az augmentációból a
függőleges tengely körüli forgatás és a skálázás elmarad (a bemenet ezekre érzéketlen); az AR(1) zaj marad, a
koordinátákra adva, a szögek előtt.

ÖSSZEVETÉS: a 7.6 (outputs/ml), a 7.6c (outputs/vegtag/ml), a 7.7 (outputs/nn) és a kameradőléssel korrigált 7.7
(outputs/kamera/nn_talaj) alanyszintű pontszámai; ΔAUC páros bootstrappal. Leíró kiegészítés: az alanyrangsorok
egyezése, és a pontszám összefüggése a becsült kameradőléssel és a megbízható képkockák arányával.
"""
import math
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import io, ml, nn
from .cleaning import clean_recording
from .config import RANDOM_SEED, CleanConfig
from .features import BRANCH_CONFIGS
from .skeleton import BODY, KP

JELOLES = "feltáró"
OUT_DIR = io.OUT_DIR / "nn_szogek"
RAW_DIR = io.DATA_DIR

# ízületi szögek (a 7.6c szögjelei: features.joint_angle)
JOINTS = ("könyök", "térd", "váll", "csípő")
SIDES = (("bal", "left"), ("jobb", "right"))
ANGLES = tuple((j, s) for j in JOINTS for s, _ in SIDES)          # 8 szög
N_ANGLES = len(ANGLES)
N_CHANNELS = 2 * N_ANGLES                                          # szög + szögsebesség
CHANNELS = [f"{j} ({s}), szög" for j, s in ANGLES] + [f"{j} ({s}), szögsebesség" for j, s in ANGLES]
_SEG = {"könyök": ("shoulder", "elbow", "wrist"), "térd": ("hip", "knee", "ankle"),
        "váll": ("shoulder", "elbow"), "csípő": ("hip", "knee")}
# a szögekhez szükséges pontok (a BODY-sorrendű tömbben): 12 végtagpont + nyak
PT_NAMES = [f"{e}_{n}" for e in ("left", "right") for n in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")] \
    + ["neck"]
PT_BODY = [BODY.index(KP[n]) for n in PT_NAMES]
_P = {n: i for i, n in enumerate(PT_NAMES)}

# a bemenet skálája (előre rögzítve, a nagyságrendből: járásban a szögeltérés ~±0,5 rad, a 7.7 bemenete ~±1)
ANGLE_GAIN = 2.0               # [1/rad]
VEL_REF_HZ = 1.0               # [Hz] a szögsebesség osztója: 2π · VEL_REF_HZ
# forgatás-ellenőrzés
ROT_SMALL = 3                  # kis forgatás (2–10°, mint a vegtag.rotation_check) ...
ROT_LARGE = 1                  # ... és egy nagy (30–180°), véletlen tengely körül
ROT_TOL = 1e-4                 # [a bemenet egységében; a bemenet szórása ~0,1–1] float32 kerekítési tűrés
ROT_CLEAN_N = 1                # a végponttól végpontig tartó (nyers forgatása → újratisztítás) próba forgatásai

VARIANTS = {
    "finom": {"nev": "(a) finom ág, a megbízhatatlan képkockák kizárva", "jel": "szogek", "forras": "finom_athidalt",
              "atlagolas": "megbizhato", "maszk_csatorna": False, "ablak_szuro": True},
    "nyers": {"nev": "(b) nyers becslés, tisztítás nélkül", "jel": "szogek", "forras": "tisztitatlan",
              "atlagolas": "mind", "maszk_csatorna": False, "ablak_szuro": False},
    "finom0": {"nev": "(a0) kiegészítő: finom ág, kizárás nélkül", "jel": "szogek", "forras": "finom",
               "atlagolas": "mind", "maszk_csatorna": False, "ablak_szuro": False},
}
VARIANT_ORDER = ("finom", "nyers", "finom0")
PAIRWISE = (("finom", "nyers", "számít-e a tisztítás? (a) − (b)"),
            ("finom0", "nyers", "számít-e az értékek javítása (kizárás nélkül)? (a0) − (b)"),
            ("finom", "finom0", "számít-e a megbízhatatlan képkockák kizárása? (a) − (a0)"))
CONFIG = {"SZOG_ANGLES": [f"{j} {s}" for j, s in ANGLES], "SZOG_ANGLE_GAIN": ANGLE_GAIN,
          "SZOG_VEL_REF_HZ": VEL_REF_HZ, "SZOG_AUGMENT": "csak AR(1) zaj (forgatás és skálázás nélkül)",
          "SZOG_VERSION": 1}

# összehasonlító modellek: (forrásmappa, fájl, szűrő, címke, csoport-típus)
REF_VEGTAG = io.OUT_DIR / "vegtag" / "ml"
REF_NN = io.OUT_DIR / "nn"
REF_NN_TALAJ = io.OUT_DIR / "kamera" / "nn_talaj"
REF_KAMERA = io.OUT_DIR / "kamera" / "doles_alany.csv"
VEGTAG_REFS = (("a", "logreg", "7.6c (a): végtagjellemzők, logisztikus regresszió (elsődleges)"),
               ("a", "rf", "7.6c (a): végtagjellemzők, random forest"),
               ("b", "logreg", "7.6c (b): végtag + a terv 6 nem gyanús jellemzője, logisztikus regresszió"),
               ("b", "rf", "7.6c (b): végtag + a terv 6 nem gyanús jellemzője, random forest"))
NN_REFS = ((REF_NN, "b", "7.7 (b): koordináták, a megbízhatatlan képkockák kizárva"),
           (REF_NN, "d", "7.7 (d): koordináták, testtartás (ablakátlag) nélkül"),
           (REF_NN_TALAJ, "b", "7.7 (b), a kameradőléssel korrigálva (talaj)"),
           (REF_NN_TALAJ, "d", "7.7 (d), a kameradőléssel korrigálva (talaj)"))
# a kiemelt ΔAUC-k (delta_referenciak.csv): a háló változatai ezekhez képest
KEY_REFS = ("7.6c (a): végtagjellemzők, logisztikus regresszió (elsődleges)",
            "7.6c (b): végtag + a terv 6 nem gyanús jellemzője, logisztikus regresszió",
            "A: L2 logisztikus regresszió",
            "7.7 (b): koordináták, a megbízhatatlan képkockák kizárva",
            "7.7 (d): koordináták, testtartás (ablakátlag) nélkül",
            "7.7 (d), a kameradőléssel korrigálva (talaj)")


# ------------------------------------------------------------------ szögek
def angles_np(x13):
    """(..., 13, 3) pontok (PT_NAMES sorrendben) → (..., 8) ízületi szög [rad], float64, az ANGLES sorrendjében."""
    x = np.asarray(x13, float)
    P = lambda n: x[..., _P[n], :]                                                  # noqa: E731
    down = 0.5 * (P("left_hip") + P("right_hip")) - P("neck")

    def ang(u, v):
        return np.arctan2(np.linalg.norm(np.cross(u, v), axis=-1), np.sum(u * v, -1))
    out = []
    for j, s in ANGLES:
        e = dict(SIDES)[s]
        seg = [P(f"{e}_{n}") for n in _SEG[j]]
        out.append(np.pi - ang(seg[0] - seg[1], seg[2] - seg[1]) if len(seg) == 3 else ang(seg[1] - seg[0], down))
    return np.stack(out, -1)


def angles_torch(x13):
    """Mint az angles_np, torch-tenzoron (a tenzor típusában)."""
    torch = nn._torch()
    P = lambda n: x13[..., _P[n], :]                                                # noqa: E731
    down = 0.5 * (P("left_hip") + P("right_hip")) - P("neck")

    def ang(u, v):
        return torch.atan2(torch.linalg.norm(torch.cross(u, v, dim=-1), dim=-1), (u * v).sum(-1))
    out = []
    for j, s in ANGLES:
        e = dict(SIDES)[s]
        seg = [P(f"{e}_{n}") for n in _SEG[j]]
        out.append(math.pi - ang(seg[0] - seg[1], seg[2] - seg[1]) if len(seg) == 3 else ang(seg[1] - seg[0], down))
    return torch.stack(out, -1)


def velocity_torch(a, fps=nn.FPS):
    """Időbeli központi differencia az ablakon belül (a széleken egyoldali) [1/s]; a: (N, L, C)."""
    torch = nn._torch()
    mid = (a[:, 2:] - a[:, :-2]) * (fps / 2)
    return torch.cat([(a[:, 1:2] - a[:, :1]) * fps, mid, (a[:, -1:] - a[:, -2:-1]) * fps], dim=1)


class AngleSignal:
    """Az nn.SIGNALS["szogek"] bemenet-típusa (nn.make_input hívja)."""

    @staticmethod
    def n_inputs(spec):
        return N_CHANNELS

    @staticmethod
    def make_input(dd, rec, start, spec, M, aug=None, ones_mask=False):
        """Ablakok → (bemenet (B, M·16, L), átlagolási maszk pm (M·B, L)). A kitöltés (rövid felvétel) a felvétel
        utolsó képkockájának ismétlése, a bemenetben nulla, az átlagolásban nem számít. aug: (gen, bank) → AR(1)
        becslési zaj a koordinátákon (testméretre normálva), a szögek előtt."""
        torch = nn._torch()
        dev = rec.device
        L = nn.win_len()
        T = dd["lens"][rec]
        pos = start[:, None] + torch.arange(L, device=dev)[None]
        present = pos < T[:, None]
        idx = dd["offs"][rec][:, None] + torch.minimum(pos, T[:, None] - 1)
        src = {"finom_athidalt": dd["Xb"], "finom": dd["X"], "tisztitatlan": dd.get("Xr")}[spec["forras"]]
        pts = torch.as_tensor(PT_BODY, device=dev)
        x = src[idx[..., None], pts]                                                 # (N, L, 13, 3)
        pres = present.float()
        pm = (dd["rel"][idx] & present).float() if spec["atlagolas"] == "megbizhato" else pres
        if aug is not None:
            gen, bank = aug
            st = torch.randint(0, len(bank) - L + 1, (len(rec),), generator=gen, device=dev)
            e = bank[(st[:, None] + torch.arange(L, device=dev)[None])[..., None], pts]   # (N, L, 13, 3)
            sig = dd["sigma"][pts][None] / dd["scale"][rec][:, None, None]          # (N, 13, 3)
            x = x + e * sig[:, None]
        a = angles_torch(x)                                                          # (N, L, 8)
        f = torch.cat([a, velocity_torch(a) / (2 * math.pi * VEL_REF_HZ)], -1) * ANGLE_GAIN
        w = pm / pm.sum(1, keepdim=True).clamp(min=1.0)
        f = (f - torch.einsum("nl,nlc->nc", w, f)[:, None]) * pres[..., None]
        return nn.to_model_layout(f, M), pm


def register():
    """A változatok és a bemenet-típus bejegyzése a mozgas.nn regisztereibe (a 7.7 változatait nem érinti)."""
    nn.EXTRA_VARIANTS.update(VARIANTS)
    nn.SIGNALS["szogek"] = AngleSignal
    nn.EXTRA_CONFIG.update(CONFIG)


register()


# ------------------------------------------------------------------ adat
def raw_arrays(name, scale, data_dir=RAW_DIR, fps=nn.FPS):
    """A nyers becslés (tisztítás nélkül; csak az io.load pótolja a forrásból hiányzó képkockákat) a 7.7 bemenetének
    alakjában: a 30 BODY pont a csípőközéphez viszonyítva, a testméretre normálva (a szögekre ez nem hat)."""
    kp = np.asarray(io.load(name, fps, data_dir)["kp3d"], float)
    hip = kp[:, [KP["left_hip"], KP["right_hip"]]].mean(axis=1, keepdims=True)
    x = ((kp[:, BODY] - hip) / scale).astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError(f"{name}: nem véges érték a nyers becslésben")
    return x


def add_raw(data, data_dir=RAW_DIR):
    """A data (nn.build_dataset) kiegészítése a nyers becsléssel (Xr), felvételenként azonos hosszal."""
    parts = []
    for r in data["recs"].itertuples(index=False):
        x = raw_arrays(r.felvetel, r.skala_m, data_dir)
        if len(x) != r.hossz:
            raise ValueError(f"{r.felvetel}: a nyers ({len(x)}) és a tisztított ({r.hossz}) hossz eltér")
        parts.append(x)
    data["Xr"] = np.concatenate(parts)
    return data


def build(clean_dir=nn.CLEAN_DIR, data_dir=RAW_DIR):
    """A teljes adat: a 7.7 adata (finom ág) + a nyers becslés; prepare után."""
    return nn.prepare(add_raw(nn.build_dataset(clean_dir), data_dir))


def save_dataset(data, path):
    nn.save_dataset(data, path)
    with np.load(path) as d:
        arrs = {k: d[k] for k in d.files}
    np.savez(path, **arrs, Xr=data["Xr"])


# ------------------------------------------------------------------ forgatás-ellenőrzés
def _rotated_dd(dd, Rm):
    torch = nn._torch()
    R = torch.as_tensor(Rm, dtype=torch.float64, device=dd["device"])
    out = dict(dd)
    for k in ("X", "Xb", "Xr"):
        if k in dd:
            out[k] = (dd[k].double() @ R.T).float()
    return out


def window_inputs(dd, data, variant, batch=256):
    """Az összes kiértékelő ablak bemenete (augmentáció nélkül), (n_ablak, C, L), a CPU-n."""
    torch = nn._torch()
    W = data["windows"]
    rec = torch.as_tensor(np.array(W["rec"], np.int64), device=dd["device"])
    st = torch.as_tensor(np.array(W["kezdet"], np.int64), device=dd["device"])
    out = []
    with torch.no_grad():
        for i in range(0, len(W), batch):
            inp, _ = nn.make_input(dd, rec[i:i + batch], st[i:i + batch], variant, 1)
            out.append(inp.cpu())
    return torch.cat(out).numpy()


def rotation_check(data, device, variants=VARIANT_ORDER, control="d", seed=RANDOM_SEED, tol=ROT_TOL):
    """Ellenőrzés kóddal: a háló TÉNYLEGES bemenete (minden kiértékelő ablak, augmentáció nélkül) a koordináták
    állandó forgatása után változatlan-e. ROT_SMALL kis (2–10°) és ROT_LARGE nagy (30–180°) forgatás, véletlen
    tengely körül. Kontroll: a 7.7 koordináta-bemenete (control, alapból a (d): ablakátlag kivonva) ugyanezzel a
    forgatással; ennek változnia kell (a próba érzékenysége). Visszaad: változat × forgatás tábla."""
    from .vegtag import random_rotation
    rng = np.random.default_rng(seed)
    dd = nn.device_data(data, device)
    rots = [("kicsi", random_rotation(rng, 10.0, 2.0)) for _ in range(ROT_SMALL)] \
        + [("nagy", random_rotation(rng, 180.0, 30.0)) for _ in range(ROT_LARGE)]
    names = list(variants) + ([control] if control else [])
    base = {v: window_inputs(dd, data, v) for v in names}
    rows = []
    for k, (kind, Rm) in enumerate(rots):
        ddr = _rotated_dd(dd, Rm)
        deg = float(np.degrees(np.arccos(np.clip((np.trace(Rm) - 1) / 2, -1, 1))))
        for v in names:
            b, r = base[v], window_inputs(ddr, data, v)
            sd = float(b.std())
            d = np.abs(r - b)
            rows.append({"valtozat": v, "nev": nn.eval_label(v), "kontroll": v == control, "forgatas": k,
                         "tipus": kind, "szog_fok": deg, "n_ablak": len(b), "bemenet_szoras": sd,
                         "max_abs_elteres": float(d.max()), "atlag_abs_elteres": float(d.mean()),
                         "max_rel_elteres": float(d.max() / sd), "tures": tol,
                         "valtozatlan": bool(d.max() <= tol)})
    return pd.DataFrame(rows)


def _clean_x(raw, ref, cfg):
    # a finom ági tisztítás, és a 7.7 bemenetének tömbjei (mint a clean_all.py mentése → nn.recording_arrays)
    rec = clean_recording(raw, ref, nn.FPS, cfg)
    d = {"keypoints_3d": rec["kp3d_clean"].astype(np.float32), "bone_ref": ref, "interpolated": rec["mask"]["short"],
         "long_gap": rec["mask"]["long"], "frame_ok": rec["frame_ok"]}
    x, r, ok, interp, _ = nn.recording_arrays(d)
    return x, r, ok, nn.frame_reliable(ok, interp)


def rotation_check_clean(data, device, n_rot=ROT_CLEAN_N, seed=RANDOM_SEED, data_dir=RAW_DIR, clean_dir=nn.CLEAN_DIR,
                         tol=ROT_TOL, log=print):
    """Szigorúbb, leíró próba a finom ágra: a NYERS becslést forgatjuk (2–10°), és a finom ági tisztítás újra lefut.
    A tisztítás maszkja nem pontosan forgatásinvariáns (a Hampel-szűrő tengelyenkénti mediánja), ezért itt
    a bemenet kis része változhat. Alap: a forgatás nélküli újratisztítás (ellenőrizve: egyezik a mentett finom
    ággal). Visszaad: (változatonkénti összesítő, felvételenkénti tábla)."""
    from .vegtag import random_rotation
    cfg = CleanConfig.from_json(BRANCH_CONFIGS["finom"])
    rng = np.random.default_rng(seed + 1)
    recs = data["recs"]
    rots = [random_rotation(rng, 10.0, 2.0) for _ in range(n_rot)]
    rows, out = [], []
    versions = [dict(data) for _ in range(n_rot + 1)]
    for v in versions:
        v.update({"X": data["X"].copy(), "R": data["R"].copy(), "ok": data["ok"].copy(), "rel": data["rel"].copy()})
    stored_max = 0.0
    for r in recs.itertuples(index=False):
        with np.load(clean_dir / f"{r.felvetel}.npz") as d:
            ref = np.asarray(d["bone_ref"], float)
        o, T = int(r.kezdet), int(r.hossz)
        for k in range(n_rot + 1):
            raw = io.load(r.felvetel, nn.FPS, data_dir)
            if k:
                Rm = rots[k - 1]
                raw["kp3d"] = (np.asarray(raw["kp3d"], float) @ Rm.T).astype(raw["kp3d"].dtype)
                raw["cam_t"] = (np.asarray(raw["cam_t"], float) @ Rm.T).astype(raw["cam_t"].dtype)
            x, rr, ok, rel = _clean_x(raw, ref, cfg)
            v = versions[k]
            v["X"][o:o + T], v["R"][o:o + T], v["ok"][o:o + T], v["rel"][o:o + T] = x, rr, ok, rel
            if k == 0:
                stored_max = max(stored_max, float(np.abs(x - data["X"][o:o + T]).max()))
                base_rel = rel
            else:
                rows.append({"felvetel": r.felvetel, "forgatas": k, "megbizhato_alap": float(base_rel.mean()),
                             "megbizhato_elter_arany": float((rel != base_rel).mean())})
    log(f"  újratisztítás forgatás nélkül vs a mentett finom ág: legnagyobb eltérés {stored_max:.2g}")
    prepared = [nn.prepare(v) for v in versions]
    dd0 = nn.device_data(prepared[0], device)
    for vname in ("finom", "finom0"):
        b = window_inputs(dd0, prepared[0], vname)
        sd = float(b.std())
        for k in range(1, n_rot + 1):
            ddk = nn.device_data(prepared[k], device)
            # a forgatott nyers adaton újratisztított váz; a bemenet maga forgatásinvariáns, így nem kell visszaforgatni
            d = np.abs(window_inputs(ddk, prepared[k], vname) - b)
            per_win = d.reshape(len(d), -1).max(1)
            per_frame = d.max(1)                                                    # (ablak, képkocka)
            vb = prepared[0]["windows"]["b_ervenyes"].to_numpy()
            vk = prepared[k]["windows"]["b_ervenyes"].to_numpy()
            out.append({"valtozat": vname, "nev": nn.eval_label(vname), "forgatas": k, "n_ablak": len(d),
                        "bemenet_szoras": sd, "valtozatlan_ablak_arany": float((per_win <= tol).mean()),
                        "elter_ablak_arany_1pct": float((per_win > 0.01 * sd).mean()),
                        "elter_kepkocka_arany_1pct": float((per_frame > 0.01 * sd).mean()),
                        "atlag_rel_elteres": float(d.mean() / sd),
                        "max_rel_elteres": float(d.max() / sd), "median_ablak_max_rel": float(np.median(per_win) / sd),
                        "ervenyes_ablak_valtozott": int((vb != vk).sum()),
                        "ujratisztitas_vs_mentett_max": stored_max})
    return pd.DataFrame(out), pd.DataFrame(rows)


# ------------------------------------------------------------------ összehasonlító modellek
def _scores_by_subject(df, subjects, col="pontszam"):
    v = df.drop_duplicates("alany").set_index("alany")[col].reindex(subjects["alany"]).to_numpy(float)
    return v if np.isfinite(v).all() else None


def extra_refs(subjects):
    """A 7.6c és a 7.7 (eredeti és kameradőléssel korrigált) alanyszintű pontszámai (summarize: extra_comp)."""
    out = []
    p = REF_VEGTAG / "alanyok.csv"
    if p.exists():
        a = pd.read_csv(p, dtype={"par": str, "alany": str})
        e = pd.read_csv(REF_VEGTAG / "eredmenyek.csv")
        for el, model, label in VEGTAG_REFS:
            sel = a[(a["elemzes"] == el) & (a["bemenet"] == "mozgás") & (a["valtozat"] == "fő") & (a["modell"] == model)]
            s = _scores_by_subject(sel, subjects)
            pp = e[(e["elemzes"] == el) & (e["bemenet"] == "mozgás") & (e["valtozat"] == "fő") & (e["modell"] == model)]
            if s is not None:
                out.append({"csoport_tipus": "végtagjellemzők (7.6c)", "modell": label, "leiras": label,
                            "scores": s, "perm_p": float(pp["perm_p"].iloc[0]) if len(pp) else np.nan,
                            "n_perm": np.nan, "null_p95": np.nan})
    for d, v, label in NN_REFS:
        p = Path(d) / "alanyok.csv"
        if not p.exists():
            continue
        a = pd.read_csv(p, dtype={"par": str, "alany": str, "mag": str})
        s = _scores_by_subject(a[(a["kiertekeles"] == v) & (a["mag"] == "együttes")], subjects)
        e = pd.read_csv(Path(d) / "eredmenyek.csv").set_index("kiertekeles")
        if s is not None:
            out.append({"csoport_tipus": "neurális háló, koordináták (7.7)", "modell": label, "leiras": label,
                        "scores": s, "perm_p": float(e.loc[v, "perm_p"]) if v in e.index else np.nan,
                        "n_perm": np.nan, "null_p95": np.nan})
    return out


def comparison_extras(t, subjects, kamera_file=REF_KAMERA, n_boot=nn.N_BOOT):
    """Leíró kiegészítő táblák a kész táblákból:
    - delta_referenciak: a háló változatai a kiemelt modellekhez képest (ΔAUC páros bootstrappal);
    - alanyrangsor_korrelacio: az alanyszintű pontszámok Spearman-ρ-ja minden modellpárra;
    - kamera_es_minoseg_fugges: a pontszám és a becsült kameradőlés, illetve a megbízható képkockák aránya közti
      Spearman-ρ, mindenkire és a csoportokon belül (a csoportkülönbség ne keveredjen bele)."""
    from scipy.stats import spearmanr
    y = (subjects["csoport"] == "beteg").to_numpy(int)
    groups = subjects["par"].astype(str).to_numpy()
    os_ = t["osszevetes_alanyok"]
    sc = {m: g.set_index("alany")["pontszam"].reindex(subjects["alany"]).to_numpy(float)
          for m, g in os_.groupby("modell", sort=False)}
    nets = [nn.eval_label(v) for v in t["eredmenyek"]["kiertekeles"]]
    rows = []
    for n in nets:
        for ref in KEY_REFS:
            if ref in sc:
                d, lo, hi = nn.delta_auc(y, sc[n], sc[ref], groups, n_boot)
                rows.append({"halo": n, "viszonyitas": ref, "auc_halo": ml.auc(y, sc[n]),
                             "auc_viszonyitas": ml.auc(y, sc[ref]), "delta_auc": d, "delta_also": lo,
                             "delta_felso": hi, "olvasat": nn.verdict(lo, hi)})
    corr = []
    names = list(sc)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            corr.append({"modell_1": a, "modell_2": b, "spearman_rho": float(spearmanr(sc[a], sc[b])[0])})
    dep = []
    covs = {}
    if Path(kamera_file).exists():
        k = pd.read_csv(kamera_file, dtype={"alany": str}).set_index("alany")
        for c, label in (("korr_bolintas_fok", "kamera bólintása, talaj-változat [°]"),
                         ("c_bolintas_fok", "kamera bólintása, c) módszer [°]"),
                         ("korr_oldaldoles_fok", "kamera oldaldőlése [°]")):
            if c in k:
                covs[label] = k[c].reindex(subjects["alany"]).to_numpy(float)
    W = t["felvetelek"]
    covs["megbízható képkockák aránya (1–4. feladat)"] = (W.groupby("alany")["megbizhato_arany"].mean()
                                                          .reindex(subjects["alany"]).to_numpy(float))
    grp = subjects["csoport"].to_numpy()
    for m in nets + [r for r in KEY_REFS if r in sc]:
        for label, cv in covs.items():
            row = {"modell": m, "valtozo": label}
            ok = np.isfinite(cv)
            row["n"] = int(ok.sum())
            row["rho_mindenki"] = float(spearmanr(sc[m][ok], cv[ok])[0]) if ok.sum() > 3 else np.nan
            for g in ("kontroll", "beteg"):
                mk = ok & (grp == g)
                row[f"rho_{g}"] = float(spearmanr(sc[m][mk], cv[mk])[0]) if mk.sum() > 3 else np.nan
            dep.append(row)
    return {"delta_referenciak": pd.DataFrame(rows), "alanyrangsor_korrelacio": pd.DataFrame(corr),
            "kamera_es_minoseg_fugges": pd.DataFrame(dep)}


# ------------------------------------------------------------------ olvasati szabályok
def short_summary(t):
    """Röviden: a rögzített olvasati szabályok alkalmazása, sablonmondatokkal."""
    f = nn._f
    r = t["eredmenyek"].set_index("kiertekeles")
    L = ["## Röviden (automatikusan, a rögzített szabályokból; feltáró)", ""]
    for v in [v for v in VARIANT_ORDER if v in r.index]:
        x = r.loc[v]
        line = (f"- **{nn.eval_label(v)}:** AUC {f(x.auc)} [{f(x.auc_also)}; {f(x.auc_felso)}], perm. p = "
                f"{nn._fp(x.perm_p)}; kategória: {x.kategoria_leiro}.")
        if "delta_minoseg_also" in r:
            line += (f" A csak-minőség modellhez képest {nn.verdict(x.delta_minoseg_also, x.delta_minoseg_felso)} "
                     f"(ΔAUC {f(x.delta_minoseg, sign=True)} [{f(x.delta_minoseg_also, sign=True)}; "
                     f"{f(x.delta_minoseg_felso, sign=True)}]).")
        L.append(line)
    if "finom" in r.index:
        x = r.loc["finom"]
        sep = x.perm_p < 0.05 and x.get("delta_minoseg_also", np.nan) > 0
        L.append(f"- **Elkülönít-e a háló a testtartás és a kamera hatása nélkül (az (a) szerint)?** "
                 f"{'Igen (érdemi, leíró)' if sep else ('Csak jelzésértékűen: a véletlennél jobb, de a csak-minőség modelltől nem különíthető el' if x.perm_p < 0.05 else 'Nem: a véletlentől nem különíthető el')}.")
    pw = t.get("valtozatok_kozott", pd.DataFrame())
    for x in pw.itertuples():
        L.append(f"- **{x.kerdes}** {nn.verdict(x.delta_also, x.delta_felso)} (ΔAUC {f(x.delta_auc, sign=True)} "
                 f"[{f(x.delta_also, sign=True)}; {f(x.delta_felso, sign=True)}]).")
    dr = t.get("delta_referenciak", pd.DataFrame())
    for x in dr[dr["halo"] == nn.eval_label("finom")].itertuples() if len(dr) else []:
        L.append(f"- (a) vs {x.viszonyitas} ({f(x.auc_viszonyitas)}): {x.olvasat} (ΔAUC {f(x.delta_auc, sign=True)} "
                 f"[{f(x.delta_also, sign=True)}; {f(x.delta_felso, sign=True)}]).")
    rc = t.get("forgatas_ellenorzes", pd.DataFrame())
    if len(rc):
        own = rc[~rc["kontroll"]]
        ctl = rc[rc["kontroll"]]
        L.append(f"- **Forgatás-ellenőrzés:** {int(own['valtozatlan'].sum())}/{len(own)} (változat × forgatás) "
                 f"bemenet változatlan (legnagyobb eltérés {own['max_abs_elteres'].max():.1g}); a kontroll "
                 f"koordináta-bemenet {int((~ctl['valtozatlan']).sum())}/{len(ctl)} esetben megváltozik.")
    L += ["- A neurális háló a terv 5.2 szerint nem alapja következtetésnek; minden kategória leíró.", ""]
    return L


def run(data, device, variants=VARIANT_ORDER, out_dir=OUT_DIR, n_seeds=nn.N_SEEDS, n_seeds_var=nn.N_SEEDS_VAR,
        n_perm=nn.N_PERM, n_perm_quality=nn.N_PERM_QUALITY, steps=nn.STEPS, max_models=nn.MAX_MODELS,
        ml_dir=io.OUT_DIR / "ml", windows_bias=None, cache=True, n_jobs=1, n_boot=nn.N_BOOT, blind_seed=None,
        rot_clean=True, log=print):
    """A teljes elemzés: forgatás-ellenőrzés, majd a 7.7 run_nn-je a szögváltozatokkal, végül a leíró kiegészítők.
    A forgatás-ellenőrzés hibájánál (a bemenet nem invariáns) leáll."""
    t0 = time.perf_counter()
    log("forgatás-ellenőrzés (a háló bemenete, minden kiértékelő ablak) ...")
    rc = rotation_check(data, device, variants)
    own = rc[~rc["kontroll"]]
    log(f"  {int(own['valtozatlan'].sum())}/{len(own)} változatlan (legnagyobb eltérés "
        f"{own['max_abs_elteres'].max():.2g}); kontroll (7.7 (d)): legkisebb eltérés "
        f"{rc.loc[rc['kontroll'], 'max_abs_elteres'].min():.2g}")
    if not own["valtozatlan"].all():
        raise AssertionError("a szögbemenet nem forgatásinvariáns:\n" + own.to_string())
    rcc, rcc_rec = (rotation_check_clean(data, device, log=log) if rot_clean and "finom" in variants
                    else (pd.DataFrame(), pd.DataFrame()))
    t_rot = time.perf_counter() - t0
    refs = extra_refs if blind_seed is None else \
        (lambda s: [{**r, "perm_p": np.nan} for r in extra_refs(s)])          # vak futásban, mint a 7.6-nál: p nélkül
    t = nn.run_nn(data, device, variants, n_seeds, n_seeds_var, n_perm, n_perm_quality, steps, max_models, ml_dir,
                  windows_bias, (Path(out_dir) / "_cache") if cache else None, n_jobs, n_boot, blind_seed, log,
                  pairwise=[p for p in PAIRWISE if p[0] in variants and p[1] in variants], extra_refs=refs)
    t["_meta"]["ido"]["forgatas_s"] = t_rot
    t["forgatas_ellenorzes"] = rc
    t["forgatas_ujratisztitassal"] = rcc
    t["forgatas_ujratisztitassal_felvetelek"] = rcc_rec
    subjects = nn.subject_table(data)
    if blind_seed is not None:
        subjects = subjects.assign(csoport=np.where(
            ml.permutation_labels((subjects["csoport"] == "beteg").to_numpy(int), subjects["par"].astype(str).to_numpy(),
                                  1, blind_seed)[0][0] == 1, "beteg", "kontroll"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t.update(comparison_extras(t, subjects, n_boot=n_boot))
    t["_meta"]["csatornak"] = CHANNELS
    t["_meta"]["jeloles"] = JELOLES
    return t


def write_outputs(t, out_dir, meta, fig=True):
    return nn.write_outputs(t, out_dir, meta, fig, summary_kw={
        "title": "Neurális háló ízületi szögeken (feltáró)", "note": "",
        "short": short_summary})
