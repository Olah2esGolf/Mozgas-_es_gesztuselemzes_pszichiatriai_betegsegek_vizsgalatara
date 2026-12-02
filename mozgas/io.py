"""Felvételek listázása és betöltése, alany- és feladatkód, csoport, párcsoport.

Fájlnév: <alany>_<feladat>.npz, pl. C101_1, C101_sitting, DEP201_3.
Csoport az alanykód elejéből: C = kontroll, DEP = beteg.
Az adatgyökér (DATA_DIR) alatt a felvételeket rekurzívan keressük; a párcsoport (pair_group) az első szintű
mappa neve (pl. data/Pair10/C107_3.npz -> Pair10). A felvételnév (alany_feladat) az egész
adatgyökérben egyedi kell legyen; a hívók továbbra is névvel hivatkoznak a felvételekre (recording_path).
Az adatgyökér csak olvasható, ide semmi nem ír.
"""
import csv
import json
import os
import re
import struct
from pathlib import Path

import numpy as np

from .config import DEFAULT_FPS, DEFAULT_FPS_SOURCE
from .skeleton import KP_NAMES

ROOT = Path(__file__).resolve().parents[1]
FILES_DIR = ROOT / "data"                        # csak olvasható
# adatgyökér: a MOZGAS_DATA környezeti változó, különben data/; a scriptekben --data felülírja
DATA_DIR = Path(os.environ.get("MOZGAS_DATA", FILES_DIR))
OUT_DIR = ROOT / "outputs"

GROUPS = {"C": "kontroll", "DEP": "beteg"}
_NAME_RE = re.compile(r"^(?P<subject>(?P<prefix>[A-Za-z]+)\d+)_(?P<task>.+)$")
_FRAME_RE = re.compile(r"^frame_\d+$")           # csomagolatlan, képkockánkénti mappák fájljai (pl. <adatgyökér>/C101_1/)
_INDEX = {}                                      # adatgyökér -> {felvételnév: útvonal}


def _scan(root):
    # név -> útvonal az adatgyökér alatt, rekurzívan; a képkockánkénti fájlok kimaradnak
    found = {}
    for p in sorted(Path(root).rglob("*.npz")):
        if _FRAME_RE.match(p.stem):
            continue
        found.setdefault(p.stem, []).append(p)
    dup = {k: v for k, v in found.items() if len(v) > 1}
    if dup:
        raise ValueError(f"ugyanaz a felvételnév több helyen is szerepel a(z) {root} alatt (duplán számolódna): "
                         + "; ".join(f"{k}: {', '.join(str(p.relative_to(root)) for p in v)}"
                                     for k, v in sorted(dup.items()))
                         + " – adj meg olyan adatgyökeret, amelyben minden felvételnév egyszer szerepel")
    return {k: v[0] for k, v in found.items()}


def recording_index(data_dir=DATA_DIR, refresh=False):
    """{felvételnév: útvonal} az adatgyökér alatt (rekurzívan, gyorsítótárazva; ismétlődő névnél ValueError)."""
    root = Path(data_dir).resolve()
    if refresh or root not in _INDEX:
        _INDEX[root] = _scan(root)
    return _INDEX[root]


def recording_path(name, data_dir=DATA_DIR):
    """A felvétel .npz fájlja; ha a gyorsítótárban nincs (vagy azóta eltűnt), újrakeres."""
    idx = recording_index(data_dir)
    if name not in idx or not idx[name].exists():
        idx = recording_index(data_dir, refresh=True)
    if name not in idx:
        raise FileNotFoundError(f"nincs ilyen felvétel: {name} ({data_dir})")
    return idx[name]


def has_recording(name, data_dir=DATA_DIR):
    try:
        recording_path(name, data_dir)
        return True
    except (FileNotFoundError, ValueError):
        return False


def list_recordings(data_dir=DATA_DIR):
    return sorted(recording_index(data_dir, refresh=True))


def recording_files(data_dir=DATA_DIR):
    # az .npz fájlok útvonalai, a felvételnév szerint rendezve
    idx = recording_index(data_dir, refresh=True)
    return [idx[n] for n in sorted(idx)]


def pair_group_of_path(path, data_dir=DATA_DIR):
    # az adatgyökér alatti első mappa neve; közvetlenül a gyökérben lévő fájlnál üres
    rel = Path(path).resolve().relative_to(Path(data_dir).resolve())
    return rel.parts[0] if len(rel.parts) > 1 else ""


def frame_dirs(data_dir=DATA_DIR):
    # csomagolatlan, képkockánkénti mappák (frame_*.npz); a leltár nem számolja őket
    return sorted({str(p.parent.relative_to(Path(data_dir))) for p in Path(data_dir).rglob("frame_*.npz")
                   if _FRAME_RE.match(p.stem)})


def natural_key(text):
    # természetes sorrend: Pair2 < Pair10
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(text))]


def parse_name(name):
    m = _NAME_RE.match(name)
    if m is None:
        raise ValueError(f"a felvétel neve nem <alany>_<feladat> alakú: {name!r}")
    return m["subject"], m["task"], m["prefix"].upper()


def subject_of(name):
    return parse_name(name)[0]


def task_of(name):
    return parse_name(name)[1]


def group_of(name):
    prefix = parse_name(name)[2]
    if prefix not in GROUPS:
        raise ValueError(f"ismeretlen csoportkód: {prefix!r} ({name}); ismert: {', '.join(GROUPS)}")
    return GROUPS[prefix]


def group_of_subject(subject):
    # alanykódból (pl. "DEP201") a csoport
    return group_of(f"{subject}_x")


def is_known_name(name):
    # megfelel-e a fájlnév az <alany>_<feladat> mintának, ismert csoportkóddal
    try:
        group_of(name)
        return True
    except ValueError:
        return False


PAIRS_FILE = ROOT / "pairs.csv"
PAIRS_COLUMNS = ["pair_group", "alany", "csoport"]


def load_pairs(path=PAIRS_FILE):
    """A párcsoportok: soronként egy alany (pair_group, alany, csoport).

    A párcsoportokat változtatás nélkül használjuk, az összetételüket nem
    ellenőrizzük (egy párcsoportban lehet 2 kontroll + 2 beteg, vagy csak egy kontroll is).
    Csak a fájl épségét nézzük: megvannak-e az oszlopok, minden alany egyszer szerepel, és a csoport egyezik
    az alanykóddal (C* kontroll, DEP* beteg).
    """
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        missing = set(PAIRS_COLUMNS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: hiányzó oszlop(ok): {', '.join(sorted(missing))} (várt: {', '.join(PAIRS_COLUMNS)})")
        rows = [{k: r[k].strip() for k in PAIRS_COLUMNS} for r in reader]
    seen = set()
    for r in rows:
        if r["alany"] in seen:
            raise ValueError(f"{path}: többször szereplő alany: {r['alany']}")
        seen.add(r["alany"])
        if not r["pair_group"]:
            raise ValueError(f"{path}: üres pair_group: {r['alany']}")
        if group_of_subject(r["alany"]) != r["csoport"]:
            raise ValueError(f"{path}: {r['alany']} csoportja {r['csoport']!r}, de az alanykód szerint "
                             f"{group_of_subject(r['alany'])!r} (C* kontroll, DEP* beteg)")
    return rows


PAR_COLUMN = "par"          # az 1:1 pár (az alanytáblázat Párok lapja)


def load_pairs_1to1(path=PAIRS_FILE):
    """A pairs.csv sorai az 1:1 párral (par, alany, csoport, pair_group). A load_pairs ellenőrzésein túl: minden
    alanynak van párja, egy párban legfeljebb egy kontroll és egy beteg van, és a pár két tagja ugyanabban a
    párcsoport-mappában van. A meglévő lánc a load_pairs-t (párcsoport) használja; ez csak az 1:1 elemzéshez kell."""
    rows = load_pairs(path)
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if PAR_COLUMN not in (reader.fieldnames or []):
            raise ValueError(f"{path}: nincs {PAR_COLUMN!r} oszlop (az 1:1 párok: scripts/alanyok_import.py)")
        par = {r["alany"].strip(): r[PAR_COLUMN].strip() for r in reader}
    out, members = [], {}
    for r in rows:
        p = par[r["alany"]]
        if not p:
            raise ValueError(f"{path}: üres {PAR_COLUMN}: {r['alany']}")
        m = members.setdefault(p, {"kontroll": [], "beteg": [], "pair_group": set()})
        m[r["csoport"]].append(r["alany"])
        m["pair_group"].add(r["pair_group"])
        out.append({PAR_COLUMN: p, **r})
    for p, m in members.items():
        if len(m["kontroll"]) > 1 or len(m["beteg"]) > 1:
            raise ValueError(f"{path}: a(z) {p} pár nem 1:1: {', '.join(m['kontroll'] + m['beteg'])}")
        if len(m["pair_group"]) > 1:
            raise ValueError(f"{path}: a(z) {p} pár tagjai más párcsoportban vannak: {', '.join(sorted(m['pair_group']))}")
    return out


def pair_of_subject(pairs):
    # alany -> pair_group
    return {r["alany"]: r["pair_group"] for r in pairs}


def pair_groups(pairs):
    """[{"pair_group", "kontroll": [alanyok], "beteg": [alanyok]}], a párcsoportok természetes sorrendjében."""
    out = {}
    for r in pairs:
        g = out.setdefault(r["pair_group"], {"pair_group": r["pair_group"], "kontroll": [], "beteg": []})
        g[r["csoport"]].append(r["alany"])
    for g in out.values():
        g["kontroll"].sort()
        g["beteg"].sort()
    return [out[k] for k in sorted(out, key=natural_key)]


def complete_pair_groups(pairs):
    # a párcsoportok, amelyekben van kontroll és beteg is (a páros összevetés egységei)
    return [g["pair_group"] for g in pair_groups(pairs) if g["kontroll"] and g["beteg"]]


def _mp4_boxes(f, start, end):
    # az mp4 (ISO BMFF) dobozai egy szinten: (típus, tartalom eleje, doboz vége)
    pos = start
    while pos + 8 <= end:
        f.seek(pos)
        size, typ = struct.unpack(">I4s", f.read(8))
        hdr = 8
        if size == 1:
            size, hdr = struct.unpack(">Q", f.read(8))[0], 16
        elif size == 0:
            size = end - pos
        if size < hdr:
            return
        yield typ.decode("latin1"), pos + hdr, pos + size
        pos += size


def _mp4_child(f, start, end, typ):
    return next(((a, b) for t, a, b in _mp4_boxes(f, start, end) if t == typ), None)


def mp4_fps(path):
    """Átlagos képkockasebesség az mp4 fejlécéből (videósáv: mdhd időskála + stts mintaidők).

    Nincs szükség OpenCV-re; ha nincs videósáv vagy a fejléc nem olvasható, None.
    """
    with open(path, "rb") as f:
        size = f.seek(0, 2)
        moov = _mp4_child(f, 0, size, "moov")
        if moov is None:
            return None
        for typ, a, b in _mp4_boxes(f, *moov):
            mdia = _mp4_child(f, a, b, "mdia") if typ == "trak" else None
            hdlr = mdia and _mp4_child(f, *mdia, "hdlr")
            if not hdlr:
                continue
            f.seek(hdlr[0] + 8)
            if f.read(4) != b"vide":
                continue
            mdhd = _mp4_child(f, *mdia, "mdhd")
            f.seek(mdhd[0])
            version = f.read(1)[0]
            f.seek(mdhd[0] + (20 if version == 1 else 12))
            timescale = struct.unpack(">I", f.read(4))[0]
            minf = _mp4_child(f, *mdia, "minf")
            stbl = minf and _mp4_child(f, *minf, "stbl")
            stts = stbl and _mp4_child(f, *stbl, "stts")
            if not stts:
                continue
            f.seek(stts[0] + 4)
            n_entries = struct.unpack(">I", f.read(4))[0]
            entries = np.frombuffer(f.read(8 * n_entries), dtype=">u4").reshape(-1, 2).astype(np.int64)
            n_frames, ticks = entries[:, 0].sum(), (entries[:, 0] * entries[:, 1]).sum()
            if ticks > 0:
                return float(timescale * n_frames / ticks)
    return None


def recording_fps_info(name, data_dir=DATA_DIR, default=DEFAULT_FPS, overrides=None):
    """(FPS, forrás); sorrend: kézi megadás -> az .npz 'fps' kulcsa -> a <név>.mp4 fejléce -> alapérték.

    A forrás: "kézi", "npz", "mp4", "megerősített" (az alapérték, DEFAULT_FPS: minden
    felvételé ennyi) vagy "feltételezett" (más alapérték, pl. --fps).
    """
    if overrides and name in overrides:
        return float(overrides[name]), "kézi"
    return path_fps_info(recording_path(name, data_dir), default)


def path_fps_info(path, default=DEFAULT_FPS):
    # mint a recording_fps_info, kézi megadás nélkül; a <név>.mp4 a .npz mellett
    path = Path(path)
    with np.load(path) as d:
        if "fps" in d.files:
            return float(d["fps"]), "npz"
    video = path.with_suffix(".mp4")
    if video.exists():
        fps = mp4_fps(video)
        if fps:
            return fps, "mp4"
    return float(default), DEFAULT_FPS_SOURCE if float(default) == DEFAULT_FPS else "feltételezett"


def recording_fps(name, data_dir=DATA_DIR, default=DEFAULT_FPS, overrides=None):
    return recording_fps_info(name, data_dir, default, overrides)[0]


def load_fps_map(path):
    # JSON: {"C101_1": 29.86, "DEP201_2": 25.0, ...}
    return {k: float(v) for k, v in json.loads(Path(path).read_text(encoding="utf-8")).items()}


INVENTORY_COLUMNS = ["fajlnev", "pair_group", "utvonal", "alany", "csoport", "feladat", "kepkockak", "hossz_s", "fps",
                     "fps_forras", "kepmeret", "kepmeret_allando", "fokusz_median_px", "valid_arany", "nan_arany",
                     "nan_cam_t_arany", "frame_idx_folytonos", "frame_idx_hianyzo", "frame_idx_leghosszabb_res",
                     "szemelyek",
                     "tobb_szemely_kepkocka", "fajlmeret_mb", "nevminta_ok", "hiba"]


def inventory_row(path, fps_default=DEFAULT_FPS, person=0, fps_map=None, data_dir=None):
    """A leltár egy sora egy .npz fájlról (scripts/inventory.py, scripts/run_all.py).

    Ismeretlen fájlnév-mintánál az alany, a csoport és a feladat üres; olvasási hibánál a 'hiba' oszlop
    mondja meg az okát. pair_group: az adatgyökér (data_dir) alatti első mappa; utvonal: a fájl az
    adatgyökérhez képest. kepmeret_allando: a bbox minden képkockán a teljes kép (0, 0, W, H), vagyis a
    képméret valóban ebből olvasható. frame_idx_leghosszabb_res: a leghosszabb hiányzó szakasz [képkocka].
    tobb_szemely_kepkocka: hány képkockán érvényes egynél több személy.
    """
    path = Path(path)
    name = path.stem
    row = dict.fromkeys(INVENTORY_COLUMNS, "")
    row.update(fajlnev=path.name, fajlmeret_mb=round(path.stat().st_size / 1e6, 3), nevminta_ok=is_known_name(name))
    if data_dir is not None:
        row.update(pair_group=pair_group_of_path(path, data_dir),
                   utvonal=path.resolve().relative_to(Path(data_dir).resolve()).as_posix())
    if row["nevminta_ok"]:
        subject, task, _ = parse_name(name)
        row.update(alany=subject, csoport=group_of(name), feladat=task)
    try:
        if fps_map and name in fps_map:
            fps, source = float(fps_map[name]), "kézi"
        else:
            fps, source = path_fps_info(path, fps_default)
        with np.load(path) as d:
            frame = d["frame_idx"]
            kp3d = d["keypoints_3d"][:, person]
            valid = d["valid"]
            # a load() függvény szerint: a bbox a teljes képkocka -> képméret
            bbox = d["bbox"][:, person]
            img_w, img_h = np.round(np.nanmedian(bbox[:, 2:], axis=0)).astype(int)
            step = np.diff(frame)
            row.update(
                kepkockak=len(frame),
                hossz_s=round(float(frame[-1] - frame[0] + 1) / fps, 2),
                fps=round(fps, 4), fps_forras=source,
                kepmeret=f"{img_w}x{img_h}",
                kepmeret_allando=bool(np.all(bbox[:, :2] == 0) and np.all(bbox[:, 2:] == bbox[0, 2:])),
                fokusz_median_px=round(float(np.nanmedian(d["focal_length"][:, person])), 2),
                valid_arany=round(float(valid[:, person].mean()), 4),
                nan_arany=round(float(np.isnan(kp3d).any(axis=(1, 2)).mean()), 4),
                nan_cam_t_arany=round(float(np.isnan(d["cam_t"][:, person]).any(axis=1).mean()), 4),
                frame_idx_folytonos=bool(np.all(step == 1)),
                frame_idx_hianyzo=int(frame[-1] - frame[0] + 1 - len(frame)),
                frame_idx_leghosszabb_res=int(max(step.max(initial=1) - 1, 0)),
                szemelyek=d["keypoints_3d"].shape[1],
                tobb_szemely_kepkocka=int((valid.sum(axis=1) > 1).sum()),
            )
    except Exception as e:  # sérült vagy más szerkezetű fájl: a sor megmarad, a hiba oka látszik
        row["hiba"] = f"{type(e).__name__}: {e}"
    return row


def inventory_anomalies(rows):
    """A leltár eltérései soronként: (fajlnev, utvonal, tipus, reszlet). Típusok: olvasási hiba, ismeretlen
    fájlnév-minta, több személy, nem folytonos frame_idx, NaN (3D pontok / cam_t), valid = False, változó
    képméret (a bbox nem a teljes kép)."""
    out = []

    def add(r, kind, detail):
        out.append({"fajlnev": r["fajlnev"], "utvonal": r.get("utvonal", ""), "tipus": kind, "reszlet": detail})

    for r in rows:
        if r["hiba"]:
            add(r, "olvasási hiba", r["hiba"])
            continue
        if not r["nevminta_ok"]:
            add(r, "ismeretlen fájlnév-minta", "nem <alany>_<feladat>, vagy a csoportkód nem " + "/".join(GROUPS))
        if r["szemelyek"] != 1 or r["tobb_szemely_kepkocka"]:
            add(r, "több személy", f"{r['szemelyek']} személyhely, {r['tobb_szemely_kepkocka']} képkockán több érvényes")
        if not r["frame_idx_folytonos"]:
            add(r, "nem folytonos frame_idx", f"{r['frame_idx_hianyzo']} hiányzó képkocka, a leghosszabb rés "
                                              f"{r['frame_idx_leghosszabb_res']} képkocka (a betöltés pótolja, a "
                                              "tisztítás kiesésként kezeli)")
        if r["nan_arany"]:
            add(r, "NaN a 3D pontokban", f"a képkockák {r['nan_arany']:.2%}-án")
        if r["nan_cam_t_arany"]:
            add(r, "NaN a cam_t-ben", f"a képkockák {r['nan_cam_t_arany']:.2%}-án")
        if r["valid_arany"] < 1:
            add(r, "valid = False", f"a képkockák {1 - r['valid_arany']:.2%}-án nincs személy")
        if not r["kepmeret_allando"]:
            add(r, "változó képméret", "a bbox nem minden képkockán a teljes kép")
    return out


def _check_layout(d, name):
    names = [str(n) for n in d["keypoint_names"]]
    if names != KP_NAMES:
        raise ValueError(f"{name}: a kulcspontok nevei/sorrendje eltér az MHR70 elrendezéstől")


def frame_gaps(frame):
    """A frame_idx hiányzó képkockái: (teljes frame_idx, a hiányzók maszkja a teljes tartományon)."""
    frame = np.asarray(frame)
    full = np.arange(frame[0], frame[-1] + 1, dtype=frame.dtype)
    return full, ~np.isin(full, frame)


def fill_missing_frames(frame, x):
    """A hiányzó képkockák (frame_gaps) lineáris pótlása a szomszédokból, az első tengely mentén.

    A pótolt képkockákat a tisztítás rövid (vagy MAX_GAP-nél hosszabb rés esetén hosszú) kiesésként kezeli
    (cleaning.clean_recording); itt csak az kell, hogy minden tömb a teljes
    tartományon, véges értékekkel legyen meg. Folytonos frame_idx-nél x változatlanul jön vissza.
    """
    full, missing = frame_gaps(frame)
    if not missing.any():
        return x
    x = np.asarray(x)
    flat = x.reshape(len(x), -1).astype(np.float64)
    out = np.stack([np.interp(full, frame, flat[:, k]) for k in range(flat.shape[1])], axis=1)
    return out.reshape((len(full),) + x.shape[1:]).astype(x.dtype)


def load(name, fps, data_dir=DATA_DIR, person=0):
    """Egy felvétel betöltése. Ha a frame_idx nem folytonos, a hiányzó képkockák lineárisan pótolva
    (rec["missing"] jelöli őket, a valid ott False); a tisztítás ezeket kiesésként kezeli."""
    with np.load(recording_path(name, data_dir)) as d:
        _check_layout(d, name)
        frame = d["frame_idx"]
        full, missing = frame_gaps(frame)
        kp3d = fill_missing_frames(frame, d["keypoints_3d"][:, person])
        cam_t = fill_missing_frames(frame, d["cam_t"][:, person])
        valid = np.zeros(len(full), dtype=bool)
        valid[~missing] = d["valid"][:, person]
        # személydetektor nem volt, így a bbox a teljes képkocka -> ebből jön a képméret
        img_w, img_h = np.round(np.nanmedian(d["bbox"][:, person, 2:], axis=0)).astype(int)
        return {
            "img_size": (int(img_w), int(img_h)),
            "name": name,
            "fps": fps,
            "frame": full,
            "t": full / fps,
            "valid": valid,
            "missing": missing,
            "kp3d": kp3d,
            "cam_t": cam_t,
            "kp_cam": kp3d + cam_t[:, None, :],
            "kp2d": fill_missing_frames(frame, d["keypoints_2d"][:, person]),
            "focal": fill_missing_frames(frame, d["focal_length"][:, person]),
        }


def load_kp3d(name, data_dir=DATA_DIR, person=0):
    # csak a testhez rögzített 3D pontok (a referencia-csonthossz kereséséhez elég); a hiányzó képkockák pótolva
    with np.load(recording_path(name, data_dir)) as d:
        return fill_missing_frames(d["frame_idx"], d["keypoints_3d"][:, person])


def load_param(name, key, data_dir=DATA_DIR, person=0):
    # MHR modellparaméter, pl. "param_scale"; a hiányzó képkockák pótolva (a hossz a load()-éval egyezik)
    with np.load(recording_path(name, data_dir)) as d:
        return fill_missing_frames(d["frame_idx"], d[key][:, person])
