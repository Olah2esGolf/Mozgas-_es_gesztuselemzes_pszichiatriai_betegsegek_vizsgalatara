"""A teljes elemzés futtatása egy paranccsal (scripts/run_all.py).

Lépések: leltár → tisztítás (configs/finom.json és configs/kinematikai.json) → QC → becslő-ellenőrzés →
mozgásjellemzők → csoport-összevetés. Minden lépés után ellenőrzés; ha az adat nem olyan, amilyenre a lánc
fel van készítve (ismeretlen fájlnév vagy feladat, eltérő felbontás/FPS, több személy, hiányzó pár, hibás
fájl), Anomalia kivétellel áll le, és az üzenet megmondja, mit kell javítani.

- A QC és a becslő-ellenőrzés a két ág közös maszkjával fut (a finom ág beállításai; a maszk paraméterei a
  két ágban azonosak).
- A statisztikai eszközök (páros próba, kevert modell, csak-minőség osztályozó) csak bias.MIN_PAIRS pártól
  futnak; kevesebb párnál a csoport-összevetés csak leíró tábla.
- A csoport-összevetés:
  osszevetes.run_comparison (statisztika, érzékenység, feltáró) és ml.run_ml (gépi tanulás).
- Futásidő és memória lépésenként és felvételenként: Meter (a folyamat munkakészlete, háttérszálas mintavétel).
"""
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import bias, features, io, ml, osszevetes, qc
from .cleaning import iter_clean, save_clean, subject_references, summarize
from .config import DEFAULT_FPS, RANDOM_SEED, CleanConfig
from .skeleton import MIN_TPOSE_FRAMES

RUN_CONFIG = io.ROOT / "configs" / "futtatas.json"
STEPS = {"leltar": "1. leltár", "tisztitas": "2. tisztítás", "qc": "3. QC", "becslo": "4. becslő-ellenőrzés",
         "jellemzok": "5. mozgásjellemzők", "osszevetes": "6. csoport-összevetés"}
MASK_BRANCH = "finom"        # a QC és a becslő-ellenőrzés maszkja (a két ágé azonos)
TPOSE_FIELDS = ("TPOSE_MAX_DEG", "TPOSE_MAX_SPEED")
N_BOOT = 2000


class Anomalia(Exception):
    """A futás leáll: az adat nem olyan, amilyenre a lánc fel van készítve."""

    def __init__(self, step, problems, hint=""):
        self.step, self.problems, self.hint = step, list(problems), hint
        msg = f"[{STEPS[step]}] a futás leállt:\n" + "\n".join(f"  - {p}" for p in self.problems)
        if hint:
            msg += f"\nTeendő: {hint}"
        super().__init__(msg)


def load_run_config(path=RUN_CONFIG):
    # az aláhúzással kezdődő kulcsok megjegyzések
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: v for k, v in d.items() if not k.startswith("_")}


# ------------------------------------------------------------------ futásidő és memória
class Meter:
    """Futásidő és memória (a folyamat RSS-e / munkakészlete) lépésenként és felvételenként.

    Egy háttérszál SAMPLE_S-enként méri az RSS-t; a mark() lezárja az előző mark (vagy a lépés kezdete) óta
    tartó szakaszt: idő, RSS a szakasz elején, csúcs-RSS a szakaszban. A lépés végén a maradék (pl. táblák,
    ábrák, statisztika) "(lépés többi része)" sorként kerül be.
    """
    SAMPLE_S = 0.02

    def __init__(self):
        import psutil
        self._proc = psutil.Process()
        self.rows, self.steps = [], []
        self._lock = threading.Lock()
        self._peak = self._rss()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        self.step = None

    def _rss(self):
        return self._proc.memory_info().rss

    def _sample(self):
        while not self._stop.wait(self.SAMPLE_S):
            r = self._rss()
            with self._lock:
                self._peak = max(self._peak, r)

    def _reset(self):
        r = self._rss()
        with self._lock:
            self._peak = r
        self._t0, self._rss0 = time.perf_counter(), r

    def begin(self, step):
        self.step, self._step_t0, self._step_peak = step, time.perf_counter(), 0
        self._reset()

    def mark(self, recording, frames=np.nan, branch=""):
        r = self._rss()
        with self._lock:
            peak = max(self._peak, r)
        self._step_peak = max(self._step_peak, peak)
        self.rows.append({"lepes": self.step, "ag": branch, "felvetel": recording, "kepkockak": frames,
                          "ido_s": time.perf_counter() - self._t0, "rss_kezdet_mb": self._rss0 / 1e6,
                          "rss_csucs_mb": peak / 1e6, "rss_novekedes_mb": (peak - self._rss0) / 1e6})
        self._reset()

    def end(self, status="kész"):
        self.mark("(lépés többi része)")
        self.steps.append({"lepes": self.step, "ido_s": time.perf_counter() - self._step_t0,
                           "rss_csucs_mb": self._step_peak / 1e6, "allapot": status})

    def close(self):
        self._stop.set()
        self._thread.join()

    def tables(self):
        return pd.DataFrame(self.rows), pd.DataFrame(self.steps)


# ------------------------------------------------------------------ a futás állapota
@dataclass
class Run:
    data_dir: Path
    pairs_file: Path
    out_dir: Path
    configs: dict                       # {"finom": CleanConfig, "kinematikai": CleanConfig}
    expect: dict                        # configs/futtatas.json
    fps_default: float = DEFAULT_FPS
    fps_map: dict = field(default_factory=dict)
    figures: bool = True
    n_boot: int = N_BOOT
    n_perm: int = ml.N_PERM                        # a gépi tanulás permutációi (terv 3.4)
    n_jobs: int = bias.N_JOBS                      # a permutációk párhuzamos folyamatai
    ml_models: tuple = ml.MODEL_ORDER
    log: object = print
    meter: Meter = None
    warnings: list = field(default_factory=list)   # (lépés, szöveg)
    outputs: dict = field(default_factory=dict)    # lépés -> a létrehozott fájlok
    notes: list = field(default_factory=list)      # (lépés, szöveg): nem figyelmeztetés, csak tájékoztatás
    names: list = None
    pairs: list = None
    refs: dict = None
    inventory: pd.DataFrame = None
    tables: dict = field(default_factory=dict)
    status: dict = field(default_factory=dict)     # lépés -> "kész" / "leállt" / "hiba"
    out_ok: bool = False                           # a kimeneti mappa ellenőrizve (nem a bemeneten belül)
    _fps: dict = field(default_factory=dict)

    def fps_info(self, name):
        if name not in self._fps:
            self._fps[name] = io.recording_fps_info(name, self.data_dir, self.fps_default, self.fps_map)
        return self._fps[name]

    def warn(self, step, text):
        self.warnings.append((step, text))
        self.log(f"  FIGYELEM: {text}")

    def note(self, step, text):
        self.notes.append((step, text))
        self.log(f"  {text}")

    def write_csv(self, step, df, rel):
        path = self.out_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False, encoding="utf-8")
        self.outputs.setdefault(step, []).append(path)
        return path

    @property
    def n_pairs(self):
        # a teljes párcsoportok száma (van kontroll és beteg is): a páros próbák egysége
        return len(io.complete_pair_groups(self.pairs or []))


def check_files(step, paths):
    """Minden várt kimenet létrejött és nem üres (a CSV-kben legalább egy adatsor)."""
    bad = []
    for p in paths:
        p = Path(p)
        if not p.exists() or p.stat().st_size == 0:
            bad.append(f"hiányzik vagy üres: {p}")
        elif p.suffix == ".csv":
            try:
                empty = len(pd.read_csv(p, nrows=1)) == 0
            except pd.errors.EmptyDataError:            # oszlopok nélküli (üres DataFrame-ből írt) tábla
                empty = True
            if empty:
                bad.append(f"nincs adatsor: {p}")
    if bad:
        raise Anomalia(step, bad, "a lépés nem hozta létre minden kimenetét; nézd meg a fenti hibaüzeneteket")


# ------------------------------------------------------------------ 1. leltár
def check_inventory(inv, pairs, expect, max_gap=CleanConfig().MAX_GAP):
    """A leltár ellenőrzése. Visszaad: (problémák, figyelmeztetések); a problémák leállítják a futást.
    A frame_idx legfeljebb max_gap képkockás rései csak figyelmeztetést adnak: a betöltés pótolja őket, a
    tisztítás rövid kiesésként kezeli; a hosszabb rés (vagy ismeretlen hossz) leállít."""
    problems, warns = [], []

    def rows(mask):
        return ", ".join(inv.loc[mask, "fajlnev"])

    err = inv["hiba"].astype(str).str.len() > 0
    if err.any():
        problems += [f"nem olvasható / más szerkezetű fájl: {r.fajlnev} ({r.hiba})" for r in inv[err].itertuples()]
    ok = ~err
    unknown = ok & ~inv["nevminta_ok"].astype(bool)
    if unknown.any():
        problems.append(f"ismeretlen fájlnév-minta (nem <alany>_<feladat>, vagy a csoportkód nem "
                        f"{'/'.join(io.GROUPS)}): {rows(unknown)}")
    known = ok & ~unknown
    bad_task = known & ~inv["feladat"].isin(list(features.FELADATOK))
    if bad_task.any():
        problems.append(f"ismeretlen feladat (nincs a features.FELADATOK táblában: "
                        f"{', '.join(features.FELADATOK)}): {rows(bad_task)}")
    persons = known & (inv["szemelyek"] != expect["SZEMELYEK"])
    if persons.any():
        problems += [f"több személy: {r.fajlnev}: {r.szemelyek} személyhely, {r.tobb_szemely_kepkocka} képkockán "
                     f"egynél több érvényes személy (várt: {expect['SZEMELYEK']})" for r in inv[persons].itertuples()]
    res = known & ~inv["kepmeret"].isin(expect["KEPMERETEK"])
    if res.any():
        problems += [f"eltérő felbontás: {r.fajlnev}: {r.kepmeret} (várt: {', '.join(expect['KEPMERETEK'])})"
                     for r in inv[res].itertuples()]
    fps = known & ((inv["fps"].astype(float) - expect["FPS"]).abs() > expect["FPS_TURES"])
    if fps.any():
        problems += [f"eltérő FPS: {r.fajlnev}: {r.fps} ({r.fps_forras}; várt: {expect['FPS']} ± {expect['FPS_TURES']})"
                     for r in inv[fps].itertuples()]
    for col, test, text in (("nan_arany", lambda s: s > 0, "NaN a 3D pontokban"),
                            ("valid_arany", lambda s: s < 1, "képkocka személy nélkül (valid = False)")):
        m = known & test(inv[col])
        if m.any():
            problems += [f"{text}: {r.fajlnev} ({col} = {getattr(r, col)})" for r in inv[m].itertuples()]
    gaps = known & ~inv["frame_idx_folytonos"].astype(bool)
    gap_len = pd.to_numeric(inv.get("frame_idx_leghosszabb_res", pd.Series(np.nan, index=inv.index)), errors="coerce")
    long_gap = gaps & ~(gap_len <= max_gap)
    if long_gap.any():
        problems += [f"hiányzó képkockák a frame_idx-ben: {r.fajlnev} (leghosszabb rés: {gap_len[i]:g} képkocka, "
                     f"> MAX_GAP = {max_gap})" for i, r in zip(inv.index[long_gap], inv[long_gap].itertuples())]

    # párcsoportok (pairs.csv: pair_group, alany, csoport; az összetételt nem ellenőrizzük)
    subjects = set(inv.loc[known, "alany"])
    paired = io.pair_of_subject(pairs)
    in_pairs = [p["alany"] for p in pairs]
    dup = sorted({s for s in in_pairs if in_pairs.count(s) > 1})
    if dup:
        problems.append(f"több párcsoportban is szereplő alany a pairs.csv-ben: {', '.join(dup)}")
    unpaired = sorted(subjects - set(paired))
    if unpaired:
        problems.append(f"hiányzó pár: ezek az alanyok nincsenek a pairs.csv-ben: {', '.join(unpaired)}")
    empty = sorted(set(paired) - subjects)
    if empty:
        problems.append(f"hiányzó pár: a pairs.csv-ben szereplő alanynak nincs felvétele: {', '.join(empty)} "
                        f"({', '.join(sorted({paired[s] for s in empty}, key=io.natural_key))})")
    if "pair_group" in inv:
        folder = inv[known & (inv["pair_group"].astype(str) != "")]
        moved = folder[folder["alany"].map(paired).fillna(folder["pair_group"]) != folder["pair_group"]]
        if len(moved):
            problems += [f"a mappa és a pairs.csv párcsoportja eltér: {r.fajlnev}: mappa {r.pair_group}, "
                         f"pairs.csv {paired[r.alany]}" for r in moved.itertuples()]

    # figyelmeztetések
    assumed = inv.loc[known, "fps_forras"] == "feltételezett"
    if assumed.any():
        warns.append(f"az FPS {assumed.sum()} / {known.sum()} felvételnél feltételezett ({expect['FPS']}; "
                     "nincs .npz fps kulcs, mp4 vagy --fps-map, és nem a megerősített alapérték)")
    filled = gaps & ~long_gap
    if filled.any():
        warns.append("hiányzó képkocka a frame_idx-ben, rövid kiesésként pótolva: "
                     + ", ".join(f"{r.fajlnev} ({r.frame_idx_hianyzo} képkocka)" for r in inv[filled].itertuples()))
    short = known & (inv["hossz_s"].astype(float) < expect["MIN_HOSSZ_S"])
    if short.any():
        warns.append(f"{expect['MIN_HOSSZ_S']:g} s-nál rövidebb felvétel (nincs teljes 2 s-os ablak): {rows(short)}")
    tasks = inv[known].groupby("alany")["feladat"].agg(set)
    for g in io.pair_groups(pairs):
        members = [s for s in g["kontroll"] + g["beteg"] if s in tasks]
        if len(members) < 2:
            continue
        union = set().union(*(tasks[s] for s in members))
        partial = sorted((t for t in union if any(t not in tasks[s] for s in members)), key=io.natural_key)
        if partial:
            warns.append(f"{g['pair_group']}: a párcsoport alanyainak feladatai eltérnek; nem mindenkinél van meg: "
                         + "; ".join(f"{t} (megvan: {', '.join(s for s in members if t in tasks[s])})" for t in partial))
    return problems, warns


def step_inventory(run):
    step = "leltar"
    try:
        paths = io.recording_files(run.data_dir)
    except ValueError as e:
        raise Anomalia(step, [str(e)], "add meg az adatgyökeret úgy, hogy minden felvétel egyszer szerepeljen") from e
    if not paths:
        raise Anomalia(step, [f"nincs .npz fájl: {run.data_dir}"], "add meg a --data mappát")
    rows = []
    for p in paths:
        rows.append(io.inventory_row(p, run.fps_default, fps_map=run.fps_map, data_dir=run.data_dir))
        run.meter.mark(p.stem, rows[-1]["kepkockak"])
    inv = pd.DataFrame(rows, columns=io.INVENTORY_COLUMNS)
    run.write_csv(step, inv, "inventory.csv")
    try:
        pairs = io.load_pairs(run.pairs_file)
    except (ValueError, KeyError, FileNotFoundError) as e:
        raise Anomalia(step, [f"a párok fájlja hibás: {run.pairs_file}: {e}"],
                       "javítsd a pairs.csv-t (pair_group, alany, csoport; scripts/make_pairs.py)") from e
    problems, warns = check_inventory(inv, pairs, run.expect, run.configs[MASK_BRANCH].MAX_GAP)
    if problems:
        raise Anomalia(step, problems, "nevezd át / javítsd a fájlokat vagy a pairs.csv-t; ha az eltérés szándékos "
                                       "(új felbontás, FPS, feladat), bővítsd a configs/futtatas.json-t vagy a "
                                       "features.FELADATOK táblát")
    for w in warns:
        run.warn(step, w)
    for d in io.frame_dirs(run.data_dir):
        run.note(step, f"csomagolatlan mappa, kimarad: {d}")
    run.inventory, run.pairs = inv, pairs
    run.names = [Path(f).stem for f in inv["fajlnev"]]
    groups = io.pair_groups(pairs)
    one_sided = [f"{g['pair_group']} ({'csak kontroll' if g['kontroll'] else 'csak beteg'})" for g in groups
                 if not (g["kontroll"] and g["beteg"])]
    run.note(step, f"{len(run.names)} felvétel, {inv['alany'].nunique()} alany, {len(groups)} párcsoport, ebből "
                   f"{run.n_pairs} teljes (kontroll és beteg is); {int(inv['kepkockak'].sum())} képkocka "
                   f"({inv['hossz_s'].sum() / 60:.1f} perc)")
    if one_sided:
        run.note(step, f"egycsoportos párcsoport (a páros összevetésből kimarad, a kevert modellben benne van): "
                       f"{', '.join(one_sided)}")
    if run.n_pairs < bias.MIN_PAIRS:
        run.note(step, f"{run.n_pairs} teljes párcsoport < {bias.MIN_PAIRS} (bias.MIN_PAIRS): a statisztikai "
                       "eszközök nem futnak, csak leíró összevetés készül")
    check_files(step, run.outputs[step])


# ------------------------------------------------------------------ 2. tisztítás
def step_clean(run):
    step = "tisztitas"
    a, b = (run.configs[k] for k in ("finom", "kinematikai"))
    if any(getattr(a, f) != getattr(b, f) for f in TPOSE_FIELDS):
        raise Anomalia(step, ["a két ág T-pose paraméterei eltérnek, a közös referencia nem használható"],
                       "állítsd azonosra a TPOSE_* mezőket a két configban")
    run.refs = subject_references(run.names, run.data_dir, lambda n: run.fps_info(n)[0], run.configs[MASK_BRANCH])
    run.meter.mark("(alanyonkénti referencia)")
    fallback = [s for s, (_, info) in run.refs.items() if info["fallback"]]
    if fallback:
        run.warn(step, f"kevesebb mint {MIN_TPOSE_FRAMES} T-pose képkocka, a referencia a teljes felvétel mediánja: "
                       f"{', '.join(fallback)}")
    frame_ok, summary, problems = {}, [], []
    for branch, cfg in run.configs.items():
        out_dir = run.out_dir / f"clean_{branch}"
        for rec in iter_clean(run.names, run.data_dir, cfg, run.fps_info, run.refs):
            n = rec["name"]
            path = save_clean(rec, out_dir, rec["fps"], cfg, ref_info=rec["ref_info"], fps_source=rec["fps_source"])
            run.outputs.setdefault(step, []).append(path)
            summary.append({"ag": branch, **summarize(rec, rec["fps"])})
            if not np.isfinite(rec["kp3d_clean"]).all() or not np.isfinite(rec["cam_t_clean"]).all():
                problems.append(f"{branch}/{n}: nem véges érték a tisztított adatban")
            prev = frame_ok.setdefault(n, rec["frame_ok"])
            if not np.array_equal(prev, rec["frame_ok"]):
                problems.append(f"{n}: a két ág frame_ok-ja eltér (a közös maszk feltétele sérül)")
            run.meter.mark(n, len(rec["t"]), branch)
            del rec
        written = sorted(p.stem for p in out_dir.glob("*.npz"))
        missing = sorted(set(run.names) - set(written))
        if missing:
            problems.append(f"{branch}: nem mentődött: {', '.join(missing)}")
    if problems:
        raise Anomalia(step, problems, "ez a lánc hibája, nem az adaté; nézd meg a felvételt külön a "
                                       "scripts/clean_all.py --only ... paranccsal")
    run.write_csv(step, pd.DataFrame(summary), "tisztitas_osszesito.csv")
    check_files(step, run.outputs[step])


# ------------------------------------------------------------------ 3. QC
def step_qc(run):
    step = "qc"
    table = qc.qc_table(run.names, run.data_dir, run.configs[MASK_BRANCH], run.fps_info, run.pairs,
                        on_record=lambda rec: run.meter.mark(rec["name"], len(rec["t"])), refs=run.refs)
    run.write_csv(step, table, "qc/qc_metrics.csv")
    tasks = qc.problem_tasks(table).reset_index()
    run.write_csv(step, tasks, "qc/feladatok.csv")
    problems = []
    if sorted(table["felvetel"]) != sorted(run.names):
        problems.append("a QC-tábla felvételei nem egyeznek a leltáréval")
    if not np.isfinite(table["megbizhato_arany"]).all():
        problems.append("nem véges megbízható arány")
    if problems:
        raise Anomalia(step, problems)
    bad = table[table["problemas"]]
    if len(bad):
        run.warn(step, f"problémás felvétel (megbízható < {qc.MIN_RELIABLE:.0%}): {len(bad)} / {len(table)}: "
                       + ", ".join(f"{r.felvetel} ({r.megbizhato_arany:.0%})" for r in bad.itertuples()))
    all_bad = table.groupby("alany")["problemas"].all()
    if all_bad.any():
        run.warn(step, f"minden felvétele problémás: {', '.join(all_bad.index[all_bad])}")
    sysbad = tasks.loc[tasks["rendszeresen_rossz"], "feladat"]
    if len(sysbad):
        run.warn(step, f"rendszeresen rossz feladat: {', '.join(map(str, sysbad))}")
    run.tables["qc"] = table
    check_files(step, run.outputs[step])


# ------------------------------------------------------------------ 4. becslő-ellenőrzés
paired_by_stratum = bias.paired_by_stratum          # a jellemzők páros próbája is ezt használja
bh_qvalues = bias.bh_qvalues


def check_lopo(split, pairs):
    """A leave-one-pair-out felosztás ellenőrzése (egység: a teljes párcsoport): minden párcsoport pontosan
    egyszer teszt, a teszt párcsoport alanyai nincsenek a tanítóban, és a tanító és a teszt halmaz
    párcsoportjai és alanyai nem fedik egymást. Visszaad: problémák."""
    problems = []
    tests = list(split["teszt_par"].astype(str))
    if sorted(tests) != sorted(set(tests)) or set(tests) != {str(p) for p in pairs}:
        problems.append(f"nem minden pár pontosan egyszer teszt: {tests}")
    for r in split.itertuples():
        if r.atfedes_par or r.atfedes_alany:
            problems.append(f"{r.teszt_par}: átfedés a tanító és a teszt halmaz között (pár: {r.atfedes_par or '–'}, "
                            f"alany: {r.atfedes_alany or '–'})")
        if len(str(r.teszt_alanyok).split(", ")) < 2:
            problems.append(f"{r.teszt_par}: a teszt halmazban kettőnél kevesebb alany van: {r.teszt_alanyok}")
        if r.tanito_parok_db != len(pairs) - 1:
            problems.append(f"{r.teszt_par}: a tanító halmazban {r.tanito_parok_db} pár van, {len(pairs) - 1} helyett")
    return problems


def qc_statistics(windows, n_boot=N_BOOT, mark=None, n_jobs=bias.N_JOBS):
    """A statisztikai eszközök a QC-mutatókon (bias.MIN_PAIRS pártól): bias.qc_statistics (páros próba
    feladatonként, kevert modellek, cellás illesztés, csak-minőség osztályozó). Visszaad: {táblanév: DataFrame}."""
    return bias.qc_statistics(windows, n_boot=n_boot, n_jobs=n_jobs, mark=mark)


def step_bias(run):
    step = "becslo"
    res = bias.analyze_recordings(run.names, run.data_dir, run.configs[MASK_BRANCH], run.fps_info, run.pairs,
                                  on_record=lambda rec: run.meter.mark(rec["name"], len(rec["t"])), refs=run.refs)
    tables = bias.report_tables(res["ablakok"], res["technikai"])
    out_dir = run.out_dir / "bias"
    paths = bias.write_report(tables, out_dir, figures=run.figures)
    run.outputs.setdefault(step, []).extend(paths)
    run.meter.mark("(táblák és ábrák)")
    w = tables["ablakok"]
    no_win = sorted(set(run.names) - set(w["felvetel"]))
    if no_win:
        run.warn(step, f"nincs teljes 2 s-os ablak: {', '.join(no_win)}")
    if sorted(tables["technikai_felvetel"]["felvetel"]) != sorted(run.names):
        raise Anomalia(step, ["a technikai tábla felvételei nem egyeznek a leltáréval"])
    if run.n_pairs >= bias.MIN_PAIRS:
        stat = qc_statistics(w, run.n_boot, mark=run.meter.mark)
        # a 'kihagyva' tábla jogosan lehet üres, ezért a check_files nem kéri tőle az adatsort
        run.outputs[step].extend(p for p in bias.write_statistics(stat, out_dir, figures=run.figures)
                                 if not p.stem.endswith("_kihagyva"))
        problems = check_lopo(stat["lopo_felosztas"], io.complete_pair_groups(run.pairs))
        if problems:
            raise Anomalia(step, problems, "a leave-one-pair-out felosztás hibás (programhiba): ne használd az "
                                           "osztályozó eredményét")
        run.note(step, f"LOPO-felosztás rendben: {len(stat['lopo_felosztas'])} fold, egyik foldban sincs pár- vagy "
                       "alany-átfedés a tanító és a teszt halmaz között")
        failed = stat["kevert_modell_qc"].query("hiba != ''")
        for r in failed.itertuples():
            run.warn(step, f"kevert modell nem illeszthető ({r.mutato}): {r.hiba}")
        run.tables["qc_stat"] = stat
    else:
        run.note(step, f"statisztika kihagyva: {run.n_pairs} pár < {bias.MIN_PAIRS}")
    run.tables["bias"] = tables
    check_files(step, run.outputs[step])


# ------------------------------------------------------------------ 5. jellemzők
def step_features(run):
    step = "jellemzok"
    table, warns = features.feature_table(run.names, run.data_dir, run.fps_info, run.pairs, run.configs,
                                          on_record=lambda rec, br: run.meter.mark(rec["name"], len(rec["t"]), br),
                                          refs=run.refs)
    mismatch = [w for w in warns if "frame_ok" in w]
    if mismatch:
        raise Anomalia(step, mismatch)
    for w in warns:
        run.warn(step, w)
    run.write_csv(step, table, "features/features.csv")
    run.write_csv(step, features.feature_catalog(), "features/jellemzok_leirasa.csv")
    run.write_csv(step, pd.DataFrame([{"feladat": k, **v} for k, v in features.FELADATOK.items()]),
                  "features/feladatok.csv")
    problems = []
    kin = set(table.loc[table["ag"] == "kinematikai", "felvetel"])
    if set(run.names) - kin:
        problems.append(f"nincs kinematikai jellemző: {', '.join(sorted(set(run.names) - kin))}")
    rest = {n for n in run.names if io.task_of(n) in features.task_set("nyugalmi")}
    fin = set(table.loc[table["ag"] == "finom", "felvetel"])
    if rest - fin:
        problems.append(f"nincs finom ágú jellemző a nyugalmi feladatban: {', '.join(sorted(rest - fin))}")
    # az elsődleges jellemzők az elsődleges feladatukban
    plan = osszevetes.plan_features()
    have = set(zip(table["jellemzo"], table["izuletcsoport"], table["feladat"].astype(str)))
    tasks_here = {io.task_of(n) for n in run.names}
    lost = [f"{p.jellemzo} ({p.izuletcsoport}, {p.feladat}. feladat)" for p in plan.itertuples()
            if p.feladat in tasks_here and (p.jellemzo, p.izuletcsoport, p.feladat) not in have]
    if lost:
        problems.append(f"hiányzó jellemző az elemzési tervből: {', '.join(lost)}")
    if problems:
        raise Anomalia(step, problems)
    for p in plan.itertuples():
        v = table[(table["jellemzo"] == p.jellemzo) & (table["izuletcsoport"] == p.izuletcsoport)
                  & (table["feladat"].astype(str) == p.feladat)]
        if len(v) and v["ertek"].isna().mean() > 0.5:
            run.warn(step, f"{p.jellemzo} ({p.izuletcsoport}, {p.feladat}. feladat): az értékek "
                           f"{v['ertek'].isna().mean():.0%}-a NaN")
    run.note(step, f"{len(table)} sor, {table['jellemzo'].nunique()} jellemző; 10 s-nál kevesebb adatból: "
                   f"{int(table['keves_adat'].sum())} sor")
    run.tables["features"] = table
    check_files(step, run.outputs[step])


# ------------------------------------------------------------------ 6. csoport-összevetés
# mozgas/osszevetes.py és mozgas/ml.py; az É5 (finom
# ág) itt nem fut, mert a tisztítási-változat táblát a scripts/feature_reliability.py készíti (a figyelmeztetés jelzi)
MAY_BE_EMPTY = ("kiugro_ertekek", "feltaro_kihagyva", "ml_null")   # jogosan lehet üres (a check_files nem kéri)


def step_compare(run):
    step = "osszevetes"
    feat, tech = run.tables["features"], run.tables["bias"]["technikai_felvetel"]
    tables, paths = osszevetes.run_comparison(
        feat, tech, run.tables["qc"], run.tables["bias"]["ablakok"], run.out_dir / "osszevetes", n_boot=run.n_boot,
        n_perm=run.n_perm, n_jobs=run.n_jobs, figures=run.figures, ml_models=run.ml_models, log=run.log,
        mark=run.meter.mark)
    run.outputs.setdefault(step, []).extend(p for p in paths if p.stem not in MAY_BE_EMPTY)
    for b in tables["egyensuly"].query("~elsodleges_alkalmazza").itertuples():
        run.note(step, f"K6: a {b.lepes} ({b.feladat}. feladat{', ' + b.mutato if b.mutato else ''}) az elsődleges "
                       f"elemzésben nem alkalmazva (kontroll {b.kontroll_kizart}/{b.kontroll_n}, beteg "
                       f"{b.beteg_kizart}/{b.beteg_n})")
    if "eredmenyek" not in tables:
        run.note(step, f"statisztika kihagyva: {run.n_pairs} pár < {bias.MIN_PAIRS}; csak a leíró tábla készült")
    else:
        for r in tables["kevert_modell"].query("hiba != ''").itertuples():
            run.warn(step, f"kevert modell (É1) nem illeszthető ({r.mutato}): {r.hiba}")
        for r in tables["eredmenyek"].query("hiba != ''").itertuples():
            run.warn(step, f"a páros próba nem értékelhető ({r.mutato}): {r.hiba}")
        if "ml_felosztas" in tables:
            problems = check_lopo(tables["ml_felosztas"], sorted(tables["ml_alanyok"]["par"].astype(str).unique()))
            if problems:
                raise Anomalia(step, problems, "a gépi tanulás leave-one-pair-group-out felosztása hibás (programhiba): "
                                               "ne használd az eredményét")
            run.note(step, f"ML LOPO-felosztás rendben: {len(tables['ml_felosztas'])} fold, átfedés nélkül")
        run.note(step, "eredmények: osszevetes/osszefoglalo.md (kategóriák a terv 5. szakasza szerint)")
    run.tables["feature_stat"] = tables
    check_files(step, run.outputs[step])


STEP_FUNCS = {"leltar": step_inventory, "tisztitas": step_clean, "qc": step_qc, "becslo": step_bias,
              "jellemzok": step_features, "osszevetes": step_compare}


# ------------------------------------------------------------------ teljes futás
def run_all(run):
    """Az összes lépés sorban; anomáliánál Anomalia. A futásidő- és memóriatáblákat mindig kiírja."""
    np.random.seed(RANDOM_SEED)
    run.meter = run.meter or Meter()
    run.status = status = {}
    data, out = Path(run.data_dir).resolve(), Path(run.out_dir).resolve()
    for protected in (data, io.FILES_DIR.resolve()):
        if out == protected or protected in out.parents:
            raise Anomalia("leltar", [f"a kimenet ({out}) nem lehet a bemeneti mappán vagy az adatmappán belül"],
                           "adj meg másik --out mappát")
    run.out_dir.mkdir(parents=True, exist_ok=True)
    run.out_ok = True
    try:
        for step, func in STEP_FUNCS.items():
            run.log(f"\n== {STEPS[step]} ==")
            run.meter.begin(step)
            try:
                func(run)
            except Anomalia:
                run.meter.end("leállt")
                status[step] = "leállt"
                raise
            except Exception:
                run.meter.end("hiba")
                status[step] = "hiba"
                raise
            run.meter.end()
            status[step] = "kész"
            run.log(f"  kész ({run.meter.steps[-1]['ido_s']:.1f} s)")
    finally:
        per_rec, per_step = run.meter.tables()
        if run.out_ok:
            per_rec.to_csv(run.out_dir / "futasido_felvetelenkent.csv", index=False, encoding="utf-8")
            per_step.to_csv(run.out_dir / "futasido_lepesenkent.csv", index=False, encoding="utf-8")
    return status


def write_summary(run, path, error=None, estimate=None):
    """A futás összefoglalója (Markdown): lépések állapota és ideje, figyelmeztetések, kimenetek, becslés."""
    per_rec, per_step = run.meter.tables()
    lines = ["# A futás", "", f"- bemenet: `{run.data_dir}`", f"- párok: `{run.pairs_file}`",
             f"- kimenet: `{run.out_dir}`", f"- felvételek: {len(run.names or [])}, párok: {run.n_pairs}", "",
             "## Lépések", "", "| lépés | állapot | idő [s] | csúcs-RSS [MB] |", "|---|---|---:|---:|"]
    done = {r["lepes"]: r for r in per_step.to_dict("records")} if len(per_step) else {}
    for step, title in STEPS.items():
        r = done.get(step)
        lines.append(f"| {title} | {getattr(run, 'status', {}).get(step, 'nem futott')} | "
                     + (f"{r['ido_s']:.1f} | {r['rss_csucs_mb']:.0f} |" if r else "– | – |"))
    if error is not None:
        lines += ["", "## Leállás", "", "```", str(error), "```"]
    for title, items in (("Figyelmeztetések", run.warnings), ("Megjegyzések", run.notes)):
        if items:
            lines += ["", f"## {title}", ""] + [f"- **{STEPS[s]}**: {t}" for s, t in items]
    lines += ["", "## Kimenetek", ""]
    for step, paths in run.outputs.items():
        rel = sorted({str(Path(p).relative_to(run.out_dir).parent if Path(p).suffix == ".npz"
                          else Path(p).relative_to(run.out_dir)) for p in paths})
        lines.append(f"- **{STEPS[step]}**: " + ", ".join(f"`{r}`" for r in rel))
    if estimate is not None:
        lines += ["", "## Futásidő-becslés", "", estimate]
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# ------------------------------------------------------------------ becslés nagyobb mintára
def time_statistics(n_pairs, windows_per_recording, n_boot=N_BOOT, seed=RANDOM_SEED):
    """A felvételszámtól nem lineárisan függő részek (QC-statisztika) ideje n_pairs kitalált páron
    (bias.synthetic_pairs), a mostani ablakszámmal. Visszaad: {rész: másodperc}."""
    w = bias.synthetic_pairs(n_pairs, windows=int(max(windows_per_recording, 5)), seed=seed)
    w["felvetel"] = w["alany"] + "_" + w["feladat"]
    times, t0 = {}, [time.perf_counter()]

    def mark(label):
        times[label] = time.perf_counter() - t0[0]
        t0[0] = time.perf_counter()

    qc_statistics(w, n_boot, mark)
    return times


def estimate_runtime(per_rec, per_step, n_pairs_now, n_pairs_target, stat_times=None):
    """Futásidő-becslés n_pairs_target párra: a felvételenkénti részek a párok számával arányosan nőnek
    (ugyanolyan összetételű párokat feltételezve); a statisztikai részek a stat_times szerint (kitalált
    párokon mérve), a többi lépésrész változatlan. Visszaad: (tábla, szöveg)."""
    f = n_pairs_target / max(n_pairs_now, 1)
    rec = per_rec[~per_rec["felvetel"].astype(str).str.startswith("(")]
    other = per_rec[per_rec["felvetel"].astype(str).str.startswith("(")]
    rows = []
    for step in per_step["lepes"]:
        r = rec[rec["lepes"] == step]
        o = other[other["lepes"] == step]
        frames = r["kepkockak"].astype(float).sum()
        now_rec, now_other = r["ido_s"].sum(), o["ido_s"].sum()
        stat_now = o.loc[o["felvetel"].isin(["(páros próba)", "(kevert modell)", "(illesztett összevetés)",
                                             "(osztályozó)", "(érvényesség, K6)", "(érzékenység)",
                                             "(gépi tanulás)", "(feltáró)"]), "ido_s"].sum()
        if stat_times is not None and step == "becslo":
            stat_target = sum(stat_times.values())
        elif step == "osszevetes":
            stat_target = stat_now                       # mutatónként rögzített bootstrap; a párszámtól alig függ
        else:
            stat_target = stat_now * f
        rest_target = (now_other - stat_now) * f         # táblák, ábrák: a sorok számával nő
        rows.append({"lepes": step, "most_s": now_rec + now_other,
                     "s_per_1000_kepkocka": 1000 * now_rec / frames if frames else np.nan,
                     "becsles_felvetelek_s": now_rec * f, "becsles_egyeb_s": rest_target + stat_target,
                     "becsles_s": now_rec * f + rest_target + stat_target})
    t = pd.DataFrame(rows)
    total, now = t["becsles_s"].sum(), t["most_s"].sum()
    peak = per_rec["rss_csucs_mb"].max()
    text = (f"{n_pairs_now} páron mérve {now / 60:.1f} perc; {n_pairs_target} párra becsülve **{total / 60:.1f} perc** "
            f"(egy szálon, ugyanilyen hosszú felvételekkel). A legnagyobb mért csúcs-RSS {peak:.0f} MB.")
    return t, text
