"""Tisztítási beállítások összevetése a szintetikus teszttel -> outputs/compare/.

Szakaszok: outputs/synthetic/segments.csv (ugyanaz, mint a synthetic_test.py-ban). Minden beállítás ugyanazokat
a véletlen injektálásokat kapja (párosított összevetés). Fázisok:
    maszk1d    a maszk paraméterei egyenként, a jelenlegi értékek körül
    maszkracs  teljes rács a --racs paraméterekre (a többi a --alap configból)
    simitas    simítási módszerek a --alap config maszkjával
    konfig     a megadott configs/*.json fájlok kiértékelése (a javaslatok ellenőrzése)

Példák:
    python scripts/compare_cleaning.py maszk1d
    python scripts/compare_cleaning.py maszkracs --racs HAMPEL_WIN HAMPEL_K HAMPEL_MIN
    python scripts/compare_cleaning.py simitas --alap configs/maszk.json
    python scripts/compare_cleaning.py konfig --konfigok configs/finom.json configs/kinematikai.json
    python scripts/compare_cleaning.py maszkracs --alap configs/maszk.json --felulir '{"MAX_GAP": 15}' ...

--alap: JSON-fájl a rögzített paraméterekkel; --felulir: JSON-szöveg, amely ezek közül néhányat felülír.
"""
import argparse
import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mozgas import io, synthetic as syn  # noqa: E402
from mozgas.config import CleanConfig  # noqa: E402

OUT_DIR = io.OUT_DIR / "compare"
MASK_GRID = {"HAMPEL_K": [3.0, 4.0, 5.0, 6.0], "HAMPEL_MIN": [0.02, 0.03, 0.04, 0.06], "HAMPEL_WIN": [5, 7, 9, 11],
             "LEN_TOL": [0.10, 0.15, 0.20], "MAX_GAP": [5, 10, 15]}


def smoothing_variants():
    # (név, felülírt paraméterek) – a maszk és az interpoláció utáni simítások
    v = [("nincs", {"SMOOTH_METHOD": "none"})]
    v += [(f"butter_{f:g}Hz", {"SMOOTH_METHOD": "butter", "CUTOFF_HZ": float(f)}) for f in (6, 8, 10, 12)]
    v += [(f"savgol_w{w}_p{p}", {"SMOOTH_METHOD": "savgol", "SG_WINDOW": w, "SG_ORDER": p})
          for w in (5, 7, 9, 11, 15) for p in (2, 3) if w > p + 1]
    v += [(f"median_{w}", {"SMOOTH_METHOD": "median", "MEDIAN_WIN": w}) for w in (3, 5)]
    v += [(f"oneeuro_fc{fc:g}_b{b:g}", {"SMOOTH_METHOD": "oneeuro", "ONEEURO_MIN_CUTOFF": float(fc),
                                         "ONEEURO_BETA": float(b)}) for fc in (1, 3) for b in (1, 10, 50)]
    v += [(f"kalman_q{q:g}", {"SMOOTH_METHOD": "kalman", "KALMAN_Q": float(q)}) for q in (0.1, 1, 10, 100)]
    v += [("nincs_fixhossz_nelkul", {"SMOOTH_METHOD": "none", "FIX_BONE_LENGTHS": False})]
    return v


_PREPARED = None


def _init():
    global _PREPARED
    _PREPARED = syn.prepare_segments(syn.load_or_select_segments())


def _evaluate(job):
    name, params = job
    cfg = CleanConfig.from_dict(params)
    res = syn.evaluate_config(_PREPARED, cfg)
    row = {"beallitas": name, **{k: v for k, v in params.items()}, **syn.score_config(res)}
    trials = {k: res[k].assign(beallitas=name) for k in TRIAL_TABLES}
    return row, trials


TRIAL_TABLES = ("szinusz", "hiba_esemeny", "hiba_futas", "alap")


def run_jobs(jobs, workers):
    t0 = time.perf_counter()
    rows, trials = [], {k: [] for k in TRIAL_TABLES}
    with ProcessPoolExecutor(max_workers=workers, initializer=_init) as ex:
        for i, (row, tr) in enumerate(ex.map(_evaluate, jobs), 1):
            rows.append(row)
            for k in trials:
                trials[k].append(tr[k])
            print(f"  [{i}/{len(jobs)}] {row['beallitas']}: maradék {row['maradek_mm']:.1f} mm, megőrzés "
                  f"{row['megorzes_alacsony']:.3f} / {row['megorzes_magas']:.3f} ({time.perf_counter() - t0:.0f} s)",
                  flush=True)
    return pd.DataFrame(rows), {k: pd.concat(v, ignore_index=True) for k, v in trials.items()}


def save(stage, summary, trials):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUT_DIR / f"{stage}.csv", index=False, encoding="utf-8")
    for k, df in trials.items():
        df.to_csv(OUT_DIR / f"{stage}_{k}.csv", index=False, encoding="utf-8")
    print(f"mentve: {OUT_DIR / (stage + '.csv')}")


def load_base(path):
    if path is None:
        return {}
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: v for k, v in d.items() if not k.startswith("_")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fazis", choices=["maszk1d", "maszkracs", "simitas", "konfig"])
    ap.add_argument("--alap", type=Path, help="JSON: a rögzített paraméterek (alapból a jelenlegi config)")
    ap.add_argument("--felulir", type=json.loads, default={},
                    help='JSON-szöveg: az --alap egyes paramétereinek felülírása, pl. {"MAX_GAP": 15}')
    ap.add_argument("--racs", nargs="+", default=["HAMPEL_WIN", "HAMPEL_K", "HAMPEL_MIN"])
    ap.add_argument("--ertekek", type=json.loads, default={},
                    help='JSON: a rács értékeinek felülírása, pl. {"MAX_GAP": [10, 15]}')
    ap.add_argument("--konfigok", nargs="+", type=Path, default=[])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--nev", help="a kimeneti fájlok neve (alapból a fázis neve)")
    a = ap.parse_args(argv)
    base = {**load_base(a.alap), **a.felulir}

    if a.fazis == "maszk1d":
        jobs = [("jelenlegi", dict(base))]
        jobs += [(f"{p}={v:g}", {**base, p: v}) for p, vals in MASK_GRID.items() for v in vals
                 if v != CleanConfig.from_dict(base).to_dict()[p]]
    elif a.fazis == "maszkracs":
        grid = {**MASK_GRID, **a.ertekek}
        combos = itertools.product(*(grid[p] for p in a.racs))
        jobs = [(", ".join(f"{p}={v:g}" for p, v in zip(a.racs, c)), {**base, **dict(zip(a.racs, c))}) for c in combos]
    elif a.fazis == "simitas":
        jobs = [(name, {**base, **params}) for name, params in smoothing_variants()]
    else:
        jobs = [("jelenlegi", {})] + [(p.stem, load_base(p)) for p in a.konfigok]
    print(f"{a.fazis}: {len(jobs)} beállítás, {a.workers} szálon")
    summary, trials = run_jobs(jobs, a.workers)
    save(a.nev or a.fazis, summary, trials)
    return summary


if __name__ == "__main__":
    main()
