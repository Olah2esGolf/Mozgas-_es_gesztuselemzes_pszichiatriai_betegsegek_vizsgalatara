"""A becslő ellenőrzése: ugyanúgy működik-e a SAM 3D Body a kontroll és a beteg alanyokon? -> outputs/bias/

Alapból a két tisztítási ág közös maszkjával (configs/maszk.json).

Leíró kimenetek:
- ablakok.csv:              2 s-os ablakok hibamutatói és körülményei
- savok.csv:                hibamutatók a mozgás, a távolság és a tájolás sávjaiban, alanyonként
- feladatok.csv:            feladatonként az alanyok ablakátlagai és a körülmények mediánjai
- illesztett_kulonbseg.csv: beteg − kontroll nyersen és hasonló körülmények között, párcsoportonként
- illesztett_cellak.csv:    a közös cellák részletesen néhány fő mutatóra
- technikai_felvetel.csv, technikai_alany.csv: felbontás, FPS, fókusz, távolság, testméret
- abrak/*.png

Statisztika (legalább bias.MIN_PAIRS teljes párcsoporttól; bias.qc_statistics):
- paros_qc.csv (+ _kihagyva):          páros Wilcoxon és Cliff-féle delta feladatonként, alanyszinten
- kevert_modell_qc*.csv:               QC ~ csoport + mozgás + távolság + tájolás + feladat + felbontás + (1 | alany)
- illesztett_feladatonkent.csv, illesztett_osszesito.csv: cellás illesztés feladatonként, párcsoport-szintű próba
- osztalyozo*.csv, lopo_felosztas.csv: csak-minőség osztályozó (leave-one-pair-group-out, permutációs teszt)

A mozgásjellemzők csoportkülönbségét itt nem számoljuk; a csoportcímke csak a minőségi mutatókhoz kell.

Futtatás a projekt gyökeréből:
    py scripts/bias_check.py [--config configs/maszk.json] [--out outputs/bias] [--only C101_1 ...] [--no-stat]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mozgas import bias, io  # noqa: E402
from mozgas.config import DEFAULT_FPS, RANDOM_SEED, CleanConfig  # noqa: E402

CURVE_METRICS = bias.CURVE_METRICS


def write_outputs(tables, out_dir, figures=True):
    return bias.write_report(tables, out_dir, figures)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=io.ROOT / "configs" / "maszk.json",
                    help="tisztítási beállítás (alap: configs/maszk.json, a két ág közös maszkja)")
    ap.add_argument("--only", nargs="+", metavar="FELVÉTEL")
    ap.add_argument("--exclude", nargs="+", metavar="FELVÉTEL", default=[],
                    help="ezek a felvételek kimaradnak (érzékenységvizsgálat, pl. a kizárási javaslat felvételei)")
    ap.add_argument("--out", type=Path, default=io.OUT_DIR / "bias")
    ap.add_argument("--data", type=Path, default=io.DATA_DIR)
    ap.add_argument("--pairs", type=Path, default=io.PAIRS_FILE)
    ap.add_argument("--fps", type=float, default=DEFAULT_FPS)
    ap.add_argument("--fps-map", type=Path)
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--no-stat", action="store_true", help="csak a leíró táblák (statisztika nélkül)")
    ap.add_argument("--n-boot", type=int, default=bias.N_BOOT)
    ap.add_argument("--n-perm", type=int, default=bias.N_PERM)
    ap.add_argument("--jobs", type=int, default=bias.N_JOBS, help="a permutációs teszt párhuzamos folyamatai")
    a = ap.parse_args(argv)

    np.random.seed(RANDOM_SEED)
    cfg = CleanConfig.from_json(a.config) if a.config else CleanConfig()
    fps_map = io.load_fps_map(a.fps_map) if a.fps_map else {}
    available = io.list_recordings(a.data)
    names = a.only or available
    bad = [n for n in names if not io.is_known_name(n)] + sorted(set(names + a.exclude) - set(available))
    if bad:
        sys.exit(f"ismeretlen vagy hiányzó felvétel: {', '.join(bad)}")
    names = [n for n in names if n not in set(a.exclude)]
    pairs = io.load_pairs(a.pairs)
    print(f"beállítás: {a.config}; {len(names)} felvétel" + (f" (kihagyva: {', '.join(a.exclude)})" if a.exclude else ""))

    t0 = time.perf_counter()
    res = bias.analyze_recordings(names, a.data, cfg, lambda n: io.recording_fps_info(n, a.data, a.fps, fps_map),
                                  pairs)
    tables = bias.report_tables(res["ablakok"], res["technikai"])
    write_outputs(tables, a.out, figures=not a.no_figures)
    for key, df in tables.items():
        print(f"mentve: {a.out / (key + '.csv')} ({len(df)} sor)")
    print(f"leíró rész: {time.perf_counter() - t0:.0f} s")

    w = tables["ablakok"]
    n_complete = len(io.complete_pair_groups(pairs))
    if a.no_stat or n_complete < bias.MIN_PAIRS:
        print(f"statisztika kihagyva ({'--no-stat' if a.no_stat else f'{n_complete} teljes párcsoport < {bias.MIN_PAIRS}'})")
        return tables

    def mark(label):
        print(f"  {label}: {time.perf_counter() - t1:.0f} s")

    t1 = time.perf_counter()
    stat = bias.qc_statistics(w, n_boot=a.n_boot, n_perm=a.n_perm, n_jobs=a.jobs, mark=mark)
    bias.write_statistics(stat, a.out, figures=not a.no_figures)
    for key, df in stat.items():
        print(f"mentve: {a.out / (key + '.csv')} ({len(df)} sor)")

    pd.set_option("display.width", 220)
    show = ["feladat", "mutato", "n_par", "kulonbseg_median", "cliff_delta", "cliff_also", "cliff_felso", "wilcoxon_p",
            "q_bh"]
    print("\nPáros összevetés feladatonként (q < 0,10):")
    p = stat["paros_qc"]
    print(p.loc[p["q_bh"] < 0.10, show].round(4).to_string(index=False) if len(p) else "–")
    m = stat["kevert_modell_qc"]
    print("\nKevert modell (minden feladat):")
    print(m[["mutato", "n", "n_alany", "csoport_szorzo", "csoport_ci_also", "csoport_ci_felso", "csoport_p", "q_bh",
             "hiba"]].round(4).to_string(index=False))
    print("\nCsak-minőség osztályozó:")
    print(stat["osztalyozo"][["reteg", "valtozat", "n_par", "auc", "perm_p", "hiba"]].round(3).to_string(index=False))
    return tables, stat


if __name__ == "__main__":
    main()
