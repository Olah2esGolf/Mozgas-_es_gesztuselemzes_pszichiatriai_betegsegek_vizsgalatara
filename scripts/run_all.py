"""A teljes futtatás egy paranccsal: leltár → tisztítás → QC → becslő-ellenőrzés → jellemzők → csoport-összevetés.

Minden lépés után ellenőrzés; anomáliánál (ismeretlen fájlnév vagy feladat, eltérő felbontás/FPS, több személy,
hiányzó pár, hibás fájl) a futás érthető üzenettel leáll (kilépési kód 2). Az elvárt technikai értékek:
configs/futtatas.json. A tisztítás a configs/finom.json és a configs/kinematikai.json beállításaival fut; a QC és a
becslő-ellenőrzés a két ág közös maszkjával. A statisztikai eszközök (páros próba, kevert modell, csak-minőség
osztályozó leave-one-pair-out felosztással) csak legalább bias.MIN_PAIRS = 6 teljes párcsoportnál futnak
(teljes: van benne kontroll és beteg is).

Kimenet (--out, alap: outputs/run_all):
    inventory.csv, clean_finom/, clean_kinematikai/, tisztitas_osszesito.csv, qc/, bias/, features/, osszevetes/,
    futasido_felvetelenkent.csv, futasido_lepesenkent.csv, futas_osszefoglalo.md (leállásnál is)

Futtatás a projekt gyökeréből:
    py scripts/run_all.py
    py scripts/run_all.py --data outputs/_foproba/files --pairs outputs/_foproba/pairs.csv --out outputs/_foproba/kimenet
    py scripts/run_all.py --becsles 30      # futásidő-becslés 30 párra (a statisztikát kitalált párokon méri)
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mozgas import bias, features, io, ml, pipeline  # noqa: E402
from mozgas.config import DEFAULT_FPS, CleanConfig  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=io.DATA_DIR, help="adatgyökér (alap: data/ vagy MOZGAS_DATA, rekurzívan)")
    ap.add_argument("--pairs", type=Path, default=io.PAIRS_FILE, help="párcsoportok (alap: pairs.csv)")
    ap.add_argument("--out", type=Path, default=io.OUT_DIR / "run_all", help="kimeneti mappa (alap: outputs/run_all)")
    ap.add_argument("--finom", type=Path, default=features.BRANCH_CONFIGS["finom"])
    ap.add_argument("--kinematikai", type=Path, default=features.BRANCH_CONFIGS["kinematikai"])
    ap.add_argument("--futtatas", type=Path, default=pipeline.RUN_CONFIG, help="elvárt technikai értékek")
    ap.add_argument("--fps", type=float, default=DEFAULT_FPS, help=f"FPS, ha nincs mp4 (alap: a megerősített {DEFAULT_FPS})")
    ap.add_argument("--fps-map", type=Path, help="JSON: felvételenkénti FPS")
    ap.add_argument("--no-figures", action="store_true", help="ábrák nélkül")
    ap.add_argument("--n-perm", type=int, default=ml.N_PERM, help=f"a gépi tanulás permutációi (alap: {ml.N_PERM})")
    ap.add_argument("--jobs", type=int, default=bias.N_JOBS, help="párhuzamos folyamatok a permutációkhoz")
    ap.add_argument("--becsles", type=int, metavar="PÁR", help="futásidő-becslés ennyi párra")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    run = pipeline.Run(
        data_dir=a.data.resolve(), pairs_file=a.pairs.resolve(), out_dir=a.out.resolve(),
        configs={"finom": CleanConfig.from_json(a.finom), "kinematikai": CleanConfig.from_json(a.kinematikai)},
        expect=pipeline.load_run_config(a.futtatas), fps_default=a.fps,
        fps_map=io.load_fps_map(a.fps_map) if a.fps_map else {}, figures=not a.no_figures, n_perm=a.n_perm,
        n_jobs=a.jobs)
    t0 = time.perf_counter()
    error, estimate = None, None
    try:
        pipeline.run_all(run)
    except pipeline.Anomalia as e:
        error = e
    finally:
        if error is None and a.becsles and run.status.get("osszevetes") == "kész":
            per_rec, per_step = run.meter.tables()
            wins = run.tables["bias"]["ablakok"].groupby("felvetel").size().mean()
            stat = pipeline.time_statistics(a.becsles, wins)
            table, text = pipeline.estimate_runtime(per_rec, per_step, run.n_pairs, a.becsles, stat)
            table.to_csv(run.out_dir / f"futasido_becsles_{a.becsles}_par.csv", index=False, encoding="utf-8")
            estimate = text + f" A QC-statisztika {a.becsles} kitalált páron mérve: " + ", ".join(
                f"{k.strip('()')} {v:.1f} s" for k, v in stat.items()) + "."
            print("\n" + estimate)
        summary = None
        if run.out_ok:                    # a védett (bemeneti) mappába nem írunk
            summary = pipeline.write_summary(run, run.out_dir / "futas_osszefoglalo.md", error, estimate)
        if run.meter is not None:
            run.meter.close()
    print(f"\nösszefoglaló: {summary}  ({time.perf_counter() - t0:.0f} s)")
    if error is not None:
        print("\n" + str(error), file=sys.stderr)
        sys.exit(2)
    return run


if __name__ == "__main__":
    main()
