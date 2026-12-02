"""Gépi tanulás, kiegészítő elemzés: a kontrollok és a betegek elkülönítése a mozgásjellemzőkből (mozgas/ml.py,
run_extended).

Az elsődleges gépi tanulás a scripts/csoport_osszevetes.py-ban fut (→ outputs/stats/ml_*.csv). Elemzések:
    A   a terv modellje (10 elsődleges jellemző az elsődleges feladatában), bővített metrikákkal;
        A1: az egycsoportos párcsoporttal, A2: az előre dőlés nélkül, A3: a négy kameradőlés-gyanús jellemző nélkül
    B   a 10 elsődleges jellemző minden feladatban, medián-pótlás + feladatonkénti hiányjelző (a tanító foldon);
        B1: hiányjelző nélkül, B2: az előre dőlés nélkül
    C   feladatonkénti modellek (1–5.; az 1. feladat a K3 nélkül is)
Modellek: L2 logisztikus regresszió, lineáris SVM, random forest. Alapok: párcsoporton belüli permutáció és a
csak-minőség modell (QC-mutatók ugyanazokban a feladatokban, ugyanazokon az alanyokon).

Bemenet: a már kiszámolt kimenetek (features.csv, a becslő-ellenőrzés technikai táblája és ablakai, a QC-tábla),
valamint a terv futásának táblái (outputs/stats: a statisztikai összevetéshez és a terv permutációs nulljainak
újrahasznosításához; ez utóbbi csak bitre azonos foldon kívüli pontszámoknál történik).

Kimenet (--out, alap: outputs/ml): eredmenyek.csv, osszevetes_minoseggel.csv, feladatonkent.csv, alanyok.csv,
hajtasok.csv, roc.csv, null.csv, magok.csv, fontossag.csv, egyutthatok.csv, fontossag_vs_statisztika.csv,
bemenet_hatasok.csv, bemenet_minden_feladat.csv, hianyjelzok.csv, egyensuly_minden_feladat.csv,
kizarasok_minden_feladat.csv, felosztas_ellenorzes.csv, szivargas_ellenorzes.csv, kihagyva.csv, futas_adatai.json,
tablazatos_osszefoglalo.md, abrak/ (a szöveges értelmezés: osszefoglalo.md, kézzel írva)

Futtatás a projekt gyökeréből:
    py scripts/gepi_tanulas.py --jobs 15                     # teljes (~5–6 óra, ebből a B random forest ~4 óra)
    py scripts/gepi_tanulas.py --jobs 15 --no-rf-perm        # a B random forest permutációja nélkül (~1,5 óra)
    py scripts/gepi_tanulas.py --n-perm 20 --out outputs/_proba_ml   # gyors próba
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from mozgas import bias, io, ml, osszevetes  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", type=Path, default=io.OUT_DIR / "features" / "features.csv")
    ap.add_argument("--technikai", type=Path, default=io.OUT_DIR / "bias" / "technikai_felvetel.csv")
    ap.add_argument("--ablakok", type=Path, default=io.OUT_DIR / "bias" / "ablakok.csv")
    ap.add_argument("--qc", type=Path, default=io.OUT_DIR / "qc" / "qc_metrics.csv")
    ap.add_argument("--stats", type=Path, default=io.OUT_DIR / "stats",
                    help="a terv futásának mappája (eredmenyek.csv, feltaro.csv, ml_*.csv)")
    ap.add_argument("--out", type=Path, default=io.OUT_DIR / "ml")
    ap.add_argument("--n-perm", type=int, default=ml.N_PERM)
    ap.add_argument("--n-boot", type=int, default=ml.N_BOOT)
    ap.add_argument("--n-seeds", type=int, default=ml.N_SEEDS, help="ismételt futás ennyi véletlenszám-maggal")
    ap.add_argument("--n-rep", type=int, default=ml.N_IMPORTANCE_EXT, help="a permutációs fontosság ismétlései")
    ap.add_argument("--jobs", type=int, default=bias.N_JOBS)
    ap.add_argument("--modellek", default=",".join(ml.EXT_MODELS))
    ap.add_argument("--no-rf-perm", action="store_true", help="a B random forest permutációs tesztje nélkül")
    ap.add_argument("--no-reuse", action="store_true", help="a terv permutációs nulljait se használja újra")
    ap.add_argument("--no-cache", action="store_true", help="a permutációs nullok gyorsítótára nélkül")
    ap.add_argument("--no-figures", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    t0 = time.perf_counter()
    read = lambda p: pd.read_csv(p, dtype={"feladat": str, "par": str})   # noqa: E731
    feat, tech, qct, win = read(a.features), read(a.technikai), read(a.qc), read(a.ablakok)
    stats_tables = {}
    for key in ("eredmenyek", "feltaro", "ml_eredmenyek", "ml_null", "ml_alanyok"):
        p = a.stats / f"{key}.csv"
        if p.exists() and not (a.no_reuse and key.startswith("ml_")):
            stats_tables[key] = read(p)
    print(f"kiegészítő gépi tanulás; kimenet: {a.out}; "
          f"terv-táblák: {', '.join(stats_tables) or 'nincs'}")
    models = tuple(m.strip() for m in a.modellek.split(",") if m.strip())
    t = ml.run_extended(feat, tech, qct, win, stats_tables, n_perm=a.n_perm, n_boot=a.n_boot, n_jobs=a.jobs,
                        models=models, rf_perm=not a.no_rf_perm, n_seeds=a.n_seeds, n_rep=a.n_rep,
                        cache_dir=None if a.no_cache else a.out / "_cache")
    meta = osszevetes.run_metadata(n_perm=a.n_perm, n_boot=a.n_boot, n_seeds=a.n_seeds, n_rep=a.n_rep,
                                   jobs=a.jobs, modellek=list(models), rf_perm=not a.no_rf_perm,
                                   terv_null_ujrahasznositas=not a.no_reuse, min_observed=ml.MIN_OBSERVED,
                                   elemzes="kiegészítő")
    paths = ml.write_extended(t, a.out, meta, figures=not a.no_figures)
    print(f"\n{len(paths)} fájl: {a.out}  ({(time.perf_counter() - t0) / 60:.1f} perc)")
    return t


if __name__ == "__main__":
    main()
