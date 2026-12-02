"""A mozgásjellemzők csoport-összevetése az elemzési terv szerint.

A már kiszámolt kimenetekből dolgozik: features.csv (scripts/compute_features.py), a becslő-ellenőrzés technikai
táblája és ablakai (scripts/bias_check.py), a QC-tábla (scripts/qc_metrics.py), valamint az É5-höz a finom ági
értékek (outputs/features/megbizhatosag_tisztitasi_valtozatok.csv, scripts/feature_reliability.py). Ugyanazt
futtatja, mint a scripts/run_all.py 6. lépése (mozgas/osszevetes.py és mozgas/ml.py); a run_all az É5-öt nem futtatja.

A terv 6. szakaszának sorrendje:
    1. érvényességi tábla és K6 (csak darabszámok)    --csak-ervenyesseg
    2. elsődleges statisztika, 3. érzékenység (É1–É6), 4. gépi tanulás, 5. másodlagos jellemzők, 6. feltáró elemzés

Kimenet (--out, alap: outputs/osszevetes):
    terv_jellemzok.csv, egyensuly.csv, ervenyesseg.csv, kiugro_ertekek.csv, leiro_parok.csv, alany_jellemzok.csv,
    elsodleges_proba.csv, kevert_modell.csv, erzekenyseg.csv, erzekenyseg_ag.csv (É5), stabilitas.csv és
    stabilitas_kihagyasonkent.csv (É6), eredmenyek.csv, ml_*.csv, feltaro.csv, futas_adatai.json, osszefoglalo.md
    (--osszefoglalo-nev), abrak/

Futtatás a projekt gyökeréből:
    py scripts/csoport_osszevetes.py --csak-ervenyesseg
    py scripts/csoport_osszevetes.py --jobs 15
    py scripts/csoport_osszevetes.py --no-ml --out outputs/stats --osszefoglalo-nev tablazatos_osszefoglalo.md
    py scripts/csoport_osszevetes.py --n-perm 50 --out outputs/_proba_osszevetes      # gyors próba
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
    ap.add_argument("--ablakok", type=Path, default=io.OUT_DIR / "bias" / "ablakok.csv",
                    help="a becslő-ellenőrzés ablakai (a csak-minőség modellhez)")
    ap.add_argument("--qc", type=Path, default=io.OUT_DIR / "qc" / "qc_metrics.csv")
    ap.add_argument("--finom-ag", type=Path,
                    default=io.OUT_DIR / "features" / "megbizhatosag_tisztitasi_valtozatok.csv",
                    help="a tisztítási-változat tábla (az É5 a finom ági soraiból; ha nincs, az É5 kimarad)")
    ap.add_argument("--out", type=Path, default=io.OUT_DIR / "osszevetes")
    ap.add_argument("--osszefoglalo-nev", default="osszefoglalo.md",
                    help="a táblákból generált Markdown-összefoglaló fájlneve")
    ap.add_argument("--n-boot", type=int, default=osszevetes.N_BOOT)
    ap.add_argument("--n-perm", type=int, default=ml.N_PERM, help=f"a gépi tanulás permutációi (alap: {ml.N_PERM})")
    ap.add_argument("--jobs", type=int, default=bias.N_JOBS, help="párhuzamos folyamatok a permutációkhoz")
    ap.add_argument("--modellek", default=",".join(ml.MODEL_ORDER), help="a futtatott modellek, vesszővel")
    ap.add_argument("--csak-ervenyesseg", action="store_true",
                    help="csak az érvényességi tábla és a K6 (a csoportkülönbségek kiszámolása nélkül)")
    ap.add_argument("--no-ml", action="store_true", help="gépi tanulás nélkül")
    ap.add_argument("--no-feltaro", action="store_true", help="feltáró elemzés nélkül")
    ap.add_argument("--no-figures", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    t0 = time.perf_counter()
    read = lambda p: pd.read_csv(p, dtype={"feladat": str, "par": str})   # noqa: E731
    feat, tech, qct = read(a.features), read(a.technikai), read(a.qc)
    windows = read(a.ablakok) if a.ablakok.exists() and not a.no_ml else None
    if windows is None and not a.no_ml:
        print(f"FIGYELEM: nincs ablaktábla ({a.ablakok}); a csak-minőség összehasonlítási alap kimarad")
    branch = read(a.finom_ag) if a.finom_ag.exists() and not a.csak_ervenyesseg else None
    if branch is None and not a.csak_ervenyesseg:
        print(f"FIGYELEM: nincs finom ági tábla ({a.finom_ag}); az É5 kimarad")
    print(f"kimenet: {a.out}")
    tables, paths = osszevetes.run_comparison(
        feat, tech, qct, windows, a.out, n_boot=a.n_boot, n_perm=a.n_perm, n_jobs=a.jobs, figures=not a.no_figures,
        do_ml=not a.no_ml, do_exploratory=not a.no_feltaro, validity_only=a.csak_ervenyesseg,
        ml_models=[m.strip() for m in a.modellek.split(",") if m.strip()], branch_feat=branch,
        summary_name=a.osszefoglalo_nev)
    print(f"\n{len(paths)} fájl: {a.out}  ({time.perf_counter() - t0:.0f} s)")
    print(f"összefoglaló: {a.out / a.osszefoglalo_nev}")
    return tables


if __name__ == "__main__":
    main()
