"""Neurális háló a mozgásidősorokon (mozgas/nn.py). Feltáró elemzés: a terv 5.2
szerint a neurális háló nem alapja következtetésnek.

Kérdés: a mozgásidősorokból (4–8 s-os ablakok, a finom ág 30 testpontja) egy kicsi időbeli konvolúciós háló
jobban elkülöníti-e a csoportokat, mint a 7.6 jellemzőalapú modellje, és segít-e a megbízhatósági maszk?
Változatok:
    a  maszk nélkül
    b  a megbízhatatlan képkockák kizárva (áthidalás + maszkolt átlagolás)
    c  a maszk bemeneti csatornaként; tesztkor csupa egyes maszkkal is (c1)
    d  kiegészítő: mint a b, testtartás nélkül (az ablak időbeli átlaga kivonva)
Keresztvalidáció: leave-one-pair-group-out, ugyanazokkal a metrikákkal, mint a 7.6. A permutációs teszt
párcsoporton belüli címkecserével, permutációnként a teljes keresztvalidációval fut. Összevetés: a 7.6 modelljei
(outputs/ml/alanyok.csv) és a csak-minőség modell ugyanazokban a feladatokban.

Bemenet: outputs/clean_finom/*.npz, pairs.csv, outputs/bias/ablakok.csv (csak-minőség modell), outputs/ml/ (a 7.6
pontszámai és p-értékei).

Kimenet (--out, alap: outputs/nn): eredmenyek.csv, osszevetes.csv, osszevetes_alanyok.csv, magok.csv, alanyok.csv,
feladatonkent.csv, maszk_tamaszkodas.csv, b_egyensuly.csv, ablak_predikciok.csv, null.csv, roc.csv,
tanitas_veszteseg.csv, felosztas_ellenorzes.csv, szivargas_ellenorzes.csv, felvetelek.csv, ablakok.csv,
futas_adatai.json, futas.log, tablazatos_osszefoglalo.md, abrak/, _adat.npz, _cache/ (a
permutációk; a megszakított futás ugyanazzal a paranccsal folytatható). A szöveges értelmezés (osszefoglalo.md)
kézzel írandó.

Futtatás a projekt gyökeréből (GPU-n, RTX 3060: ~2–2,5 óra):
    py scripts/neuralis_halo.py                       # a teljes elemzés → outputs/nn
    py scripts/neuralis_halo.py --proba               # vak próbafutás (~5 perc) → outputs/nn/_proba; NEM eredmény
    py scripts/neuralis_halo.py --n-perm 200          # bővítés: a kész 100 permutáció a gyorsítótárból jön
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from mozgas import bias, io, nn, osszevetes  # noqa: E402

PROBA = {"steps": 60, "n_perm": 4, "n_seeds_var": 4, "n_perm_quality": 20, "n_boot": 200}
BLIND_SEED = 20261109


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=None, help="kimeneti mappa (alap: outputs/nn; --proba: outputs/nn/_proba)")
    ap.add_argument("--clean-dir", type=Path, default=nn.CLEAN_DIR)
    ap.add_argument("--ml-dir", type=Path, default=io.OUT_DIR / "ml", help="a 7.6 kiegészítő gépi tanulásának mappája")
    ap.add_argument("--ablakok", type=Path, default=io.OUT_DIR / "bias" / "ablakok.csv",
                    help="a becslő-ellenőrzés ablakai (a csak-minőség modellhez)")
    ap.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    ap.add_argument("--valtozatok", default=",".join(nn.VARIANT_ORDER))
    ap.add_argument("--n-seeds", type=int, default=nn.N_SEEDS, help="az együttes (és a permutációs teszt) magjai")
    ap.add_argument("--n-seeds-var", type=int, default=nn.N_SEEDS_VAR, help="a változékonyság leírásának magjai")
    ap.add_argument("--n-perm", type=int, default=nn.N_PERM)
    ap.add_argument("--n-perm-minoseg", type=int, default=nn.N_PERM_QUALITY)
    ap.add_argument("--n-boot", type=int, default=nn.N_BOOT)
    ap.add_argument("--steps", type=int, default=nn.STEPS, help="optimalizálási lépés modellenként")
    ap.add_argument("--max-models", type=int, default=nn.MAX_MODELS, help="ennyi modell tanul egyszerre")
    ap.add_argument("--jobs", type=int, default=bias.N_JOBS, help="CPU-szálak a csak-minőség modell permutációihoz")
    ap.add_argument("--no-cache", action="store_true", help="a permutációk gyorsítótára nélkül")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--vak", action="store_true", help="vak futás: párcsoporton belül összekevert címkék (nem eredmény)")
    ap.add_argument("--proba", action="store_true",
                    help="vak próbafutás kevés lépéssel és permutációval (a kód és a futásidő ellenőrzése)")
    a = ap.parse_args(argv)
    if a.proba:
        a.vak = True
        for k, v in PROBA.items():
            dest = {"n_perm_quality": "n_perm_minoseg"}.get(k, k)
            if getattr(a, dest) == ap.get_default(dest):
                setattr(a, dest, v)
    if a.out is None:
        a.out = io.OUT_DIR / "nn" / "_proba" if a.proba else io.OUT_DIR / "nn"
    return a


def main(argv=None):
    a = parse_args(argv)
    t0 = time.perf_counter()
    a.out.mkdir(parents=True, exist_ok=True)
    log_file = open(a.out / "futas.log", "a", encoding="utf-8")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    device = nn.setup_device(a.device)
    variants = tuple(v.strip() for v in a.valtozatok.split(",") if v.strip())
    unknown = set(variants) - set(nn.VARIANTS)
    if unknown:
        raise SystemExit(f"ismeretlen változat: {sorted(unknown)}")
    log(f"neurális háló; kimenet: {a.out}; eszköz: {nn.device_info(device)}"
        + ("; VAK FUTÁS (nem eredmény)" if a.vak else ""))
    data = nn.build_dataset(a.clean_dir)
    nn.save_dataset(data, a.out / nn.DATA_FILE)
    data = nn.prepare(data)
    win = pd.read_csv(a.ablakok, dtype={"feladat": str, "par": str}) if a.ablakok.exists() else None
    if win is None:
        log(f"FIGYELEM: nincs {a.ablakok}; a csak-minőség modell (1–4. feladat) kimarad")
    if not (a.ml_dir / "alanyok.csv").exists():
        log(f"FIGYELEM: nincs {a.ml_dir / 'alanyok.csv'}; a 7.6 modelljeivel nem lesz összevetés")
    tables = nn.run_nn(data, device, variants, a.n_seeds, a.n_seeds_var, a.n_perm, a.n_perm_minoseg, a.steps,
                       a.max_models, a.ml_dir, win, None if a.no_cache else a.out / "_cache", a.jobs, a.n_boot,
                       BLIND_SEED if a.vak else None, log)
    meta = osszevetes.run_metadata(elemzes="neurális háló, feltáró",
                                   beallitasok=nn.config_dict(), n_boot=a.n_boot, jobs=a.jobs,
                                   adat=nn.data_checksum(data), **tables.pop("_meta"))
    paths = nn.write_outputs(tables, a.out, meta, fig=not a.no_figures)
    log(f"{len(paths)} fájl: {a.out}  ({(time.perf_counter() - t0) / 60:.1f} perc)")
    res = tables["eredmenyek"]
    for r in res.itertuples():
        log(f"  {r.nev}: AUC {r.auc:.2f} [{r.auc_also:.2f}; {r.auc_felso:.2f}], perm. p = {r.perm_p:.3g}"
            + (" (VAK)" if a.vak else ""))
    log_file.close()
    return tables


if __name__ == "__main__":
    main()
