"""Kétfejű szögháló: csoport (beteg / kontroll) és súlyosság (HAM-D) egyszerre (mozgas/nn_sulyossag.py). Feltáró elemzés.

Bemenet: a szögháló (a) változata (8 ízületi szög és szögsebesség, ablakátlag kivonva, finom ág, a megbízhatatlan
képkockák kizárva), csak a 2. és a 4. feladat; 19 hivatalos 1:1 pár (38 alany), leave-one-pair-out. A HAM-D és a BDI
nem bemenet. Fejek:
    mt   (a) kétfejű: osztályozás + HAM-D (a veszteség 1 : 1)  — elsődleges, P1 és P2 permutációval
    cls  (k1) kiegészítő: csak a csoport                       — leíró
    reg  (k2) kiegészítő: csak a HAM-D                         — leíró

Bemenet: outputs/clean_finom/*.npz, pairs.csv (par), outputs/intake/alanyok.csv (ÉRZÉKENY), outputs/bias/ablakok.csv
(csak-minőség modell), outputs/bias/technikai_felvetel.csv, outputs/qc/qc_metrics.csv, outputs/kamera/doles_alany.csv
(minőségi mutatók), outputs/sulyossag/ (a B elemzés becslései), outputs/nn_szogek/ (kontextus).

Kimenet (--out, alap: outputs/nn_sulyossag; ÉRZÉKENY, nem verziókezelt): eredmenyek.csv, osszevetes.csv,
tobbfeladatos.csv, magok.csv, alanyok.csv, minoseg*.csv, null.csv, tanitas_veszteseg.csv, ablak_egyensuly.csv,
felosztas_ellenorzes.csv, szivargas_ellenorzes.csv, felvetelek.csv, futas_adatai.json, futas.log,
tablazatos_osszefoglalo.md, abrak/, _cache/. A szöveges összefoglaló (osszefoglalo.md) kézzel írandó.

Futtatás a projekt gyökeréből (GPU-n):
    py scripts/neuralis_halo_sulyossag.py --jobs 15        # a teljes elemzés → outputs/nn_sulyossag
    py scripts/neuralis_halo_sulyossag.py --proba          # vak próbafutás → outputs/nn_sulyossag/_proba; NEM eredmény
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from mozgas import bias, io, ml, nn, osszevetes  # noqa: E402
from mozgas import nn_sulyossag as NS  # noqa: E402
from mozgas import sulyossag as S  # noqa: E402

PROBA = {"steps": 60, "n_perm": 3, "n_seeds_var": 4, "n_perm_quality": 20, "n_boot": 200}
BLIND_SEED = 20261121


def read(path):
    return pd.read_csv(path, dtype={"feladat": str, "alany": str, "par": str}, keep_default_na=False, na_values=[""])


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=None,
                    help="kimeneti mappa (alap: outputs/nn_sulyossag; --proba: outputs/nn_sulyossag/_proba)")
    ap.add_argument("--clean-dir", type=Path, default=nn.CLEAN_DIR)
    ap.add_argument("--alanyok", type=Path, default=S.ALANYOK_FILE, help="az alanytábla (ÉRZÉKENY)")
    ap.add_argument("--ablakok", type=Path, default=io.OUT_DIR / "bias" / "ablakok.csv",
                    help="a becslő-ellenőrzés ablakai (a csak-minőség modellekhez)")
    ap.add_argument("--sulyossag", type=Path, default=NS.REF_SULYOSSAG, help="a B elemzés kimenete")
    ap.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    ap.add_argument("--fejek", default=",".join(NS.HEAD_ORDER))
    ap.add_argument("--n-seeds", type=int, default=nn.N_SEEDS)
    ap.add_argument("--n-seeds-var", type=int, default=nn.N_SEEDS_VAR)
    ap.add_argument("--n-perm", type=int, default=NS.N_PERM, help="a háló permutációi sémánként (P1, P2)")
    ap.add_argument("--n-perm-minoseg", type=int, default=NS.N_PERM_QUALITY)
    ap.add_argument("--n-boot", type=int, default=ml.N_BOOT)
    ap.add_argument("--steps", type=int, default=nn.STEPS)
    ap.add_argument("--max-models", type=int, default=nn.MAX_MODELS)
    ap.add_argument("--jobs", type=int, default=bias.N_JOBS, help="CPU-szálak a csak-minőség modellek permutációihoz")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--vak", action="store_true", help="vak futás: a csoport és a HAM-D páron belül összekeverve")
    ap.add_argument("--proba", action="store_true", help="vak próbafutás kevés lépéssel és permutációval")
    a = ap.parse_args(argv)
    if a.proba:
        a.vak = True
        for k, v in PROBA.items():
            dest = {"n_perm_quality": "n_perm_minoseg"}.get(k, k)
            if getattr(a, dest) == ap.get_default(dest):
                setattr(a, dest, v)
    if a.out is None:
        a.out = NS.OUT_DIR / "_proba" if a.proba else NS.OUT_DIR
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
    heads = tuple(h.strip() for h in a.fejek.split(",") if h.strip())
    unknown = set(heads) - set(NS.HEADS)
    if unknown:
        raise SystemExit(f"ismeretlen fej: {sorted(unknown)}")
    log(f"kétfejű szögháló (feltáró); kimenet: {a.out}; eszköz: {nn.device_info(device)}"
        + ("; VAK FUTÁS (nem eredmény)" if a.vak else ""))
    data = NS.build(a.clean_dir)
    alanyok = read(a.alanyok)
    win = read(a.ablakok) if a.ablakok.exists() else None
    if win is None:
        log(f"FIGYELEM: nincs {a.ablakok}; a csak-minőség modellek kimaradnak")
    qc_paths = (io.OUT_DIR / "bias" / "technikai_felvetel.csv", io.OUT_DIR / "qc" / "qc_metrics.csv", S.GROUND_FILE)
    qc_inputs = tuple(read(p) for p in qc_paths) if all(p.exists() for p in qc_paths) else None
    tables = NS.run(data, alanyok, device, heads, a.n_seeds, a.n_seeds_var, a.n_perm, a.n_perm_minoseg, a.steps,
                    a.max_models, win, qc_inputs, a.sulyossag, NS.REF_SZOGEK,
                    None if a.no_cache else a.out / "_cache", a.jobs, a.n_boot,
                    BLIND_SEED if a.vak else None, log)
    meta = osszevetes.run_metadata(elemzes="kétfejű szögháló (csoport + HAM-D), " + NS.JELOLES,
                                   beallitasok=NS.config_dict(), n_boot=a.n_boot, jobs=a.jobs,
                                   adat=nn.data_checksum(data), **tables.pop("_meta"))
    paths = NS.write_outputs(tables, a.out, meta, fig=not a.no_figures)
    log(f"{len(paths)} fájl: {a.out}  ({(time.perf_counter() - t0) / 60:.1f} perc)")
    for line in NS.short_summary(tables):
        if line:
            log(line + (" (VAK)" if a.vak and line.startswith("- **") else ""))
    log_file.close()
    return tables


if __name__ == "__main__":
    main()
