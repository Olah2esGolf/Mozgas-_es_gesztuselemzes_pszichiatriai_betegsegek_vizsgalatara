"""Neurális háló ízületi szögeken (mozgas/nn_szogek.py). Feltáró elemzés: a
terv 5.2 szerint a neurális háló nem alapja következtetésnek.

Kérdés: a 7.7 hálója elkülöníti-e a csoportokat, ha a bemenet csak a végtagok mozgása (8 ízületi szög és
szögsebességük, az ablak időbeli átlaga nélkül), így sem a testtartás, sem a kamera dőlése nem lehet benne; és
számít-e a tisztítás? Változatok:
    finom   (a) a finom ág, a megbízhatatlan képkockák kizárva (mint a 7.7 (b) és (d))
    nyers   (b) a nyers becslés, tisztítás nélkül
    finom0  (a0) kiegészítő: a finom ág kizárás nélkül
Minden más a 7.7 szerint (scripts/neuralis_halo.py), az augmentációban forgatás és skálázás nélkül.

Bemenet: outputs/clean_finom/*.npz, data/ (nyers), pairs.csv, outputs/bias/ablakok.csv (csak-minőség
modell), outputs/ml/, outputs/vegtag/ml/, outputs/nn/, outputs/kamera/ (összehasonlítás).

Kimenet (--out, alap: outputs/nn_szogek): a 7.7 táblái (eredmenyek.csv, osszevetes.csv, ... ) és
forgatas_ellenorzes.csv, forgatas_ujratisztitassal*.csv, delta_referenciak.csv, alanyrangsor_korrelacio.csv,
kamera_es_minoseg_fugges.csv, futas_adatai.json, futas.log, tablazatos_osszefoglalo.md, abrak/, _adat.npz, _cache/.
A szöveges értelmezés (osszefoglalo.md) kézzel írandó.

Futtatás a projekt gyökeréből (GPU-n, RTX 3060: ~1,5–2 óra):
    py scripts/neuralis_halo_szogek.py                    # a teljes elemzés → outputs/nn_szogek
    py scripts/neuralis_halo_szogek.py --proba            # vak próbafutás (~5 perc) → outputs/nn_szogek/_proba; NEM eredmény
    py scripts/neuralis_halo_szogek.py --csak-forgatas    # csak a forgatás-ellenőrzés
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from mozgas import bias, io, nn, nn_szogek, osszevetes  # noqa: E402

PROBA = {"steps": 60, "n_perm": 4, "n_seeds_var": 4, "n_perm_quality": 20, "n_boot": 200}
BLIND_SEED = 20261117


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=None,
                    help="kimeneti mappa (alap: outputs/nn_szogek; --proba: outputs/nn_szogek/_proba)")
    ap.add_argument("--clean-dir", type=Path, default=nn.CLEAN_DIR)
    ap.add_argument("--data", type=Path, default=io.DATA_DIR, help="a nyers becslés gyökere")
    ap.add_argument("--ml-dir", type=Path, default=io.OUT_DIR / "ml", help="a 7.6 kiegészítő gépi tanulásának mappája")
    ap.add_argument("--ablakok", type=Path, default=io.OUT_DIR / "bias" / "ablakok.csv",
                    help="a becslő-ellenőrzés ablakai (a csak-minőség modellhez)")
    ap.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    ap.add_argument("--valtozatok", default=",".join(nn_szogek.VARIANT_ORDER))
    ap.add_argument("--n-seeds", type=int, default=nn.N_SEEDS)
    ap.add_argument("--n-seeds-var", type=int, default=nn.N_SEEDS_VAR)
    ap.add_argument("--n-perm", type=int, default=nn.N_PERM)
    ap.add_argument("--n-perm-minoseg", type=int, default=nn.N_PERM_QUALITY)
    ap.add_argument("--n-boot", type=int, default=nn.N_BOOT)
    ap.add_argument("--steps", type=int, default=nn.STEPS)
    ap.add_argument("--max-models", type=int, default=nn.MAX_MODELS)
    ap.add_argument("--jobs", type=int, default=bias.N_JOBS, help="CPU-szálak a csak-minőség modell permutációihoz")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--no-ujratisztitas", action="store_true",
                    help="a végponttól végpontig tartó forgatás-próba (nyers forgatása → újratisztítás) nélkül")
    ap.add_argument("--csak-forgatas", action="store_true", help="csak a forgatás-ellenőrzés")
    ap.add_argument("--vak", action="store_true", help="vak futás: párcsoporton belül összekevert címkék (nem eredmény)")
    ap.add_argument("--proba", action="store_true", help="vak próbafutás kevés lépéssel és permutációval")
    a = ap.parse_args(argv)
    if a.proba:
        a.vak = True
        for k, v in PROBA.items():
            dest = {"n_perm_quality": "n_perm_minoseg"}.get(k, k)
            if getattr(a, dest) == ap.get_default(dest):
                setattr(a, dest, v)
    if a.out is None:
        a.out = nn_szogek.OUT_DIR / "_proba" if a.proba else nn_szogek.OUT_DIR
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
    unknown = set(variants) - set(nn_szogek.VARIANTS)
    if unknown:
        raise SystemExit(f"ismeretlen változat: {sorted(unknown)}")
    log(f"neurális háló ízületi szögeken (feltáró); kimenet: {a.out}; eszköz: {nn.device_info(device)}"
        + ("; VAK FUTÁS (nem eredmény)" if a.vak else ""))
    data = nn_szogek.build(a.clean_dir, a.data)
    nn_szogek.save_dataset(data, a.out / nn.DATA_FILE)
    if a.csak_forgatas:
        rc = nn_szogek.rotation_check(data, device, variants)
        rc.to_csv(a.out / "forgatas_ellenorzes.csv", index=False)
        log(rc[["valtozat", "tipus", "szog_fok", "max_abs_elteres", "max_rel_elteres", "valtozatlan"]].to_string())
        if not a.no_ujratisztitas:
            s, r = nn_szogek.rotation_check_clean(data, device, log=log)
            s.to_csv(a.out / "forgatas_ujratisztitassal.csv", index=False)
            r.to_csv(a.out / "forgatas_ujratisztitassal_felvetelek.csv", index=False)
            log(s.to_string())
        log_file.close()
        return rc
    win = pd.read_csv(a.ablakok, dtype={"feladat": str, "par": str}) if a.ablakok.exists() else None
    if win is None:
        log(f"FIGYELEM: nincs {a.ablakok}; a csak-minőség modell (1–4. feladat) kimarad")
    tables = nn_szogek.run(data, device, variants, a.out, a.n_seeds, a.n_seeds_var, a.n_perm, a.n_perm_minoseg,
                           a.steps, a.max_models, a.ml_dir, win, not a.no_cache, a.jobs, a.n_boot,
                           BLIND_SEED if a.vak else None, not a.no_ujratisztitas, log)
    meta = osszevetes.run_metadata(elemzes="neurális háló ízületi szögeken, " + nn_szogek.JELOLES,
                                   beallitasok=nn.config_dict(), n_boot=a.n_boot, jobs=a.jobs,
                                   adat=nn.data_checksum(data), **tables.pop("_meta"))
    paths = nn_szogek.write_outputs(tables, a.out, meta, fig=not a.no_figures)
    log(f"{len(paths)} fájl: {a.out}  ({(time.perf_counter() - t0) / 60:.1f} perc)")
    for r in tables["eredmenyek"].itertuples():
        log(f"  {r.nev}: AUC {r.auc:.2f} [{r.auc_also:.2f}; {r.auc_felso:.2f}], perm. p = {r.perm_p:.3g}"
            + (" (VAK)" if a.vak else ""))
    log_file.close()
    return tables


if __name__ == "__main__":
    main()
