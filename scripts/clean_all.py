"""Az adatgyökér (alapból data/ vagy MOZGAS_DATA, rekurzívan) .npz felvételeinek tisztítása egy paranccsal.

Felvételenként tölt be (egyszerre csak egy felvétel van a memóriában). Az alany
referencia-csonthosszait az alany összes felvételéből számolja (a legtöbb T-pose frame-et
tartalmazó felvételből), akkor is, ha --only csak néhány felvételt kér.

Példák (a projekt gyökeréből):
    python scripts/clean_all.py
    python scripts/clean_all.py --only C101_1 DEP201_1 --out outputs/proba
    python scripts/clean_all.py --config params.json --fps-map fps.json

--config: JSON, a felülírandó CleanConfig mezőkkel, pl. {"MAX_GAP": 15, "CUTOFF_HZ": 6.0}
--fps-map: JSON, felvételenkénti FPS, pl. {"C101_1": 29.86}; ami nincs benne, az --fps értéket kapja

A kimeneti mappába a felvételek mellé:
- tisztitas_osszesito.csv: felvételenként a gyanús, interpolált, hosszú kiesés és megbízható arány;
- referencia_csonthossz.csv: alanyonként a referencia forrása, a T-pose képkockák száma felvételenként, és
  hogy a referencia a teljes felvétel mediánjából jött-e (kevés T-pose képkocka).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mozgas import io  # noqa: E402
from mozgas.cleaning import iter_clean, save_clean, subject_reference, summarize  # noqa: E402
from mozgas.config import DEFAULT_FPS, RANDOM_SEED, CleanConfig  # noqa: E402
from mozgas.skeleton import MIN_TPOSE_FRAMES  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, help="JSON a tisztítási paraméterekkel (a hiányzók alapértéket kapnak)")
    ap.add_argument("--only", nargs="+", metavar="FELVÉTEL", help="csak ezek a felvételek (pl. C101_1 DEP201_1)")
    ap.add_argument("--out", type=Path, default=io.OUT_DIR / "clean", help="kimeneti mappa (alap: outputs/clean)")
    ap.add_argument("--data", type=Path, default=io.DATA_DIR, help="adatgyökér (alap: data/ vagy MOZGAS_DATA)")
    ap.add_argument("--fps", type=float, default=DEFAULT_FPS, help=f"alapértelmezett FPS (alap: {DEFAULT_FPS})")
    ap.add_argument("--fps-map", type=Path, help="JSON: felvételenkénti FPS")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    np.random.seed(RANDOM_SEED)
    cfg = CleanConfig.from_json(a.config) if a.config else CleanConfig()
    fps_map = io.load_fps_map(a.fps_map) if a.fps_map else {}
    data_dir, out_dir = a.data.resolve(), a.out.resolve()
    if any(out_dir == d or d in out_dir.parents for d in (data_dir, io.FILES_DIR.resolve())):
        sys.exit("a kimenet nem lehet a bemeneti (adat-) mappán belül")

    available = io.list_recordings(data_dir)
    names = a.only or available
    missing = sorted(set(names) - set(available))
    if missing:
        sys.exit(f"nincs ilyen felvétel a {data_dir} mappában: {', '.join(missing)}")
    for n in names:
        io.group_of(n)                    # hibás fájlnév / ismeretlen csoport: már az elején álljon meg

    def fps_info(n):
        return io.recording_fps_info(n, data_dir, default=a.fps, overrides=fps_map)

    def fps_of(n):
        return fps_info(n)[0]

    print(f"paraméterek: {cfg.to_dict()}")
    refs, fallback = {}, []
    for subj in sorted({io.subject_of(n) for n in names}):
        refs[subj] = subject_reference(subj, data_dir, fps_of, cfg)
        info = refs[subj][1]
        print(f"{subj}: referencia = {info['recording']}, {info['tpose_frames']} T-pose frame "
              f"(T-pose frame-ek felvételenként: {info['counts']})")
        if info["fallback"]:
            fallback.append(subj)
            print(f"  FIGYELEM: {subj}: kevesebb mint {MIN_TPOSE_FRAMES} T-pose frame -> a referencia-csonthossz "
                  f"a teljes {info['recording']} felvétel mediánja (params: REF_FALLBACK = true)")

    rows = []
    t0 = time.perf_counter()
    for rec in iter_clean(names, data_dir, cfg, fps_info, refs):
        n, fps = rec["name"], rec["fps"]
        path = save_clean(rec, out_dir, fps, cfg, ref_info=rec["ref_info"], fps_source=rec["fps_source"])
        row = summarize(rec, fps)
        rows.append(row)
        print(f"{n:14s} {io.group_of(n):8s} {len(rec['t']):6d} frame  fps {fps:g} ({rec['fps_source']})  "
              f"megbízható {row['megbízható frame [%]']:5.1f}%  interpolált {row['interpolált [%]']:5.2f}%  "
              f"hosszú kiesés {row['hosszú kiesés [%]']:5.2f}%  -> {path}  ({time.perf_counter() - t0:.1f} s)")
        del rec
        t0 = time.perf_counter()
    print(f"kész: {len(rows)} felvétel -> {out_dir}")
    print("T-pose nélküli (teljes felvétel mediánjából számolt) referencia:",
          ", ".join(fallback) if fallback else f"nincs (minden alanynál >= {MIN_TPOSE_FRAMES} T-pose frame)")

    summary = pd.DataFrame(rows)
    summary.insert(1, "alany", summary["felvétel"].map(io.subject_of))
    summary.insert(2, "csoport", summary["felvétel"].map(io.group_of))
    summary.insert(3, "feladat", summary["felvétel"].map(io.task_of))
    summary.to_csv(out_dir / "tisztitas_osszesito.csv", index=False, encoding="utf-8")
    ref_rows = [{"alany": s, "csoport": io.group_of(info["recording"]), "ref_felvetel": info["recording"],
                 "ref_tpose_frame_db": info["tpose_frames"], "teljes_median_referencia": bool(info["fallback"]),
                 "tpose_frame_db_felvetelenkent": "; ".join(f"{n}: {c}" for n, c in info["counts"].items())}
                for s, (_, info) in refs.items()]
    pd.DataFrame(ref_rows).to_csv(out_dir / "referencia_csonthossz.csv", index=False, encoding="utf-8")
    print(f"mentve: {out_dir / 'tisztitas_osszesito.csv'}, {out_dir / 'referencia_csonthossz.csv'}")
    return rows


if __name__ == "__main__":
    main()
