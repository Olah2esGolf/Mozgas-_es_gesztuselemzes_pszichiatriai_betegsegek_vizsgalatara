"""Szintetikus teszt a tisztítási lánchoz -> outputs/synthetic/.

Ismert apró mozgásokat (szinusz, rándulás) és ismert hibákat (ugrás, eltolódás, bal–jobb csere,
összemenés) ad valódi, 30–60 s-os szakaszokhoz, és megméri, mi marad belőlük a tisztítás után.
A szakaszok kiválasztása az outputs/synthetic/segments.csv-ben rögzített; --reselect újra kiválasztja.

Futtatás a projekt gyökeréből:
    python scripts/synthetic_test.py [--config params.json] [--reselect] [--out outputs/synthetic]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mozgas import io, synthetic as syn  # noqa: E402
from mozgas.config import DEFAULT_FPS, RANDOM_SEED, CleanConfig  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--out", type=Path, default=syn.OUT_DIR)
    ap.add_argument("--data", type=Path, default=io.DATA_DIR)
    ap.add_argument("--reselect", action="store_true", help="a szakaszok újraválasztása (felülírja a segments.csv-t)")
    ap.add_argument("--fps", type=float, default=DEFAULT_FPS)
    ap.add_argument("--fps-map", type=Path)
    a = ap.parse_args(argv)

    cfg = CleanConfig.from_json(a.config) if a.config else CleanConfig()
    fps_map = io.load_fps_map(a.fps_map) if a.fps_map else {}

    def fps_info(n):
        return io.recording_fps_info(n, a.data, a.fps, fps_map)

    seg = syn.load_or_select_segments(a.out / "segments.csv", a.reselect, data_dir=a.data, cfg=cfg,
                                      fps_info=fps_info, seed=RANDOM_SEED)
    print(f"{len(seg)} szakasz ({seg['hossz_s'].sum() / 60:.1f} perc):")
    print(seg[["szakasz", "feladat", "kezdet_s", "hossz_s", "frame_ok_arany"]].to_string(index=False))
    t0 = time.perf_counter()
    res = syn.run_all(seg, a.data, cfg, fps_info, progress=lambda s: print(f"  kész: {s} ({time.perf_counter() - t0:.0f} s)"))
    res = syn.summarize(res)
    syn.write_results(res, a.out)
    print(f"\nmentve: {a.out}")
    print("\nMegőrzött amplitúdó aránya (medián), ízületcsoport × amplitúdó [mm] × frekvencia [Hz]:")
    print(res["atvitel_median"].round(2).to_string())
    print("\nHibatípusok:")
    print(res["hiba_osszesites"].round(3).to_string())
    print("\nTéves riasztás (új hibásnak jelölt pont, átlag) a szinuszoknál: "
          f"{100 * res['szinusz']['teves_bad'].mean():.3f}%, rándulásoknál az ablakban: "
          f"{100 * res['randulas']['teves_bad_ablak'].mean():.3f}%")
    return res


if __name__ == "__main__":
    main()
