"""A becslési zaj számszerűsítése felvételenként, ízületenként és tengelyenként -> outputs/noise/.

Kimenetek:
- noise_floor.csv:   felvétel × ízület × tengely × módszer (diff2, kvazistat, diff2_korr, psd_4_14, ...)
- noise_acf.csv:     a kvázi-statikus reziduális autokorrelációja (lag 1–5) és a fehér zaj nullreferenciája
- noise_windows.csv: 4 s-os ablakok Δ²-σ-ja a magyarázó változókkal (kamera-z, oldalnézet, mozgásszint)
- noise_summary.csv: ízületcsoport × tengely, a módszerek mediánja [mm]

Futtatás a projekt gyökeréből:
    python scripts/noise_floor.py [--only C101_3 ...] [--config params.json] [--out outputs/noise]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mozgas import io, noise  # noqa: E402
from mozgas.config import DEFAULT_FPS, RANDOM_SEED, CleanConfig  # noqa: E402


def write_tables(tables, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for key, df in tables.items():
        paths[key] = out_dir / f"noise_{key}.csv"
        df.to_csv(paths[key], index=key == "summary", encoding="utf-8")
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--only", nargs="+", metavar="FELVÉTEL")
    ap.add_argument("--out", type=Path, default=io.OUT_DIR / "noise")
    ap.add_argument("--data", type=Path, default=io.DATA_DIR)
    ap.add_argument("--fps", type=float, default=DEFAULT_FPS)
    ap.add_argument("--fps-map", type=Path)
    a = ap.parse_args(argv)

    np.random.seed(RANDOM_SEED)
    cfg = CleanConfig.from_json(a.config) if a.config else CleanConfig()
    fps_map = io.load_fps_map(a.fps_map) if a.fps_map else {}
    available = io.list_recordings(a.data)
    names = a.only or available
    bad = [n for n in names if not io.is_known_name(n)] + sorted(set(names) - set(available))
    if bad:
        sys.exit(f"ismeretlen vagy hiányzó felvétel: {', '.join(bad)}")

    tables = noise.noise_tables(names, a.data, cfg, lambda n: io.recording_fps_info(n, a.data, a.fps, fps_map))
    tables["summary"] = noise.summary_table(tables["floor"])
    paths = write_tables(tables, a.out)
    for key, p in paths.items():
        print(f"mentve: {p} ({len(tables[key])} sor)")
    print("\nJellemző zajszint [mm], ízületcsoport × tengely (medián a felvételeken):")
    print(tables["summary"].round(2).to_string())
    return tables


if __name__ == "__main__":
    main()
