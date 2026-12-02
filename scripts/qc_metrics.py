"""Felvételenkénti QC-mutatók -> outputs/qc/qc_metrics.csv (és mellé az összesítők).

A felvételeket egyenként tölti be és tisztítja (ugyanaz a lánc, mint a clean_all.py-ban),
majd kiszámolja a mozgas.qc.qc_metrics mutatóit. Problémás: megbízható képkockák aránya < 70%.
Alapból a két ág közös maszkjával (configs/maszk.json).

Mellé (ugyanabba a mappába): feladatok.csv (rendszeresen rossz feladat), csoport_feladat.csv (csoportonként és
feladatonként), kuszob_egyensuly.csv (küszöbönként a kieső felvételek csoportonként), kizarasi_javaslat.csv
(a javasolt szabály jelölései; semmit nem zár ki).

Futtatás a projekt gyökeréből:
    python scripts/qc_metrics.py [--only C101_1 ...] [--config params.json] [--out outputs/qc/qc_metrics.csv]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mozgas import io, qc  # noqa: E402
from mozgas.config import DEFAULT_FPS, RANDOM_SEED, CleanConfig  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=io.ROOT / "configs" / "maszk.json",
                    help="JSON a tisztítási paraméterekkel (alap: configs/maszk.json, a közös maszk)")
    ap.add_argument("--only", nargs="+", metavar="FELVÉTEL")
    ap.add_argument("--out", type=Path, default=io.OUT_DIR / "qc" / "qc_metrics.csv")
    ap.add_argument("--data", type=Path, default=io.DATA_DIR)
    ap.add_argument("--pairs", type=Path, default=io.PAIRS_FILE)
    ap.add_argument("--fps", type=float, default=DEFAULT_FPS)
    ap.add_argument("--fps-map", type=Path)
    a = ap.parse_args(argv)

    np.random.seed(RANDOM_SEED)
    cfg = CleanConfig.from_json(a.config) if a.config else CleanConfig()
    fps_map = io.load_fps_map(a.fps_map) if a.fps_map else {}
    pairs = io.load_pairs(a.pairs) if a.pairs.exists() else []
    available = io.list_recordings(a.data)
    names = a.only or available
    unknown = [n for n in names if not io.is_known_name(n)]
    if unknown:
        sys.exit(f"ismeretlen fájlnév-minta (lásd scripts/inventory.py): {', '.join(unknown)}")
    missing = sorted(set(names) - set(available))
    if missing:
        sys.exit(f"nincs ilyen felvétel: {', '.join(missing)}")

    table = qc.qc_table(names, a.data, cfg, lambda n: io.recording_fps_info(n, a.data, a.fps, fps_map), pairs)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(a.out, index=False, encoding="utf-8")
    for key, df in qc.report_tables(table).items():
        if key != "qc_metrics":
            df.to_csv(a.out.parent / f"{key}.csv", index=False, encoding="utf-8")

    show = ["felvetel", "csoport", "feladat", "megbizhato_arany", "interpolalt_arany", "hosszu_kieses_arany",
            "sebesseg_p99_ms", "cam_z_szoras_m", "tpose_frame_db", "problemas"]
    print(table[show].round(3).to_string(index=False))
    print(f"\nmentve: {a.out} ({len(table)} felvétel)")
    bad = table.loc[table["problemas"], ["felvetel", "megbizhato_arany"]]
    print(f"problémás (megbízható < {qc.MIN_RELIABLE:.0%}):",
          ", ".join(f"{r.felvetel} ({r.megbizhato_arany:.1%})" for r in bad.itertuples()) or "nincs")
    fallback = sorted(table.loc[table["ref_teljes_median"] == True, "alany"].unique())  # noqa: E712
    print("referencia a teljes felvétel mediánjából (< 5 T-pose frame):", ", ".join(fallback) or "nincs")
    unpaired = sorted(set(table["alany"]) - set(io.pair_of_subject(pairs)))
    if unpaired:
        print("párba nem sorolt alany (pairs.csv):", ", ".join(unpaired))
    return table


if __name__ == "__main__":
    main()
