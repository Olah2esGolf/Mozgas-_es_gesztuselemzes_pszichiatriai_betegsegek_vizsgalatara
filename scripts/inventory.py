"""Leltár: az adatgyökér (alapból data/ vagy MOZGAS_DATA) alatti minden .npz felvételről egy sor az outputs/inventory.csv-be.

A felvételeket rekurzívan keressük; a párcsoport (pair_group) az adatgyökér alatti első mappa neve. Ismétlődő felvételnévnél
a leltár leáll. Az FPS a felvétel <név>.mp4 fájljának fejlécéből jön, ha van; különben 29,86 (fps_forras =
"megerősített"). Az ismeretlen mintájú fájlneveknél (nem <alany>_<feladat>, vagy nem
C/DEP csoportkód) nem találgatunk: az alany, csoport és feladat üres marad.
Az eltérések (ismeretlen fájlnév-minta, több személy, nem folytonos frame_idx, NaN, valid = False, változó
képméret, olvasási hiba) külön táblába kerülnek: outputs/inventory_anomaliak.csv.
Egyszerre csak egy fájl van a memóriában.

Futtatás a projekt gyökeréből:
    py scripts/inventory.py [--data "data"] [--out outputs/inventory.csv]
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mozgas import io  # noqa: E402
from mozgas.config import DEFAULT_FPS  # noqa: E402

# a sor számítása a csomagban van (a scripts/run_all.py is ezt használja)
COLUMNS = io.INVENTORY_COLUMNS
ANOMALY_COLUMNS = ["fajlnev", "utvonal", "tipus", "reszlet"]
inventory_row = io.inventory_row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=io.DATA_DIR, help="adatgyökér (alap: data/ vagy MOZGAS_DATA)")
    ap.add_argument("--out", type=Path, default=io.OUT_DIR / "inventory.csv")
    ap.add_argument("--fps", type=float, default=DEFAULT_FPS,
                    help=f"FPS, ha nincs mp4 (alap: a megerősített {DEFAULT_FPS})")
    a = ap.parse_args(argv)

    try:
        paths = io.recording_files(a.data)
    except ValueError as e:
        sys.exit(f"HIBA: {e}")
    rows = [inventory_row(p, a.fps, data_dir=a.data) for p in paths]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    anomalies = io.inventory_anomalies(rows)
    anomaly_path = a.out.with_name(f"{a.out.stem}_anomaliak.csv")
    with open(anomaly_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ANOMALY_COLUMNS)
        w.writeheader()
        w.writerows(anomalies)

    for r in rows:
        print(f"{r['pair_group'] or '-':7s} {r['fajlnev']:20s} {r['alany'] or '?':8s} {r['csoport'] or '?':9s} "
              f"{str(r['kepkockak']):>6s} frame  {str(r['hossz_s']):>7s} s  {r['fps']} fps ({r['fps_forras']})  "
              f"{r['kepmeret']}  valid {r['valid_arany']}  NaN {r['nan_arany']}  folytonos {r['frame_idx_folytonos']}  "
              f"személy {r['szemelyek']}  {r['fajlmeret_mb']} MB" + (f"  HIBA: {r['hiba']}" if r["hiba"] else ""))
    print(f"\nmentve: {a.out} ({len(rows)} sor)")

    groups = sorted({r["pair_group"] for r in rows}, key=io.natural_key)
    print(f"párcsoportok ({len(groups)}): {', '.join(g or '(gyökér)' for g in groups)}")
    sources = {}
    for r in rows:
        sources[r["fps_forras"]] = sources.get(r["fps_forras"], 0) + 1
    print("FPS forrása:", ", ".join(f"{k}: {v}" for k, v in sources.items()))
    print(f"\neltérések ({len(anomalies)}) -> {anomaly_path}")
    for kind in sorted({x["tipus"] for x in anomalies}):
        files = [x["utvonal"] or x["fajlnev"] for x in anomalies if x["tipus"] == kind]
        print(f"  {kind} ({len(files)}): {', '.join(files)}")
    if not anomalies:
        print("  nincs (ismeretlen fájlnév-minta, több személy, nem folytonos frame_idx, NaN, valid = False: egyik sem)")
    stems = {p.stem for p in paths}
    orphan_mp4 = sorted(p.relative_to(a.data).as_posix() for p in a.data.rglob("*.mp4") if p.stem not in stems)
    if orphan_mp4:
        print("mp4 .npz nélkül:", ", ".join(orphan_mp4))
    folders = io.frame_dirs(a.data)
    if folders:
        print("csomagolatlan (képkockánkénti) mappák, nincsenek a leltárban:", ", ".join(folders))
    return rows


if __name__ == "__main__":
    main()
