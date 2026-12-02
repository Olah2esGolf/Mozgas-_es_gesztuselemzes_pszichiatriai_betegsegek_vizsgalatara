"""A pairs.csv elkészítése a mappaszerkezetből: soronként egy alany (pair_group, alany, csoport).

A pair_group az adatgyökér alatti mappa
neve, az alanyok a benne lévő <alany>_<feladat>.npz fájlok alanykódjai, a csoport az alanykódból (C* kontroll,
DEP* beteg). Változtatás és összetétel-ellenőrzés nélkül írjuk ki; leáll, ha egy alany több mappában is van,
vagy egy fájlnév nem <alany>_<feladat> alakú. Ha a meglévő kimeneti fájlban van 1:1 pár oszlop (par; a
scripts/alanyok_import.py írja), az megmarad (par, alany, csoport, pair_group).

Futtatás a projekt gyökeréből:
    py scripts/make_pairs.py [--data "data"] [--out pairs.csv]
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mozgas import io  # noqa: E402


def pair_rows(data_dir=io.DATA_DIR):
    """[{pair_group, alany, csoport}] a mappaszerkezetből, párcsoport és alany szerint rendezve."""
    data_dir = Path(data_dir).resolve()
    where, bad = {}, []
    for p in io.recording_files(data_dir):
        if not io.is_known_name(p.stem):
            bad.append(p.relative_to(data_dir).as_posix())
            continue
        where.setdefault(io.subject_of(p.stem), set()).add(io.pair_group_of_path(p, data_dir))
    if bad:
        raise ValueError(f"ismeretlen fájlnév-minta: {', '.join(bad)}")
    multi = {s: g for s, g in where.items() if len(g) > 1}
    if multi:
        raise ValueError("több párcsoport-mappában is szereplő alany: "
                         + "; ".join(f"{s}: {', '.join(sorted(g))}" for s, g in sorted(multi.items())))
    loose = sorted(s for s, g in where.items() if "" in g)
    if loose:
        raise ValueError(f"párcsoport-mappán kívüli felvétel (közvetlenül az adatgyökérben): {', '.join(loose)}")
    rows = [{"pair_group": next(iter(g)), "alany": s, "csoport": io.group_of_subject(s)} for s, g in where.items()]
    return sorted(rows, key=lambda r: (io.natural_key(r["pair_group"]), r["csoport"] != "kontroll", r["alany"]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=io.DATA_DIR, help="adatgyökér (alap: data/ vagy MOZGAS_DATA)")
    ap.add_argument("--out", type=Path, default=io.PAIRS_FILE)
    a = ap.parse_args(argv)
    try:
        rows = pair_rows(a.data)
    except ValueError as e:
        sys.exit(f"HIBA: {e}")
    # a meglévő fájl 1:1 pár oszlopa (par; scripts/alanyok_import.py) megmarad, ha van
    par = {}
    if a.out.exists():
        with open(a.out, encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if io.PAR_COLUMN in (reader.fieldnames or []):
                par = {r["alany"].strip(): r[io.PAR_COLUMN].strip() for r in reader}
    fields = io.PAIRS_COLUMNS
    if par:
        fields = [io.PAR_COLUMN, "alany", "csoport", "pair_group"]
        rows = [{io.PAR_COLUMN: par.get(r["alany"], ""), **r} for r in rows]
        new = [r["alany"] for r in rows if not r[io.PAR_COLUMN]]
        if new:
            print(f"FIGYELEM: 1:1 pár nélküli alany(ok): {', '.join(new)} – futtasd: py scripts/alanyok_import.py")
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    rows = [{k: r[k] for k in io.PAIRS_COLUMNS} for r in rows]
    io.load_pairs(a.out)                       # a beolvasó elfogadja-e
    for g in io.pair_groups(rows):
        print(f"{g['pair_group']:7s} kontroll: {', '.join(g['kontroll']) or '–':14s} beteg: {', '.join(g['beteg']) or '–'}")
    n = {c: sum(r["csoport"] == c for r in rows) for c in ("kontroll", "beteg")}
    print(f"mentve: {a.out} ({len(rows)} alany: {n['kontroll']} kontroll, {n['beteg']} beteg; "
          f"{len({r['pair_group'] for r in rows})} párcsoport)")
    return rows


if __name__ == "__main__":
    main()
