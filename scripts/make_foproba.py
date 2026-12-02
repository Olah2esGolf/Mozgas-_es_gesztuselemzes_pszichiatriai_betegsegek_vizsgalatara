"""Főpróba-adatkészlet kitalált párokkal -> outputs/_foproba/ (files/ almappa, pairs.csv, foproba_leiras.json).

Két forrásalany felvételeinek átnevezett, enyhén módosított másolatai (testméret, elfordulás, kameradőlés, mért szintű
zaj; lásd mozgas/foproba.py). Csak a scripts/run_all.py végigpróbálására; az eredmények nem értelmezhetők.

Futtatás a projekt gyökeréből:
    py scripts/make_foproba.py --kontroll C101 --beteg DEP201 [--pairs 8] [--out outputs/_foproba]
    py scripts/run_all.py --data outputs/_foproba/files --pairs outputs/_foproba/pairs.csv --out outputs/_foproba/kimenet
"""
import argparse
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mozgas import foproba, io  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", type=int, default=8, help="kitalált párok száma (alap: 8)")
    ap.add_argument("--out", type=Path, default=io.OUT_DIR / "_foproba")
    ap.add_argument("--data", type=Path, default=io.DATA_DIR)
    ap.add_argument("--kontroll", required=True, help="a kontroll forrásalany kódja")
    ap.add_argument("--beteg", required=True, help="a beteg forrásalany kódja")
    a = ap.parse_args(argv)

    out = a.out.resolve()
    if io.OUT_DIR.resolve() not in out.parents:
        sys.exit(f"a főpróba-adat csak az outputs/ alá kerülhet (megadva: {out})")
    if (out / "files").exists():
        shutil.rmtree(out / "files")          # a korábbi főpróba-felvételek (csak az outputs/ alatt)
    t0 = time.perf_counter()
    info = foproba.make_rehearsal(out, a.pairs, a.data, sources={"kontroll": a.kontroll, "beteg": a.beteg})
    for p in info["parok"]:
        print(f"{p['par']}: {p['kontroll']} – {p['beteg']}" + ("  (fordított forrás)" if p["forditott_forras"] else ""))
    size = sum(f.stat().st_size for f in (out / "files").glob("*.npz")) / 1e6
    print(f"kész: {len(info['felvetelek'])} felvétel, {size:.0f} MB -> {out / 'files'}  "
          f"({time.perf_counter() - t0:.0f} s)")
    return info


if __name__ == "__main__":
    main()
