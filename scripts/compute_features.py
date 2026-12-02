"""A mozgásjellemzők kiszámítása a tisztított adatból -> outputs/features/

Kimenetek:
- features.csv:          tidy tábla (felvétel, pár, alany, csoport, feladat, jellemző, jellemzőcsoport,
                         ízületcsoport, érték, mértékegység, felhasznált másodpercek, keves_adat, ág, nan_ok);
                         keves_adat = True, ha az érték a jellemző küszöbénél (alapból 10 s; a ritmus- és
                         koordinációs jellemzőknél 0, mert ezek saját szabállyal adnak NaN-t) kevesebb megbízható
                         adatból készült; nan_ok: ha az érték NaN, az oka (pl. kevés lépés)
- jellemzok_leirasa.csv: a jellemzők katalógusa (definíció, mértékegység, ág, feladatok)
- feladatok.csv:         a feladatok leírása és jellege (mozgas.features.FELADATOK)

A sebesség-, gyorsulás- és jerk-alapú jellemzők a configs/kinematikai.json, a mikromozgás- és spektrális
jellemzők a configs/finom.json beállításával tisztított adatból számolódnak. Statisztikai összevetés nincs.

Futtatás a projekt gyökeréből:
    py scripts/compute_features.py [--only C101_3 ...] [--out outputs/features] [--fps-map fps.json]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mozgas import features, io  # noqa: E402
from mozgas.config import DEFAULT_FPS, RANDOM_SEED, CleanConfig  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", metavar="FELVÉTEL")
    ap.add_argument("--out", type=Path, default=io.OUT_DIR / "features")
    ap.add_argument("--data", type=Path, default=io.DATA_DIR)
    ap.add_argument("--kinematikai", type=Path, default=features.BRANCH_CONFIGS["kinematikai"])
    ap.add_argument("--finom", type=Path, default=features.BRANCH_CONFIGS["finom"])
    ap.add_argument("--fps", type=float, default=DEFAULT_FPS)
    ap.add_argument("--fps-map", type=Path)
    a = ap.parse_args(argv)

    np.random.seed(RANDOM_SEED)
    fps_map = io.load_fps_map(a.fps_map) if a.fps_map else {}
    available = io.list_recordings(a.data)
    names = a.only or available
    bad = [n for n in names if not io.is_known_name(n)] + sorted(set(names) - set(available))
    if bad:
        sys.exit(f"ismeretlen vagy hiányzó felvétel: {', '.join(bad)}")

    configs = {"kinematikai": CleanConfig.from_json(a.kinematikai), "finom": CleanConfig.from_json(a.finom)}
    table, warnings = features.feature_table(names, a.data, lambda n: io.recording_fps_info(n, a.data, a.fps, fps_map),
                                             io.load_pairs(), configs)
    a.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(a.out / "features.csv", index=False, encoding="utf-8")
    features.feature_catalog().to_csv(a.out / "jellemzok_leirasa.csv", index=False, encoding="utf-8")
    pd.DataFrame([{"feladat": k, **v} for k, v in features.FELADATOK.items()]).to_csv(
        a.out / "feladatok.csv", index=False, encoding="utf-8")
    for w in warnings:
        print("FIGYELEM:", w)
    print(f"mentve: {a.out / 'features.csv'} ({len(table)} sor, {table['jellemzo'].nunique()} jellemző, "
          f"{table['felvetel'].nunique()} felvétel)")
    print(f"NaN érték: {table['ertek'].isna().sum()}, a küszöbnél kevesebb adatból: {table['keves_adat'].sum()}")
    print(table.groupby(["feladat", "ag"]).size().unstack(fill_value=0))
    new = table[table["jellemzocsoport"].isin(["ritmus", "koordinacio"])]
    if len(new):
        print("\nritmus és koordináció: NaN-arány és a leggyakoribb ok feladatonként")
        for (j, f), d in new.groupby(["jellemzo", "feladat"]):
            why = d.loc[d["ertek"].isna(), "nan_ok"].str.split(" \\(").str[0].value_counts()
            print(f"  {j:30s} {f:3s} NaN {d['ertek'].isna().mean():5.0%}" + (f"  ({why.index[0]})" if len(why) else ""))
    return table


if __name__ == "__main__":
    main()
