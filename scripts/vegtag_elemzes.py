"""Végtagjellemzők ízületi szögekből -> outputs/vegtag/   (feltáró blokk)

A jellemzők
(mozgas.features.VEGTAG_FEATURES) két testszegmens szögéből vagy a medencéhez viszonyított mozgás nagyságából
készülnek, ezért a kamera dőlése és a nézőpont nem hat rájuk.

Lépések (ebben a sorrendben):
    jellemzok       a jellemzők a teljes felvételeken -> features.csv, jellemzok_leirasa.csv, nan_arany.csv
    forgatas        ellenőrzés kóddal: állandó, véletlen forgatás után 1%-on belül -> forgatas_ellenorzes.csv
                    (--nyers: a nyers becslést forgatva, a tisztítást újrafuttatva is -> forgatas_nyers*.csv; leíró)
    megbizhatosag   csoportcímke NÉLKÜL, a megbízhatósági feltételekkel -> megbizhatosag_*.csv, lista_jeloltek.csv
    csoport         a terv statisztikája az új családon -> stats/
    ml              a terv gépi tanulása két bemenettel -> ml/
    tabla           a táblákból generált összefoglaló -> tablazatos_osszefoglalo.md

Futtatás a projekt gyökeréből:
    py scripts/vegtag_elemzes.py jellemzok
    py scripts/vegtag_elemzes.py forgatas --nyers
    py scripts/vegtag_elemzes.py megbizhatosag
    py scripts/vegtag_elemzes.py csoport
    py scripts/vegtag_elemzes.py ml --jobs 15
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mozgas import features as F  # noqa: E402
from mozgas import bias, io, ml, osszevetes, vegtag as V  # noqa: E402
from mozgas import reliability as R  # noqa: E402
from mozgas.cleaning import iter_clean, subject_references  # noqa: E402
from mozgas.config import DEFAULT_FPS, RANDOM_SEED  # noqa: E402

STEPS = ("jellemzok", "forgatas", "megbizhatosag", "csoport", "ml", "tabla")


def read(path):
    return pd.read_csv(path, dtype={"feladat": str, "alany": str, "par": str}, keep_default_na=False, na_values=[""])


def write(df, path):
    df.to_csv(path, index=False, encoding="utf-8")
    print(f"mentve: {path} ({len(df)} sor)")


def setup(a):
    names = a.only or [n for n in io.list_recordings(a.data) if io.is_known_name(n) and io.task_of(n) in F.FELADATOK]

    def fps_info(n):
        return io.recording_fps_info(n, a.data, a.fps)

    refs = subject_references(names, a.data, lambda n: fps_info(n)[0], V.kin_config())
    return names, fps_info, refs


def step_jellemzok(a):
    names, fps_info, refs = setup(a)
    table, warnings = V.feature_table(names, a.data, fps_info, io.load_pairs(), refs)
    for w in warnings:
        print("FIGYELEM:", w)
    write(table, a.out / "features.csv")
    write(F.feature_catalog(V.REGISTRY), a.out / "jellemzok_leirasa.csv")
    # csoportvak NaN-tábla (a csoportcímke nélkül)
    nans = R.nan_by_task(table.drop(columns=list(R.NO_LABEL_COLS)).assign(nan_ok=lambda d: d["nan_ok"].fillna("")))
    write(nans, a.out / "nan_arany.csv")
    print(f"{table['felvetel'].nunique()} felvétel, {table['jellemzo'].nunique()} jellemző, "
          f"{table.groupby(['jellemzo', 'izuletcsoport']).ngroups} jellemző × ízület; NaN: {table['ertek'].isna().sum()}")
    rc = nans[nans["jellemzo"].map(lambda n: any(f.name == n and f.group in R.RHYTHM_GROUPS for f in V.REGISTRY))]
    print(rc[["feladat", "jellemzo", "izuletcsoport", "nan_arany", "nan_fo_ok"]].round(2).to_string(index=False))


def step_forgatas(a):
    names, fps_info, refs = setup(a)
    cfg = V.kin_config()
    chk = V.rotation_check(iter_clean(names, a.data, cfg, fps_info, refs), cfg, a.n_rot, V.ROT_MAX_DEG, RANDOM_SEED)
    write(chk, a.out / "forgatas_ellenorzes.csv")
    print(f"tisztított adat forgatva ({len(names)} felvétel × {a.n_rot} forgatás): "
          f"{int(chk['rendben'].sum())}/{len(chk)} jellemző × ízület rendben; legnagyobb relatív eltérés "
          f"{chk['max_rel_elteres'].max():.2e}; NaN-változás: {int(chk['nan_valtozas'].sum())}")
    if not chk["rendben"].all():
        print(chk[~chk["rendben"]].to_string(index=False))
        sys.exit("HIBA: a forgatás-ellenőrzés nem teljesül (tisztított adat)")
    if a.nyers:
        raw, masks = V.rotation_check_raw(names, a.data, fps_info, refs, cfg, 1, V.ROT_MAX_DEG, RANDOM_SEED)
        write(raw, a.out / "forgatas_nyers.csv")
        write(masks, a.out / "forgatas_nyers_maszk.csv")
        print(f"nyers adat forgatva, újratisztítva (leíró): {int(raw['rendben'].sum())}/{len(raw)} rendben; a frame_ok "
              f"{int((masks['frame_ok_elter_arany'] > 0).sum())}/{len(masks)} felvételen változik "
              f"(legfeljebb {masks['frame_ok_elter_arany'].max():.1%})")
        print(raw.sort_values("max_rel_elteres", ascending=False).head(15)[
            ["jellemzo", "izuletcsoport", "median_rel_elteres", "max_rel_elteres", "tures_felett_arany",
             "nan_valtozas"]].to_string(index=False))


def step_megbizhatosag(a):
    paths = {k: a.out / f"megbizhatosag_{k}.csv" for k in ("ablakok", "qc_ablakok", "tisztitasi_valtozatok")}
    t0 = time.perf_counter()
    if a.meglevo:
        win, qcw, versions = (read(paths[k]) for k in ("ablakok", "qc_ablakok", "tisztitasi_valtozatok"))
    else:
        names, fps_info, refs = setup(a)
        win, qcw, versions = V.reliability_inputs(names, a.data, fps_info, refs)
        for k, df in (("ablakok", win), ("qc_ablakok", qcw), ("tisztitasi_valtozatok", versions)):
            write(df, paths[k])
    feat = read(a.out / "features.csv")
    rank = V.reliability_ranking(win, qcw, versions, feat)
    write(rank, a.out / "megbizhatosag_feladatonkent.csv")
    cand = V.candidates(rank)
    write(cand, a.out / "lista_jeloltek.csv")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 400)
    show = ["feladat", "jellemzocsoport", "jellemzo", "izuletcsoport", "icc", "n_alany", "tisztitas_pont",
            "qc_max_abs_rho", "nan_arany", "statusz"]
    print(cand[show].round(2).to_string(index=False))
    print(f"\nátmegy: {int(rank['atmegy'].sum())}/{len(rank)} sor; jelölt (1–4. feladat, kétoldali átlag vagy páros "
          f"jellemző): {len(cand)}  ({time.perf_counter() - t0:.0f} s)")


def read_plain(path):
    return pd.read_csv(path, dtype={"feladat": str, "par": str, "alany": str})


def step_csoport(a):
    feat, tech, qct = read(a.out / "features.csv"), read_plain(a.technikai), read_plain(a.qc)
    branch = read(a.out / "megbizhatosag_tisztitasi_valtozatok.csv")
    t = V.run_statistics(feat, tech, qct, branch, a.n_boot)
    meta = osszevetes.run_metadata(elemzes=V.JELOLES, n_boot=a.n_boot, csalad=V.CSALAD,
                                   lista=[f"{j} | {p} @{task}" for j, p, task, *_ in V.LISTA])
    V.write_tables(t, a.out / "stats", meta)
    pd.set_option("display.width", 250)
    show = ["celterulet", "mutato", "feladat", "n_par", "kontroll_median", "beteg_median", "cliff_delta", "cliff_also",
            "cliff_felso", "p", "q_bh", "e1_p", "e6_stabilitas", "rho_megbizhato_arany", "kategoria"]
    print(t["eredmenyek"][show].round(3).to_string(index=False))
    print(t["dimenziok"].round(2).to_string(index=False))
    print(f"mentve: {a.out / 'stats'}")


def step_ml(a):
    feat, tech, qct = read(a.out / "features.csv"), read_plain(a.technikai), read_plain(a.qc)
    plan_feat, win = read_plain(a.terv_features), read_plain(a.ablakok)
    models = tuple(m.strip() for m in a.modellek.split(",") if m.strip())
    perm = tuple(m.strip() for m in (a.perm_modellek or a.modellek).split(",") if m.strip())
    t0 = time.perf_counter()
    t = V.run_ml(feat, plan_feat, tech, qct, win, a.n_perm, a.n_boot, a.jobs, models, perm,
                 None if a.no_cache else a.out / "ml" / "_cache")
    meta = osszevetes.run_metadata(elemzes=V.JELOLES, n_perm=a.n_perm, n_boot=a.n_boot, jobs=a.jobs,
                                   modellek=list(models), permutacio_modellek=list(perm),
                                   futasido_perc=round((time.perf_counter() - t0) / 60, 1))
    V.write_tables(t, a.out / "ml", meta)
    chk, leak = t["felosztas_ellenorzes"], t["szivargas_ellenorzes"]
    print(f"felosztás: {len(chk)} fold, párcsoport-átfedés {int(chk['atfedes_par'].sum())}, alany-átfedés "
          f"{int(chk['atfedes_alany'].sum())}, belső átfedés {int(chk['belso_atfedes'].sum())}; szivárgás-próba: "
          f"{int(leak['rendben'].sum())}/{len(leak)} rendben")
    pd.set_option("display.width", 250)
    print(t["osszevetes_minoseggel"].drop(columns=["bemenet", "modell_nev"]).round(3).to_string(index=False))
    print(f"mentve: {a.out / 'ml'}  ({(time.perf_counter() - t0) / 60:.1f} perc)")


def step_tabla(a):
    def load(folder):
        d = a.out / folder
        return {p.stem: read_plain(p) for p in d.glob("*.csv")} if d.exists() else None

    stat, mlt = load("stats"), load("ml")
    meta = osszevetes.run_metadata()
    path = a.out / "tablazatos_osszefoglalo.md"
    path.write_text(V.summary_markdown(stat if stat and "eredmenyek" in stat else None,
                                       mlt if mlt and "osszevetes_minoseggel" in mlt else None, meta), encoding="utf-8")
    print(f"mentve: {path}")
    if stat and "eredmenyek" in stat:
        print(f"ábra: {V.forest_figure(stat['eredmenyek'], a.out / 'abrak' / 'hatasnagysag_forest.png')}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lepes", choices=STEPS)
    ap.add_argument("--out", type=Path, default=io.OUT_DIR / "vegtag")
    ap.add_argument("--data", type=Path, default=io.DATA_DIR)
    ap.add_argument("--fps", type=float, default=DEFAULT_FPS)
    ap.add_argument("--only", nargs="+", metavar="FELVÉTEL", help="csak ezek a felvételek (próbafuttatás)")
    ap.add_argument("--n-rot", type=int, default=V.ROT_N, help="forgatás: véletlen forgatások felvételenként")
    ap.add_argument("--nyers", action="store_true", help="forgatás: a nyers adat forgatásával, újratisztítva is")
    ap.add_argument("--meglevo", action="store_true", help="megbízhatóság: a mentett ablak- és változattáblákból")
    ap.add_argument("--technikai", type=Path, default=io.OUT_DIR / "bias" / "technikai_felvetel.csv")
    ap.add_argument("--ablakok", type=Path, default=io.OUT_DIR / "bias" / "ablakok.csv")
    ap.add_argument("--qc", type=Path, default=io.OUT_DIR / "qc" / "qc_metrics.csv")
    ap.add_argument("--terv-features", type=Path, default=io.OUT_DIR / "features" / "features.csv")
    ap.add_argument("--n-perm", type=int, default=ml.N_PERM)
    ap.add_argument("--n-boot", type=int, default=osszevetes.N_BOOT)
    ap.add_argument("--jobs", type=int, default=bias.N_JOBS)
    ap.add_argument("--modellek", default=",".join(V.ML_MODELS))
    ap.add_argument("--perm-modellek", default=None,
                    help="ml: mely mozgásmodellekre fusson permutáció (alap: mind; a random forest a leglassabb)")
    ap.add_argument("--no-cache", action="store_true", help="ml: a permutációs nullok gyorsítótára nélkül")
    a = ap.parse_args(argv)
    np.random.seed(RANDOM_SEED)
    a.out.mkdir(parents=True, exist_ok=True)
    globals()[f"step_{a.lepes}"](a)


if __name__ == "__main__":
    main()
