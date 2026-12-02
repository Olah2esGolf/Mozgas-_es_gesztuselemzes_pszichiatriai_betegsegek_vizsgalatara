"""A mozgásjellemzők megbízhatósága a teljes adaton, feladatonként, csoportcímke nélkül -> outputs/features/

Lépések (mozgas/reliability.py):
1. a jellemzők ablakonként a feladat szerinti ablakokon (1., 2.: a felvétel két fele; a többi: 15 s), a saját
   águkon, csak frame_ok; az ablakok QC-mutatói;
2. a jellemzők a teljes felvételen nyers, finom és kinematikai adatból (tisztítás-érzékenység);
3. a NaN-arány a teljes felvételek jellemzőiből (outputs/features/features.csv, előbb: scripts/compute_features.py);
4. feladatonként: alanyok közti ICC (az ablakok ismételt mérések), tisztítás- és QC-érzékenység, NaN-arány, a
   megbízhatósági feltételek (ICC >= 0,5; tisztítás <= 0,5; QC <= 0,3) és a NaN-küszöb.

A csoport- és a párcímke nem kerül a táblákba, és semmi nem bomlik csoportokra.

Kimenetek:
- megbizhatosag_ablakok.csv, megbizhatosag_qc_ablakok.csv, megbizhatosag_tisztitasi_valtozatok.csv
- megbizhatosag_feladatonkent.csv: feladat × jellemző × ízületcsoport, a feltételekkel és a státusszal
- vegleges_jellemzok.md: a végleges lista javaslata (reliability.VEGLEGES_JAVASLAT; nincs zárolva)
- abrak/megbizhatosag_feladatonkent.png

Futtatás a projekt gyökeréből:
    py scripts/feature_reliability.py [--meglevo] [--no-figures]
--meglevo: az 1–2. lépés helyett a korábban mentett ablak- és változattáblákat tölti be.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mozgas import io, reliability as R, viz  # noqa: E402
from mozgas.cleaning import subject_references  # noqa: E402
from mozgas.config import DEFAULT_FPS, RANDOM_SEED, CleanConfig  # noqa: E402
from mozgas.features import BRANCH_CONFIGS, FEATURES  # noqa: E402

WIN_KEYS = ["felvetel", "alany", "feladat", "ablak", "ablak_kezdet_s", "jellemzo", "jellemzocsoport", "mertekegyseg",
            "ag"]
REC_KEYS = ["felvetel", "alany", "feladat", "jellemzo", "jellemzocsoport", "mertekegyseg", "ag"]


def candidate_rows():
    """Az ábra sorai: a rövid lista javasolt és feltételes jellemzői, a karok átlaga, majd minden ritmus- és
    koordinációs jellemző."""
    rows = [(n, p) for n, p, _ in R.JAVASOLT + R.FELTETELES]
    rows += [(n, R.ARM_MEAN) for n in R.ARM_MEAN_FEATURES]
    rows += [(n, p) for n, p, *_ in R.VEGLEGES_JAVASLAT]
    rows += [(f.name, p) for f in FEATURES if f.group in ("ritmus", "koordinacio") for p in f.parts]
    return list(dict.fromkeys(rows))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=io.OUT_DIR / "features")
    ap.add_argument("--data", type=Path, default=io.DATA_DIR)
    ap.add_argument("--fps", type=float, default=DEFAULT_FPS)
    ap.add_argument("--meglevo", action="store_true", help="a mentett ablak- és változattáblák betöltése")
    ap.add_argument("--only", nargs="+", metavar="FELVÉTEL", help="csak ezek a felvételek (próbafuttatás)")
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args(argv)

    np.random.seed(RANDOM_SEED)
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    paths = {k: out / f"megbizhatosag_{k}.csv" for k in ("ablakok", "qc_ablakok", "tisztitasi_valtozatok")}
    t0 = time.perf_counter()
    if a.meglevo:
        read = lambda p: pd.read_csv(p, dtype={"feladat": str, "alany": str})   # noqa: E731
        win, qcw, versions = (read(paths[k]) for k in ("ablakok", "qc_ablakok", "tisztitasi_valtozatok"))
    else:
        names = a.only or [n for n in io.list_recordings(a.data) if io.is_known_name(n)]

        def fps_info(n):
            return io.recording_fps_info(n, a.data, a.fps)

        refs = subject_references(names, a.data, lambda n: fps_info(n)[0],
                                  CleanConfig.from_json(BRANCH_CONFIGS["kinematikai"]))
        win, qcw = R.window_features(names, a.data, fps_info, per_task=True, refs=refs)
        print(f"ablakok: {win[['felvetel', 'ablak']].drop_duplicates().shape[0]} ({time.perf_counter() - t0:.0f} s)")
        versions = R.cleaning_versions(names, a.data, fps_info, refs=refs)
        print(f"tisztítási változatok: {len(versions)} sor ({time.perf_counter() - t0:.0f} s)")
        win.to_csv(paths["ablakok"], index=False, encoding="utf-8")
        qcw.to_csv(paths["qc_ablakok"], index=False, encoding="utf-8")
        versions.to_csv(paths["tisztitasi_valtozatok"], index=False, encoding="utf-8")

    feat = pd.read_csv(out / "features.csv", dtype={"feladat": str, "alany": str}, keep_default_na=False,
                       na_values=[""]).drop(columns=list(R.NO_LABEL_COLS), errors="ignore")
    feat["nan_ok"] = feat["nan_ok"].fillna("")
    win = R.add_arm_mean(win, WIN_KEYS)
    versions = R.add_arm_mean(versions, REC_KEYS)
    feat = R.add_arm_mean(feat, REC_KEYS)
    feat.loc[(feat["izuletcsoport"] == R.ARM_MEAN) & feat["ertek"].isna(), "nan_ok"] = "valamelyik kar értéke hiányzik"
    feat["keves_adat"] = feat["keves_adat"].fillna(False)

    stab = R.stability_by_task(win)
    clean = R.cleaning_sensitivity(versions, by=("feladat",))
    qcs = R.qc_sensitivity(win, qcw, by=("feladat",))
    nans = R.nan_by_task(feat)
    rank = R.ranking_by_task(stab, clean, qcs, nans)
    rank.to_csv(out / "megbizhatosag_feladatonkent.csv", index=False, encoding="utf-8")
    print(f"mentve: {out / 'megbizhatosag_feladatonkent.csv'} ({len(rank)} sor)")
    if not a.only:
        (out / "vegleges_jellemzok.md").write_text(R.final_list_markdown(rank), encoding="utf-8")
        print(f"mentve: {out / 'vegleges_jellemzok.md'}")
    if not a.no_figures:
        viz.plot_reliability_by_task(rank, candidate_rows(), show=False)
        print(f"ábra: {viz.REL_FIG_DIR / 'megbizhatosag_feladatonkent.png'}")

    pd.set_option("display.width", 230)
    pd.set_option("display.max_rows", 300)
    show = ["feladat", "jellemzo", "izuletcsoport", "icc", "n_alany", "tisztitas_pont", "qc_max_abs_rho",
            "nan_arany", "statusz"]
    cand = rank.set_index(["jellemzo", "izuletcsoport"]).loc[
        [r for r in candidate_rows() if r in set(zip(rank["jellemzo"], rank["izuletcsoport"]))]].reset_index()
    print(cand[show].round(2).to_string(index=False))
    print(f"\nkész ({time.perf_counter() - t0:.0f} s)")
    return rank


if __name__ == "__main__":
    main()
