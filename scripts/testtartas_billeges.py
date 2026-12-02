"""Testtartás és billegés -> outputs/testtartas_billeges/

Testtartás a test saját koordináta-rendszerében (A1) és billegés a járásos felvételeken (A2).

Lépések (ebben a sorrendben; az első kettő csoportcímke NÉLKÜL):
    jellemzok     a jellemzők és a lépésciklusok -> jellemzok.csv, lepesciklusok.csv, jellemzok_leirasa.csv
    ellenorzes    forgatásinvariancia, kamerafüggetlenség, megbízhatóság -> forgatas_ellenorzes.csv,
                  kamera_fuggetlenseg.csv, kamera_regi_uj.csv, megbizhatosag.csv (+ ablaktáblák)
    csoport       páros összevetés a 19 páron, kevert modell, azonos adatmennyiség -> eredmenyek.csv, ...
    ml            modell a járásos felvételekből -> ml_*.csv  (--jobs, --n-perm, --no-rf-perm)
    tabla         -> osszefoglalo_tablak.md (generált); a szöveges összefoglaló: osszefoglalo.md

Futtatás a projekt gyökeréből:
    py scripts/testtartas_billeges.py jellemzok
    py scripts/testtartas_billeges.py ellenorzes
    py scripts/testtartas_billeges.py csoport
    py scripts/testtartas_billeges.py ml --jobs 15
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
from mozgas import io  # noqa: E402
from mozgas import testtartas_billeges as T  # noqa: E402
from mozgas.cleaning import iter_clean, subject_references  # noqa: E402

STEPS = ("jellemzok", "ellenorzes", "csoport", "ml", "tabla")


def read(path):
    return pd.read_csv(path, dtype={"feladat": str, "alany": str, "par": str}, keep_default_na=False, na_values=[""])


def write(df, path):
    df.to_csv(path, index=False, encoding="utf-8")
    print(f"mentve: {path} ({len(df)} sor)")


def setup(a):
    allnames = [n for n in io.list_recordings(a.data) if io.is_known_name(n) and io.task_of(n) in F.FELADATOK]

    def fps_info(n):
        return io.recording_fps_info(n, a.data)

    refs = subject_references(allnames, a.data, lambda n: fps_info(n)[0], T.kin_config())
    names = [n for n in allnames if io.task_of(n) in ("1", "2", "3", "4")]
    return names, fps_info, refs


def par_of():
    return {r["alany"]: r[io.PAR_COLUMN] for r in io.load_pairs_1to1()}


def meta(step, **kw):
    return {"lepes": step, "jeloles": T.JELOLES, "git_head":
            __import__("mozgas.osszevetes", fromlist=["git_head"]).git_head(), "idopont": time.strftime("%Y-%m-%dT%H:%M:%S"),
            **kw}


def step_jellemzok(a):
    names, fps_info, refs = setup(a)
    t0 = time.perf_counter()
    feat, st, bt = T.compute(names, a.data, fps_info, refs, par_of())
    write(feat, a.out / "jellemzok.csv")
    write(st, a.out / "lepesciklusok.csv")
    write(bt, a.out / "jarasszakaszok.csv")
    write(T.catalog(), a.out / "jellemzok_leirasa.csv")
    # csoportcímke nélküli összesítés
    f = feat.drop(columns=["csoport", "par"])
    s = f.groupby(["feladat", "jellemzo"])["ertek"].agg(n="size", nan=lambda x: x.isna().mean(), median="median")
    print(s.round(3).to_string())
    p = T.pooled_values(st, bt, subjects=f.loc[f["feladat"].isin(T.GAIT_TASKS), "alany"].unique())
    print("összevont (2+4):")
    print(p.groupby("jellemzo")["ertek"].agg(n="size", nan=lambda x: x.isna().mean(), median="median").round(3)
          .to_string())
    print(f"({time.perf_counter() - t0:.0f} s)")


def step_ellenorzes(a):
    names, fps_info, refs = setup(a)
    feat = read(a.out / "jellemzok.csv")
    cfg = T.kin_config()
    t0 = time.perf_counter()
    rot = T.rotation_checks(iter_clean(names, a.data, cfg, fps_info, refs))
    write(rot, a.out / "forgatas_ellenorzes.csv")
    rot = rot.assign(rendben=rot["rendben"].astype(bool))
    print(rot[["proba", "jellemzo", "n_ertek", "max_rel_elteres", "nan_valtozas", "rendben"]].to_string(index=False))
    cam = pd.read_csv(T.GROUND_FILE)
    plan_feat = read(io.OUT_DIR / "features" / "features.csv")
    chk, corr = T.camera_check(feat, plan_feat, cam)
    write(chk, a.out / "kamera_fuggetlenseg.csv")
    write(corr, a.out / "kamera_regi_uj.csv")
    print(chk.round(3).to_string(index=False))
    print(corr.round(3).to_string(index=False))
    rank, win, qcw, versions = T.reliability(names, feat, a.data, fps_info, refs)
    write(rank, a.out / "megbizhatosag.csv")
    st, bt = read(a.out / "lepesciklusok.csv"), read(a.out / "jarasszakaszok.csv")
    pooled = T.pooled_values(st, bt, subjects=feat.loc[feat["feladat"].isin(T.GAIT_TASKS), "alany"].unique())
    prel = T.pooled_reliability(rank, pooled)
    write(prel, a.out / "megbizhatosag_osszevont.csv")
    print(prel.round(2).to_string(index=False))
    write(win, a.out / "megbizhatosag_ablakok.csv")
    write(qcw, a.out / "megbizhatosag_qc_ablakok.csv")
    write(versions, a.out / "megbizhatosag_tisztitasi_valtozatok.csv")
    show = rank[rank["jellemzo"].isin([f.name for f in T.REGISTRY if f.func.test])]
    print(show[["feladat", "jellemzo", "icc", "n_alany", "tisztitas_pont", "qc_max_abs_rho", "nan_arany", "statusz",
                "megbukott"]].round(2).to_string(index=False))
    (a.out / "futas_adatai_ellenorzes.json").write_text(json.dumps(meta("ellenorzes", ido_s=time.perf_counter() - t0),
                                                                   ensure_ascii=False, indent=2), encoding="utf-8")
    if not rot["rendben"].all():
        sys.exit("HIBA: a forgatás-ellenőrzés nem teljesül")


def _inputs(a):
    feat = read(a.out / "jellemzok.csv")
    qct = read(io.OUT_DIR / "qc" / "qc_metrics.csv")
    po = par_of()
    st, bt = read(a.out / "lepesciklusok.csv"), read(a.out / "jarasszakaszok.csv")
    vals = T.subject_values(feat, qct, po, st, bt)
    excluded = T.excluded_recordings(feat, qct)
    return feat, qct, po, vals, excluded


def step_csoport(a):
    feat, qct, po, vals, excluded = _inputs(a)
    print(f"K1: kizárt felvételek: {', '.join(excluded) or '–'}")
    st = read(a.out / "lepesciklusok.csv")
    eq = T.equal_data(st, po, excluded)
    write(eq, a.out / "azonos_adatmennyiseg.csv")
    cam = pd.read_csv(T.GROUND_FILE)
    alanyok = read(T.ALANYOK_FILE)
    tech = read(io.OUT_DIR / "bias" / "technikai_felvetel.csv")
    cov = T.covariate_table(vals, alanyok, tech, cam)
    rank = pd.concat([read(a.out / "megbizhatosag.csv"), read(a.out / "megbizhatosag_osszevont.csv")],
                     ignore_index=True)
    rank["megbukott"] = rank["megbukott"].astype(str).str.lower().eq("true")
    res = T.group_tests(vals, eq, cov, rank)
    write(res, a.out / "eredmenyek.csv")
    write(T.check_task(vals), a.out / "ellenorzes_1_feladat.csv")
    write(T.per_task(vals), a.out / "feladatonkent.csv")
    write(T.partial_camera(vals, cam), a.out / "kamera_parcialis.csv")
    write(vals, a.out / "alany_ertekek.csv")
    cols = ["csalad", "jellemzo", "feladat", "n_par", "kontroll_median", "beteg_median", "cliff_delta", "cliff_also",
            "cliff_felso", "wilcoxon_p", "q_bh", "e1_p", "e2_cliff_delta", "e2_wilcoxon_p", "k7_szelekcio", "kategoria"]
    print(res.reindex(columns=cols).round(3).to_string(index=False))


def step_ml(a):
    feat, qct, po, vals, excluded = _inputs(a)
    eq = read(a.out / "azonos_adatmennyiseg.csv")
    windows = read(io.OUT_DIR / "bias" / "ablakok.csv")
    t0 = time.perf_counter()
    tables = T.run_model(vals, eq, windows, po, a.n_perm, a.n_boot, a.jobs, a.out / "_cache",
                         rf_perm=not a.no_rf_perm)
    for k, df in tables.items():
        write(df, a.out / f"{k}.csv")
    print(tables["ml_osszevetes"].round(3).to_string(index=False))
    (a.out / "futas_adatai_ml.json").write_text(json.dumps(meta("ml", n_perm=a.n_perm, n_boot=a.n_boot,
                                                                 rf_perm=not a.no_rf_perm,
                                                                 ido_s=time.perf_counter() - t0),
                                                            ensure_ascii=False, indent=2), encoding="utf-8")


def _f(v, d=2):
    if v is None or (isinstance(v, (float, np.floating)) and not np.isfinite(v)):
        return "–"
    return f"{v:.{d}f}".replace(".", ",").replace("-", "−")


def step_tabla(a):
    res = read(a.out / "eredmenyek.csv")
    L = [f"# Testtartás és billegés: táblák (generált)", "", f"*{T.JELOLES}*", "",
         "| család | jellemző | feladat | n pár | kontroll | beteg | δ [95%] | p | q | É-A1 p | É-A2 δ (p) | K7 | "
         "megbízhatóság | kategória |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res.itertuples():
        e2 = f"{_f(getattr(r, 'e2_cliff_delta', np.nan))} ({_f(getattr(r, 'e2_wilcoxon_p', np.nan), 3)})"
        L.append(f"| {r.csalad} | `{r.jellemzo}` | {r.feladat}. | {_f(r.n_par, 0)} | {_f(r.kontroll_median)} | "
                 f"{_f(r.beteg_median)} | {_f(r.cliff_delta)} [{_f(r.cliff_also)}; {_f(r.cliff_felso)}] | "
                 f"{_f(r.wilcoxon_p, 3)} | {_f(r.q_bh, 3)} | {_f(r.e1_p, 3)} | {e2} | "
                 f"{'igen' if r.k7_szelekcio else '–'} | {r.megbizhatosag} | **{r.kategoria}** |")
    p = a.out / "ml_osszevetes.csv"
    if p.exists():
        m = read(p)
        L += ["", "| modell | bemenet | AUC [95%] | perm. p | csak-minőség | ΔAUC [95%] | kategória |",
              "|---|---|---|---|---|---|---|"]
        for r in m.itertuples():
            L.append(f"| {r.modell_nev} | {r.valtozat} | {_f(r.auc)} [{_f(r.auc_also)}; {_f(r.auc_felso)}] | "
                     f"{_f(r.perm_p, 3)} | {_f(r.auc_minoseg)} ({r.minoseg_valtozat}) | {_f(r.delta_auc)} "
                     f"[{_f(r.delta_also)}; {_f(r.delta_felso)}] | **{r.kategoria}** |")
    (a.out / "osszefoglalo_tablak.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"mentve: {a.out / 'osszefoglalo_tablak.md'}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lepes", choices=STEPS)
    ap.add_argument("--data", type=Path, default=io.DATA_DIR)
    ap.add_argument("--out", type=Path, default=T.OUT_DIR)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--no-rf-perm", action="store_true", help="a random forest permutációja nélkül (~2 óra)")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    {"jellemzok": step_jellemzok, "ellenorzes": step_ellenorzes, "csoport": step_csoport, "ml": step_ml,
     "tabla": step_tabla}[a.lepes](a)


if __name__ == "__main__":
    main()
