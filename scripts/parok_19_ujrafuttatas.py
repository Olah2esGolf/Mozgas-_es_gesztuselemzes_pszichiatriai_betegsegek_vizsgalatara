"""Érzékenységvizsgálat: az elsődleges páros elemzés és az A modell az 1:1 párokkal.

Az elsődleges elemzés a mappaszerkezet párcsoportjain fut (2 + 2-es csoportokban átlag). Ez a script ugyanazt a
kódot és beállításokat futtatja
(`osszevetes.run_comparison`, L2 logisztikus regresszió, 1000 permutáció, 2000 bootstrap), csak a bemeneti táblák
`par` oszlopa a pairs.csv 1:1 párja (`io.load_pairs_1to1`) a párcsoport helyett. Ettől:
    - a páros próba egysége a pár (2 + 2 átlag helyett két 1 + 1 pár);
    - a keresztvalidáció leave-one-pair-out (páronként egy fold), a permutáció páron belül cserél, a bootstrap párokat húz;
    - az É1 véletlen hatása (1 | pár), az É6 egy párt hagy ki.

Változatok: eredeti (outputs/features/features.csv), talaj és test (a kameradőlésre korrigált jellemzők,
outputs/kamera/features_korrigalt_<v>.csv). A párcsoportos összevetési alap: outputs/stats/,
outputs/kamera/stats_<v>/.

Ellenőrzés: minden változat előbb a régi párcsoportokkal, gépi tanulás nélkül fut, és a statisztikai táblának
egyeznie kell a közölttel (különben leáll).

Kimenet (--out, alap: outputs/parok_19):
    <változat>/        a run_comparison táblái (eredmenyek.csv, ml_*.csv, tablazatos_osszefoglalo.md, abrak/)
    osszevetes_17_19.csv, osszevetes_17_19_ml.csv, osszefoglalo.md

Futtatás a projekt gyökeréből:
    py scripts/parok_19_ujrafuttatas.py --jobs 15            (~45–60 perc)
    py scripts/parok_19_ujrafuttatas.py --csak-tabla         (csak a 17 vs 19 tábla a meglévő kimenetekből)
"""
import argparse
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mozgas import bias, io, ml, osszevetes  # noqa: E402

OUT = io.OUT_DIR
VALTOZATOK = {
    "eredeti": {"features": OUT / "features" / "features.csv",
                "finom_ag": OUT / "features" / "megbizhatosag_tisztitasi_valtozatok.csv", "regi": OUT / "stats",
                "leiras": "eredeti (a közölt elsődleges elemzés)"},
    "talaj": {"features": OUT / "kamera" / "features_korrigalt_talaj.csv",
              "finom_ag": OUT / "kamera" / "finom_ag_korrigalt_talaj.csv", "regi": OUT / "kamera" / "stats_talaj",
              "leiras": "kameradőlésre korrigált, talaj-változat (fő korrekció)"},
    "test": {"features": OUT / "kamera" / "features_korrigalt_test.csv",
             "finom_ag": OUT / "kamera" / "finom_ag_korrigalt_test.csv", "regi": OUT / "kamera" / "stats_test",
             "leiras": "kameradőlésre korrigált, test-változat (érzékenység)"},
}
CHECK_COLS = ["n_par", "wilcoxon_W", "p", "q_bh", "cliff_delta", "e1_p", "kategoria"]
RES_COLS = ["n_par", "kontroll_median", "beteg_median", "kulonbseg_median", "cliff_delta", "cliff_also",
            "cliff_felso", "p", "q_bh", "e1_becsles", "e1_p", "robusztus", "e6_stabilitas", "kategoria"]


def read(p):
    return pd.read_csv(p, dtype={"feladat": str, "par": str})


def remap(df, par_of):
    """A par oszlop a pairs.csv 1:1 párja (az alanykód szerint)."""
    miss = sorted(set(df["alany"]) - set(par_of), key=io.natural_key)
    if miss:
        raise ValueError(f"nincs 1:1 párja: {', '.join(miss)}")
    return df.assign(par=df["alany"].map(par_of))


def inputs(v):
    c = VALTOZATOK[v]
    return dict(feat=read(c["features"]), tech=read(OUT / "bias" / "technikai_felvetel.csv"),
                qct=read(OUT / "qc" / "qc_metrics.csv"), windows=read(OUT / "bias" / "ablakok.csv"),
                branch=read(c["finom_ag"]))


def identity_check(v, inp, tmp):
    """A régi párcsoportokkal, gépi tanulás nélkül: a statisztikának a közölt táblát kell visszaadnia."""
    tables, _ = osszevetes.run_comparison(inp["feat"], inp["tech"], inp["qct"], None, tmp, do_ml=False,
                                          do_exploratory=False, figures=False, branch_feat=inp["branch"],
                                          log=lambda *a: None)
    new = tables["eredmenyek"].set_index("mutato")[CHECK_COLS]
    old = read(VALTOZATOK[v]["regi"] / "eredmenyek.csv").set_index("mutato")[CHECK_COLS].loc[new.index]
    bad = []
    for c in CHECK_COLS:
        a, b = new[c], old[c]
        numeric = pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b)
        same = (a.astype(str) == b.astype(str)) if not numeric else np.isclose(
            a.astype(float), b.astype(float), rtol=1e-9, atol=1e-12, equal_nan=True)
        bad += [f"{m}: {c}" for m in new.index[~np.asarray(same)]]
    if bad:
        raise SystemExit(f"HIBA ({v}): a régi párcsoportokkal a statisztika eltér a közölttől: {'; '.join(bad)}")
    shutil.rmtree(tmp, ignore_errors=True)


def run_variant(v, out, n_perm, jobs, figures, log=print):
    inp = inputs(v)
    t0 = time.perf_counter()
    identity_check(v, inp, out / f"_ellenorzes_{v}")
    log(f"[{v}] azonossági próba (17 párcsoport, gépi tanulás nélkül): egyezik a közölttel ({time.perf_counter() - t0:.0f} s)")
    par_of = {r["alany"]: r[io.PAR_COLUMN] for r in io.load_pairs_1to1()}
    m = {k: remap(inp[k], par_of) for k in ("feat", "tech", "qct", "windows")}
    t0 = time.perf_counter()
    osszevetes.run_comparison(m["feat"], m["tech"], m["qct"], m["windows"], out / v, n_perm=n_perm, n_jobs=jobs,
                              figures=figures, do_ml=True, do_exploratory=False, ml_models=["logreg"],
                              branch_feat=inp["branch"], summary_name="tablazatos_osszefoglalo.md", log=log)
    log(f"[{v}] 19 pár kész ({(time.perf_counter() - t0) / 60:.1f} perc)")


# ------------------------------------------------------------------ 17 vs 19 tábla
def compare_stats(out):
    rows = []
    for v, c in VALTOZATOK.items():
        if not (out / v / "eredmenyek.csv").exists():
            continue
        old = read(c["regi"] / "eredmenyek.csv").set_index("mutato")
        new = read(out / v / "eredmenyek.csv").set_index("mutato")
        for mut in old.index:
            o, n = old.loc[mut], new.loc[mut]
            r = {"valtozat": v, "csalad": o["csalad"], "mutato": mut, "feladat": o["feladat"], "proba": o["proba"]}
            r.update({f"{k}_17": o[k] for k in RES_COLS})
            r.update({f"{k}_19": n[k] for k in RES_COLS})
            r["kategoria_valtozik"] = o["kategoria"] != n["kategoria"]
            r["delta_elojel_valtozik"] = bool(np.sign(o["cliff_delta"]) != np.sign(n["cliff_delta"])) \
                if np.isfinite(o["cliff_delta"]) and np.isfinite(n["cliff_delta"]) else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


def compare_ml(out):
    rows = []
    cols = ["n_alany", "n_par", "auc", "auc_also", "auc_felso", "kiegyensulyozott_pontossag", "paros_helyes_arany",
            "perm_p", "null_auc_p95"]
    for v, c in VALTOZATOK.items():
        if not (out / v / "ml_osszevetes.csv").exists():
            continue
        r = {"valtozat": v}
        for tag, d in (("17", c["regi"]), ("19", out / v)):
            res = read(d / "ml_eredmenyek.csv")
            res = res[(res["modell"] == "logreg")]
            main = res[(res["bemenet"] == "mozgás") & (res["valtozat"] == "fő")].iloc[0]
            r.update({f"{k}_{tag}": main[k] for k in cols})
            for _, q in res[res["bemenet"] != "mozgás"].iterrows():
                r[f"auc_{q['bemenet']}_{q['valtozat']}_{tag}"] = q["auc"]
            for _, q in res[(res["bemenet"] == "mozgás") & (res["valtozat"] != "fő")].iterrows():
                r[f"auc_{q['valtozat']}_{tag}"], r[f"perm_p_{q['valtozat']}_{tag}"] = q["auc"], q["perm_p"]
            cmp_ = read(d / "ml_osszevetes.csv")
            cmp_ = cmp_[cmp_["modell"] == "logreg"].iloc[0]
            r.update({f"{k}_{tag}": cmp_[k] for k in ("auc_minoseg", "minoseg_valtozat", "delta_auc", "delta_also",
                                                       "delta_felso", "kategoria")})
        r["kategoria_valtozik"] = r["kategoria_17"] != r["kategoria_19"]
        rows.append(r)
    return pd.DataFrame(rows)


def _f(v, d=2):
    if isinstance(v, (bool, np.bool_)):
        return "igen" if v else "nem"
    if v is None or (isinstance(v, (float, np.floating)) and not np.isfinite(v)):
        return "–"
    if isinstance(v, str):
        return v
    return f"{v:.{d}f}".replace(".", ",").replace("-", "−")


def summary(st, mlt, out):
    L = ["# Érzékenységvizsgálat: párcsoportok kontra 1:1 párok", "",
         "*Érzékenységvizsgálat: ugyanaz a kód és beállítás fut, csak a páros egység az "
         "1:1 pár (`pairs.csv`, `par` oszlop). Keresztvalidáció: leave-one-pair-out. "
         "Script: `scripts/parok_19_ujrafuttatas.py`.*", ""]
    for v, c in VALTOZATOK.items():
        d = st[(st["valtozat"] == v) & (st["csalad"] == "elsődleges")]
        if not len(d):
            continue
        L += [f"## {c['leiras']}", "",
              "| jellemző | feladat | n (17 / 19) | δ 17 [95%] | δ 19 [95%] | p 17 / 19 | q 17 / 19 | É1 p 17 / 19 | "
              "kategória 17 | kategória 19 |", "|---|---|---|---|---|---|---|---|---|---|"]
        for r in d.itertuples():
            ch = " ⚠" if r.kategoria_valtozik else ""
            L.append(f"| `{r.mutato}` | {r.feladat}. | {_f(r.n_par_17, 0)} / {_f(r.n_par_19, 0)} | "
                     f"{_f(r.cliff_delta_17)} [{_f(r.cliff_also_17)}; {_f(r.cliff_felso_17)}] | "
                     f"{_f(r.cliff_delta_19)} [{_f(r.cliff_also_19)}; {_f(r.cliff_felso_19)}] | "
                     f"{_f(r.p_17, 3)} / {_f(r.p_19, 3)} | {_f(r.q_bh_17, 3)} / {_f(r.q_bh_19, 3)} | "
                     f"{_f(r.e1_p_17, 3)} / {_f(r.e1_p_19, 3)} | {r.kategoria_17} | **{r.kategoria_19}**{ch} |")
        L.append("")
        s2 = st[(st["valtozat"] == v) & (st["csalad"] == "másodlagos")]
        if len(s2):
            L.append("Másodlagos (m = 3): " + "; ".join(f"`{r.mutato}` {r.kategoria_17} → {r.kategoria_19}"
                                                       for r in s2.itertuples()) + ".")
            L.append("")
    if len(mlt):
        L += ["## A terv A modellje (L2 logisztikus regresszió)", "",
              "| változat | egység | AUC [95%] | perm. p | null p95 | csak-minőség AUC | ΔAUC [95%] | kategória |",
              "|---|---|---|---|---|---|---|---|"]
        for r in mlt.itertuples():
            for tag, unit in (("17", "17 párcsoport"), ("19", "19 pár")):
                g = lambda k: getattr(r, f"{k}_{tag}")  # noqa: E731
                L.append(f"| {r.valtozat} | {unit} ({_f(g('n_alany'), 0)} alany) | {_f(g('auc'))} "
                         f"[{_f(g('auc_also'))}; {_f(g('auc_felso'))}] | {_f(g('perm_p'), 3)} | "
                         f"{_f(g('null_auc_p95'))} | {_f(g('auc_minoseg'))} ({g('minoseg_valtozat')}) | "
                         f"{_f(g('delta_auc'))} [{_f(g('delta_also'))}; {_f(g('delta_felso'))}] | "
                         f"{'**' if tag == '19' else ''}{g('kategoria')}{'**' if tag == '19' else ''} |")
        L.append("")
    n_ch = int(st["kategoria_valtozik"].sum()) if len(st) else 0
    L += ["## Röviden", "",
          f"- kategóriaváltás a statisztikában (13 jellemző × {st['valtozat'].nunique()} változat): {n_ch}",
          f"- kategóriaváltás az A modellben: {int(mlt['kategoria_valtozik'].sum()) if len(mlt) else 0} / {len(mlt)}",
          "", "*A kategóriák a terv 5. szakasza szerint, leíró jelleggel; az elsődleges eredmény a 17 párcsoportos.*"]
    (out / "osszefoglalo.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT / "parok_19")
    ap.add_argument("--valtozatok", default=",".join(VALTOZATOK))
    ap.add_argument("--n-perm", type=int, default=ml.N_PERM)
    ap.add_argument("--jobs", type=int, default=bias.N_JOBS)
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--csak-tabla", action="store_true", help="csak a 17 vs 19 tábla a meglévő kimenetekből")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if not a.csak_tabla:
        pairs = io.load_pairs_1to1()
        n = len(io.complete_pair_groups([{"pair_group": r[io.PAR_COLUMN], **{k: r[k] for k in ("alany", "csoport")}}
                                         for r in pairs]))
        print(f"1:1 párok a pairs.csv-ben: {n} teljes pár")
        for v in [x.strip() for x in a.valtozatok.split(",") if x.strip()]:
            run_variant(v, a.out, a.n_perm, a.jobs, not a.no_figures)
    st, mlt = compare_stats(a.out), compare_ml(a.out)
    st.to_csv(a.out / "osszevetes_17_19.csv", index=False, encoding="utf-8")
    mlt.to_csv(a.out / "osszevetes_17_19_ml.csv", index=False, encoding="utf-8")
    summary(st, mlt, a.out)
    print(f"kész: {a.out} ({(time.perf_counter() - t0) / 60:.1f} perc); összefoglaló: {a.out / 'osszefoglalo.md'}")


if __name__ == "__main__":
    main()
