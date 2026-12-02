"""A súlyosság (HAM-D, BDI) becslése mozgásjellemzőkből -> outputs/sulyossag/
(feltáró)

ÉRZÉKENY: a kimenetek alanyonkénti klinikai pontszámokat tartalmaznak; az outputs/sulyossag/ nem verziókezelt.
A HAM-D és a BDI célváltozó, soha nem bemenet.

Lépések (ebben a sorrendben):
    bemenet    a bemeneti mátrix (címke és pontszám nélküli összesítés) -> bemenet.csv, bemenet_leiras.csv
    leiro      a pontszámok eloszlása, egyezése, összefüggései (5.3) -> leiro_*.csv
    a          (a) 38 alany: ridge és random forest, leave-one-pair-out (5.4) -> a_*.csv  (--jobs, --no-rf-perm)
    b          (b) 19 beteg: parciális Spearman, LOO ridge (5.5) -> b_*.csv
    ero        erőbecslés (5.5) -> ero_analitikus.csv, ero_szimulacio*.csv
    minoseg    minőségi mutatók (5.7), a (b) kategóriája, határesetek (5.6) -> minoseg.csv, c_*.csv, abrak/
    tabla      -> tablazatos_osszefoglalo.md (generált); a szöveges összefoglaló: osszefoglalo.md

Futtatás a projekt gyökeréből:
    py scripts/sulyossag.py bemenet
    py scripts/sulyossag.py mind --jobs 15        (bemenet → tabla, egymás után)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mozgas import io  # noqa: E402
from mozgas import sulyossag as S  # noqa: E402

STEPS = ("bemenet", "leiro", "a", "b", "ero", "minoseg", "tabla")


def read(path):
    return pd.read_csv(path, dtype={"feladat": str, "alany": str, "par": str}, keep_default_na=False, na_values=[""])


def write(df, path):
    df.to_csv(path, index=False, encoding="utf-8")
    print(f"mentve: {path} ({len(df)} sor)")


def meta(a, step, **kw):
    from mozgas.osszevetes import git_head
    p = a.out / "futas_adatai.json"
    d = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"jeloles": S.JELOLES}
    d[step] = {"git_head": git_head(), "idopont": time.strftime("%Y-%m-%dT%H:%M:%S"), **kw}
    p.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")


def load_inputs():
    alanyok = read(S.ALANYOK_FILE)
    subj, X, info = S.build_inputs(read(S.VEGTAG_INPUT), read(S.TB_VALUES), alanyok)
    return alanyok, subj, X, info


def step_bemenet(a):
    _, subj, X, info = load_inputs()
    write(info, a.out / "bemenet_leiras.csv")
    write(pd.concat([subj[["par", "alany", "csoport"]], X], axis=1), a.out / "bemenet.csv")
    print(f"{len(subj)} alany, {len(set(subj['par']))} pár; megtartott bemenet: {X.shape[1]} "
          f"({len(S.movement_columns(X))} mozgás + {len(S.DEMO)} demográfia)")
    print(info[["forras", "bemenet", "n_ertek", "megtartva"]].to_string(index=False))


def step_leiro(a):
    alanyok, subj, X, info = load_inputs()
    dist, agree, assoc = S.describe_scores(subj, alanyok)
    write(dist, a.out / "leiro_eloszlas.csv")
    write(agree, a.out / "leiro_egyezes.csv")
    write(assoc, a.out / "leiro_osszefugges.csv")
    print(dist.round(2).to_string(index=False))
    print(agree.round(3).to_string(index=False))
    print(assoc.round(3).to_string(index=False))


def step_a(a):
    _, subj, X, info = load_inputs()
    t0 = time.perf_counter()
    tabs = S.run_a(subj, X, a.n_perm, a.n_boot, a.jobs, a.out / "_cache", rf_perm=not a.no_rf_perm)
    for k, df in tabs.items():
        write(df, a.out / f"{k}.csv")
    print(tabs["a_eredmenyek"].round(3).to_string(index=False))
    print(tabs["a_osszevetes"].round(3).to_string(index=False))
    print(f"szivárgás-próba: {int(tabs['a_szivargas']['rendben'].sum())}/{len(tabs['a_szivargas'])} rendben")
    meta(a, "a", n_perm=a.n_perm, n_boot=a.n_boot, rf_perm=not a.no_rf_perm, ido_s=time.perf_counter() - t0)
    if not tabs["a_szivargas"]["rendben"].all():
        sys.exit("HIBA: a szivárgás-próba nem teljesül")


def step_b(a):
    _, subj, X, info = load_inputs()
    t0 = time.perf_counter()
    tabs, _ = S.run_b(subj, X, a.n_perm, a.n_boot, a.jobs, a.out / "_cache")
    for k, df in tabs.items():
        write(df, a.out / f"{k}.csv")
    print(tabs["b_parcialis"].sort_values("p").head(12).round(3).to_string(index=False))
    print(tabs["b_eredmenyek"].round(3).to_string(index=False))
    print(f"szivárgás-próba: {int(tabs['b_szivargas']['rendben'].sum())}/{len(tabs['b_szivargas'])} rendben")
    meta(a, "b", n_perm=a.n_perm, n_boot=a.n_boot, ido_s=time.perf_counter() - t0)
    if not tabs["b_szivargas"]["rendben"].all():
        sys.exit("HIBA: a szivárgás-próba nem teljesül")


def step_ero(a):
    _, subj, X, info = load_inputs()
    part = read(a.out / "b_parcialis.csv")
    write(S.power_table(part), a.out / "ero_analitikus.csv")
    br = read(a.out / "b_eredmenyek.csv")
    br = br[br["bemenet"] == "mozgás + demográfia"]
    null95 = {r.pontszam.replace("-", ""): r.null_rho_p95 for r in br.itertuples()}
    sick = (subj["csoport"] == "beteg").to_numpy()
    Xs = X[sick].reset_index(drop=True)
    mov = [i for i, c in enumerate(Xs.columns) if c in S.movement_columns(Xs)]
    t0 = time.perf_counter()
    long, agg = S.power_simulation(Xs.to_numpy(float), mov, null95, n_sims=a.power_sims, n_jobs=a.jobs)
    write(long, a.out / "ero_szimulacio_hosszu.csv")
    write(agg, a.out / "ero_szimulacio.csv")
    print(read(a.out / "ero_analitikus.csv").round(3).to_string(index=False))
    print(agg.round(3).to_string(index=False))
    meta(a, "ero", n_sims=a.power_sims, null95=null95, ido_s=time.perf_counter() - t0)


def step_minoseg(a):
    _, subj, X, info = load_inputs()
    tech = read(io.OUT_DIR / "bias" / "technikai_felvetel.csv")
    qct = read(io.OUT_DIR / "qc" / "qc_metrics.csv")
    cam = read(S.GROUND_FILE)
    qcs = S.qc_subjects(tech, qct, cam, subj["alany"])
    write(qcs, a.out / "minoseg_alanyok.csv")
    ea, eb = read(a.out / "a_becslesek.csv"), read(a.out / "b_becslesek.csv")
    qc = pd.concat([S.qc_check(ea, qcs, "a"), S.qc_check(eb, qcs, "b")], ignore_index=True)
    write(qc, a.out / "minoseg.csv")
    bres = S.finalize_b(read(a.out / "b_eredmenyek.csv"), qc)
    write(bres, a.out / "b_eredmenyek.csv")
    comp = read(a.out / "a_osszevetes.csv")
    fl = {m: S.qc_flags(qc, "a", f"becsles_{m}") for m in comp["modell"].unique()}
    comp["minosegi_gyanu"] = [bool(fl[m].get(t, False)) for m, t in zip(comp["modell"], comp["pontszam"])]
    write(comp, a.out / "a_osszevetes.csv")
    write(S.borderline(ea, subj), a.out / "c_hataresetek.csv")
    S.borderline_figure(ea, subj, a.out / "abrak" / "hataresetek.png")
    print(f"mentve: {a.out / 'abrak' / 'hataresetek.png'}")
    show = qc[qc["becsles"].isin(["becsles_ridge", "becsles_rf", "valodi"])]
    print(show.round(2).to_string(index=False))
    print(bres[["pontszam", "bemenet", "rho", "mae", "mae_atlagbecslo", "perm_p_rho", "minosegi_gyanu", "kategoria"]]
          .round(3).to_string(index=False))


def _f(v, d=2, sign=False):
    if v is None or (isinstance(v, (float, np.floating)) and not np.isfinite(v)):
        return "–"
    s = f"{v:+.{d}f}" if sign else f"{v:.{d}f}"
    return s.replace(".", ",").replace("-", "−")


def step_tabla(a):
    L = ["# A súlyosság-elemzés táblái (generált)", "", f"*{S.JELOLES}*", ""]
    ar, ac = read(a.out / "a_eredmenyek.csv"), read(a.out / "a_osszevetes.csv")
    L += ["## (a) 38 alany, leave-one-pair-out", "",
          "| pontszám | becslő | modell | ρ [95%] | MAE [95%] | perm. p (ρ) | ρ kontroll | ρ beteg |",
          "|---|---|---|---|---|---|---|---|"]
    for r in ar.itertuples():
        L.append(f"| {r.pontszam} | {r.becslo} | {r.modell} | {_f(r.rho)} [{_f(r.rho_also)}; {_f(r.rho_felso)}] | "
                 f"{_f(r.mae, 1)} [{_f(r.mae_also, 1)}; {_f(r.mae_felso, 1)}] | {_f(r.perm_p_rho, 3)} | "
                 f"{_f(r.rho_kontroll)} | {_f(r.rho_beteg)} |")
    L += ["", "| pontszám | modell | ρ | Δρ a csoportbecslőhöz [95%] | ΔMAE [95%] | Δρ a demográfiához [95%] | "
          "minőségi gyanú | kategória |", "|---|---|---|---|---|---|---|---|"]
    for r in ac.itertuples():
        L.append(f"| {r.pontszam} | {r.modell} | {_f(r.rho)} | {_f(r.delta_rho, sign=True)} [{_f(r.delta_rho_also)}; "
                 f"{_f(r.delta_rho_felso)}] | {_f(r.delta_mae, 1, True)} [{_f(r.delta_mae_also, 1)}; "
                 f"{_f(r.delta_mae_felso, 1)}] | {_f(r.delta_rho_demografia, sign=True)} "
                 f"[{_f(r.delta_rho_demografia_also)}; {_f(r.delta_rho_demografia_felso)}] | "
                 f"{'igen' if str(getattr(r, 'minosegi_gyanu', '')).lower() == 'true' else 'nem'} | **{r.kategoria}** |")
    br, bp = read(a.out / "b_eredmenyek.csv"), read(a.out / "b_parcialis.csv")
    L += ["", "## (b) 19 beteg, leave-one-out", "",
          "| pontszám | bemenet | ρ [95%] | MAE | MAE (átlagbecslő) | perm. p (ρ) | minőségi gyanú | kategória |",
          "|---|---|---|---|---|---|---|---|"]
    for r in br.itertuples():
        L.append(f"| {r.pontszam} | {r.bemenet} | {_f(r.rho)} [{_f(r.rho_also)}; {_f(r.rho_felso)}] | {_f(r.mae, 1)} | "
                 f"{_f(r.mae_atlagbecslo, 1)} | {_f(r.perm_p_rho, 3)} | "
                 f"{'igen' if str(getattr(r, 'minosegi_gyanu', '')).lower() == 'true' else 'nem'} | "
                 f"**{getattr(r, 'kategoria', '–')}** |")
    L += ["", "Parciális Spearman (korra), a 8 legkisebb p:", "",
          "| pontszám | bemenet | n | ρ parciális | p | q (BH) | kategória |", "|---|---|---|---|---|---|---|"]
    for r in bp.sort_values("p").head(8).itertuples():
        L.append(f"| {r.pontszam} | `{r.bemenet}` | {r.n} | {_f(r.rho_parcialis)} | {_f(r.p, 3)} | {_f(r.q_bh, 3)} | "
                 f"{r.kategoria} |")
    pe = a.out / "ero_analitikus.csv"
    if pe.exists():
        e = read(pe)
        L += ["", "## Erőbecslés (analitikus, korra kontrollált Spearman)", "",
              "| n | α | 80%-os erővel kimutatható |ρ| |", "|---|---|---|"]
        for r in e.itertuples():
            L.append(f"| {r.n} | {r.alfa_leiras} | {_f(r.min_rho_80)} |")
    ps = a.out / "ero_szimulacio.csv"
    if ps.exists():
        e = read(ps)
        L += ["", "Szimuláció (LOO ridge a valódi bemeneten, szintetikus célváltozó):", "",
              "| valódi ρ | szimuláció | ρ_CV medián | " + " | ".join(f"erő ({c[4:]})" for c in e.columns
                                                              if c.startswith("ero_")) + " |",
              "|---|---|---|" + "---|" * sum(c.startswith("ero_") for c in e.columns)]
        for r in e.to_dict("records"):
            L.append(f"| {_f(r['valodi_rho'], 1)} | {r['n_szim']} | {_f(r['rho_cv_median'])} | "
                     + " | ".join(_f(r[c]) for c in e.columns if c.startswith("ero_")) + " |")
    (a.out / "tablazatos_osszefoglalo.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"mentve: {a.out / 'tablazatos_osszefoglalo.md'}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lepes", choices=STEPS + ("mind",))
    ap.add_argument("--out", type=Path, default=S.OUT_DIR)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--power-sims", type=int, default=S.POWER_SIMS)
    ap.add_argument("--no-rf-perm", action="store_true", help="a random forest permutációja nélkül")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    funcs = {"bemenet": step_bemenet, "leiro": step_leiro, "a": step_a, "b": step_b, "ero": step_ero,
             "minoseg": step_minoseg, "tabla": step_tabla}
    for s in (STEPS if a.lepes == "mind" else (a.lepes,)):
        print(f"=== {s} ===")
        funcs[s](a)


if __name__ == "__main__":
    main()
