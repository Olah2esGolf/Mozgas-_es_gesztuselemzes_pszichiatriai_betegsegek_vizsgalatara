"""Az alanyok táblázatának beolvasása (data/alanyok.xlsx) -> outputs/intake/, és a pairs.csv 1:1 párjai.

ÉRZÉKENY ADAT: minden kimenete az outputs/ alá kerül. A pairs.csv csak alanykódot, csoportot, a párt és a
párcsoportot tartalmazza.

Lépések (mozgas/alanyok.py):
    1. alanyok: kód, csoport, pár, kor, nem, BMI (testsúly / magasság²), HAM-D, BDI, diagnózis, gyógyszeres-e,
       megjegyzés; az ismert hibák javítva (alanyok.KNOWN_FIXES: felcserélt magasság és testsúly); ellenőrzés: BMI,
       BMI-kategória, értéktartományok, hiányzó mezők, a kódok egyezése a felvételek alanyaival és a Párok lappal
    2. párok: a Párok lap 25 párja a felvételi állapottal; a felvétel nélküli párok listája; a pairs.csv új
       változata (par, alany, csoport, pair_group – a régi párcsoport-beosztás megmarad)
    3. párillesztés: a kor, a nem és a BMI párokon belüli különbsége; csoportonkénti leíró tábla

Kimenet (--out, alap: outputs/intake):
    alanyok.csv, alanyok_elteresek.csv, parok_1_1.csv, hianyzo_parok.csv, par_illesztes.csv,
    par_illesztes_osszesito.csv, demografia_csoportonkent.csv, alanyok_osszefoglalo.md

Futtatás a projekt gyökeréből:
    py scripts/alanyok_import.py [--xlsx "data/alanyok.xlsx"] [--data "data"]
                                 [--pairs pairs.csv] [--no-pairs-csv]
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mozgas import alanyok as A  # noqa: E402
from mozgas import io  # noqa: E402


def folder_pairs(data_dir):
    """{alany: párcsoport-mappa} a felvételekből (mint a scripts/make_pairs.py)."""
    out = {}
    for p in io.recording_files(data_dir):
        if io.is_known_name(p.stem):
            out.setdefault(io.subject_of(p.stem), set()).add(io.pair_group_of_path(p, data_dir))
    multi = {s: g for s, g in out.items() if len(g) > 1}
    if multi:
        raise ValueError(f"több mappában szereplő alany: {multi}")
    return {s: next(iter(g)) for s, g in out.items()}


def _f(v, d=1):
    return "–" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{d}f}".replace(".", ",")


def summary_md(subj, issues, pairs, match, msum, demo, pairs_written):
    L = ["# Alanyok: az alanytáblázat átvétele", "",
         "*ÉRZÉKENY ADAT – nem verziókezelt (`.gitignore`). Forrás: `data/alanyok.xlsx`; "
         "script: `scripts/alanyok_import.py`*", ""]
    rec = subj[subj["felvetel"]]
    L += ["## Alanyok", "",
          f"- a táblázatban: {int((subj.csoport == 'kontroll').sum())} kontroll, {int((subj.csoport == 'beteg').sum())} beteg;",
          f"- felvétellel: {int((rec.csoport == 'kontroll').sum())} kontroll, {int((rec.csoport == 'beteg').sum())} beteg;",
          f"- felvétel nélkül: {', '.join(subj.loc[~subj.felvetel, 'alany'])}.", ""]
    L += ["## Eltérések és javítások (`alanyok_elteresek.csv`)", "",
          "| típus | alany | lap | mező | táblázat értéke | megjegyzés |", "|---|---|---|---|---|---|"]
    order = {"javítva": 0, "hiba": 1, "hiányzó adat": 2, "elírás": 3, "megfigyelés": 4}
    for r in issues.sort_values("tipus", key=lambda c: c.map(order), kind="stable").itertuples():
        L.append(f"| {r.tipus} | {r.alany} | {r.lap} | {r.mezo} | {r.tabla_erteke} | {r.megjegyzes} |")
    L += ["", "## Párok (`parok_1_1.csv`, `hianyzo_parok.csv`)", ""]
    for state in ("teljes", "csak kontroll", "csak beteg", "nincs"):
        d = pairs[pairs.felvetel == state]
        if len(d):
            L.append(f"- **{state}** ({len(d)}): " + ", ".join(
                f"{r.par} ({r.kontroll}–{r.beteg}{'; mappa: ' + r.pair_group if r.pair_group else ''})"
                for r in d.itertuples()))
    L += ["", f"A pairs.csv {'új változata elkészült' if pairs_written else 'nem változott (--no-pairs-csv)'} "
              "(`par, alany, csoport, pair_group`).", ""]
    L += ["## Párillesztés (`par_illesztes.csv`; különbség = beteg − kontroll)", "",
          "| párok | változó | n pár | átlag ± SD | medián [min; max] | medián abs. | beteg nagyobb | Wilcoxon p |",
          "|---|---|---|---|---|---|---|---|"]
    for r in msum.itertuples():
        if r.valtozo == "nem":
            L.append(f"| {r.parok} | nem | {r.n_par} | azonos nemű pár: {int(r.nem_egyezik)}/{r.n_par} | | | | |")
        else:
            L.append(f"| {r.parok} | {r.valtozo} ({r.egyseg}) | {r.n_par} | {_f(r.kulonbseg_atlag)} ± "
                     f"{_f(r.kulonbseg_sd)} | {_f(r.kulonbseg_median)} [{_f(r.kulonbseg_min)}; {_f(r.kulonbseg_max)}] | "
                     f"{_f(r.abs_median)} | {int(r.beteg_nagyobb)}/{r.n_par} | {_f(r.wilcoxon_p, 3)} |")
    t = match[match.felvetel == "teljes"]
    L += ["", "Páronként (a felvételes párok):", "",
          "| pár | kontroll | beteg | kor (k / b / Δ) | nem (k / b) | BMI (k / b / Δ) |", "|---|---|---|---|---|---|"]
    for r in t.itertuples():
        L.append(f"| {r.par} | {r.kontroll} | {r.beteg} | {_f(r.kor_kontroll, 0)} / {_f(r.kor_beteg, 0)} / "
                 f"{_f(r.kor_kulonbseg, 0)} | {r.nem_kontroll} / {r.nem_beteg}{'' if r.nem_egyezik else ' ⚠'} | "
                 f"{_f(r.bmi_kontroll)} / {_f(r.bmi_beteg)} / {_f(r.bmi_kulonbseg)} |")
    L += ["", "## Csoportonként (a felvételes, teljes párok alanyai; `demografia_csoportonkent.csv`)", "",
          "| csoport | n | nő | kor medián [IQR] | BMI medián [IQR] | BDI medián [IQR] | HAM-D medián [IQR] |",
          "|---|---|---|---|---|---|---|"]
    for r in demo.itertuples():
        cells = [f"{_f(getattr(r, c + '_median'))} [{_f(getattr(r, c + '_q1'))}; {_f(getattr(r, c + '_q3'))}]"
                 for c in ("kor", "bmi", "bdi", "hamd")]
        L.append(f"| {r.csoport} | {r.n} | {r.no_n} | " + " | ".join(cells) + " |")
    b = demo[demo.csoport == "beteg"].iloc[0]
    L += ["", f"Betegek: gyógyszeres {int(b.gyogyszeres_igen)}, nem szed {int(b.gyogyszeres_nem)}, nincs adat "
              f"{int(b.gyogyszeres_nincs_adat)}; a diagnózisban szerepel a depresszió: {int(b.diagnozis_depresszio)}/{int(b.n)}."]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xlsx", type=Path, default=A.XLSX_FILE)
    ap.add_argument("--data", type=Path, default=io.DATA_DIR, help="adatgyökér (alap: data/ vagy MOZGAS_DATA)")
    ap.add_argument("--pairs", type=Path, default=io.PAIRS_FILE, help="a pairs.csv (ezt egészíti ki a par oszloppal)")
    ap.add_argument("--no-pairs-csv", action="store_true", help="a pairs.csv-t nem írja át")
    ap.add_argument("--out", type=Path, default=A.OUT_DIR)
    a = ap.parse_args(argv)

    sheets, comments = A.read_xlsx(a.xlsx), A.read_comments(a.xlsx)
    fp = folder_pairs(a.data)
    old = io.load_pairs(a.pairs)
    diff = {r["alany"] for r in old} ^ set(fp)
    moved = [r["alany"] for r in old if fp.get(r["alany"], r["pair_group"]) != r["pair_group"]]
    if diff or moved:
        sys.exit(f"HIBA: a pairs.csv és a mappaszerkezet eltér ({', '.join(sorted(diff | set(moved)))}); "
                 "előbb: py scripts/make_pairs.py")
    subj, issues = A.subject_table(sheets, fp.keys(), fp, comments)
    pairs = A.pair_table(sheets, fp.keys(), fp)
    match = A.matching_table(subj, pairs)
    msum = A.matching_summary(match)
    demo = A.group_demographics(subj, pairs)

    a.out.mkdir(parents=True, exist_ok=True)
    outs = {"alanyok.csv": subj, "alanyok_elteresek.csv": issues, "parok_1_1.csv": pairs,
            "hianyzo_parok.csv": pairs[pairs.felvetel != "teljes"], "par_illesztes.csv": match,
            "par_illesztes_osszesito.csv": msum, "demografia_csoportonkent.csv": demo}
    for name, df in outs.items():
        df.to_csv(a.out / name, index=False, encoding="utf-8")

    written = False
    if not a.no_pairs_csv:
        rows = A.pairs_csv_rows(pairs, old)
        with open(a.pairs, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=[io.PAR_COLUMN, "alany", "csoport", "pair_group"])
            w.writeheader()
            w.writerows(rows)
        # a régi párcsoport-beosztás változatlan, és a pár 1:1, a két tag egy mappában
        key = lambda rs: sorted((r["pair_group"], r["alany"], r["csoport"]) for r in rs)  # noqa: E731
        if key(io.load_pairs(a.pairs)) != key(old):
            sys.exit("HIBA: az új pairs.csv párcsoport-beosztása eltér a régitől")
        io.load_pairs_1to1(a.pairs)
        written = True
    (a.out / "alanyok_osszefoglalo.md").write_text(summary_md(subj, issues, pairs, match, msum, demo, written),
                                                   encoding="utf-8")

    n = pairs["felvetel"].value_counts()
    print(f"alanyok: {len(subj)} ({int(subj.felvetel.sum())} felvétellel); eltérések: "
          + ", ".join(f"{k} {v}" for k, v in issues["tipus"].value_counts().items()))
    print(f"párok a Párok lapon: {len(pairs)}; " + ", ".join(f"{k}: {v}" for k, v in n.items()))
    print("felvétel nélküli / hiányos párok: " + "; ".join(
        f"{r.par} ({r.felvetel}; hiányzik: {r.hianyzik})" for r in pairs[pairs.felvetel != "teljes"].itertuples()))
    print(f"pairs.csv: {'átírva (par, alany, csoport, pair_group)' if written else 'változatlan'}")
    print(f"kimenet: {a.out} (ÉRZÉKENY, nem verziókezelt)")
    return subj, issues, pairs, match, msum


if __name__ == "__main__":
    main()
