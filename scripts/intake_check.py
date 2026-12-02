"""Az új adatok átvétele a teljes tisztítás előtt -> outputs/intake/ (ábrák: outputs/figures/intake/).

- alany_feladat_matrix.csv (1 = megvan), alany_feladat_hossz.csv (a felvétel hossza [s]) és hőtérkép;
- feladat_ellenorzes.csv: felvételenként a próbák mérőszámai és eredménye (mozgas.intake.FELADAT_PROBAK);
  a fennakadt felvételekről egy-egy ábra (cam_t pálya, törzs-elfordulás, sebesség-hőtérkép). Senkit nem
  zárunk ki, csak listázunk;
- technikai_egyensuly.csv, technikai_eltelesek.csv: felbontás, fókusz, felvételhossz (és kamera-távolság)
  feladatonként, kontroll kontra beteg, jelzéssel;
- futasido_becsles.csv, futasido_meres.csv: a teljes tisztítás becsült ideje néhány felvétel mért idejéből
  (a mérés tisztított kimenete ideiglenes mappába kerül, majd törlődik);
- osszefoglalo.md: összesítő (alanyok, felvételek, párcsoportok csoportonként), eltérések, fennakadt felvételek.

Futtatás a projekt gyökeréből:
    py scripts/intake_check.py [--data "data"] [--pairs pairs.csv] [--out outputs/intake]
                               [--ido C101_3 DEP201_2 ...] [--no-figures]
"""
import argparse
import sys
import tempfile
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

matplotlib.use("Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mozgas import intake, io, pipeline, viz  # noqa: E402
from mozgas.config import RANDOM_SEED, CleanConfig  # noqa: E402
from mozgas.features import BRANCH_CONFIGS  # noqa: E402

TIMING_DEFAULT = []   # üres: néhány felvétel automatikusan, mindkét csoportból


def group_summary(inv, pairs):
    rows = []
    for grp in ("kontroll", "beteg"):
        x = inv[inv["csoport"] == grp]
        subj = [p["alany"] for p in pairs if p["csoport"] == grp]
        rows.append({"csoport": grp, "alanyok": len(subj), "felvetelek": len(x),
                     "parcsoportok": len({p["pair_group"] for p in pairs if p["csoport"] == grp}),
                     "video_perc": round(x["hossz_s"].sum() / 60, 1)})
    return pd.DataFrame(rows)


def md_table(df, floatfmt=".2f"):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        cells = [(f"{v:{floatfmt}}" if isinstance(v, float) and np.isfinite(v) else ("–" if isinstance(v, float) else str(v)))
                 for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=io.DATA_DIR, help="adatgyökér (alap: data/ vagy MOZGAS_DATA)")
    ap.add_argument("--pairs", type=Path, default=io.PAIRS_FILE)
    ap.add_argument("--out", type=Path, default=io.OUT_DIR / "intake")
    ap.add_argument("--ido", nargs="*", default=TIMING_DEFAULT, metavar="FELVÉTEL",
                    help="a futásidő-méréshez használt felvételek (üres: nincs mérés)")
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args(argv)
    np.random.seed(RANDOM_SEED)
    out = a.out
    out.mkdir(parents=True, exist_ok=True)

    # leltár és párcsoportok
    inv = pd.DataFrame([io.inventory_row(p, data_dir=a.data) for p in io.recording_files(a.data)],
                       columns=io.INVENTORY_COLUMNS)
    pairs = io.load_pairs(a.pairs)
    problems, warns = pipeline.check_inventory(inv, pairs, pipeline.load_run_config())
    anomalies = pd.DataFrame(io.inventory_anomalies(inv.to_dict("records")))
    known = inv[inv["nevminta_ok"].astype(bool)]
    summary = group_summary(known, pairs)
    summary.to_csv(out / "osszesito_csoportonkent.csv", index=False, encoding="utf-8")
    print(summary.to_string(index=False))

    # alany × feladat
    have, dur = intake.subject_task_matrix(inv, pairs)
    have.to_csv(out / "alany_feladat_matrix.csv", index=False, encoding="utf-8")
    dur.to_csv(out / "alany_feladat_hossz.csv", index=False, encoding="utf-8")
    if not a.no_figures:
        viz.plot_task_matrix(have, dur, show=False)

    # feladat-ellenőrzés
    def on_record(s, row):
        if not a.no_figures and row["megfelel"] is False:
            viz.plot_task_check(s, row, show=False)

    checks = intake.task_check_table(inv, a.data, on_record=on_record)
    checks = checks.merge(inv[["fajlnev", "kepmeret", "fokusz_median_px"]].assign(felvetel=lambda x: x["fajlnev"].str[:-4])
                          .drop(columns="fajlnev"), on="felvetel")
    checks.to_csv(out / "feladat_ellenorzes.csv", index=False, encoding="utf-8")
    failed = checks[checks["megfelel"] == False]          # noqa: E712 (NaN: nincs próba a feladatra)
    print(f"\nfeladat-ellenőrzés: {len(failed)} / {int(checks['megfelel'].notna().sum())} felvétel tér el")
    for r in failed.itertuples():
        print(f"  {r.felvetel:10s} {r.csoport:8s} {r.feladat}: {r.elteres}")

    # technikai egyensúly
    balance = intake.technical_balance(inv, checks)
    balance.to_csv(out / "technikai_egyensuly.csv", index=False, encoding="utf-8")
    flags = intake.technical_flags(inv, balance)
    flags.to_csv(out / "technikai_eltelesek.csv", index=False, encoding="utf-8")
    if not a.no_figures:
        viz.plot_technical_balance(checks, show=False)
    print("\ntechnikai eltérés (jelzés):")
    print(flags[flags["jelzes"]].to_string(index=False) if flags["jelzes"].any() else "  nincs")
    short = intake.short_recordings(checks)
    short.to_csv(out / "rovid_felvetelek.csv", index=False, encoding="utf-8")
    print(f"\nfeltűnően rövid felvétel: {', '.join(short['felvetel']) or 'nincs'}")

    # futásidő-becslés
    estimate_text, est = "", None
    if a.ido:
        configs = {b: CleanConfig.from_json(p) for b, p in BRANCH_CONFIGS.items()}
        with tempfile.TemporaryDirectory() as tmp:
            rec_t, ref_t, peak_mb = intake.time_cleaning(a.ido, configs, a.data, Path(tmp))
        rec_t.to_csv(out / "futasido_meres.csv", index=False, encoding="utf-8")
        ref_t.to_csv(out / "futasido_referencia.csv", index=False, encoding="utf-8")
        est, estimate_text = intake.estimate_cleaning(inv, rec_t, ref_t)
        est.to_csv(out / "futasido_becsles.csv", index=False, encoding="utf-8")
        estimate_text += f"; a mérés csúcs-RSS-e {peak_mb:.0f} MB"
        print("\nfutásidő:", estimate_text)

    write_summary(out / "osszefoglalo.md", a, inv, pairs, summary, have, anomalies, problems, warns, checks, failed,
                  flags, balance, est, estimate_text)
    print(f"\nmentve: {out}")
    return {"inventory": inv, "checks": checks, "flags": flags, "balance": balance, "estimate": est}


def write_summary(path, a, inv, pairs, summary, have, anomalies, problems, warns, checks, failed, flags, balance,
                  est, estimate_text):
    tasks = [c for c in intake.TASK_ORDER if c in have.columns]
    groups = io.pair_groups(pairs)
    lines = ["# Az új adatok átvétele", "", f"- adatgyökér: `{a.data}`", f"- párcsoportok: `{a.pairs}`", "",
             "## Összesítő csoportonként", ""]
    lines += md_table(summary, ".1f")
    lines += ["", f"Párcsoportok: {len(groups)} ({', '.join(g['pair_group'] for g in groups)}); teljes (kontroll és "
                  f"beteg is): {len(io.complete_pair_groups(pairs))}.", ""]
    odd = [g for g in groups if (len(g["kontroll"]), len(g["beteg"])) != (1, 1)]
    lines += [f"- {g['pair_group']}: kontroll {', '.join(g['kontroll']) or '–'}; beteg {', '.join(g['beteg']) or '–'}"
              for g in odd]
    lines += ["", "## Leltár", "",
              f"- {len(inv)} felvétel; FPS forrása: " + ", ".join(f"{k}: {v}" for k, v in
                                                                  inv["fps_forras"].value_counts().items()),
              "- képméret: " + ", ".join(f"{k}: {v}" for k, v in inv["kepmeret"].value_counts().items()),
              "- eltérések (ismeretlen fájlnév-minta, több személy, nem folytonos frame_idx, NaN, valid = False):"]
    lines += [f"  - {r.utvonal}: {r.tipus} ({r.reszlet})" for r in anomalies.itertuples()] or ["  - nincs"]
    lines += ["- a futtató (pipeline.check_inventory) leállító problémái:"]
    lines += [f"  - {p}" for p in problems] or ["  - nincs"]
    lines += ["- figyelmeztetések:"] + ([f"  - {w}" for w in warns] or ["  - nincs"])
    lines += ["", "## Alany × feladat", "", "Felvételek feladatonként: "
              + ", ".join(f"{t}: {int(have[t].sum())}" for t in tasks) + ".", ""]
    by_subj = have.set_index("alany")
    lines += ["Hiányzó feladatok (a sitting nélkül):", ""]
    for s, r in by_subj.iterrows():
        miss = [t for t in tasks if t != "sitting" and r[t] == 0]
        if miss:
            lines.append(f"- {r['pair_group']} {s}: {', '.join(miss)}")
    lines += ["", "## Feladat-ellenőrzés", "",
              "Próbák (mozgas.intake.FELADAT_PROBAK; nyers becslés, cam_t 2 Hz, testpontok 5 képkockás medián + 2 Hz):", ""]
    for t, probes in intake.FELADAT_PROBAK.items():
        lines.append(f"- {t}.: " + "; ".join(f"{label}: `{col}` {op} {thr:g}" for col, op, thr, label in probes))
    n_eval = int(checks["megfelel"].notna().sum())
    lines += ["", f"Eltérő felvétel: **{len(failed)} / {n_eval}** (nem zártuk ki őket; ábra: "
                  "`outputs/figures/intake/feladat_ellenorzes_<felvétel>.png`).", ""]
    lines += md_table(failed[["felvetel", "pair_group", "csoport", "feladat", "elteres"]])
    per_task = checks.groupby("feladat").agg(felvetelek=("felvetel", "size"),
                                             elter=("megfelel", lambda s: int((s == False).sum())))  # noqa: E712
    lines += ["", "Feladatonként (eltérő / összes): " + ", ".join(f"{t}: {r.elter} / {r.felvetelek}"
                                                               for t, r in per_task.iterrows()) + ".", ""]
    lines += ["## Technikai egyensúly (kontroll kontra beteg)", ""]
    show = balance[["feladat", "csoport", "felvetelek", "alanyok", "db_1280x720", "db_1920x1080", "fokusz_median_px",
                    "hossz_median_s", "hossz_p25_s", "hossz_p75_s", "kamera_z_median_m"]]
    lines += md_table(show, ".1f")
    lines += ["", f"Jelzés (a 1920x1080-as arány különbsége ≥ {intake.MAX_RES_SHARE_DIFF:g}; "
                  f"a medián hossz aránya {intake.DURATION_RATIO[0]:g}–{intake.DURATION_RATIO[1]:g}-en kívül, vagy "
                  f"Mann–Whitney p < {intake.DURATION_P:g} alanyszinten; a medián kamera-távolság különbsége ≥ "
                  f"{intake.MAX_DIST_DIFF_M:g} m):", ""]
    lines += md_table(flags.assign(jelzes=flags["jelzes"].map({True: "**igen**", False: "nem"})), ".3g")
    short = intake.short_recordings(checks)
    lines += ["", f"### Feltűnően rövid felvételek (a feladat medián hosszának {intake.SHORT_FRACTION:g}-szeresénél "
                  "rövidebb; csonka felvétel gyanúja)", ""]
    lines += md_table(short, ".1f") if len(short) else ["nincs"]
    t1, t5 = checks[checks["feladat"] == "1"], checks[checks["feladat"] == "5"]
    rest = checks[checks["feladat"].isin(["1", "2", "3", "4"])]
    lines += ["", "## Megfigyelések", "",
              f"- 1. feladat: a törzs elfordulásának tartománya {t1['torzs_fordulas_fok'].min():.0f}–"
              f"{t1['torzs_fordulas_fok'].max():.0f}° (minden felvételen): az alanyok T-pose-ban egy teljes kört "
              "fordulnak. A megerősített leírás (T-pose és karmozgatás) ezt nem említi.",
              f"- 5. feladat: a kamera közelebb van (a felvételek medián kamera-távolsága "
              f"{t5['kamera_z_median_m'].median():.1f} m, az 1–4. feladatban {rest['kamera_z_median_m'].median():.1f} m), "
              f"a törzs medián tájolása {t5['tajolas_median_fok'].median():.0f}° (0 = szemből; az 1–4. feladatban "
              f"{rest['tajolas_median_fok'].median():.0f}°), és a felvételek "
              f"{int((t5['megfelel'] == False).sum())} / {len(t5)}-a nem „kevés mozgás”. Oldalnézetben a "   # noqa: E712
              "mélységbecslés zajosabb, ezért a látszólagos helyváltoztatás részben becslési zaj lehet; a karok "
              "mozgása (sebesség-hőtérkép) viszont valódi aktivitásra utal.",
              ]
    dist = rest.groupby(["alany", "csoport"])["kamera_z_median_m"].mean().reset_index()
    dk, db = (dist.loc[dist["csoport"] == g, "kamera_z_median_m"] for g in ("kontroll", "beteg"))
    lines.append(f"- Kamera-távolság az 1–4. feladatban (alanyonként átlagolva): kontroll {dk.median():.2f} m, beteg "
                 f"{db.median():.2f} m (Mann–Whitney p = {mannwhitneyu(db, dk).pvalue:.2g}); a jelzési küszöb alatt. "
                 "A cam_t mélysége a becsült testmérettől is függ (kalibrálatlan kamera).")
    if est is not None:
        lines += ["", "## Futásidő-becslés (teljes tisztítás)", "", estimate_text + ".", ""]
        lines += md_table(est, ".3g")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    main()
