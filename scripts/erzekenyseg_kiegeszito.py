"""Kiegészítő érzékenységvizsgálatok a fő eredményekre (leíró; mozgas/erzekenyseg.py).

Változatok: alap (ellenőrzés), S1 (a régi 1280×720-as felvételek nélkül), S2a / S2b (szigorúbb kizárás: 60% / 70%),
S2c (lazább: K1 és K3 nélkül), S3 (csak az 1–4. feladat), S4 (a feladat-ellenőrzésen fennakadt felvételek nélkül).

Elemzések (mindegyik a meglévő kódon, változatlan beállításokkal):
    bias      – a becslő-ellenőrzés teljes statisztikája (bias.qc_statistics; 1000 permutáció)
    stats     – a terv statisztikája (10 elsődleges + 3 másodlagos jellemző, É1–É4, É6)
    mlA       – a terv A modellje és az A3 (L2 logisztikus regresszió, 1000 permutáció, csak-minőség alap)
    mlB       – a kiegészítő gépi tanulás B elemzése 1–5., illetve 1–4. feladattal (logreg)
    kamera    – a kamera dőlése a két csoportban (az olvasati szabály)
    korr      – a terv statisztikája és A modellje a talajhoz igazított jellemzőkkel (a változat szögeivel)
    vegtag    – a végtagjellemzők listája és gépi tanulása ((a), (b); logreg)
    nn        – a neurális hálók alanyszintű AUC-ja a mentett ablak-valószínűségekből (újratanítás nélkül)

Kimenet: outputs/erzekenyseg/ (reszek/: elemzés × változat; osszesito_*.csv; futas_adatai.json). A kész részeket
nem számolja újra (--ujra: mégis). Futtatás a projekt gyökeréből:
    py scripts/erzekenyseg_kiegeszito.py --jobs 15
    py scripts/erzekenyseg_kiegeszito.py --elemzesek stats,kamera --valtozatok alap,S1 --n-perm 0   # gyors
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from mozgas import bias, kamera, ml, osszevetes  # noqa: E402
from mozgas import erzekenyseg as E  # noqa: E402

PLAN = {"bias": ("alap", "S1", "S2a", "S2b", "S3", "S4"),
        "stats": ("alap", "S1", "S2a", "S2b", "S2c", "S4"),
        "mlA": ("alap", "S1", "S2a", "S2b", "S2c", "S4"),
        "mlB": ("alap", "S3"),
        "kamera": ("alap", "S1", "S2a", "S2b", "S4"),
        "korr": ("alap", "S1", "S2a", "S2b", "S2c", "S4"),
        "vegtag": ("alap", "S1", "S2a", "S2b", "S2c", "S4"),
        "nn": ("alap", "S1", "S2a", "S2b", "S4")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=E.OUT_DIR)
    ap.add_argument("--elemzesek", default=",".join(PLAN))
    ap.add_argument("--valtozatok", default="", help="csak ezek a változatok (vesszővel; alap: a terv szerint mind)")
    ap.add_argument("--n-perm", type=int, default=ml.N_PERM)
    ap.add_argument("--jobs", type=int, default=bias.N_JOBS)
    ap.add_argument("--ujra", action="store_true", help="a kész részeket is újraszámolja")
    ap.add_argument("--tabla", action="store_true", help="csak az összesítés a kész részekből (osszesito.*)")
    a = ap.parse_args(argv)
    parts = a.out / "reszek"
    if a.tabla:
        long, fig = E.summary_rows(parts)
        long.to_csv(a.out / "osszesito.csv", index=False, encoding="utf-8")
        fig.to_csv(a.out / "osszesito_abra.csv", index=False, encoding="utf-8")
        head = ["# Kiegészítő érzékenységvizsgálat: melyik eredmény marad meg (leíró)", "",
                "*Generált tábla (`py scripts/erzekenyseg_kiegeszito.py --tabla`); a számok: `outputs/erzekenyseg/"
                "osszesito.csv` (`ertek` oszlop), a részek: `outputs/erzekenyseg/reszek/`. Ez a tábla "
                "csak azt mutatja, mennyire függ az adatok kiválasztásától.*", "",
                "Változatok:", ""] + [f"- {v}" for k, v in E.VARIANTS.items() if k != "alap"] + [
                "", "Jelek: ✓ = a közölt kategória megmarad; ✗ = más kategória; ○ = nem értékelhető (kevés párcsoport); "
                "– = a változat erre az elemzésre nem vonatkozik vagy nem futott.", ""]
        (a.out / "osszesito_tabla.md").write_text("\n".join(head) + E.summary_markdown(long) + "\n", encoding="utf-8")
        print(E.summary_markdown(long))
        return
    parts.mkdir(parents=True, exist_ok=True)
    cache = a.out / "_cache"
    D = E.load_inputs()
    only = {v.strip() for v in a.valtozatok.split(",") if v.strip()}
    t_all = time.perf_counter()
    log = lambda s: print(s, flush=True)   # noqa: E731
    for an in [x.strip() for x in a.elemzesek.split(",") if x.strip()]:
        for key in PLAN[an]:
            if only and key not in only:
                continue
            path = parts / f"{an}__{key}.csv"
            if path.exists() and not a.ujra:
                log(f"[{an} / {key}] kész, kihagyva")
                continue
            spec = E.variant_spec(key, D)
            t0 = time.perf_counter()
            log(f"[{an} / {key}] {spec['leiras']}: alany {sorted(spec['alanyok'])}, felvétel {len(spec['felvetelek'])}, "
                f"feladat {sorted(spec['feladatok'])}, K1 {spec['k1']}, K3 {spec['k3']}")
            feat, tech, qct = E.apply(D["feat"], spec), E.apply(D["tech"], spec), E.apply(D["qc"], spec)
            # a csak-minőség alap ablakai: alany- és feladat-elhagyásnál szűrve, felvétel-elhagyásnál változatlan
            win_ml = E.apply(D["win"], spec, recordings=False)
            with E.k1_threshold(spec["k1"]):
                if an == "bias":
                    stat, row = E.run_bias(E.apply(D["win"], spec), a.n_perm, a.jobs)
                    sub = a.out / "bias" / key
                    sub.mkdir(parents=True, exist_ok=True)
                    for k, df in stat.items():
                        df.to_csv(sub / f"{k}.csv", index=False, encoding="utf-8")
                    out = pd.DataFrame([row])
                elif an == "stats":
                    res, bal = E.run_stats(feat, tech, qct)
                    bal.to_csv(parts / f"stats_egyensuly__{key}.csv", index=False, encoding="utf-8")
                    out = res
                elif an == "mlA":
                    out = pd.DataFrame(E.run_ml_a(feat, tech, qct, win_ml, a.n_perm, a.jobs, cache))
                elif an == "mlB":
                    tasks = E.TASKS_14 if key == "S3" else ml.TASKS_ALL
                    out = pd.DataFrame(E.run_ml_b(feat, tech, qct, win_ml, tasks, a.n_perm, a.jobs, cache))
                elif an == "kamera":
                    subj = kamera.subject_table(E.apply(D["recs"], spec))
                    subj.to_csv(parts / f"kamera_alany__{key}.csv", index=False, encoding="utf-8")
                    out = E.camera_group(subj, drop_subjects=spec["alanyok"])
                    ch = E.changed_angles(subj, D["subj0"])
                    out["valtozott_szogu_alany"] = len(ch)
                    out["legnagyobb_szogvaltozas_fok"] = float(ch.max()) if len(ch) else 0.0
                elif an == "korr":
                    subj = kamera.subject_table(E.apply(D["recs"], spec))
                    fk, info = E.corrected_features(D, subj, spec, log)
                    res, _ = E.run_stats(fk, tech, qct)
                    res = res[res["mutato"].isin(E.SUSPECT_TASK)]
                    ml_rows = E.run_ml_a(fk, tech, qct, win_ml, a.n_perm, a.jobs, cache, with_a3=False)
                    res = res.assign(**{f"info_{k}": v for k, v in info.items()})
                    pd.DataFrame(ml_rows).assign(**{f"info_{k}": v for k, v in info.items()}).to_csv(
                        parts / f"korr_ml__{key}.csv", index=False, encoding="utf-8")
                    out = res
                elif an == "vegtag":
                    res, stat, ml_rows = E.run_vegtag(E.apply(D["vfeat"], spec), feat, tech, qct, win_ml, a.n_perm,
                                                      a.jobs, cache)
                    res.to_csv(parts / f"vegtag_lista__{key}.csv", index=False, encoding="utf-8")
                    out = pd.DataFrame(ml_rows).assign(**stat)
                elif an == "nn":
                    out = pd.DataFrame(E.nn_subset(spec["felvetelek"], spec["alanyok"]))
                else:
                    raise SystemExit(f"ismeretlen elemzés: {an}")
            out.insert(0, "valtozat", key)
            out.to_csv(path, index=False, encoding="utf-8")
            log(f"[{an} / {key}] kész ({time.perf_counter() - t0:.0f} s)")
    meta = osszevetes.run_metadata(elemzes="kiegészítő érzékenységvizsgálat (leíró)",
                                   n_perm=a.n_perm, jobs=a.jobs, valtozatok=E.VARIANTS,
                                   futasido_perc=round((time.perf_counter() - t_all) / 60, 1))
    E.write_json(a.out / "futas_adatai.json", meta)
    log(f"kész: {a.out} ({(time.perf_counter() - t_all) / 60:.1f} perc)")


if __name__ == "__main__":
    main()
