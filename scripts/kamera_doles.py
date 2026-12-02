"""A kamera dőlésének ellenőrzése (mozgas/kamera.py) -> outputs/kamera/


Lépések (külön-külön futtathatók; a sorrend kötött, mert a becslés csoportcímke nélkül készül):
    becsles     1. a dőlés becslése felvételenként és alanyonként, három módszerrel, CSOPORTCÍMKE NÉLKÜL
                   -> doles_felvetel.csv, doles_alany.csv, modszerek_egyezese.csv, felbontas.csv, abrak/modszerek.png
    csoport     2. a becsült dőlés a két csoportban, párcsoportonként, és az összefüggése a testtartás-jellemzőkkel
                   -> csoport_doles.csv, parcsoport_doles.csv, doles_vs_testtartas.csv, doles_modell.csv,
                      alany_doles_csoporttal.csv, abrak/csoport_doles.png, abrak/doles_vs_eloredoles.png
    korrekcio   3. a jellemzők újraszámolása a talajhoz igazított koordinátákban, változatonként (talaj, test)
                   -> features_korrigalt_<v>.csv (csak a 4 gyanús jellemző cserélve), features_korrigalt_mind_<v>.csv
                      (minden kinematikai jellemző), finom_ag_korrigalt_<v>.csv (az É5-höz), jellemzo_valtozas.csv,
                      forgatas_ellenorzes.csv
    forgatas    4. a finom ág mentett tisztított adata a talajhoz igazítva (a neurális háló bemenete)
                   -> clean_finom_<v>/
    tabla       5. az eredeti és a korrigált eredmények egy táblában (a stats_<v>/ és az nn_<v>/ mappákból)
                   -> eredeti_vs_korrigalt.csv, eredeti_vs_korrigalt_ml.csv, eredeti_vs_korrigalt.md
A statisztika és a terv A modellje a korrigált táblával a scripts/csoport_osszevetes.py-val fut (változatlan kód):
    py scripts/csoport_osszevetes.py --features outputs/kamera/features_korrigalt_talaj.csv --finom-ag outputs/kamera/finom_ag_korrigalt_talaj.csv --modellek logreg --jobs 15 --out outputs/kamera/stats_talaj
A neurális háló:
    py scripts/neuralis_halo.py --clean-dir outputs/kamera/clean_finom_talaj --out outputs/kamera/nn_talaj

Futtatás a projekt gyökeréből:
    py scripts/kamera_doles.py becsles
    py scripts/kamera_doles.py csoport
    py scripts/kamera_doles.py korrekcio
    py scripts/kamera_doles.py forgatas
    py scripts/kamera_doles.py tabla
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from mozgas import bias, io, kamera, ml, osszevetes  # noqa: E402

OUT = io.OUT_DIR / "kamera"
PARAMS = ("GROUND_TASKS", "PATH_TASKS", "LEAN_TASKS", "LEAN_AUX_TASKS", "CORRECT_TASKS", "FOOT_POINTS", "STANCE_SPEED",
          "RANSAC_ITER", "RANSAC_TOL", "MIN_STANCE_FRAMES", "MIN_INLIER", "CELL_M", "MIN_CELL_POINTS", "MIN_CELLS",
          "MIN_Z_RANGE", "MIN_X_RANGE", "MAX_SE_DEG", "BLOCK_S", "N_BOOT", "HUBER_K", "MIN_DIR_SD", "MIN_LEAN_S",
          "DIFF_FLAG_DEG", "SUBJECT_SOURCES", "MIN_CALIB", "VARIANTS")
# a 2. lépés mutatói (alanyszint) és a 4 gyanús jellemző az elsődleges feladatában
TILT_METRICS = {"korr_bolintas_fok": "bólintás, talaj-változat (a korrekció fő szöge) [°]",
                "korrc_bolintas_fok": "bólintás, test-változat [°]",
                "a_bolintas_fok": "bólintás, a) talajsík [°]", "b_bolintas_fok": "bólintás, b) csípőpálya [°]",
                "c_bolintas_fok": "bólintás, c) dőlés–tájolás [°]",
                "korr_oldaldoles_fok": "oldaldőlés, a korrekció szöge [°]",
                "a_oldaldoles_fok": "oldaldőlés, a) talajsík [°]", "b_oldaldoles_fok": "oldaldőlés, b) csípőpálya [°]",
                "c_oldaldoles_fok": "oldaldőlés, c) dőlés–tájolás [°]",
                "korr_oldaldoles_abs_fok": "|oldaldőlés|, a korrekció szöge [°]",
                "kamera_magassag_m": "a kamera magassága a talaj fölött [m]",
                # leíró: a keretezés
                "csipo_sugar_fok": "a csípő látósugara az optikai tengely alatt, 1–4. feladat mediánja [°] (nem előre rögzített)",
                "csipo_z_m": "a csípő becsült távolsága, 1–4. feladat mediánja [m] (nem előre rögzített)"}
PRIMARY_TILT = ("korr_bolintas_fok", "c_bolintas_fok")       # az olvasati szabály mutatói
SUSPECT_TASK = {"torzs_elore_fok | törzs": "3", "fej_elore_fok | fej": "3", "torzs_oldal_szoras_fok | törzs": "2",
                "vall_aszimmetria_szoras_cm | törzs": "2"}
NOTE = "Ellenőrzés; az elsődleges eredmények változatlanok."


def read(path):
    return pd.read_csv(path, dtype={"feladat": str, "par": str})


def write_meta(out, step, **extra):
    meta = osszevetes.run_metadata(elemzes=f"kameradőlés-ellenőrzés ({step})",
                                   parameterek={k: getattr(kamera, k) for k in PARAMS}, **extra)
    (out / f"futas_adatai_{step}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=list),
                                                   encoding="utf-8")


def suspect_pairs():
    return [tuple(s.split(" | ")) for s in ml.CAMERA_SUSPECT]


# ------------------------------------------------------------------ 1. becslés (csoportcímke nélkül)
def step_becsles(a):
    recs = kamera.recording_table(data_dir=a.data)
    subj = kamera.subject_table(recs)
    agree = kamera.method_agreement(subj)
    a.out.mkdir(parents=True, exist_ok=True)
    recs.to_csv(a.out / "doles_felvetel.csv", index=False, encoding="utf-8")
    subj.to_csv(a.out / "doles_alany.csv", index=False, encoding="utf-8")
    agree.to_csv(a.out / "modszerek_egyezese.csv", index=False, encoding="utf-8")
    res = recs.groupby("felbontas").agg(felvetel=("felvetel", "size"), alany=("alany", "nunique"),
                                        a_bolintas=("a_bolintas_fok", "median"), b_bolintas=("b_bolintas_fok", "median"),
                                        c_bolintas=("c_bolintas_fok", "median"),
                                        kamera_magassag_m=("a_kamera_magassag_m", "median")).reset_index()
    res.to_csv(a.out / "felbontas.csv", index=False, encoding="utf-8")
    write_meta(a.out, "becsles")
    print(f"{len(recs)} felvétel, {len(subj)} alany -> {a.out}")
    for m in kamera.METHODS:
        for ang in kamera.ANGLES:
            print(f"  {m}) {ang}: megbízható alany {int(subj[f'{m}_{ang}_fok'].notna().sum())}/{len(subj)}")
    for ang in kamera.ANGLES:
        print(f"  a korrekció forrása ({ang}):", subj[f"korr_{ang}_forras"].value_counts().to_dict(),
              "| eltérést jelölt alany:", int((subj[f"elter_{ang}"].fillna("") != "").sum()))
    print(agree.round(2).to_string(index=False))
    if not a.no_figures:
        figure_methods(subj, a.out / "abrak" / "modszerek.png")


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def figure_methods(subj, path):
    plt = _plt()
    pairs = (("a", "b"), ("a", "c"), ("b", "c"))
    names = {"a": "a) talajsík (4. feladat)", "b": "b) csípőpálya (4. feladat)", "c": "c) dőlés–tájolás (2. feladat)"}
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for i, ang in enumerate(kamera.ANGLES):
        for j, (p, q) in enumerate(pairs):
            ax = axes[i, j]
            x, y = subj[f"{p}_{ang}_fok"], subj[f"{q}_{ang}_fok"]
            ax.scatter(x, y, s=22, color="0.25")
            lim = np.nanmax(np.abs(np.r_[x, y, 1.0])) * 1.1
            ax.plot([-lim, lim], [-lim, lim], color="0.6", lw=1, ls="--")
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_xlabel(f"{names[p]} [°]")
            ax.set_ylabel(f"{names[q]} [°]")
            ax.set_title({"bolintas": "bólintás", "oldaldoles": "oldaldőlés"}[ang])
            ax.grid(alpha=0.3)
    fig.suptitle("A kamera dőlésének három becslése alanyonként (csoportbontás nélkül)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------ 2. a dőlés csoportonként
def subject_frame(a):
    """Az alanyszintű dőléstábla a pár- és csoportcímkével és a 4 gyanús jellemző eredeti értékével (elsődleges
    feladat, kinematikai ág, a features.csv-ből)."""
    subj = read(a.out / "doles_alany.csv")
    subj["korr_oldaldoles_abs_fok"] = subj["korr_oldaldoles_fok"].abs()
    recs = read(a.out / "doles_felvetel.csv")
    subj = subj.merge(recs.groupby("alany")[["csipo_sugar_fok", "csipo_z_m"]].median().reset_index(), on="alany", how="left")
    pairs = pd.DataFrame(io.load_pairs()).rename(columns={"pair_group": "par"})
    pairs["par"] = pairs["par"].astype(str)
    d = pairs.merge(subj, on="alany", how="left")
    feat = read(a.features)
    feat = feat[feat["ag"] == "kinematikai"]
    for mutato, task in SUSPECT_TASK.items():
        j, part = mutato.split(" | ")
        f = feat[(feat["jellemzo"] == j) & (feat["izuletcsoport"] == part) & (feat["feladat"] == task)]
        d = d.merge(f.groupby("alany")["ertek"].median().rename(mutato).reset_index(), on="alany", how="left")
    return d


def ols(y, X, names):
    """Legkisebb négyzetek t-próbával: sorok (tag, becslés, SE, p); + n és R²."""
    m = np.isfinite(y) & np.isfinite(X).all(axis=1)
    y, X = y[m], X[m]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    dof = len(y) - X.shape[1]
    cov = np.linalg.inv(X.T @ X) * (res @ res / dof)
    se = np.sqrt(np.diag(cov))
    p = 2 * stats.t.sf(np.abs(beta / se), dof)
    r2 = 1 - res @ res / np.sum((y - y.mean()) ** 2)
    return [{"tag": n, "becsles": b, "se": s, "p": pp, "n": len(y), "r2": r2} for n, b, s, pp in zip(names, beta, se, p)]


def step_csoport(a):
    d = subject_frame(a)
    complete = set(io.complete_pair_groups(io.load_pairs()))
    rows = []
    for m, label in TILT_METRICS.items():
        row = {"mutato": m, "leiras": label}
        for g in ("kontroll", "beteg"):
            x = d.loc[d["csoport"] == g, m].dropna()
            row.update({f"{g}_n": len(x), f"{g}_median": x.median(), f"{g}_atlag": x.mean(), f"{g}_szoras": x.std()})
        try:
            r = bias.paired_comparison(d[d["par"].isin(complete)][["par", "alany", "csoport", m]], [m],
                                       n_boot=a.n_boot).iloc[0].to_dict()
            row.update({k: v for k, v in r.items() if k not in ("mutato", "alternativa")})
            row["hiba"] = ""
        except ValueError as e:
            row["hiba"] = str(e)
        row["olvasati_szabaly"] = m in PRIMARY_TILT
        rows.append(row)
    grp = pd.DataFrame(rows)
    grp.to_csv(a.out / "csoport_doles.csv", index=False, encoding="utf-8")

    cols = ["korr_bolintas_fok", "korrc_bolintas_fok", "korr_oldaldoles_fok", "kamera_magassag_m"]
    pg = d.groupby(["par", "csoport"])[cols].mean().unstack("csoport")
    pg.columns = [f"{c}__{g}" for c, g in pg.columns]
    for c in cols:
        if f"{c}__beteg" in pg and f"{c}__kontroll" in pg:
            pg[f"{c}__kulonbseg"] = pg[f"{c}__beteg"] - pg[f"{c}__kontroll"]
    n = d.groupby(["par", "csoport"])["alany"].count().unstack("csoport").add_prefix("n_")
    pg = n.join(pg).reset_index()
    pg = pg.loc[sorted(pg.index, key=lambda i: io.natural_key(pg.loc[i, "par"]))]
    pg.to_csv(a.out / "parcsoport_doles.csv", index=False, encoding="utf-8")

    # összefüggés a 4 gyanús jellemzővel: Spearman (mind, csoporton belül) és modell: jellemző ~ csoport + dőlés
    cor, mod = [], []
    sick = (d["csoport"] == "beteg").to_numpy(float)
    both = np.isfinite(d[["korr_bolintas_fok", "korrc_bolintas_fok"]].to_numpy(float)).all(axis=1)
    for mutato in SUSPECT_TASK:
        for m in ("korr_bolintas_fok", "korrc_bolintas_fok", "a_bolintas_fok", "b_bolintas_fok", "c_bolintas_fok",
                  "korr_oldaldoles_abs_fok", "kamera_magassag_m"):
            row = {"jellemzo": mutato, "feladat": SUSPECT_TASK[mutato], "doles": m}
            for key, sel in (("mind", np.ones(len(d), bool)), ("kontroll", (d["csoport"] == "kontroll").to_numpy()),
                             ("beteg", (d["csoport"] == "beteg").to_numpy())):
                x = d.loc[sel, [m, mutato]].dropna()
                rho, p = stats.spearmanr(x[m], x[mutato]) if len(x) >= 5 else (np.nan, np.nan)
                row.update({f"n_{key}": len(x), f"rho_{key}": rho, f"p_{key}": p})
            cor.append(row)
        y = np.where(both, d[mutato].to_numpy(float), np.nan)
        one = np.ones(len(d))
        for m in (None, "korr_bolintas_fok", "korrc_bolintas_fok"):
            if m is None:
                X, names = np.c_[one, sick], ["tengelymetszet", "csoport (beteg − kontroll)"]
            else:
                X = np.c_[one, sick, d[m].to_numpy(float)]
                names = ["tengelymetszet", "csoport (beteg − kontroll)", "dőlés [1/°]"]
            for r in ols(y, X, names):
                mod.append({"jellemzo": mutato, "feladat": SUSPECT_TASK[mutato],
                            "modell": "csoport" if m is None else f"csoport + {m}", **r})
    cor, mod = pd.DataFrame(cor), pd.DataFrame(mod)
    cor.to_csv(a.out / "doles_vs_testtartas.csv", index=False, encoding="utf-8")
    mod.to_csv(a.out / "doles_modell.csv", index=False, encoding="utf-8")
    d.drop(columns=[c for c in d if c.endswith("_n")]).to_csv(a.out / "alany_doles_csoporttal.csv", index=False,
                                                              encoding="utf-8")
    write_meta(a.out, "csoport", n_boot=a.n_boot)
    show = ["mutato", "kontroll_n", "beteg_n", "kontroll_median", "beteg_median", "n_par", "kulonbseg_median",
            "beteg_nagyobb_par", "wilcoxon_p", "cliff_delta", "cliff_also", "cliff_felso"]
    print(NOTE)
    print(grp[[c for c in show if c in grp]].round(3).to_string(index=False))
    print(cor[["jellemzo", "doles", "n_mind", "rho_mind", "p_mind", "rho_kontroll", "rho_beteg"]].round(2).to_string(index=False))
    print(mod.round(3).to_string(index=False))
    if not a.no_figures:
        figure_groups(d, grp, a.out / "abrak")


def figure_groups(d, grp, fig_dir):
    plt = _plt()
    fig_dir.mkdir(parents=True, exist_ok=True)
    col = {"kontroll": "#1f77b4", "beteg": "#d62728"}
    show = ["korr_bolintas_fok", "c_bolintas_fok", "b_bolintas_fok", "korr_oldaldoles_fok", "kamera_magassag_m"]
    fig, axes = plt.subplots(1, len(show), figsize=(3.6 * len(show), 4.8))
    rng = np.random.default_rng(0)
    for ax, m in zip(axes, show):
        w = d.groupby(["par", "csoport"])[m].mean().unstack("csoport")
        for _, r in w.dropna().iterrows():
            ax.plot([0, 1], [r["kontroll"], r["beteg"]], color="0.8", lw=0.8, zorder=1)
        for i, g in enumerate(("kontroll", "beteg")):
            x = d.loc[d["csoport"] == g, m].dropna()
            ax.scatter(i + rng.uniform(-0.07, 0.07, len(x)), x, s=24, color=col[g], zorder=2)
            ax.plot([i - 0.2, i + 0.2], [x.median()] * 2, color="k", lw=2, zorder=3)
        r = grp[grp["mutato"] == m].iloc[0]
        ax.set_xticks([0, 1], ["kontroll", "beteg"])
        ax.set_title(f"{TILT_METRICS[m]}\nδ = {r.get('cliff_delta', np.nan):+.2f}, p = {r.get('wilcoxon_p', np.nan):.3f}",
                     fontsize=8)
        ax.grid(alpha=0.3, axis="y")
    fig.suptitle("A kamera becsült dőlése a két csoportban; szürke vonal: párcsoport, fekete: medián",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / "csoport_doles.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for i, mutato in enumerate(("torzs_elore_fok | törzs", "fej_elore_fok | fej")):
        for j, m in enumerate(("korr_bolintas_fok", "korrc_bolintas_fok")):
            ax = axes[i, j]
            for g in ("kontroll", "beteg"):
                x = d[d["csoport"] == g]
                ax.scatter(x[m], x[mutato], s=26, color=col[g], label=g)
            lo, hi = np.nanmin(d[m]), np.nanmax(d[m])
            off = np.nanmedian(d[mutato] - d[m])
            ax.plot([lo, hi], [lo + off, hi + off], color="0.5", ls="--", lw=1, label="1 : 1 meredekség")
            ax.set_xlabel(TILT_METRICS[m])
            ax.set_ylabel(f"{mutato.split(' | ')[0]} a 3. feladatban [°] (eredeti)")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
    fig.suptitle("Az előre dőlés és a kamera becsült bólintása alanyonként")
    fig.tight_layout()
    fig.savefig(fig_dir / "doles_vs_eloredoles.png", dpi=130)
    plt.close(fig)


# ------------------------------------------------------------------ 3. korrekció
def step_korrekcio(a):
    subj = read(a.out / "doles_alany.csv")
    feat = read(a.features)
    sets = {v: kamera.subject_rotations(subj, v) for v in kamera.VARIANTS}
    sets["azonos"] = {}                                          # forgatás nélkül: a features.csv-t kell visszaadnia
    tables = kamera.corrected_features(sets, data_dir=a.data)
    key = ["felvetel", "jellemzo", "izuletcsoport"]
    # ellenőrzés: forgatás nélkül a jellemzők (a saját águkon) egyeznek a features.csv-vel
    same = tables.pop("azonos")
    k = same.merge(feat, on=key + ["ag"], suffixes=("_uj", "_regi"))
    diff = (k["ertek_uj"] - k["ertek_regi"]).abs()
    check = pd.DataFrame([{"sorok": len(k), "legnagyobb_elteres": float(diff.max()),
                           "eltero_sor_1e-9": int((diff > 1e-9).sum()),
                           "nan_egyezik": bool((k["ertek_uj"].isna() == k["ertek_regi"].isna()).all())}])
    check.to_csv(a.out / "forgatas_ellenorzes.csv", index=False, encoding="utf-8")
    print("forgatás nélkül vs features.csv:", check.iloc[0].to_dict())
    if check["eltero_sor_1e-9"].iloc[0] or not check["nan_egyezik"].iloc[0]:
        raise SystemExit("a forgatás nélküli újraszámolás nem adja vissza a features.csv-t; a korrekció nem készül el")
    branch = read(a.finom_ag) if a.finom_ag.exists() else None
    change = []
    for v, t in tables.items():
        own = t.merge(feat[key + ["ag"]].drop_duplicates(), on=key + ["ag"])       # csak a jellemző saját ága
        f4, n4 = kamera.replace_features(feat, own, suspect_pairs(), "kinematikai")
        fall, nall = kamera.replace_features(feat, own, None, "kinematikai")
        f4.to_csv(a.out / f"features_korrigalt_{v}.csv", index=False, encoding="utf-8")
        fall.to_csv(a.out / f"features_korrigalt_mind_{v}.csv", index=False, encoding="utf-8")
        nb = 0
        if branch is not None:
            b4, nb = kamera.replace_features(branch, t, suspect_pairs(), "finom")
            b4.to_csv(a.out / f"finom_ag_korrigalt_{v}.csv", index=False, encoding="utf-8")
        print(f"{v}: {n4} sor cserélve (4 gyanús jellemző), {nall} sor (minden kinematikai), finom ág: {nb}")
        m = feat.merge(f4, on=key + ["ag"], suffixes=("_eredeti", "_korrigalt"))
        m = m[pd.MultiIndex.from_frame(m[["jellemzo", "izuletcsoport"]]).isin(suspect_pairs()) & (m["ag"] == "kinematikai")]
        change.append(m[["felvetel", "alany_eredeti", "feladat_eredeti", "jellemzo", "izuletcsoport", "ertek_eredeti",
                         "ertek_korrigalt"]].rename(columns={"alany_eredeti": "alany", "feladat_eredeti": "feladat"})
                      .assign(valtozat=v))
    change = pd.concat(change, ignore_index=True)
    change["valtozas"] = change["ertek_korrigalt"] - change["ertek_eredeti"]
    change.to_csv(a.out / "jellemzo_valtozas.csv", index=False, encoding="utf-8")
    write_meta(a.out, "korrekcio", valtozatok=kamera.VARIANTS)
    print(change.groupby(["valtozat", "jellemzo", "feladat"])["valtozas"].agg(["median", "min", "max"]).round(2).to_string())


# ------------------------------------------------------------------ 4. forgatott finom ági adat (neurális háló)
def step_forgatas(a):
    subj = read(a.out / "doles_alany.csv")
    for v in kamera.VARIANTS:
        n = kamera.rotate_clean_dir(a.clean_finom, a.out / f"clean_finom_{v}", kamera.subject_rotations(subj, v))
        print(f"{v}: {n} felvétel -> {a.out / f'clean_finom_{v}'}")


# ------------------------------------------------------------------ 5. eredeti vs korrigált
def _stat_rows(path, label):
    r = read(path / "eredmenyek.csv")
    r = r[r["csalad"] == "elsődleges"]
    keep = ["mutato", "feladat", "n_par", "kontroll_median", "beteg_median", "cliff_delta", "cliff_also", "cliff_felso", "p",
            "q_bh", "e1_becsles", "e1_p", "kategoria", "e6_stabilitas"]
    return r[[c for c in keep if c in r]].assign(valtozat=label)


def _ml_rows(path, label):
    f = path / "ml_osszevetes.csv"
    if not f.exists():
        return pd.DataFrame()
    r = read(f)
    return r[r["modell"] == "logreg"].assign(valtozat=label)


def _nn_rows(path, label):
    f = path / "eredmenyek.csv"
    return read(f).assign(valtozat=label) if f.exists() else pd.DataFrame()


def step_tabla(a):
    runs = [("eredeti", a.stats)] + [(d.name.replace("stats_", "korrigált: "), d) for d in sorted(a.out.glob("stats_*"))
                                     if (d / "eredmenyek.csv").exists()]
    st = pd.concat([_stat_rows(p, lab) for lab, p in runs], ignore_index=True)
    mlr = pd.concat([_ml_rows(p, lab) for lab, p in runs], ignore_index=True)
    st.to_csv(a.out / "eredeti_vs_korrigalt.csv", index=False, encoding="utf-8")
    mlr.to_csv(a.out / "eredeti_vs_korrigalt_ml.csv", index=False, encoding="utf-8")
    nn_runs = [("eredeti", a.nn)] + [(d.name.replace("nn_", "korrigált: "), d) for d in sorted(a.out.glob("nn_*"))]
    nnr = pd.concat([_nn_rows(p, lab) for lab, p in nn_runs], ignore_index=True)
    if len(nnr):
        nnr.to_csv(a.out / "eredeti_vs_korrigalt_nn.csv", index=False, encoding="utf-8")
    f = osszevetes._fmt
    labels = [lab for lab, _ in runs]
    lines = [f"# Eredeti és korrigált eredmények\n\n*{NOTE}*\n", "## Elsődleges jellemzők (terv 2.2): δ [95%], p, q, kategória\n",
             "| jellemző (feladat) | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]
    for mutato in st.loc[st["valtozat"] == "eredeti", "mutato"]:
        cells = []
        for lab in labels:
            r = st[(st["valtozat"] == lab) & (st["mutato"] == mutato)]
            if not len(r):
                cells.append("–")
                continue
            r = r.iloc[0]
            cells.append(f"δ = {f(r.cliff_delta)} [{f(r.cliff_also)}; {f(r.cliff_felso)}], p = {f(r.p, 4)}, "
                         f"q = {f(r.q_bh, 3)}; {r.kategoria}")
        task = st.loc[st["mutato"] == mutato, "feladat"].iloc[0]
        lines.append(f"| {mutato} ({task}.) | " + " | ".join(cells) + " |")
    if len(mlr):
        lines += ["\n## A terv A modellje (L2 logisztikus regresszió; terv 3.)\n",
                  "| változat | AUC [95%] | perm. p | csak-minőség AUC | ΔAUC [95%] | kategória (5.2) |", "|---|---|---|---|---|---|"]
        for r in mlr.itertuples():
            lines.append(f"| {r.valtozat} | {f(r.auc_mozgas)} [{f(r.auc_also)}; {f(r.auc_felso)}] | {f(r.perm_p, 3)} | "
                         f"{f(r.auc_minoseg)} ({r.minoseg_valtozat}) | {f(r.delta_auc)} [{f(r.delta_also)}; "
                         f"{f(r.delta_felso)}] | {r.kategoria} |")
    (a.out / "eredeti_vs_korrigalt.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    if len(nnr):
        cols = [c for c in ("valtozat", "nev", "auc", "auc_also", "auc_felso", "perm_p") if c in nnr]
        print(nnr[cols].round(3).to_string(index=False))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lepes", choices=tuple(STEPS))
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--data", type=Path, default=io.DATA_DIR)
    ap.add_argument("--features", type=Path, default=io.OUT_DIR / "features" / "features.csv")
    ap.add_argument("--finom-ag", type=Path, default=io.OUT_DIR / "features" / "megbizhatosag_tisztitasi_valtozatok.csv")
    ap.add_argument("--clean-finom", type=Path, default=io.OUT_DIR / "clean_finom")
    ap.add_argument("--stats", type=Path, default=io.OUT_DIR / "stats", help="az eredeti csoport-összevetés mappája")
    ap.add_argument("--nn", type=Path, default=io.OUT_DIR / "nn", help="az eredeti neurális háló mappája")
    ap.add_argument("--n-boot", type=int, default=osszevetes.N_BOOT)
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args(argv)
    STEPS[a.lepes](a)


STEPS = {"becsles": step_becsles, "csoport": step_csoport, "korrekcio": step_korrekcio, "forgatas": step_forgatas,
         "tabla": step_tabla}

if __name__ == "__main__":
    main()
