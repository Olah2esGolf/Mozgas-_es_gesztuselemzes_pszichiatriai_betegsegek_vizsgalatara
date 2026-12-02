"""Összefoglaló ábrák nyomdakész formában (PDF + PNG, egységes stílus, magyar feliratok) → outputs/dolgozat_abrak/.

Minden ábra a meglévő CSV-kimenetekből készül (forrás: az ábra mellett, a forras.csv-ben). Új számolás nincs,
kivéve az alanyszintű pontdiagramokat (a CSV-k értékei, változtatás nélkül ábrázolva).

Színek: kontroll = kék (#2a78d6), beteg = narancs (#eb6834), harmadik kategória = türkiz (#1baf7a); a referencia-
paletta első három, egymás közt is színtévesztésre ellenőrzött helye. A szín mellett mindig felirat vagy jelmagyarázat is
van. Futtatás: py scripts/dolgozat_abrak.py [--csak 1,3]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mozgas import io  # noqa: E402

O = io.OUT_DIR
OUT = O / "dolgozat_abrak"
KONTROLL, BETEG, HARMADIK = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
GROUP_COLOR = {"kontroll": KONTROLL, "beteg": BETEG}
CM = 1 / 2.54
W1, W2 = 16 * CM, 16 * CM          # teljes szövegszélesség (A4, 2,5 cm-es margók)

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"], "font.size": 8.5,
    "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "lines.linewidth": 2, "legend.frameon": False, "figure.dpi": 150, "savefig.dpi": 300,
    "pdf.fonttype": 42, "ps.fonttype": 42, "axes.titleweight": "bold", "axes.titlelocation": "left"})

SOURCES = []


def read(path):
    return pd.read_csv(O / path, dtype={"feladat": str, "par": str})


def _hu(v, _pos=None):
    s = f"{v:.10g}".replace("-", "−").replace(".", ",")
    return s


def save(fig, name, sources, caption):
    from matplotlib.ticker import FuncFormatter, ScalarFormatter
    for ax in fig.axes:      # magyar tizedesvessző a számtengelyeken
        for axis in (ax.xaxis, ax.yaxis):
            if axis.get_scale() == "linear" and isinstance(axis.get_major_formatter(), ScalarFormatter):
                axis.set_major_formatter(FuncFormatter(_hu))
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    SOURCES.append({"abra": name, "forras": "; ".join(f"outputs/{s}" for s in sources), "abrafelirat": caption})
    print(f"mentve: {OUT / name}.pdf / .png")


def strip(ax, values_by_group, x0, jitter=0.08, rng=None, size=14, medians=None):
    """Csoportonkénti pontok (kontroll balra, beteg jobbra) + medián vonal (medians: megadott medián csoportonként,
    pl. a párcsoport-szintű, amely a táblázatokban szerepel; alapból a pontok mediánja)."""
    rng = rng or np.random.default_rng(0)
    for i, g in enumerate(("kontroll", "beteg")):
        v = np.asarray(values_by_group.get(g, []), float)
        v = v[np.isfinite(v)]
        x = x0 + (i - 0.5) * 0.36 + rng.uniform(-jitter, jitter, len(v))
        ax.scatter(x, v, s=size, color=GROUP_COLOR[g], edgecolor="white", linewidth=0.6, zorder=3)
        med = medians[g] if medians is not None else (np.median(v) if len(v) else np.nan)
        if np.isfinite(med):
            ax.plot([x0 + (i - 0.5) * 0.36 - 0.13, x0 + (i - 0.5) * 0.36 + 0.13], [med] * 2, color=INK,
                    lw=2, solid_capstyle="round", zorder=4)


def paired_panel(ax, d, m):
    """Alanyszintű pontok, a teljes párcsoportok kontroll–beteg átlagát összekötő vonal és a párcsoport-szintű medián
    (a 2 + 2-es párcsoportban a csoport átlaga, az egycsoportos párcsoport nélkül: a táblázatok mediánja)."""
    pg = d.groupby(["par", "csoport"])[m].mean().unstack().dropna()
    for _, row in pg.iterrows():
        ax.plot([-0.18, 0.18], [row["kontroll"], row["beteg"]], color=GRID, lw=1, zorder=1)
    strip(ax, {g: d.loc[d["csoport"] == g, m] for g in GROUP_COLOR}, 0, jitter=0.03,
          medians={g: pg[g].median() for g in GROUP_COLOR})
    ax.set_xticks([-0.18, 0.18], ["kontroll", "beteg"])
    ax.set_xlim(-0.5, 0.5)
    ax.grid(axis="x", visible=False)


def group_legend(ax, loc="upper right", extra=()):
    h = [plt.Line2D([], [], marker="o", ls="", color=GROUP_COLOR[g], label=g, markersize=6) for g in GROUP_COLOR]
    h += [plt.Line2D([], [], color=INK, lw=2, label="medián")] + list(extra)
    ax.legend(handles=h, loc=loc)


# ------------------------------------------------------------------ 1. megbízható képkockák aránya
def fig1():
    q = read("qc/qc_metrics.csv")
    q = q[q["feladat"].isin(["1", "2", "3", "4", "5"])]
    fig, ax = plt.subplots(figsize=(W1, 7 * CM))
    for k, t in enumerate(["1", "2", "3", "4", "5"]):
        d = q[q["feladat"] == t]
        strip(ax, {g: 100 * d.loc[d["csoport"] == g, "megbizhato_arany"] for g in GROUP_COLOR}, k)
    ax.axhline(70, color=MUTED, lw=1, ls="--")
    ax.axhline(50, color=MUTED, lw=1, ls=":")
    ax.text(2.5, 71, "70%: problémás felvétel", color=INK2, fontsize=7.5, va="bottom", ha="center")
    ax.text(2.5, 51, "50%: K1 kizárás", color=INK2, fontsize=7.5, va="bottom", ha="center")
    names = ["1. T-pose,\nkarmozgatás", "2. járás\noda-vissza", "3. nyugodt\nállás", "4. közeledés–\ntávolodás",
             "5. álló, oldal-\nnézet (feltáró)"]
    ax.set_xticks(range(5), names)
    ax.set_ylabel("megbízható képkockák aránya [%]")
    ax.set_ylim(25, 102)
    ax.grid(axis="x", visible=False)
    ax.set_title("A becslés minősége feladatonként (felvételenként egy pont)")
    group_legend(ax, loc="lower left")
    save(fig, "01_megbizhato_arany", ["qc/qc_metrics.csv"],
         "A megbízható képkockák aránya felvételenként, feladat és csoport szerint; a vízszintes vonalak a QC (70%) és a "
         "K1 kizárási (50%) küszöbe.")


# ------------------------------------------------------------------ 2. becslő-ellenőrzés: kevert modell
def fig2():
    k = read("bias/kevert_modell_qc.csv")
    label = {"megbizhatatlan_arany": "megbízhatatlan képkocka", "gyanus_arany": "gyanús pont (összes)",
             "gyanus_csonthossz_arany": "gyanús pont: csonthossz", "gyanus_hampel_arany": "gyanús pont: Hampel",
             "osszement_frame_arany": "összement képkocka", "interpolalt_arany": "interpolált pont",
             "zaj_diff2_xy_mm": "Δ²-zaj, x/y", "zaj_diff2_z_mm": "Δ²-zaj, z", "zaj_kvazistat_xy_mm": "nyugalmi zaj, x/y",
             "zaj_kvazistat_z_mm": "nyugalmi zaj, z"}
    k = k[k["mutato"].isin(label)].iloc[::-1]
    fig, ax = plt.subplots(figsize=(W1, 7.5 * CM))
    y = np.arange(len(k))
    est, lo, hi = k["csoport_szorzo"], np.exp(k["csoport_ci_also"]), np.exp(k["csoport_ci_felso"])
    ax.hlines(y, lo, hi, color=INK2, lw=2)
    ax.scatter(est, y, s=36, color=INK, zorder=3)
    ax.axvline(1, color=MUTED, lw=1, ls="--")
    ax.set_xscale("log")
    ax.set_xticks([0.35, 0.5, 0.7, 1, 1.4, 2], ["0,35", "0,5", "0,7", "1", "1,4", "2"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks(y, [label[m] for m in k["mutato"]])
    for yi, p in zip(y, k["csoport_p"]):
        ax.text(2.25, yi, f"p = {p:.2f}".replace(".", ","), va="center", fontsize=7.5, color=INK2)
    ax.set_xlim(0.3, 2.9)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("beteg / kontroll (esélyhányados az arányoknál, arány a zajnál), 95%-os intervallum")
    ax.set_title("A becslés minősége a két csoportban, a körülményekre illesztve (kevert modell)")
    save(fig, "02_becslo_kevert_modell", ["bias/kevert_modell_qc.csv"],
         "A minőségi mutatók csoporthatása a kevert modellben (minden feladat együtt; mozgás, távolság, tájolás, feladat "
         "és felbontás illesztve; véletlen hatás: alany). Az 1 = nincs különbség.")


# ------------------------------------------------------------------ 3. elsődleges jellemzők: δ forest
NAMES = {"torzs_elore_fok | törzs": "törzs előre dőlése (3.)", "torzs_oldal_fok | törzs": "törzs oldalra dőlése (3.)",
         "vall_aszimmetria_cm | törzs": "vállaszimmetria (3.)", "fej_elore_fok | fej": "fej előre dőlése (3.)",
         "fejforgas_abs_median_fok | fej": "fejforgás (3.)",
         "torzs_oldal_szoras_fok | törzs": "törzs billegésének szórása (2.)",
         "vall_aszimmetria_szoras_cm | törzs": "vállaszimmetria szórása (2.)",
         "globalis_sebesseg_p90 | egész test": "járássebesség p90 (2.)", "ldlj | bal láb": "LDLJ, bal láb (2.)",
         "ldlj | jobb láb": "LDLJ, jobb láb (2.)", "kadencia | láb": "kadencia (2.)",
         "lepes_szabalyossag | láb": "lépésszabályosság (2.)", "kar_lab_fazis_csatolas | kar–láb": "kar–láb fáziscsatolás (2.)"}


def forest(ax, df, names, cat_col="kategoria", right_text=True):
    df = df.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(df))
    ok = df["cliff_delta"].notna()
    ax.hlines(y[ok], df.loc[ok, "cliff_also"], df.loc[ok, "cliff_felso"], color=INK2, lw=2)
    ax.scatter(df.loc[ok, "cliff_delta"], y[ok], s=36, color=INK, zorder=3)
    ax.axvline(0, color=MUTED, lw=1, ls="--")
    ax.set_yticks(y, [names.get(m, m) for m in df["mutato"]])
    ax.set_xlim(-1.05, 1.05)
    ax.grid(axis="y", visible=False)
    if right_text:
        for yi, c in zip(y, df[cat_col]):
            ax.text(1.1, yi, c, va="center", fontsize=7.5, color=INK2, transform=ax.get_yaxis_transform())
    return y


def fig3():
    r = read("stats/eredmenyek.csv")
    fig, ax = plt.subplots(figsize=(W1, 9 * CM))
    y = forest(ax, r, NAMES)
    n_sec = int((r["csalad"] == "másodlagos").sum())
    ax.axhline(n_sec - 0.5, color=AXIS, lw=0.8)
    ax.text(1.03, n_sec - 0.5, "↑ elsődleges\n↓ másodlagos", fontsize=7, color=MUTED, va="center", ha="right")
    ax.set_xlabel("Cliff-féle δ, 95%-os bootstrap-intervallum (+ = a betegeknél nagyobb)")
    ax.set_title("A terv jellemzői: hatásnagyság párcsoportonként (kategória jobbra)")
    save(fig, "03_terv_hatasnagysag", ["stats/eredmenyek.csv"],
         "A terv 10 elsődleges és 3 másodlagos jellemzőjének Cliff-féle δ-ja (párcsoport-szint); jobbra a terv 5.1 "
         "szerinti kategória. A lépésszabályosság nem értékelhető (5 teljes párcsoport).")


# ------------------------------------------------------------------ 4. alanyszintű pontdiagram, a 4 „különböző” jellemző
def fig4():
    a = read("stats/alany_jellemzok.csv")
    a = a[a["elsodleges_elemzesben"].astype(bool) & (a["terv_csalad"] == "elsődleges")]
    a["mutato"] = a["jellemzo"] + " | " + a["izuletcsoport"]
    feats = [("torzs_elore_fok | törzs", "3", "törzs előre dőlése [°]"), ("fej_elore_fok | fej", "3", "fej előre dőlése [°]"),
             ("torzs_oldal_szoras_fok | törzs", "2", "törzs billegésének szórása [°]"),
             ("vall_aszimmetria_szoras_cm | törzs", "2", "vállaszimmetria szórása [cm]")]
    fig, axes = plt.subplots(1, 4, figsize=(W2, 7 * CM))
    for ax, (m, t, lab) in zip(axes, feats):
        d = a[(a["mutato"] == m) & (a["feladat"] == t)]
        paired_panel(ax, d, "ertek")
        ax.set_title(f"{lab}\n({t}. feladat)", fontsize=8, fontweight="normal")
    fig.suptitle("A négy eltérő terv-jellemző alanyonként (szürke vonal: a párcsoport átlagai)", x=0.01, ha="left",
                 fontsize=9, fontweight="bold")
    fig.tight_layout()
    save(fig, "04_alanyszintu_ertekek", ["stats/alany_jellemzok.csv"],
         "Az elemzésbe bekerült alanyszintű értékek (elsődleges feladat, a terv kizárásaival); fekete vonal: csoportmedián, "
         "szürke vonal: a párcsoport kontroll- és betegátlaga.")


# ------------------------------------------------------------------ 5. kameradőlés csoportonként
def fig5():
    d = read("kamera/alany_doles_csoporttal.csv")
    cd = read("kamera/csoport_doles.csv").set_index("mutato")
    feats = [("korr_bolintas_fok", "bólintás, talaj-változat [°]"), ("c_bolintas_fok", "bólintás, c) dőlés–tájolás [°]"),
             ("csipo_sugar_fok", "a csípő látósugara\na képközép alatt [°]"), ("kamera_magassag_m", "kamera magassága [m]")]
    fig, axes = plt.subplots(1, 4, figsize=(W2, 7 * CM))
    for ax, (m, lab) in zip(axes, feats):
        paired_panel(ax, d, m)
        r = cd.loc[m]
        p = "< 0,001" if r["wilcoxon_p"] < 0.001 else f"= {r['wilcoxon_p']:.3f}".replace(".", ",")
        dl = f"{r['cliff_delta']:+.2f}".replace(".", ",").replace("-", "−")
        ax.set_title(f"{lab}\nδ = {dl}, p {p}", fontsize=8, fontweight="normal")
    fig.suptitle("A kamera becsült dőlése alanyonként ", x=0.01, ha="left", fontsize=9,
                 fontweight="bold")
    fig.tight_layout()
    save(fig, "05_kameradoles_csoportonkent", ["kamera/alany_doles_csoporttal.csv", "kamera/csoport_doles.csv"],
         "A kamera bólintása (+ = lefelé néz) két becsléssel, a csípő helyzete a képen és a kamera magassága; δ és p: "
         "páros Wilcoxon a párcsoportokon.")


# ------------------------------------------------------------------ 6. előre dőlés vs kamera bólintása
def fig6():
    d = read("kamera/alany_doles_csoporttal.csv")
    dv = read("kamera/doles_vs_testtartas.csv")
    fig, axes = plt.subplots(1, 2, figsize=(W2, 7.5 * CM), sharex=True)
    for ax, (m, lab) in zip(axes, (("torzs_elore_fok | törzs", "törzs előre dőlése, 3. feladat [°]"),
                                  ("fej_elore_fok | fej", "fej előre dőlése, 3. feladat [°]"))):
        for g in GROUP_COLOR:
            x = d[d["csoport"] == g]
            ax.scatter(x["korr_bolintas_fok"], x[m], s=22, color=GROUP_COLOR[g], edgecolor="white", linewidth=0.6,
                       label=g, zorder=3)
        rho = dv[(dv["jellemzo"] == m) & (dv["doles"] == "korr_bolintas_fok")]["rho_mind"].iloc[0]
        ax.set_title(f"{lab}\nSpearman-ρ = {rho:.2f}".replace(f"{rho:.2f}", f"{rho:.2f}".replace(".", ",")),
                     fontsize=8, fontweight="normal")
        ax.set_xlabel("a kamera bólintása, talaj-változat [°]")
    axes[0].legend(loc="upper left")
    fig.suptitle("Az előre dőlés a kamera dőlésével együtt nő (alanyonként egy pont)", x=0.01, ha="left", fontsize=9,
                 fontweight="bold")
    fig.tight_layout()
    save(fig, "06_eloredoles_es_kameradoles", ["kamera/alany_doles_csoporttal.csv", "kamera/doles_vs_testtartas.csv"],
         "A törzs és a fej előre dőlése nyugodt állásban a kamera becsült bólintásának függvényében.")


# ------------------------------------------------------------------ 7. eredeti vs korrigált δ
def fig7():
    e = read("kamera/eredeti_vs_korrigalt.csv")
    feats = ["torzs_elore_fok | törzs", "fej_elore_fok | fej", "torzs_oldal_szoras_fok | törzs",
             "vall_aszimmetria_szoras_cm | törzs"]
    variants = [("eredeti", "eredeti", INK), ("korrigált: talaj", "korrigált: talaj (fő)", HARMADIK),
                ("korrigált: test", "korrigált: test", MUTED)]
    fig, ax = plt.subplots(figsize=(W1, 8 * CM))
    for j, (v, lab, col) in enumerate(variants):
        d = e[(e["valtozat"] == v) & e["mutato"].isin(feats)].set_index("mutato").loc[feats[::-1]]
        y = np.arange(len(feats)) + (1 - j) * 0.22
        ax.hlines(y, d["cliff_also"], d["cliff_felso"], color=col, lw=2)
        ax.scatter(d["cliff_delta"], y, s=30, color=col, label=lab, zorder=3, edgecolor="white", linewidth=0.6)
    ax.axvline(0, color=MUTED, lw=1, ls="--")
    ax.set_yticks(range(len(feats)), [NAMES[m] for m in feats[::-1]])
    ax.set_xlim(-1.05, 0.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Cliff-féle δ, 95%-os intervallum (− = a betegeknél kisebb)")
    ax.set_title("A négy kameragyanús jellemző a dőlés korrekciója előtt és után", pad=22)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, handletextpad=0.3, columnspacing=1.2)
    save(fig, "07_korrekcio_elott_utan", ["kamera/eredeti_vs_korrigalt.csv"],
         "Hatásnagyság az eredeti és a kameradőlésre korrigált vázból (talaj-változat: fő; test-változat: érzékenység).")


# ------------------------------------------------------------------ 8. gépi tanulás: AUC intervallumokkal
def fig8():
    st = read("stats/ml_osszevetes.csv").set_index("modell")
    km = read("kamera/eredeti_vs_korrigalt_ml.csv").set_index("valtozat")
    ml = read("ml/osszevetes_minoseggel.csv")
    vm = read("vegtag/ml/osszevetes_minoseggel.csv")
    nn = read("nn/eredmenyek.csv").set_index("kiertekeles")
    kn = read("kamera/eredeti_vs_korrigalt_nn.csv")
    nz = read("nn_szogek/eredmenyek.csv").set_index("kiertekeles")
    no = read("nn/osszevetes.csv").set_index("modell")
    rows = []

    def add(label, fam, auc, lo, hi, p):
        rows.append((label, fam, auc, lo, hi, p))
    t = "testtartás-alapú (terv)"
    add("terv A modellje (logreg), eredeti", t, st.loc["logreg", "auc_mozgas"], st.loc["logreg", "auc_also"],
        st.loc["logreg", "auc_felso"], st.loc["logreg", "perm_p"])
    for v, lab in (("korrigált: talaj", "terv A, dőlésre korrigálva (talaj)"), ("korrigált: test", "terv A, dőlésre korrigálva (test)")):
        add(lab, t, km.loc[v, "auc_mozgas"], km.loc[v, "auc_also"], km.loc[v, "auc_felso"], km.loc[v, "perm_p"])
    a3 = ml[(ml["elemzes"] == "A3") & (ml["modell"] == "logreg")].iloc[0]
    add("terv A3: a 4 kameragyanús jellemző nélkül", t, a3["auc_mozgas"], a3["auc_also"], a3["auc_felso"], a3["perm_p"])
    add("háló 7.7 (b), koordináták", t, nn.loc["b", "auc"], nn.loc["b", "auc_also"], nn.loc["b", "auc_felso"], nn.loc["b", "perm_p"])
    r = kn[(kn["valtozat"] == "korrigált: talaj") & (kn["kiertekeles"] == "b")].iloc[0]
    add("háló 7.7 (b), dőlésre korrigálva (talaj)", t, r["auc"], r["auc_also"], r["auc_felso"], r["perm_p"])
    v_ = "végtag-kinematikai (leírás)"
    for el, lab in (("a", "végtagjellemzők (a), logreg"), ("b", "végtag + 6 nem gyanús (b), logreg")):
        r = vm[(vm["elemzes"] == el) & (vm["modell"] == "logreg")].iloc[0]
        add(lab, v_, r["auc_mozgas"], r["auc_also"], r["auc_felso"], r["perm_p"])
    add("szögháló (a), finom ág", v_, nz.loc["finom", "auc"], nz.loc["finom", "auc_also"], nz.loc["finom", "auc_felso"],
        nz.loc["finom", "perm_p"])
    r = kn[(kn["valtozat"] == "korrigált: talaj") & (kn["kiertekeles"] == "d")].iloc[0]
    add("háló 7.7 (d), testtartás nélkül, korrigálva", v_, r["auc"], r["auc_also"], r["auc_felso"], r["perm_p"])
    v4 = "1:1 párok (kamerafüggetlen)"
    srcs = []
    if (O / "testtartas_billeges" / "ml_osszevetes.csv").exists():
        tm = read("testtartas_billeges/ml_osszevetes.csv")
        for m, lab in (("logreg", "A: billegés + járás, logreg"), ("rf", "A: billegés + járás, random forest")):
            r = tm[(tm["modell"] == m) & (tm["valtozat"] == "teljes adat")].iloc[0]
            add(lab, v4, r["auc"], r["auc_also"], r["auc_felso"], r["perm_p"])
        srcs.append("testtartas_billeges/ml_osszevetes.csv")
    if (O / "nn_sulyossag" / "eredmenyek.csv").exists():
        ns = read("nn_sulyossag/eredmenyek.csv").set_index("fej")
        add("kétfejű szögháló (csoport + HAM-D)", v4, ns.loc["mt", "auc"], ns.loc["mt", "auc_also"],
            ns.loc["mt", "auc_felso"], ns.loc["mt", "perm_p_auc"])
        srcs.append("nn_sulyossag/eredmenyek.csv")
    q = "csak-minőség (viszonyítás)"
    sq = read("stats/ml_eredmenyek.csv").query("bemenet == 'csak-minőség' and valtozat == 'nyers' and modell == 'logreg'").iloc[0]
    add("csak-minőség, 2–3. feladat (nyers)", q, sq["auc"], sq["auc_also"], sq["auc_felso"], sq["perm_p"])
    cq = no.loc["csak-minőség, 1–4. feladat (nyers) — az összehasonlítás alapja"]
    add("csak-minőség, 1–4. feladat (nyers)", q, cq["auc"], cq["auc_also"], cq["auc_felso"], cq["perm_p"])
    if (O / "nn_sulyossag" / "osszevetes.csv").exists():
        nq = read("nn_sulyossag/osszevetes.csv").set_index("modell")
        r = nq.loc["L2 logisztikus regresszió (nyers) — az osztályozás alapja"]
        add("csak-minőség, 2. és 4. feladat, 19 pár (nyers)", q, r["auc"], r["auc_also"], r["auc_felso"], r["perm_p_auc"])
        srcs.append("nn_sulyossag/osszevetes.csv")
    fam_col = {t: KONTROLL, v_: BETEG, v4: HARMADIK, q: MUTED}
    df = pd.DataFrame(rows, columns=["nev", "csalad", "auc", "lo", "hi", "p"]).iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(W1, 12 * CM))
    y = np.arange(len(df))
    for fam, col in fam_col.items():
        m = df["csalad"] == fam
        ax.hlines(y[m], df.loc[m, "lo"], df.loc[m, "hi"], color=col, lw=2)
        ax.scatter(df.loc[m, "auc"], y[m], s=36, color=col, zorder=3, label=fam, edgecolor="white", linewidth=0.6)
    ax.axvline(0.5, color=MUTED, lw=1, ls="--")
    for yi, p in zip(y, df["p"]):
        ax.text(1.03, yi, f"p = {p:.3f}".replace(".", ","), va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(y, df["nev"])
    ax.set_xlim(0.3, 1.0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("AUC, 95%-os párcsoport-bootstrap intervallum (0,5 = véletlen); jobbra: permutációs p")
    ax.set_title("Gépi tanulás: a csoportok elkülöníthetősége", pad=36)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=7.5, handletextpad=0.3, columnspacing=1.2)
    save(fig, "08_gepi_tanulas_auc", ["stats/ml_osszevetes.csv", "stats/ml_eredmenyek.csv", "kamera/eredeti_vs_korrigalt_ml.csv",
                                      "ml/osszevetes_minoseggel.csv", "vegtag/ml/osszevetes_minoseggel.csv", "nn/eredmenyek.csv",
                                      "nn/osszevetes.csv", "kamera/eredeti_vs_korrigalt_nn.csv", "nn_szogek/eredmenyek.csv"] + srcs,
         "Az AUC és a 95%-os intervallum a terv testtartás-alapú modelljeinél, a leírás szerinti végtag-kinematikai "
         "modelleknél és a kamerafüggetlen modelleknél (1:1 párok, leave-one-pair-out; a többi "
         "a párcsoportokon), a csak-minőség modellhez viszonyítva. A hálók permutációs p-je 100, a többié 1000 "
         "permutációból.")


# ------------------------------------------------------------------ 9. végtagjellemzők δ
def fig9():
    r = read("vegtag/stats/eredmenyek.csv")
    names = {"szogsebesseg_p90 | váll": "váll szögsebessége, p90 (1.)", "vegpont_sebesseg_p90 | csukló": "csukló sebessége, p90",
             "szogsebesseg_median | térd": "térd szögsebessége, medián", "vegpont_gyorsulas_p90 | csukló": "csukló gyorsulása, p90",
             "szog_ldlj | csípő": "csípőszög LDLJ", "szog_ldlj | térd": "térdszög LDLJ",
             "terd_kadencia | láb (fordulókkal)": "kadencia (térd)", "terd_lepesido_cv | láb (fordulókkal)": "lépésidő CV",
             "terd_szabalyossag | láb (fordulókkal)": "szabályosság (térd)",
             "terd_fazis_elteres_fok | láb (fordulókkal)": "térdek eltérése az ellenfázistól",
             "terd_fazis_csatolas | láb (fordulókkal)": "térdek fáziscsatolása",
             "vall_terd_fazis_csatolas | kar–láb (fordulókkal)": "váll–térd fáziscsatolás",
             "tartomany_aszimmetria | csípő": "csípő tartomány-aszimmetriája", "mozgastartomany_fok | váll": "váll mozgástartománya",
             "mozgastartomany_fok | térd": "térd mozgástartománya"}
    fig, ax = plt.subplots(figsize=(W1, 10 * CM))
    forest(ax, r, names)
    ax.set_xlabel("Cliff-féle δ, 95%-os bootstrap-intervallum (+ = a betegeknél nagyobb); 2. feladat, ha nincs jelölve")
    ax.set_title("Végtagjellemzők ízületi szögekből: hatásnagyság (kategória jobbra)")
    save(fig, "09_vegtag_hatasnagysag", ["vegtag/stats/eredmenyek.csv"],
         "A 15 jellemzős feltételes végtaglista Cliff-féle δ-ja (BH, m = 15). Három jellemzőt a K3 teljesen kizár.")


# ------------------------------------------------------------------ 10. érzékenységvizsgálat
def fig10():
    p = O / "erzekenyseg" / "osszesito_abra.csv"
    if not p.exists():
        print("10. ábra kihagyva: nincs outputs/erzekenyseg/osszesito_abra.csv")
        return
    d = pd.read_csv(p)
    order = list(dict.fromkeys(d["eredmeny"]))
    variants = list(dict.fromkeys(d["valtozat"]))
    fig, axes = plt.subplots(1, len(order), figsize=(W2, 7.5 * CM), sharey=True)
    for ax, res in zip(np.atleast_1d(axes), order):
        x = d[d["eredmeny"] == res].set_index("valtozat").reindex(variants)
        y = np.arange(len(variants))[::-1]
        ax.hlines(y, x["also"], x["felso"], color=INK2, lw=2)
        col = [HARMADIK if v == "alap" else INK for v in variants]
        ax.scatter(x["ertek"], y, s=30, color=col, zorder=3)
        ref = x["referencia"].dropna().iloc[0]
        ax.axvline(ref, color=MUTED, lw=1, ls="--")
        lo = np.nanmin(x["also"].to_numpy(float))
        for yy, v in zip(y, x["ertek"].to_numpy(float)):
            if not np.isfinite(v):
                ax.text(lo, yy, "nem értékelhető", fontsize=6.5, color=MUTED, va="center", ha="left")
        ax.set_title(res, fontsize=8, fontweight="normal")
        ax.set_xlabel(x["skala"].dropna().iloc[0], fontsize=7.5)
        ax.grid(axis="y", visible=False)
    np.atleast_1d(axes)[0].set_yticks(np.arange(len(variants))[::-1], variants)
    fig.suptitle("A fő eredmények érzékenysége az adatválasztásra", x=0.01, ha="left", fontsize=9, fontweight="bold")
    fig.tight_layout()
    save(fig, "10_erzekenyseg", ["erzekenyseg/osszesito_abra.csv"],
         "A fő eredmények az érzékenységi változatokban (alap = a közölt eredmény, zöld). S1: a régi 1280×720-as "
         "felvételek nélkül; S2a/S2b: szigorúbb kizárás (60% / 70%); S2c: lazább kizárás (K1, K3 nélkül); S4: a "
         "feladat-ellenőrzésen fennakadt felvételek nélkül. Pont: becslés, vonal: 95%-os bootstrap-intervallum; a "
         "szaggatott vonal a „nincs hatás” szintje (δ = 0, illetve AUC = 0,5).")


# ------------------------------------------------------------------ 11. párcsoportok vs 1:1 párok
def fig11():
    p = O / "parok_19" / "osszevetes_17_19.csv"
    if not p.exists():
        print("11. ábra kihagyva: nincs outputs/parok_19/osszevetes_17_19.csv")
        return
    d = read("parok_19/osszevetes_17_19.csv")
    d = d[d["csalad"] == "elsődleges"]
    feats = list(dict.fromkeys(d["mutato"]))
    fig, axes = plt.subplots(1, 2, figsize=(W2, 9 * CM), sharey=True)
    for ax, (v, title) in zip(axes, (("eredeti", "eredeti (a közölt elemzés)"),
                                     ("talaj", "kameradőlésre korrigálva (talaj)"))):
        x = d[d["valtozat"] == v].set_index("mutato").loc[feats[::-1]]
        y = np.arange(len(feats))
        for k, (suf, lab, col) in enumerate((("17", "17 párcsoport", INK), ("19", "19 hivatalos 1:1 pár", HARMADIK))):
            yy = y + (0.17 if k == 0 else -0.17)
            ax.hlines(yy, x[f"cliff_also_{suf}"], x[f"cliff_felso_{suf}"], color=col, lw=2)
            ax.scatter(x[f"cliff_delta_{suf}"], yy, s=26, color=col, zorder=3, label=lab, edgecolor="white",
                       linewidth=0.6)
        ax.axvline(0, color=MUTED, lw=1, ls="--")
        ax.set_xlim(-1.05, 1.05)
        ax.grid(axis="y", visible=False)
        ax.set_title(title, fontsize=8, fontweight="normal")
        ax.set_xlabel("Cliff-féle δ, 95%-os intervallum")
    axes[0].set_yticks(np.arange(len(feats)), [NAMES.get(m, m) for m in feats[::-1]])
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.08), ncol=2)
    fig.suptitle("A terv elsődleges jellemzői a párcsoportokon és az 1:1 párokon", x=0.01,
                 ha="left", fontsize=9, fontweight="bold")
    fig.tight_layout()
    save(fig, "11_parcsoport_vs_1_1_par", ["parok_19/osszevetes_17_19.csv"],
         "A terv 10 elsődleges jellemzőjének Cliff-féle δ-ja a párcsoportokon (az elsődleges elemzés) és az "
         "1:1 párokon, ugyanazzal a kóddal; balra eredeti, jobbra kameradőlésre korrigált (talaj) "
         "váz. A kategóriák egyik jellemzőnél sem változnak.")


# ------------------------------------------------------------------ 12. testtartás kamerafüggetlenül, billegés
def fig12():
    p = O / "testtartas_billeges" / "eredmenyek.csv"
    if not p.exists():
        print("12. ábra kihagyva: nincs outputs/testtartas_billeges/eredmenyek.csv")
        return
    r = read("testtartas_billeges/eredmenyek.csv")
    k = read("testtartas_billeges/kamera_fuggetlenseg.csv")
    names = {"torzs_lab_szagittalis_fok": "törzs a lábhoz, előre (3.)", "torzs_comb_szagittalis_fok": "törzs a combhoz, előre (3.)",
             "torzs_lab_frontalis_fok": "törzs a lábhoz, oldalra (3.)", "torzs_comb_frontalis_fok": "törzs a combhoz, oldalra (3.)",
             "fej_torzs_szagittalis_ful_fok": "fej a törzshöz, fülközép (3.)",
             "fej_torzs_szagittalis_orr_fok": "fej a törzshöz, orr (3.)",
             "torzs_medence_oldal_amplitudo_fok": "törzs–medence oldalhajlás (2+4)",
             "torzs_medence_oldal_amplitudo_szoras_fok": "ugyanennek a szórása (2+4)",
             "lepesciklus_ido_s": "lépésciklus-idő (2+4)", "haladasi_sebesseg_m_s": "haladási sebesség (2+4)",
             "csipo_oldal_kiteres_cm": "csípő oldalkitérése (2+4)", "csipo_oldal_kiteres_szoras_cm": "ugyanennek a szórása (2+4)"}
    r = r.assign(mutato=r["jellemzo"])
    fig, axes = plt.subplots(1, 2, figsize=(W2, 9 * CM), gridspec_kw={"width_ratios": [1.7, 1]})
    ax = axes[0]
    df = r.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(df))
    ok = df["cliff_delta"].notna()
    ax.hlines(y[ok], df.loc[ok, "cliff_also"], df.loc[ok, "cliff_felso"], color=INK2, lw=2)
    ax.scatter(df.loc[ok, "cliff_delta"], y[ok], s=30, color=INK, zorder=3)
    for yi, c, n in zip(y, df["kategoria"], df["n_par"]):
        ax.text(1.08, yi, f"{c} ({int(n)} pár)", va="center", fontsize=6.8, color=INK2,
                transform=ax.get_yaxis_transform())
    ax.axvline(0, color=MUTED, lw=1, ls="--")
    ax.set_yticks(y, [names.get(m, m) for m in df["mutato"]])
    ax.set_xlim(-1.05, 1.05)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Cliff-féle δ, 95%-os intervallum (19 pár)")
    ax.set_title("Hatásnagyság", fontsize=8, fontweight="normal")
    ax = axes[1]
    k = k.assign(abs_rho=np.nanmax(np.abs(k[["rho_talaj", "rho_c"]].to_numpy(float)), axis=1))
    lab = {"torzs_elore_fok (kamera-koordináták)": "kamera-koordinátás: törzs előre dőlése", "fej_elore_fok (kamera-koordináták)":
           "kamera-koordinátás: fej előre dőlése"}
    k = k.sort_values(["kamera_koordinatas", "abs_rho"]).reset_index(drop=True)
    yk = np.arange(len(k))
    col = [BETEG if c else KONTROLL for c in k["kamera_koordinatas"].astype(bool)]
    ax.barh(yk, k["abs_rho"], color=col, height=0.6)
    ax.axvline(0.3, color=MUTED, lw=1, ls="--")
    ax.text(0.32, -0.45, "küszöb: 0,3", fontsize=7, color=INK2, va="center")
    ax.set_yticks(yk, [lab.get(j, names.get(j, j).replace(" (3.)", "")) for j in k["jellemzo"]], fontsize=7)
    ax.set_xlim(0, 1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("|Spearman-ρ| a becsült kameradőléssel\n(a két becslés közül a nagyobb)")
    ax.set_title("Kamerafüggetlenség (3. feladat)", fontsize=8, fontweight="normal")
    fig.suptitle("Testtartás a test saját rendszerében és billegés járás közben", x=0.01, ha="left",
                 fontsize=9, fontweight="bold")
    fig.tight_layout()
    save(fig, "12_testtartas_billeges", ["testtartas_billeges/eredmenyek.csv", "testtartas_billeges/kamera_fuggetlenseg.csv"],
         "Balra: a kamerafüggetlen testtartás-szögek (3. feladat) és a járás közbeni billegés- és járásjellemzők (a 2. és "
         "a 4. feladat összevont lépésciklusai) Cliff-féle δ-ja az 1:1 párokon; jobbra a kategória és a párok "
         "száma. A csípő oldalkitérése 2 párban mérhető (nem értékelhető). Jobbra: az új szögek és a kamera-koordinátás "
         "előre dőlése (narancs) összefüggése a becsült kameradőléssel.")


# ------------------------------------------------------------------ 13. súlyosság-modellek (regresszió és kétfejű háló)
def fig13():
    p = O / "nn_sulyossag" / "osszevetes.csv"
    if not p.exists():
        print("13. ábra kihagyva: nincs outputs/nn_sulyossag/osszevetes.csv")
        return
    c = read("nn_sulyossag/osszevetes.csv").set_index("modell")
    rows = [("(a) kétfejű: csoport + HAM-D", "kétfejű szögháló (csoport + HAM-D)", HARMADIK, True),
            ("(k2) kiegészítő: csak a HAM-D", "szögháló, csak HAM-D (leíró)", HARMADIK, True),
            ("B (a): ridge, mozgás + demográfia (elsődleges)", "B: ridge, 20 mozgás + 3 demográfiai bemenet", BETEG, True),
            ("B (a): random forest, mozgás + demográfia", "B: random forest", BETEG, True),
            ("B (a): csoportbecslő (logreg → pontszám)", "B: csak a csoportot becslő modell", BETEG, False),
            ("B (a): csak demográfia (ridge)", "B: csak kor, nem, BMI", BETEG, False),
            ("ridge a HAM-D-re (nyers) — a regresszió alapja", "csak-minőség: ridge (QC, 2. és 4. feladat)", MUTED, True),
            ("B (a): csoport-orákulum (a valódi csoport)", "csoport-orákulum (a valódi csoport ismerete)", INK, False)]
    rows = [r for r in rows if r[0] in c.index][::-1]
    fig, axes = plt.subplots(1, 2, figsize=(W2, 8.5 * CM), sharey=True)
    y = np.arange(len(rows))
    for ax, (col_, title) in zip(axes, (("mind", "minden alany (38)"), ("beteg", "csak a betegek (19)"))):
        for yi, (key, lab, color, pat_ok) in zip(y, rows):
            r = c.loc[key]
            v, lo, hi = r[f"rho_{col_}"], r[f"rho_{col_}_also"], r[f"rho_{col_}_felso"]
            if col_ == "beteg" and not pat_ok:
                ax.text(0.04, yi, "mechanikusan torzított:\nnem ábrázoljuk", fontsize=6.3, color=MUTED, va="center")
                continue
            if np.isfinite(v):
                if np.isfinite(lo):
                    ax.hlines(yi, lo, hi, color=color, lw=2)
                ax.scatter(v, yi, s=30, color=color, zorder=3, edgecolor="white", linewidth=0.6)
                pp = r.get(f"perm_p_rho_{col_}", np.nan)
                if np.isfinite(pp):
                    ax.text(1.02, yi, f"p = {pp:.3f}".replace(".", ","), fontsize=7, color=INK2, va="center",
                            transform=ax.get_yaxis_transform())
        ax.axvline(0, color=MUTED, lw=1, ls="--")
        ax.set_xlim(-1, 1)
        ax.grid(axis="y", visible=False)
        ax.set_title(title, fontsize=8, fontweight="normal")
        ax.set_xlabel("Spearman-ρ, 95%-os intervallum")
    axes[0].set_yticks(y, [r[1] for r in rows])
    fig.suptitle("A súlyosság (HAM-D) becslése kamerafüggetlen mozgásból (regresszió és kétfejű háló)", x=0.01,
                 ha="left", fontsize=9, fontweight="bold")
    fig.tight_layout()
    fig.subplots_adjust(wspace=0.35)
    save(fig, "13_sulyossag_becslese", ["nn_sulyossag/osszevetes.csv", "sulyossag/a_eredmenyek.csv"],
         "A HAM-D foldon kívüli becslésének Spearman-ρ-ja (leave-one-pair-out, 19 hivatalos 1:1 pár) minden alanyon és a "
         "betegeken belül; jobbra a permutációs p (a hálónál 100, a többinél 1000 permutáció; a betegeken belül a háló "
         "és a csak-minőség ridge esetében a betegek között kevert HAM-D-vel). A csoportbecslő, a csak-demográfia és "
         "az orákulum betegeken belüli ρ-ját a tanító fold átlaga mechanikusan torzítja, ezért ott nem ábrázoljuk. "
         "Csak összesített érték; alanyonkénti klinikai pontszám az ábrán nincs.")


FIGS = {1: fig1, 2: fig2, 3: fig3, 4: fig4, 5: fig5, 6: fig6, 7: fig7, 8: fig8, 9: fig9, 10: fig10, 11: fig11,
        12: fig12, 13: fig13}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csak", default="")
    a = ap.parse_args()
    only = [int(x) for x in a.csak.split(",") if x.strip()] or list(FIGS)
    for k in only:
        FIGS[k]()
    src = OUT / "forras.csv"
    new = pd.DataFrame(SOURCES)
    if src.exists() and a.csak:
        old = pd.read_csv(src)
        new = pd.concat([old[~old["abra"].isin(new["abra"])], new]).sort_values("abra")
    new.to_csv(src, index=False, encoding="utf-8")


if __name__ == "__main__":
    main()
