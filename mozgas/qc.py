"""Felvételenkénti minőségmutatók (QC) a tisztítás után.

A mutatók leíró jellegűek; egy párból statisztikai próbát nem végzünk.
Arányok 0–1 között; a sebességmutatók a NYERS adaton, csak megbízható (frame_ok) képkocka-párokon.
"""
import numpy as np
import pandas as pd

from . import io
from .cleaning import iter_clean
from .config import DEFAULT
from .skeleton import BODY, TREE_NAMES, bone_lengths, joint_speed, tpose_mask, tree_lengths

MIN_RELIABLE = 0.70    # ennél kisebb megbízható képkocka-arány: problémás felvétel

# kizárási JAVASLAT; semmit nem zárunk ki automatikusan, csak jelölünk
EXCLUDE_RELIABLE = 0.50             # ennél kisebb megbízható arány: a felvétel egészét javasoljuk kihagyni
EXPLORATORY_TASKS = ("5",)          # rendszeresen rossz és tartalmilag bizonytalan feladat: csak feltáró elemzés
COVARIATE_TASKS = ("2",)            # a megbízható arány kovariáns, érzékenység: a problémás felvételek nélkül
BALANCE_THRESHOLDS = (0.5, 0.6, 0.7)

# a referenciától való eltéréshez: törzs, alkar, lábszár (bal–jobb átlag)
BONE_GROUPS = {
    "torzs": ["hip_mid–neck"],
    "alkar": ["left_elbow–left_wrist", "right_elbow–right_wrist"],
    "labszar": ["left_knee–left_ankle", "right_knee–right_ankle"],
}

# a riportban kiemelt fő mutatók
MAIN_METRICS = ["megbizhato_arany", "interpolalt_arany", "hosszu_kieses_arany", "osszement_frame_arany",
                "csonthossz_cv_median_pct", "pca1_magyarazott_var", "sebesseg_p99_ms", "sebesseg_5ms_feletti_arany",
                "cam_z_szoras_m", "tpose_frame_db"]


def scale_pca(kp3d, param_scale=None):
    # a nyers csonthosszak log-arányának PCA-ja; PC1 magyarázott varianciája és
    # legnagyobb |korrelációja| a param_scale komponenseivel (NaN, ha nincs param_scale)
    L = bone_lengths(kp3d)
    lr = np.log(L / np.median(L, axis=0))
    lr -= lr.mean(axis=0)
    s = np.linalg.svd(lr, compute_uv=False)
    pc1_score = lr @ np.linalg.svd(lr, full_matrices=False)[2][0]
    corr = np.nan
    if param_scale is not None:
        corr = max((abs(np.corrcoef(pc1_score, param_scale[:, i])[0, 1])
                    for i in range(param_scale.shape[1]) if param_scale[:, i].std() > 0), default=np.nan)
    return float(s[0] ** 2 / np.sum(s ** 2)), float(corr)


def qc_metrics(rec, cfg=DEFAULT, param_scale=None, pair_id=""):
    """Egy tisztított felvétel (cleaning.clean_recording / iter_clean kimenete) QC-mutatói."""
    name, fps, M = rec["name"], rec["fps"], rec["mask"]
    subject, task, _ = io.parse_name(name)
    info = rec.get("ref_info", {})
    kp = rec["kp3d"]

    # nyers ízületsebesség, csak ott, ahol mindkét képkocka megbízható
    pair = rec["frame_ok"][1:] & rec["frame_ok"][:-1]
    v = joint_speed(kp[:, BODY], fps)[pair]
    has_v = v.size > 0

    L = bone_lengths(kp)
    cv = L.std(axis=0) / L.mean(axis=0)
    pca_var, pca_corr = scale_pca(kp, param_scale)

    cam_z = rec["cam_t"][:, 2]
    own = np.median(tree_lengths(kp), axis=0)
    ref = rec["bone_ref"]

    row = {
        "felvetel": name, "alany": subject, "csoport": io.group_of(name), "feladat": task, "par": pair_id,
        "kepkockak": len(rec["t"]), "hossz_s": round(len(rec["t"]) / fps, 2),
        "fps": fps, "fps_forras": rec.get("fps_source", ""),
        "megbizhato_arany": rec["frame_ok"].mean(),
        "interpolalt_arany": M["short"][:, BODY].mean(),
        "hosszu_kieses_arany": M["long"][:, BODY].mean(),
        "gyanus_csonthossz_arany": M["len"][:, BODY].mean(),
        "gyanus_hampel_arany": M["hampel"][:, BODY].mean(),
        "osszement_frame_arany": M["frame"].mean(),
        "csonthossz_cv_median_pct": 100 * float(np.median(cv)),
        "pca1_magyarazott_var": pca_var,
        "pca1_param_scale_korr": pca_corr,
        "sebesseg_median_ms": float(np.median(v)) if has_v else np.nan,
        "sebesseg_p99_ms": float(np.percentile(v, 99)) if has_v else np.nan,
        "sebesseg_5ms_feletti_arany": float(np.mean(v > 5)) if has_v else np.nan,
        "cam_z_szoras_m": float(cam_z.std()),
        "cam_z_sebesseg_p99_ms": float(np.percentile(np.abs(np.diff(cam_z)) * fps, 99)),
    }
    for group, bones in BONE_GROUPS.items():
        idx = [TREE_NAMES.index(b) for b in bones]
        row[f"{group}_elteres_cm"] = 100 * float(np.mean(own[idx] - ref[idx]))
    row.update({
        "tpose_frame_db": int(tpose_mask(kp, fps, cfg).sum()),
        "ref_felvetel": info.get("recording", ""),
        "ref_tpose_frame_db": info.get("tpose_frames", np.nan),
        "ref_teljes_median": info.get("fallback", np.nan),
        "problemas": rec["frame_ok"].mean() < MIN_RELIABLE,
    })
    return row


def _param_scale(name, data_dir):
    try:
        return io.load_param(name, "param_scale", data_dir)
    except KeyError:
        return None


def qc_table(names=None, data_dir=io.DATA_DIR, cfg=DEFAULT, fps_info=None, pairs=None, on_record=None, refs=None):
    """QC-táblázat a felvételekre (egyenként betöltve). on_record(rec): pl. ábra mentése felvételenként.
    refs: kész alanyonkénti referencia (cleaning.subject_references); None: itt számolódik."""
    names = names or io.list_recordings(data_dir)
    pair_of = io.pair_of_subject(pairs) if pairs else {}
    rows = []
    for rec in iter_clean(names, data_dir, cfg, fps_info, refs):
        rows.append(qc_metrics(rec, cfg, _param_scale(rec["name"], data_dir), pair_of.get(io.subject_of(rec["name"]), "")))
        if on_record is not None:
            on_record(rec)
        del rec
    return pd.DataFrame(rows)


def task_comparison(qc, pair, metrics=MAIN_METRICS):
    """Egy párcsoport alanyainak mutatói feladatonként egymás mellett (sor: feladat × mutató, oszlop: alany).
    pair: egy elem az io.pair_groups() listájából (kontroll, majd beteg alanyok)."""
    subjects = pair["kontroll"] + pair["beteg"]
    sub = qc[qc["alany"].isin(subjects)]
    long = sub.melt(id_vars=["feladat", "alany"], value_vars=list(metrics), var_name="mutato")
    table = long.pivot_table(index=["feladat", "mutato"], columns="alany", values="value", aggfunc="first")
    index = pd.MultiIndex.from_product([sorted(sub["feladat"].unique()), list(metrics)], names=["feladat", "mutato"])
    return table.reindex(index=index, columns=[s for s in subjects if s in table.columns])


def group_task_summary(qc):
    """Csoportonként és feladatonként: felvételek, problémás felvételek (száma, aránya, nevük a megbízható arány
    szerint növekvő sorrendben), a megbízható arány mediánja és minimuma. Az 'összes' sorok a feladatokon,
    illetve a csoportokon összesítenek. Leíró tábla, próba nélkül."""
    def agg(d):
        bad = d[d["problemas"]].sort_values("megbizhato_arany")
        return {"felvetelek": len(d), "problemas": len(bad), "problemas_arany": len(bad) / len(d),
                "megbizhato_median": d["megbizhato_arany"].median(), "megbizhato_min": d["megbizhato_arany"].min(),
                "problemas_felvetelek": ", ".join(bad["felvetel"])}

    tasks = sorted(qc["feladat"].unique(), key=io.natural_key) + ["összes"]
    rows = []
    for g in [*[c for c in io.GROUPS.values() if c in set(qc["csoport"])], "összes"]:
        for t in tasks:
            d = qc[((qc["csoport"] == g) | (g == "összes")) & ((qc["feladat"] == t) | (t == "összes"))]
            if len(d):
                rows.append({"csoport": g, "feladat": t, **agg(d)})
    return pd.DataFrame(rows)


def threshold_balance(qc, thresholds=BALANCE_THRESHOLDS):
    """Megbízható-arány küszöbönként és feladatonként: hány kontroll- és hány betegfelvétel esne ki. Egy
    kizárási szabály csak akkor semleges, ha a két csoportból hasonló arányban vesz el."""
    rows = []
    tasks = sorted(qc["feladat"].unique(), key=io.natural_key)
    for thr in thresholds:
        for task in tasks:
            d = qc[qc["feladat"] == task]
            row = {"kuszob": thr, "feladat": task}
            for g in ("kontroll", "beteg"):
                dg = d[d["csoport"] == g]
                n_bad = int((dg["megbizhato_arany"] < thr).sum())
                row.update({f"{g}_felvetelek": len(dg), f"{g}_kiesne": n_bad,
                            f"{g}_kiesne_arany": n_bad / len(dg) if len(dg) else np.nan})
            rows.append(row)
    return pd.DataFrame(rows)


def exclusion_proposal(qc):
    """A javasolt kizárási szabály alkalmazása JELÖLÉSKÉNT (semmit nem töröl).

    Felvételenként:
    - 'kizaras': megbízható arány < EXCLUDE_RELIABLE: a felvétel egésze kimaradna;
    - 'feltaro': a feladat az EXPLORATORY_TASKS-ban van (rendszeresen rossz): csak feltáró elemzés;
    - 'kovarians': COVARIATE_TASKS-beli problémás felvétel: benne marad, a megbízható arány kovariáns, és az
      érzékenységvizsgálatban kimarad;
    - 'problemas': a többi 70% alatti felvétel (most nincs ilyen): egyedi átnézés.
    Csak a jelölt felvételek sorai; az 'indok' oszlop szövegesen.
    """
    rows = []
    for r in qc.sort_values("megbizhato_arany").itertuples():
        task, rel = str(r.feladat), r.megbizhato_arany
        if rel < EXCLUDE_RELIABLE:
            label, why = "kizaras", f"megbízható arány {rel:.0%} < {EXCLUDE_RELIABLE:.0%}"
        elif not r.problemas:
            continue
        elif task in EXPLORATORY_TASKS:
            label, why = "feltaro", (f"megbízható arány {rel:.0%} < {MIN_RELIABLE:.0%}; a(z) {task}. feladat "
                                     "rendszeresen rossz: csak feltáró elemzés")
        elif task in COVARIATE_TASKS:
            label, why = "kovarians", (f"megbízható arány {rel:.0%} < {MIN_RELIABLE:.0%} a(z) {task}. feladatban: "
                                       "kovariáns, érzékenységvizsgálatban kimarad")
        else:
            label, why = "problemas", f"megbízható arány {rel:.0%} < {MIN_RELIABLE:.0%}: egyedi átnézés"
        rows.append({"felvetel": r.felvetel, "alany": r.alany, "csoport": r.csoport, "feladat": task, "par": r.par,
                     "megbizhato_arany": rel, "megbizhato_s": rel * r.hossz_s, "javaslat": label, "indok": why})
    return pd.DataFrame(rows, columns=["felvetel", "alany", "csoport", "feladat", "par", "megbizhato_arany",
                                       "megbizhato_s", "javaslat", "indok"])


def report_tables(qc):
    """Az outputs/qc/ táblái: {fájlnév-tő: DataFrame}."""
    return {"qc_metrics": qc, "feladatok": problem_tasks(qc).reset_index(), "csoport_feladat": group_task_summary(qc),
            "kuszob_egyensuly": threshold_balance(qc), "kizarasi_javaslat": exclusion_proposal(qc)}


def problem_tasks(qc, min_share=0.5, min_recordings=2):
    """Feladatonként a problémás felvételek aránya; 'rendszeresen_rossz', ha a felvételek több mint
    min_share része problémás, és legalább min_recordings felvétel van belőle (egy párnál: mindkettő)."""
    t = qc.groupby("feladat").agg(felvetelek=("felvetel", "size"), problemas=("problemas", "sum"),
                                  megbizhato_median=("megbizhato_arany", "median"))
    t["problemas_arany"] = t["problemas"] / t["felvetelek"]
    t["rendszeresen_rossz"] = (t["problemas_arany"] > min_share) & (t["felvetelek"] >= min_recordings)
    return t.sort_values("megbizhato_median")
