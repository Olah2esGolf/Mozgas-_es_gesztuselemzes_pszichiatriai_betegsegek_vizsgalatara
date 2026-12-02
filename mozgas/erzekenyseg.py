"""Kiegészítő érzékenységvizsgálatok a fő eredményekre (leíró).

Az elsődleges és a kiegészítő elemzések (kameradőlés, végtagjellemzők, neurális hálók) fő eredményeit futtatja
újra négyféle adatváltozással, változatlan kóddal és beállításokkal. Az elsődleges eredmények és kategóriák nem
változnak, a kimenet csak azt mutatja, hogy megmaradnak-e.

Változatok (VARIANTS):
    alap  – a meglévő bemenetek változtatás nélkül (a futtató ellenőrzésként ezzel kezd: vissza kell adnia a
            közölt eredményeket);
    S1    – az 1280×720-as felbontású alanyok összes felvétele nélkül;
    S2a   – szigorúbb kizárás: minden 60% alatti megbízható arányú felvétel kimarad, a K6 egyensúly-szabály nélkül
            (a K6 a 2. feladatban kikapcsolná: 5 vs 1 alany);
    S2b   – szigorúbb kizárás: ugyanez 70%-kal (a statisztikában ez az É2; a többi elemzésben új);
    S2c   – lazább kizárás: sem K1, sem K3 (a statisztikában a K1 nélküli rész az É4);
    S3    – csak az 1–4. feladat (az 5. feladat nélkül); csak ott, ahol az 5. feladat egyáltalán szerepel
            (becslő-ellenőrzés, a kiegészítő gépi tanulás B elemzése);
    S4    – a feladat-ellenőrzésen (intake.FELADAT_PROBAK) fennakadt felvételek nélkül.

Szabályok:
- alanyszintű elhagyás (S1) és feladat-elhagyás (S3): minden bemeneti táblából (jellemzők, QC, ablakok, dőlés);
- felvétel-szintű elhagyás (S2a, S2b, S4): a jellemzőkből és a dőlésbecslésből; a becslő-ellenőrzésben az
  ablakokból is (ott ez maga az elemzés). A gépi tanulás csak-minőség alapja ilyenkor változatlan (ugyanazok az
  alanyok és feladatok), a kizárt felvétel mozgásjellemzőjét a tanító fold mediánja pótolja, mint a tervben;
- a kamerakorrekció szögei a változat adatából újra (kamera.subject_table); akinél a szög változik, annak az
  1–4. feladatos felvételeit újra forgatjuk és a 4 gyanús jellemzőt újraszámoljuk (talaj-változat);
- a neurális hálókat nem tanítjuk újra: a mentett, foldon kívüli ablak-valószínűségekből számoljuk újra az
  alanyszintű pontszámot a kihagyott felvételek, illetve alanyok nélkül (permutációs p nincs).
"""
from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import bias, io, ml, qc
from . import osszevetes as O
from .config import RANDOM_SEED

OUT_DIR = io.OUT_DIR / "erzekenyseg"
LOW_RES_WIDTH = 1280
STRICT = {"S2a": 0.60, "S2b": 0.70}
TASKS_14 = ("1", "2", "3", "4")
VARIANTS = {
    "alap": "alap (változtatás nélkül; ellenőrzés)",
    "S1": "S1: az 1280×720-as felvételek nélkül",
    "S2a": "S2a: szigorúbb kizárás (megbízható arány < 60%, a K6 nélkül)",
    "S2b": "S2b: szigorúbb kizárás (megbízható arány < 70%, a K6 nélkül)",
    "S2c": "S2c: lazább kizárás (K1 és K3 nélkül)",
    "S3": "S3: csak az 1–4. feladat (az 5. nélkül)",
    "S4": "S4: a feladat-ellenőrzésen fennakadt 21 felvétel nélkül",
}
SUSPECT_TASK = {"torzs_elore_fok | törzs": "3", "fej_elore_fok | fej": "3", "torzs_oldal_szoras_fok | törzs": "2",
                "vall_aszimmetria_szoras_cm | törzs": "2"}


# ------------------------------------------------------------------ bemenetek
def _read(path, **kw):
    return pd.read_csv(path, dtype={"feladat": str, "par": str}, **kw)


def load_inputs(out=io.OUT_DIR):
    """A meglévő kimenetek, amelyekből a változatok készülnek."""
    out = Path(out)
    return {"feat": _read(out / "features" / "features.csv"),
            "tech": _read(out / "bias" / "technikai_felvetel.csv"),
            "qc": _read(out / "qc" / "qc_metrics.csv"),
            "win": _read(out / "bias" / "ablakok.csv"),
            "vfeat": _read(out / "vegtag" / "features.csv"),
            "recs": _read(out / "kamera" / "doles_felvetel.csv"),
            "subj0": _read(out / "kamera" / "doles_alany.csv"),
            "fkorr": _read(out / "kamera" / "features_korrigalt_talaj.csv"),
            "check": _read(out / "intake" / "feladat_ellenorzes.csv")}


def variant_spec(key, D):
    """A változat adatváltozása: {'alanyok': kihagyott alanyok, 'felvetelek': kihagyott felvételek, 'feladatok':
    kihagyott feladatok, 'k1': a K1 küszöbe (None: a terv 50%-a), 'k3': alkalmazható-e a K3}."""
    spec = {"kulcs": key, "leiras": VARIANTS[key], "alanyok": set(), "felvetelek": set(), "feladatok": set(),
            "k1": None, "k3": True}
    if key == "S1":
        t = D["tech"]
        spec["alanyok"] = set(t.loc[t["kep_szelesseg_px"].astype(int) == LOW_RES_WIDTH, "alany"])
    elif key in STRICT:
        q = D["qc"]
        spec["felvetelek"] = set(q.loc[q["megbizhato_arany"] < STRICT[key], "felvetel"])
    elif key == "S2c":
        spec["k1"], spec["k3"] = 0.0, False
    elif key == "S3":
        spec["feladatok"] = {"5"}
    elif key == "S4":
        c = D["check"]
        spec["felvetelek"] = set(c.loc[~c["megfelel"].astype(bool), "felvetel"])
    return spec


def apply(df, spec, recordings=True):
    """A változat sorai: a kihagyott alanyok, feladatok és (recordings=True) felvételek nélkül; a K3 nélküli
    változatban a keves_adat mindenhol hamis."""
    if df is None:
        return None
    keep = pd.Series(True, index=df.index)
    if "alany" in df and spec["alanyok"]:
        keep &= ~df["alany"].isin(spec["alanyok"])
    if "feladat" in df and spec["feladatok"]:
        keep &= ~df["feladat"].astype(str).isin(spec["feladatok"])
    if recordings and "felvetel" in df and spec["felvetelek"]:
        keep &= ~df["felvetel"].isin(spec["felvetelek"])
    out = df[keep].copy()
    if not spec["k3"] and "keves_adat" in out:
        out["keves_adat"] = False
    return out


@contextlib.contextmanager
def k1_threshold(value):
    """A K1 küszöbének ideiglenes felülírása (qc.EXCLUDE_RELIABLE; None: változatlan)."""
    old = qc.EXCLUDE_RELIABLE
    if value is not None:
        qc.EXCLUDE_RELIABLE = value
    try:
        yield
    finally:
        qc.EXCLUDE_RELIABLE = old


# ------------------------------------------------------------------ gépi tanulás: permutáció gyorsítótárral
def _null(X, y, groups, model, n_perm, n_jobs, cache_dir, imputer=None, seed=RANDOM_SEED):
    labels, exact = ml.permutation_labels(y, groups, n_perm, seed)
    h = hashlib.sha1()
    for part in (np.nan_to_num(np.ascontiguousarray(X, float), nan=-9.87e300).tobytes(), np.asarray(y).tobytes(),
                 "|".join(map(str, groups)).encode(), f"{model}|{seed}|{n_perm}|{ml.CACHE_VERSION}".encode(),
                 repr(None if imputer is None else imputer.get_params()).encode()):
        h.update(part)
    path = Path(cache_dir) / f"null_{model}_{h.hexdigest()[:16]}.npy" if cache_dir else None
    if path is not None and path.exists():
        return np.load(path), exact
    null = ml.permutation_null(X, labels, groups, model, seed, None, n_jobs, imputer)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, null)
    return null, exact


def fit_eval(X, y, groups, n_perm, n_jobs, cache_dir, imputer=None, model="logreg", n_boot=ml.N_BOOT):
    """Beágyazott LOPO-keresztvalidáció (ml.analyze, a terv beállításaival) + permutációs null (gyorsítótárral)."""
    res = ml.analyze(X, y, groups, model, n_perm=0, n_boot=n_boot, imputer=imputer)
    if n_perm:
        res["null"], res["perm_egzakt"] = _null(X, y, groups, model, n_perm, n_jobs, cache_dir, imputer)
        res["perm_p"] = ml.perm_p(res["null"], res["auc"], res["perm_egzakt"])
    return res


def compare(y, groups, main, quality, model="logreg", n_boot=ml.N_BOOT):
    """A terv 3.5 szerint: a csak-minőség modellek közül a nagyobb AUC-jú a mérce; ΔAUC páros bootstrappal; a 5.2
    kategóriája."""
    v, best = max(quality.items(), key=lambda kv: kv[1]["auc"])
    thr = ml.THRESHOLD.get(model, 0.5)
    boot = ml.bootstrap_metrics(y, [main["scores"], best["scores"]], groups, [thr, thr], n_boot)
    lo, hi = np.percentile(boot[:, 0, 0] - boot[:, 1, 0], [2.5, 97.5])
    return {"n_alany": len(y), "n_par": len(set(groups)), "auc": main["auc"], "auc_also": main["auc_also"],
            "auc_felso": main["auc_felso"], "perm_p": main["perm_p"], "auc_minoseg": best["auc"],
            "minoseg_valtozat": v, "delta_auc": main["auc"] - best["auc"], "delta_also": float(lo),
            "delta_felso": float(hi), "kategoria": ml.ml_category(main["perm_p"], float(lo))}


# ------------------------------------------------------------------ 1. becslő-ellenőrzés
def bias_summary(stat):
    """A becslő-ellenőrzés fő megállapításai egy sorban: a páros próba legkisebb q-ja, a kevert modell (minden
    feladat) legkisebb p-je, a csak-minőség osztályozó (minden feladat) AUC-ja és p-je nyersen és illesztve."""
    p, m, c = stat["paros_qc"], stat["kevert_modell_qc"], stat["osztalyozo"]
    i = p["q_bh"].idxmin()
    row = {"paros_n_proba": len(p), "paros_min_q": p.loc[i, "q_bh"],
           "paros_min_q_hol": f"{p.loc[i, 'feladat']}. feladat, {p.loc[i, 'mutato']}",
           "paros_min_p": p["wilcoxon_p"].min(), "paros_q_alatt": int((p["q_bh"] < 0.05).sum()),
           "kevert_min_p": m["csoport_p"].min(), "kevert_n_par_min": int(p["n_par"].min())}
    for v in ("nyers", "illesztett"):
        r = c[(c["reteg"] == "összes") & (c["valtozat"] == v)]
        row[f"osztalyozo_{v}_auc"] = float(r["auc"].iloc[0]) if len(r) else np.nan
        row[f"osztalyozo_{v}_p"] = float(r["perm_p"].iloc[0]) if len(r) else np.nan
    row["kovetkeztetes"] = ("nincs csoportkülönbség" if row["paros_q_alatt"] == 0 and row["kevert_min_p"] >= 0.05
                            and row["osztalyozo_nyers_p"] >= 0.05 and row["osztalyozo_illesztett_p"] >= 0.05
                            else "van eltérés")
    return row


def run_bias(win, n_perm, n_jobs, n_boot=bias.N_BOOT):
    stat = bias.qc_statistics(win, n_boot=n_boot, n_perm=n_perm, n_jobs=n_jobs)
    return stat, bias_summary(stat)


# ------------------------------------------------------------------ 2. a terv statisztikája
def run_stats(feat, tech, qct, n_boot=O.N_BOOT):
    """A terv elsődleges és másodlagos próbái (É1–É4, É6; az É5 a finom ági tábla nélkül kimarad)."""
    plan = O.plan_features()
    rec = O.recording_table(feat, tech, qct, plan)
    bal = O.balance_table(rec)
    dec = O.rule_decisions(bal, plan)
    valid = O.validity_table(rec, dec, plan)
    primary = O.select_values(rec, dec, "elsodleges")
    prim = O.paired_tests(primary, plan, n_boot)
    mm = O.mixed_models(primary, plan)
    sens = O.sensitivity(rec, dec, plan, n_boot)
    res = O.results_table(prim, mm, sens, valid, plan)
    _, jack = O.jackknife(primary, plan, prim)
    return O.extend_results(res, None, jack), bal


# ------------------------------------------------------------------ 3. a terv A modellje (és az A3)
def run_ml_a(feat, tech, qct, win, n_perm, n_jobs, cache_dir, with_a3=True):
    plan = O.plan_features()
    rec = O.recording_table(feat, tech, qct, plan)
    dec = O.rule_decisions(O.balance_table(rec), plan)
    vals = O.select_values(rec, dec)
    subj = ml.subject_frame(rec)
    y = (subj["csoport"] == "beteg").to_numpy(int)
    groups = subj["par"].astype(str).to_numpy()
    prim = list(plan.loc[plan["csalad"] == "elsődleges", "mutato"])
    X = ml._wide(vals, subj, prim)
    qual = {v: fit_eval(ml.qc_matrix(win, subj, v)[0], y, groups, n_perm, n_jobs, cache_dir)
            for v in ("nyers", "illesztett")}
    rows = [{"elemzes": "A", **compare(y, groups, fit_eval(X, y, groups, n_perm, n_jobs, cache_dir), qual)}]
    if with_a3:
        keep = [j for j, n in enumerate(prim) if n not in ml.CAMERA_SUSPECT]
        rows.append({"elemzes": "A3", **compare(y, groups, fit_eval(X[:, keep], y, groups, n_perm, n_jobs, cache_dir),
                                                qual)})
    return rows


def run_ml_b(feat, tech, qct, win, tasks, n_perm, n_jobs, cache_dir):
    """A kiegészítő gépi tanulás B elemzése (a 10 jellemző minden megadott feladatban, hiányjelzővel), logreg."""
    plan = O.plan_features()
    rec = O.recording_table(feat, tech, qct, plan)
    subj = ml.subject_frame(rec)
    y = (subj["csoport"] == "beteg").to_numpy(int)
    groups = subj["par"].astype(str).to_numpy()
    vals_b, xp, *_ = ml.extended_values(feat, tech, qct, plan, tasks=tasks)
    cols = list(xp["mutato"])
    task_of = xp.set_index("mutato")["feladat"]
    blocks = ml.task_blocks(cols, task_of)
    X = ml._wide(vals_b, subj, cols)
    imp = ml.TaskImputer(tuple(blocks), tuple(cols), True)
    qual = {}
    for v in ("nyers", "illesztett"):
        Xq, qn = ml.qc_matrix(win, subj, v, tasks)
        qi = ml.TaskImputer(tuple(ml.task_blocks(qn, {n: n.split("|")[1] for n in qn})), tuple(qn), True)
        qual[v] = fit_eval(Xq, y, groups, n_perm, n_jobs, cache_dir, qi)
    main = fit_eval(X, y, groups, n_perm, n_jobs, cache_dir, imp)
    return [{"elemzes": f"B ({', '.join(tasks)}. feladat)", "n_oszlop": len(cols), **compare(y, groups, main, qual)}]


# ------------------------------------------------------------------ 4. a kamera dőlése és a korrigált jellemzők
TILT = ("korr_bolintas_fok", "c_bolintas_fok")


def camera_group(subj, n_boot=bias.N_BOOT, drop_subjects=()):
    """A dőlés páros összevetése (az olvasati szabály két mutatója) a teljes párcsoportokon."""
    pairs = pd.DataFrame(io.load_pairs()).rename(columns={"pair_group": "par"})
    pairs = pairs[~pairs["alany"].isin(drop_subjects)]
    pairs["par"] = pairs["par"].astype(str)
    d = pairs.merge(subj, on="alany", how="left")
    complete = set(io.complete_pair_groups(pairs.rename(columns={"par": "pair_group"}).to_dict("records")))
    rows = []
    for m in TILT:
        try:
            r = bias.paired_comparison(d[d["par"].isin(complete)][["par", "alany", "csoport", m]], [m],
                                       n_boot=n_boot).iloc[0].to_dict()
            rows.append({"mutato": m, **{k: v for k, v in r.items() if k not in ("mutato", "alternativa")},
                         "hiba": ""})
        except ValueError as e:
            rows.append({"mutato": m, "hiba": f"nem értékelhető: {e}"})
    t = pd.DataFrame(rows)
    if "wilcoxon_p" not in t:
        t["wilcoxon_p"] = np.nan
    t["elter"] = bool((t["wilcoxon_p"] < 0.05).any())
    return t


def changed_angles(subj, subj0, tol=1e-9):
    a = subj.set_index("alany")[["korr_bolintas_fok", "korr_oldaldoles_fok"]]
    b = subj0.set_index("alany")[["korr_bolintas_fok", "korr_oldaldoles_fok"]].reindex(a.index)
    diff = (a - b).abs().max(axis=1)
    return diff[diff > tol]


def corrected_features(D, subj, spec, log=print):
    """A talaj-változat korrigált jellemzőtáblája a változat szögeivel: akinél a szög változott, annak az 1–4.
    feladatos felvételein a 4 gyanús jellemzőt újraszámoljuk (kinematikai ág). Ellenőrzés: ugyanezeken a
    felvételeken az eredeti szöggel is számolunk, és ennek egyeznie kell a mentett korrigált táblával."""
    from . import kamera
    from .config import CleanConfig
    from .features import BRANCH_CONFIGS
    fk = apply(D["fkorr"], spec)
    changed = changed_angles(subj, D["subj0"])
    info = {"valtozott_alany": len(changed), "legnagyobb_szogvaltozas_fok": float(changed.max()) if len(changed) else 0.0,
            "ellenorzes_legnagyobb_elteres": np.nan}
    if not len(changed):
        return fk, info
    names = [n for n in io.list_recordings() if io.subject_of(n) in set(changed.index)
             and io.task_of(n) in kamera.CORRECT_TASKS]
    rot_new = kamera.subject_rotations(subj[subj["alany"].isin(changed.index)], "talaj")
    rot_old = kamera.subject_rotations(D["subj0"][D["subj0"]["alany"].isin(changed.index)], "talaj")
    cfg = {"kinematikai": CleanConfig.from_json(BRANCH_CONFIGS["kinematikai"])}
    log(f"    kamera: {len(changed)} alany szöge változott (legfeljebb {info['legnagyobb_szogvaltozas_fok']:.2f}°), "
        f"{len(names)} felvétel újraszámolva")
    t = kamera.corrected_features({"uj": rot_new, "eredeti": rot_old}, names=names, configs=cfg, only_branch=True)
    pairs = [tuple(s.split(" | ")) for s in ml.CAMERA_SUSPECT]
    key = ["felvetel", "jellemzo", "izuletcsoport", "ag"]
    chk = t["eredeti"].merge(D["fkorr"], on=key, suffixes=("_uj", "_mentett"))
    chk = chk[pd.MultiIndex.from_frame(chk[["jellemzo", "izuletcsoport"]]).isin(pairs)]
    info["ellenorzes_legnagyobb_elteres"] = float((chk["ertek_uj"] - chk["ertek_mentett"]).abs().max())
    out, n = kamera.replace_features(fk, t["uj"], pairs, "kinematikai")
    info["csere_sor"] = n
    return out, info


# ------------------------------------------------------------------ 5. végtagjellemzők
def run_vegtag(vfeat, feat, tech, qct, win, n_perm, n_jobs, cache_dir, n_boot=O.N_BOOT):
    from . import vegtag as V
    t = V.run_statistics(vfeat, tech, qct, None, n_boot, exploratory=False, log=lambda *a: None)
    res = t["eredmenyek"]
    ok = res[res["hiba"] == ""]
    stat = {"lista_ertekelheto": len(ok), "lista_min_q": res["q_bh"].min(),
            "lista_q_alatt": int((res["q_bh"] < 0.05).sum()), "lista_nevleges": int((ok["p"] < 0.05).sum()),
            "nevleges_jellemzok": "; ".join(f"{r.mutato} (p = {r.p:.3f}, δ = {r.cliff_delta:+.2f}, {r.kategoria})"
                                            for r in ok[ok["p"] < 0.05].itertuples())}
    dims = t["dimenziok"]
    stat["dimenzio_hordoz"] = int(((dims["lista_q_alatt"] > 0)).sum())
    subjects, y, groups, inputs = V.ml_inputs(vfeat, feat, tech, qct)
    rows = []
    for key, (X, names, tasks) in inputs.items():
        qual = {v: fit_eval(ml.qc_matrix(win, subjects, v, tasks)[0], y, groups, n_perm, n_jobs, cache_dir)
                for v in ("nyers", "illesztett")}
        rows.append({"elemzes": f"végtag ML ({key})", **compare(y, groups, fit_eval(X, y, groups, n_perm, n_jobs,
                                                                                    cache_dir), qual)})
    return res, stat, rows


# ------------------------------------------------------------------ 6. neurális hálók (újratanítás nélkül)
NN_SOURCES = {"7.7 (b)": ("nn", "b"), "7.7 (d)": ("nn", "d"),
              "7.7 (b), talaj": ("kamera/nn_talaj", "b"), "7.7 (d), talaj": ("kamera/nn_talaj", "d"),
              "szögháló (a) finom": ("nn_szogek", "finom"), "szögháló (b) nyers": ("nn_szogek", "nyers")}


def nn_scores(folder, variant, drop_recordings=(), drop_subjects=(), out=io.OUT_DIR):
    """Az együttes alanyszintű pontszám újraszámolva a mentett ablak-valószínűségekből (nn.subject_scores, majd a
    magok átlaga), a megadott felvételek és alanyok ablakai nélkül. Az együttes magjai: amelyekkel a mentett
    együttes pontszám pontosan visszajön."""
    folder = Path(out) / folder
    win = pd.read_csv(folder / "ablakok.csv", dtype={"feladat": str, "par": str})
    pred = pd.read_csv(folder / "ablak_predikciok.csv", dtype={"mag": str})
    subj = pd.read_csv(folder / "alanyok.csv", dtype={"par": str, "mag": str})
    ens = subj[(subj["kiertekeles"] == variant) & (subj["mag"] == "együttes")].reset_index(drop=True)
    pv = pred[pred["kiertekeles"] == variant].merge(win[["ablak", "felvetel", "alany", "feladat"]], on="ablak")
    seeds = sorted(pv["mag"].unique(), key=int)

    def score(p, seed_list):
        per = (p[p["mag"].isin(seed_list)].groupby(["mag", "alany", "feladat"])["p"].mean()
               .groupby(level=[0, 1]).mean().unstack(0))
        return per.reindex(ens["alany"]).mean(axis=1).fillna(0.5).to_numpy(float)

    use = None
    for k in range(1, len(seeds) + 1):
        if np.allclose(score(pv, seeds[:k]), ens["pontszam"].to_numpy(float), atol=1e-6):
            use = seeds[:k]
            break
    if use is None:
        raise ValueError(f"{folder.name}/{variant}: az együttes pontszám nem állítható vissza")
    keep = ~pv["felvetel"].isin(drop_recordings) & ~pv["alany"].isin(drop_subjects)
    s = score(pv[keep], use)
    sel = ~ens["alany"].isin(drop_subjects).to_numpy()
    return ens.loc[sel, ["par", "alany", "csoport"]].reset_index(drop=True), s[sel], use


def nn_subset(drop_recordings=(), drop_subjects=(), n_boot=ml.N_BOOT):
    rows = []
    for name, (folder, variant) in NN_SOURCES.items():
        subj, s, _ = nn_scores(folder, variant, drop_recordings, drop_subjects)
        complete = set(io.complete_pair_groups(subj.rename(columns={"par": "pair_group"}).to_dict("records")))
        m = subj["par"].isin(complete).to_numpy()
        y = (subj.loc[m, "csoport"] == "beteg").to_numpy(int)
        ev = ml.evaluate(y, s[m], subj.loc[m, "par"].astype(str).to_numpy(), "logreg", n_boot)
        rows.append({"elemzes": name, "n_alany": int(m.sum()), "n_par": len(complete), "auc": ev["auc"],
                     "auc_also": ev["auc_also"], "auc_felso": ev["auc_felso"]})
    return rows


# ------------------------------------------------------------------ 7. összesítés: megmarad-e?
ORDER = ("alap", "S1", "S2a", "S2b", "S2c", "S3", "S4")
EXISTING = {("stats", "S2b"): "a 2. feladatban azonos az É2-vel", ("stats", "S2c"): "a K1 nélküli rész az É4",
            ("korr", "S2b"): "a 2. feladatban azonos az É2-vel", ("korr", "S2c"): "a K1 nélküli rész az É4"}


def _part(parts, name, key):
    p = Path(parts) / f"{name}__{key}.csv"
    return pd.read_csv(p) if p.exists() else None


def _fmt(v, d=2):
    return "–" if v is None or not np.isfinite(v) else f"{v:.{d}f}".replace(".", ",").replace("-", "−")


def summary_rows(parts):
    """A fő eredmények változatonként, hosszú táblában: eredmény, változat, érték (szöveg), kategória, a közölt
    (alap) kategória és hogy megmarad-e; plusz egy ábratábla (pont + intervallum) a 10. ábrához."""
    rows, fig = [], []

    def add(res, key, value, cat, base_cat, keep=None, note=""):
        if keep is None:
            keep = cat == base_cat
        rows.append({"eredmeny": res, "valtozat": key, "ertek": value, "kategoria": cat, "alap_kategoria": base_cat,
                     "megmarad": "igen" if keep else "nem", "megjegyzes": note})

    for key in ORDER:
        b = _part(parts, "bias", key)
        if b is not None:
            r = b.iloc[0]
            add("becslő: nincs minőségi csoportkülönbség", key,
                f"páros min q = {_fmt(r.paros_min_q)}; kevert min p = {_fmt(r.kevert_min_p)}; osztályozó AUC "
                f"{_fmt(r.osztalyozo_nyers_auc)} (p = {_fmt(r.osztalyozo_nyers_p, 3)}) / illesztve "
                f"{_fmt(r.osztalyozo_illesztett_auc)} (p = {_fmt(r.osztalyozo_illesztett_p, 3)})",
                r.kovetkeztetes, "nincs csoportkülönbség")
        s = _part(parts, "stats", key)
        if s is not None:
            base = _part(parts, "stats", "alap").set_index("mutato")
            s = s.set_index("mutato")
            for m, lab in (("torzs_oldal_szoras_fok | törzs", "terv: törzs billegésének szórása (2.)"),
                           ("vall_aszimmetria_szoras_cm | törzs", "terv: vállaszimmetria szórása (2.)"),
                           ("torzs_elore_fok | törzs", "terv: törzs előre dőlése (3.)"),
                           ("fej_elore_fok | fej", "terv: fej előre dőlése (3.)")):
                r = s.loc[m]
                add(lab, key, f"δ = {_fmt(r.cliff_delta)} [{_fmt(r.cliff_also)}; {_fmt(r.cliff_felso)}], p = "
                    f"{_fmt(r.p, 4)}, q = {_fmt(r.q_bh, 3)}, n = {int(r.n_par)}", r.kategoria, base.loc[m, "kategoria"],
                    note=EXISTING.get(("stats", key), "") if m in ("torzs_oldal_szoras_fok | törzs",
                                                                     "vall_aszimmetria_szoras_cm | törzs") else "")
                if m in ("torzs_oldal_szoras_fok | törzs", "torzs_elore_fok | törzs"):
                    fig.append({"eredmeny": "billegés szórása (2.), δ" if "szoras" in m else "törzs előre dőlése (3.), δ",
                                "valtozat": key, "ertek": r.cliff_delta, "also": r.cliff_also, "felso": r.cliff_felso,
                                "referencia": 0.0, "skala": "Cliff-féle δ"})
            other = [m for m in base.index if base.loc[m, "csalad"] == "elsődleges" and base.loc[m, "kategoria"] == "nem kimutatható"]
            n_same = int(sum(s.loc[m, "kategoria"] == "nem kimutatható" for m in other))
            n_ne = int(sum(s.loc[m, "kategoria"] == "nem értékelhető" for m in other))
            other_cats = {s.loc[m, "kategoria"] for m in other} - {"nem kimutatható", "nem értékelhető"}
            add("terv: a többi 6 elsődleges jellemző nem kimutatható", key, f"{n_same}/{len(other)} nem kimutatható"
                + (f", {n_ne} nem értékelhető" if n_ne else ""), f"{n_same}/{len(other)}", f"{len(other)}/{len(other)}",
                note=(f"a többi {n_ne} nem értékelhető, új eltérés nincs" if n_ne and not other_cats else ""))
            sec = s[s["csalad"] == "másodlagos"]
            cat = ("nem értelmezhető" if not sec["kategoria"].isin(["névleges", "nem kimutatható"]).any()
                   else "értelmezhető")
            add("terv: másodlagos jellemzők nem értelmezhetők", key,
                "; ".join(f"{i.split(' | ')[0]}: {c}" for i, c in sec["kategoria"].items()), cat, "nem értelmezhető",
                note=("egyik sem névleges" if cat == "értelmezhető" and not (sec["kategoria"] == "névleges").any() else ""))
        a = _part(parts, "mlA", key)
        if a is not None:
            for el, lab in (("A", "terv A modellje (logreg)"), ("A3", "terv A3: a 4 kameragyanús jellemző nélkül")):
                r = a[a["elemzes"] == el].iloc[0]
                base = _part(parts, "mlA", "alap")
                bc = base[base["elemzes"] == el]["kategoria"].iloc[0]
                add(lab, key, f"AUC {_fmt(r.auc)} [{_fmt(r.auc_also)}; {_fmt(r.auc_felso)}], p = {_fmt(r.perm_p, 3)}, "
                    f"ΔAUC {_fmt(r.delta_auc)} [{_fmt(r.delta_also)}; {_fmt(r.delta_felso)}], n = {int(r.n_alany)}",
                    r.kategoria, bc)
                if el == "A":
                    fig.append({"eredmeny": "terv A modellje, AUC", "valtozat": key, "ertek": r.auc, "also": r.auc_also,
                                "felso": r.auc_felso, "referencia": 0.5, "skala": "AUC"})
        mb = _part(parts, "mlB", key)
        if mb is not None:
            r = mb.iloc[0]
            bc = _part(parts, "mlB", "alap").iloc[0]["kategoria"]
            add("B: a 10 jellemző minden feladatban (logreg; leíró)", key,
                f"{r.elemzes}: AUC {_fmt(r.auc)} [{_fmt(r.auc_also)}; {_fmt(r.auc_felso)}], p = {_fmt(r.perm_p, 3)}, "
                f"csak-minőség {_fmt(r.auc_minoseg)}, ΔAUC {_fmt(r.delta_auc)} [{_fmt(r.delta_also)}; {_fmt(r.delta_felso)}]",
                r.kategoria, bc)
        k = _part(parts, "kamera", key)
        if k is not None:
            t = k.set_index("mutato")
            txt = "; ".join(f"{'talaj' if m == 'korr_bolintas_fok' else 'c)'}: "
                            + (f"{_fmt(t.loc[m, 'kontroll_median'], 1)}° vs {_fmt(t.loc[m, 'beteg_median'], 1)}°, p = "
                               f"{_fmt(t.loc[m, 'wilcoxon_p'], 4)}" if pd.notna(t.loc[m, "wilcoxon_p"]) else "nem értékelhető")
                            for m in TILT)
            add("kamera: a dőlés eltér a csoportok között", key, txt + f"; változott szögű alany: {int(k['valtozott_szogu_alany'].iloc[0])}",
                "eltér" if bool(k["elter"].iloc[0]) else "nem tér el", "eltér")
        c = _part(parts, "korr", key)
        if c is not None:
            base = _part(parts, "korr", "alap").set_index("mutato")
            t = c.set_index("mutato")
            for m, lab in (("torzs_oldal_szoras_fok | törzs", "korrigált (talaj): billegés szórása"),
                           ("torzs_elore_fok | törzs", "korrigált (talaj): törzs előre dőlése"),
                           ("fej_elore_fok | fej", "korrigált (talaj): fej előre dőlése")):
                r = t.loc[m]
                add(lab, key, f"δ = {_fmt(r.cliff_delta)} [{_fmt(r.cliff_also)}; {_fmt(r.cliff_felso)}], p = {_fmt(r.p, 3)}",
                    r.kategoria, base.loc[m, "kategoria"])
            cm = _part(parts, "korr_ml", key)
            if cm is not None:
                r = cm.iloc[0]
                add("korrigált (talaj): terv A modellje", key,
                    f"AUC {_fmt(r.auc)} [{_fmt(r.auc_also)}; {_fmt(r.auc_felso)}], p = {_fmt(r.perm_p, 3)}, "
                    f"ΔAUC {_fmt(r.delta_auc)} [{_fmt(r.delta_also)}; {_fmt(r.delta_felso)}]", r.kategoria,
                    _part(parts, "korr_ml", "alap").iloc[0]["kategoria"])
        v = _part(parts, "vegtag", key)
        if v is not None:
            r0 = v.iloc[0]
            add("végtag: egyik lista-jellemző sem q < 0,05", key,
                f"min q = {_fmt(r0.lista_min_q)}; névleges: {r0.nevleges_jellemzok if isinstance(r0.nevleges_jellemzok, str) else '–'}",
                "egyik sem" if int(r0.lista_q_alatt) == 0 else f"{int(r0.lista_q_alatt)} q < 0,05", "egyik sem")
            base = _part(parts, "vegtag", "alap")
            for el in ("végtag ML (a)", "végtag ML (b)"):
                r = v[v["elemzes"] == el].iloc[0]
                add(f"{el} (logreg)", key, f"AUC {_fmt(r.auc)} [{_fmt(r.auc_also)}; {_fmt(r.auc_felso)}], p = "
                    f"{_fmt(r.perm_p, 3)}, ΔAUC {_fmt(r.delta_auc)} [{_fmt(r.delta_also)}; {_fmt(r.delta_felso)}]",
                    r.kategoria, base[base["elemzes"] == el]["kategoria"].iloc[0])
                if el == "végtag ML (a)":
                    fig.append({"eredmeny": "végtag ML (a), AUC", "valtozat": key, "ertek": r.auc, "also": r.auc_also,
                                "felso": r.auc_felso, "referencia": 0.5, "skala": "AUC"})
        n = _part(parts, "nn", key)
        if n is not None:
            base = _part(parts, "nn", "alap").set_index("elemzes")
            for r in n.itertuples():
                a0 = base.loc[r.elemzes, "auc"]
                add(f"háló {r.elemzes} (újratanítás nélkül, leíró; megmarad, ha az AUC legfeljebb 0,05-tel változik)",
                    key, f"AUC {_fmt(r.auc)} [{_fmt(r.auc_also)}; {_fmt(r.auc_felso)}], n = {r.n_alany}",
                    f"AUC {_fmt(a0)} → {_fmt(r.auc)}", f"AUC {_fmt(a0)}", keep=abs(r.auc - a0) <= 0.05)
    return pd.DataFrame(rows), pd.DataFrame(fig)


def summary_markdown(long):
    """Széles tábla: eredmény × változat, cellában 'megmarad' / 'nem' és a kategória."""
    cols = [k for k in ORDER if k in set(long["valtozat"])]
    lines = ["| eredmény | közölt kategória | " + " | ".join(cols[1:]) + " |",
             "|---|---|" + "---|" * (len(cols) - 1)]
    for res, d in long.groupby("eredmeny", sort=False):
        d = d.set_index("valtozat")
        cells = []
        for k in cols[1:]:
            if k not in d.index:
                cells.append("–")
                continue
            r = d.loc[k]
            # ○: a változatban nem értékelhető (nem ellentmondás, csak nincs elég párcsoport)
            mark = ("✓" if r["megmarad"] == "igen" else
                    "○" if str(r["kategoria"]) == "nem értékelhető" or "nem értékelhető" in str(r["megjegyzes"]) else "✗")
            cells.append(f"{mark} {r['kategoria']}" + (f" ({r['megjegyzes']})" if isinstance(r["megjegyzes"], str) and r["megjegyzes"] else ""))
        base = d.loc["alap", "kategoria"] if "alap" in d.index else d.iloc[0]["alap_kategoria"]
        lines.append(f"| {res} | {base} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
