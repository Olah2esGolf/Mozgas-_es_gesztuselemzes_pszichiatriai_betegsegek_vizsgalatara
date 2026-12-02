"""Kétfejű neurális háló ízületi szögeken: a csoport (beteg / kontroll) és a súlyosság (HAM-D) egyszerre.

Feltáró elemzés; minden kategória leíró. A kimenet (outputs/nn_sulyossag/)
alanyonkénti HAM-D értékeket tartalmaz: ÉRZÉKENY, nem verziókezelt.

KÉRDÉS: a szögháló (mozgas/nn_szogek.py, (a) finom változat) bemenetéből egy közös törzzsel és két kimeneti fejjel
tanulva becsülhető-e a súlyosság, a teljes mintán túl a csoport ismeretén és a betegeken belül is?

- A HAM-D és a BDI CÉLVÁLTOZÓ, soha nem bemenet; a csoportcímke sem bemenet. A BDI-t nem használjuk.
- Bemenet: a szögháló (a) változata (nn_szogek.VARIANTS["finom"]): 8 ízületi szög és szögsebességük, az ablak időbeli
  átlaga kivonva, a finom ágból, a megbízhatatlan képkockák kizárva; CSAK a 2. és a 4. feladat ablakai.
- Alanyok: a 19 hivatalos 1:1 pár (38 alany; io.load_pairs_1to1). Keresztvalidáció: leave-one-pair-out (19 fold).
- Háló: a 7.7 TCN-je változatlanul (nn.build_multi), a közös jellemzővektoron két lineáris fej: logit (osztályozás) és
  a standardizált HAM-D (regresszió). A HAM-D standardizálása foldonként, a tanító alanyokon (átlag, szórás).
- Veszteség: W_CLS · osztálysúlyozott BCE + W_REG · négyzetes hiba (a standardizált HAM-D-n), W_CLS = W_REG = 1,
  előre rögzítve. Minden más (ablakok, 600 lépés, AdamW, AR(1) zaj, 3 mag együttese, 10 mag) a szögháló szerint.
- Alanyszintű pontszám: feladatonként az ablakok átlaga, majd a két feladat átlaga (mindkét fejre).
- Permutáció (100-100, a teljes keresztvalidációval):
  P1: a (csoport, HAM-D) együtt cserél páron belül → az AUC és a minden alanyon mért ρ nullja;
  P2: a HAM-D szabad keverése a 19 beteg között, a csoport változatlan → a betegeken belüli ρ nullja.
- Kiegészítő, leíró: ugyanez egy fejjel (csak csoport: W_REG = 0; csak HAM-D: W_CLS = 0), permutáció nélkül.
- Összevetés: a B elemzés (outputs/sulyossag/) klasszikus modelljei ugyanezeken az alanyokon és párokon, és a
  csak-minőség modell a 2. és a 4. feladat QC-mutatóiból (osztályozás: L2 logisztikus regresszió; regresszió: ridge).
"""
import hashlib
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import io, ml, nn
from . import nn_szogek  # noqa: F401  (bejegyzi a szögbemenetet és a "finom" változatot)
from . import sulyossag as S
from .config import RANDOM_SEED

JELOLES = ("Feltáró elemzés, minden kategória leíró. "
           "ÉRZÉKENY: alanyonkénti HAM-D, nem verziókezelt.")
OUT_DIR = io.OUT_DIR / "nn_sulyossag"
REF_SULYOSSAG = io.OUT_DIR / "sulyossag"
REF_SZOGEK = io.OUT_DIR / "nn_szogek"

TASKS = ("2", "4")
INPUT_VARIANT = "finom"        # nn_szogek: finom ág, a megbízhatatlan képkockák kizárva
TARGET = "hamd"
W_CLS, W_REG = 1.0, 1.0        # a veszteség súlyai (előre rögzítve, nem hangolva)
HEADS = {
    "mt": {"nev": "(a) kétfejű: csoport + HAM-D", "w_cls": W_CLS, "w_reg": W_REG},
    "cls": {"nev": "(k1) kiegészítő: csak a csoport", "w_cls": W_CLS, "w_reg": 0.0},
    "reg": {"nev": "(k2) kiegészítő: csak a HAM-D", "w_cls": 0.0, "w_reg": W_REG},
}
HEAD_ORDER = ("mt", "cls", "reg")
PRIMARY = "mt"
REG_INIT_OFFSET = 1_000_003    # a regressziós fej inicializálásának magja: nn.fold_seed(mag, REG_INIT_OFFSET + fold)
FLIP_TARGET = 60.0             # szivárgás-próba: a teszt pár HAM-D-je → FLIP_TARGET − HAM-D
QC_RHO = S.QC_RHO              # minőségi gyanú: |ρ| ≥ 0,3
N_PERM = nn.N_PERM             # 100 (P1 és P2 külön)
N_PERM_QUALITY = ml.N_PERM     # 1000 (a csak-minőség modellek)
CACHE_VERSION = 2              # 2: a standardizált kimenet is a gyorsítótárban
CONFIG = {"SULY_TASKS": list(TASKS), "SULY_INPUT": INPUT_VARIANT, "SULY_TARGET": TARGET, "SULY_W_CLS": W_CLS,
          "SULY_W_REG": W_REG, "SULY_REG_INIT_OFFSET": REG_INIT_OFFSET, "SULY_PAIRS": "1:1 (par)",
          "SULY_CACHE_VERSION": CACHE_VERSION}


def head_label(h):
    return HEADS[h]["nev"]


def config_dict():
    return {**nn.config_dict(), **CONFIG, "HEADS": HEADS}


# ------------------------------------------------------------------ adat
def pairs_1to1(path=io.PAIRS_FILE):
    """A hivatalos 1:1 párok az nn.build_dataset alakjában (a 'pair_group' helyén a pár)."""
    return [{"pair_group": r[io.PAR_COLUMN], "alany": r["alany"], "csoport": r["csoport"]}
            for r in io.load_pairs_1to1(path)]


def build(clean_dir=nn.CLEAN_DIR, pairs=None, tasks=TASKS):
    """A 2. és a 4. feladat felvételei a finom ágból, a teljes 1:1 párok alanyaival (a recs 'par' oszlopa a pár)."""
    pairs = pairs_1to1() if pairs is None else pairs
    return nn.prepare(nn.build_dataset(clean_dir, pairs, tasks))


def subject_targets(data, alanyok, target=TARGET):
    """Az alanyok (par, alany, csoport) a 7.6 sorrendjében, a célváltozóval (az alanytáblából, ÉRZÉKENY)."""
    subj = nn.subject_table(data)
    a = alanyok.assign(alany=alanyok["alany"].astype(str)).drop_duplicates("alany").set_index("alany")
    subj = subj.assign(**{target: subj["alany"].map(a[target]).astype(float)})
    if subj[target].isna().any():
        raise ValueError(f"hiányzó {target}: {subj.loc[subj[target].isna(), 'alany'].tolist()}")
    return subj


# ------------------------------------------------------------------ tanítás és kiértékelés
def cv_specs(subjects, labels, targets, seed_list, tag=None, flip_test=False):
    """Egy teljes leave-one-pair-out kör modelljei magonként (mag-főrendben); labels: csoport (0/1), targets: HAM-D."""
    lab = tuple(zip(subjects["alany"], (int(v) for v in labels)))
    tg = tuple(zip(subjects["alany"], (float(v) for v in targets)))
    return [dict(seed=s, k=k, group=g, labels=lab, targets=tg, tag=tag, flip_test=flip_test)
            for s in seed_list for k, g in enumerate(nn.outer_groups(subjects))]


def _forward(model, x, pool_mask, task):
    """A MultiTCN (nn.build_multi) törzse, majd a két fej a közös jellemzővektoron: (logit, regresszió), (B, M)."""
    torch = nn._torch()
    F = torch.nn.functional
    act = F.gelu
    h = act(model.down(act(model.inp(x))))
    for conv in model.blocks:
        h = h + act(conv(model.drop(h)))
    B, _, L2 = h.shape
    h = h.view(B, model.M, nn.HIDDEN, L2)
    m = pool_mask[:, :, ::2][..., :L2]
    pooled = (h * m[:, :, None]).sum(-1) / m.sum(-1, keepdim=True).clamp(min=1.0)
    feat = torch.cat([model.drop(pooled), F.one_hot(task, model.n_tasks).float()], -1)
    logit = torch.einsum("bmf,mf->bm", feat, model.head_w) + model.head_b
    reg = torch.einsum("bmf,mf->bm", feat, model.reg_w) + model.reg_b
    return logit, reg


def build_model(specs, c_in):
    """M független kétfejű modell: a törzs és az osztályozó fej a 7.7 inicializálásával (nn.fold_seed(mag, fold)), a
    regressziós fej egy külön, rögzített magból."""
    torch = nn._torch()
    M = len(specs)
    model = nn.build_multi(M, c_in)
    for m, sp in enumerate(specs):
        torch.manual_seed(nn.fold_seed(sp["seed"], sp["k"]))
        model.load_single(m, nn.build_model(c_in))
    F_ = nn.HIDDEN + len(nn.TASKS)
    w, b = torch.zeros(M, F_), torch.zeros(M)
    for m, sp in enumerate(specs):
        torch.manual_seed(nn.fold_seed(sp["seed"], REG_INIT_OFFSET + sp["k"]))
        lin = torch.nn.Linear(F_, 1)
        w[m], b[m] = lin.weight.detach()[0], lin.bias.detach()[0]
    model.reg_w = torch.nn.Parameter(w)
    model.reg_b = torch.nn.Parameter(b)
    return model


def train_eval(dd, data, head, specs, steps=nn.STEPS, detail=False, variant=INPUT_VARIANT):
    """M = len(specs) kétfejű modell tanítása egyszerre (mint az nn.train_eval), majd a kiértékelésük a saját teszt
    párjukon. A véletlen sorozat (mintavétel, dropout, zaj) a fejtől független (nn.chunk_seed a bemenet-változattal),
    így a három fej ugyanazokat a kötegeket látja.

    Visszaad modellenként: head, seed, k, group, tag, subjects, scores (P(beteg)), reg (becsült HAM-D, a tanító fold
    skáláján visszaalakítva), mu, sd, n_ablak_nelkul, train_subjects, train_groups; detail: windows, p, r, loss."""
    torch = nn._torch()
    dev = dd["device"]
    M = len(specs)
    w_cls, w_reg = HEADS[head]["w_cls"], HEADS[head]["w_reg"]
    spec = nn.variant_spec(variant)
    recs = data["recs"]
    alany = recs["alany"].astype(str).to_numpy()
    par = recs["par"].astype(str).to_numpy()
    tab, cnt = dd["tabs"][spec["ablak_szuro"]]
    cnt_np = cnt.cpu().numpy()
    lab_rec = np.zeros((M, len(recs)), np.float32)
    z_rec = np.zeros((M, len(recs)), np.float32)
    mu, sd = np.zeros(M), np.ones(M)
    lists, tests = [], []
    for m, sp in enumerate(specs):
        lab, tg = dict(sp["labels"]), dict(sp["targets"])
        test = par == str(sp["group"])
        if sp.get("flip_test"):
            for a in set(alany[test]):
                lab[a] = 1 - lab[a]
                tg[a] = FLIP_TARGET - tg[a]
        tr = np.flatnonzero(~test & (cnt_np > 0))
        v = np.array([tg[a] for a in sorted(set(alany[tr]))], float)
        mu[m] = v.mean()
        sd[m] = v.std() if v.std() > 0 else 1.0
        lab_rec[m] = np.array([lab[a] for a in alany], np.float32)
        z_rec[m] = ((np.array([tg[a] for a in alany], float) - mu[m]) / sd[m]).astype(np.float32)
        lists.append(tr)
        tests.append(test)
    nR = np.array([len(x) for x in lists])
    train_list = np.zeros((M, nR.max()), np.int64)
    for m, x in enumerate(lists):
        train_list[m, :len(x)] = x
    pos = np.array([lab_rec[m, lists[m]].sum() for m in range(M)])
    pw = (nR - pos) / np.maximum(pos, 1.0)

    seed_c = nn.chunk_seed(variant, specs)
    torch.manual_seed(seed_c)
    gen = torch.Generator(device=dev).manual_seed(seed_c)
    c_in = nn.n_inputs(variant)
    model = build_model(specs, c_in)
    torch.manual_seed(seed_c)
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=nn.LR, weight_decay=nn.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(steps, 1))
    bank = nn.noise_bank(gen, dev)
    t_list, t_nR = torch.as_tensor(train_list, device=dev), torch.as_tensor(nR, device=dev)
    t_y, t_z = torch.as_tensor(lab_rec, device=dev), torch.as_tensor(z_rec, device=dev)
    t_pw = torch.as_tensor(pw, dtype=torch.float32, device=dev)
    sp_ = torch.nn.functional.softplus
    model.train()
    hist, acc = [], torch.zeros(3, M, device=dev)
    for step in range(steps):
        ri = (torch.rand(M, nn.BATCH, generator=gen, device=dev) * t_nR[:, None]).long()
        rec = t_list.gather(1, torch.minimum(ri, t_nR[:, None] - 1))
        si = (torch.rand(M, nn.BATCH, generator=gen, device=dev) * cnt[rec]).long()
        start = tab[rec, torch.minimum(si, cnt[rec] - 1)]
        inp, pm = nn.make_input(dd, rec.reshape(-1), start.reshape(-1), variant, M, aug=(gen, bank))
        with nn._autocast(dev):
            logit, reg = _forward(model, inp, pm.view(M, nn.BATCH, -1).transpose(0, 1), dd["task"][rec].T)
        logit, reg = logit.float(), reg.float()
        y = t_y.gather(1, rec).T                                                          # (B, M)
        z = t_z.gather(1, rec).T
        l_cls = (t_pw * y * sp_(-logit) + (1 - y) * sp_(logit)).mean(0)
        l_reg = ((reg - z) ** 2).mean(0)
        terms = ([w_cls * l_cls] if w_cls else []) + ([w_reg * l_reg] if w_reg else [])
        loss_m = terms[0] if len(terms) == 1 else terms[0] + terms[1]
        opt.zero_grad(set_to_none=True)
        loss_m.sum().backward()
        opt.step()
        sched.step()
        acc += torch.stack([loss_m, l_cls, l_reg]).detach()
        if (step + 1) % nn.LOSS_BLOCK == 0 or step + 1 == steps:
            hist.append((acc / ((step % nn.LOSS_BLOCK) + 1)).cpu().numpy())
            acc.zero_()
    model.eval()

    W = data["windows"]
    valid_w = W["b_ervenyes"].to_numpy() if spec["ablak_szuro"] else np.ones(len(W), bool)
    win_rec = W["rec"].to_numpy()
    per_model = [np.flatnonzero(np.isin(win_rec, np.flatnonzero(t)) & valid_w) for t in tests]
    probs = [np.empty(len(w)) for w in per_model]
    regs = [np.empty(len(w)) for w in per_model]
    Wmax = max(1, max(len(w) for w in per_model))
    w_rec = torch.as_tensor(np.array(W["rec"], np.int64), device=dev)
    w_start = torch.as_tensor(np.array(W["kezdet"], np.int64), device=dev)
    EB = nn.EVAL_BATCH
    with torch.no_grad():
        for b in range(0, Wmax, EB):
            ids = np.zeros((M, EB), np.int64)
            ok = np.zeros((M, EB), bool)
            for m, w in enumerate(per_model):
                part = w[b:b + EB]
                ids[m, :len(part)] = part if len(part) else 0
                ok[m, :len(part)] = True
            t_ids = torch.as_tensor(ids.reshape(-1), device=dev)
            inp, pm = nn.make_input(dd, w_rec[t_ids], w_start[t_ids], variant, M)
            task = dd["task"][w_rec[t_ids]].view(M, EB).T
            with nn._autocast(dev):
                logit, reg = _forward(model, inp, pm.view(M, EB, -1).transpose(0, 1), task)
            p = torch.sigmoid(logit.float()).T.cpu().numpy()
            r = reg.float().T.cpu().numpy()
            for m in range(M):
                n = ok[m].sum()
                if n:
                    probs[m][b:b + n] = p[m, :n]
                    regs[m][b:b + n] = r[m, :n]
    hist = np.array(hist) if hist else np.zeros((0, 3, M))
    out = []
    for m, sp in enumerate(specs):
        test_subj = sorted(set(alany[tests[m]]), key=io.natural_key)
        Wm = W.iloc[per_model[m]]
        sc = nn.subject_scores(Wm, probs[m], test_subj)
        rz = nn.subject_scores(Wm, regs[m], test_subj)
        miss = ~np.isfinite(sc)
        res = {"head": head, "variant": head, "seed": sp["seed"], "k": sp["k"], "group": str(sp["group"]),
               "tag": sp.get("tag"), "flip_test": bool(sp.get("flip_test")), "subjects": test_subj,
               "scores": np.where(miss, 0.5, sc), "reg": np.where(miss, mu[m], mu[m] + sd[m] * rz),
               "reg_z": np.where(miss, 0.0, rz),
               "mu": float(mu[m]), "sd": float(sd[m]), "n_ablak_nelkul": int(miss.sum()),
               "train_subjects": sorted(set(alany[lists[m]])), "train_groups": sorted(set(par[lists[m]]))}
        if detail:
            res.update({"windows": Wm.index.to_numpy(), "p": probs[m], "r": mu[m] + sd[m] * regs[m],
                        "loss": hist[:, :, m]})
        out.append(res)
    return out


def run_specs(dd, data, head, specs, max_models=nn.MAX_MODELS, steps=nn.STEPS, detail=False, log=print, label=""):
    t0 = time.perf_counter()
    chunks = [specs[i:i + max_models] for i in range(0, len(specs), max_models)]
    out = []
    for j, ch in enumerate(chunks, 1):
        out += train_eval(dd, data, head, ch, steps, detail)
        if log is not None:
            el = time.perf_counter() - t0
            log(f"    {label}{head}: {j}/{len(chunks)} menet ({el / 60:.1f} perc)")
    return out


def collect(results, subjects):
    """{(fej, mag): (P, HAM-D-becslés, standardizált becslés)} az alanyok sorrendjében. A standardizált becslés a
    háló kimenete a fold skálázása nélkül: a rangsorolás (ρ) ezen történik, mert a visszaalakításban a tanító fold
    átlaga (a kihagyott pár nélkül) a kihagyott értékkel mechanikusan ellentétesen mozog."""
    idx = {a: i for i, a in enumerate(subjects["alany"])}
    out = {}
    for r in results:
        vecs = out.setdefault((r["head"], r["seed"]), tuple(np.full(len(subjects), np.nan) for _ in range(3)))
        for a, sp, sr, sz in zip(r["subjects"], r["scores"], r["reg"], r["reg_z"]):
            vecs[0][idx[a]], vecs[1][idx[a]], vecs[2][idx[a]] = sp, sr, sz
    return out


def ensemble(scores, head, seed_list):
    """A magok átlaga: (P, HAM-D-becslés, standardizált becslés)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return tuple(np.nanmean(np.vstack([scores[(head, s)][j] for s in seed_list]), axis=0) for j in range(3))


def leakage_rows(base, flipped, tol=1e-6):
    """Szivárgás-próba: ugyanaz a menet, de minden modellben a saját teszt párjának csoportja megfordítva és a HAM-D-je
    FLIP_TARGET − HAM-D → egyik fej tesztbecslése sem változhat (és a standardizálás sem, mert a tanító alanyokból
    jön)."""
    fb = {(r["head"], r["seed"], r["group"]): r for r in base}
    rows = []
    for r in flipped:
        b = fb[(r["head"], r["seed"], r["group"])]
        dp = float(np.max(np.abs(np.asarray(b["scores"]) - np.asarray(r["scores"]))))
        dr = float(np.max(np.abs(np.asarray(b["reg"]) - np.asarray(r["reg"]))))
        rows.append({"fej": r["head"], "mag": r["seed"], "teszt_par": r["group"], "max_elteres_p": dp,
                     "max_elteres_hamd": dr, "rendben": bool(dp <= tol and dr <= 1e-4)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ permutáció
def joint_permutations(y, hamd, pairs, n_perm, seed=RANDOM_SEED):
    """P1: a (csoport, HAM-D) együtt cserél páron belül (S.within_pair_permutations; ugyanazok a címke-kiosztások,
    mint az ml.permutation_labels-é). Visszaad: (címkék [n, alany], HAM-D [n, alany], egzakt)."""
    idx, exact = S.within_pair_permutations(y, pairs, n_perm, seed)
    return np.asarray(y)[idx], np.asarray(hamd, float)[idx], exact


def patient_permutations(y, hamd, n_perm, seed=RANDOM_SEED + 2):
    """P2: a HAM-D szabad keverése a betegek között; a csoport és a kontrollok HAM-D-je változatlan."""
    y = np.asarray(y, int)
    hamd = np.asarray(hamd, float)
    pat = np.flatnonzero(y == 1)
    rng = np.random.default_rng(seed)
    tg = np.tile(hamd, (n_perm, 1))
    for i in range(n_perm):
        tg[i, pat] = hamd[pat][rng.permutation(len(pat))]
    return np.tile(y, (n_perm, 1)), tg, False


def _cache_dir(cache_dir, data, steps, seed_list):
    h = hashlib.sha256()
    h.update(json.dumps({**config_dict(), "STEPS": steps, "magok": list(seed_list)}, sort_keys=True,
                        default=str).encode())
    h.update(nn.data_checksum(data).encode())
    d = Path(cache_dir) / h.hexdigest()[:16]
    d.mkdir(parents=True, exist_ok=True)
    return d


def permutation_scores(dd, data, subjects, head, scheme, lab_perm, tg_perm, seed_list, steps=nn.STEPS,
                       max_models=nn.MAX_MODELS, cache_dir=None, log=print):
    """Minden permutációra és magra a teljes keresztvalidáció; menetenként néhány permutáció, a kész menetek a
    cache_dir-ben (megszakítás után ugyanaz a parancs folytatja). Visszaad: (P, HAM-D) [n_perm, n_mag, n_alany]."""
    groups = nn.outer_groups(subjects)
    P = nn.perms_per_chunk(len(seed_list), len(groups), max_models)
    cdir = _cache_dir(cache_dir, data, steps, seed_list) if cache_dir is not None else None
    n = len(lab_perm)
    out_p = np.full((n, len(seed_list), len(subjects)), np.nan)
    out_r = np.full_like(out_p, np.nan)
    out_z = np.full_like(out_p, np.nan)
    blocks = [list(range(i, min(i + P, n))) for i in range(0, n, P)]
    t0, done = time.perf_counter(), 0
    for j, block in enumerate(blocks, 1):
        f = None
        if cdir is not None:
            hh = hashlib.sha256(np.ascontiguousarray(lab_perm[block]).tobytes()
                                + np.ascontiguousarray(tg_perm[block]).tobytes()).hexdigest()[:16]
            f = cdir / f"{head}_{scheme}_{hh}.npz"
            if f.exists():
                with np.load(f) as z:
                    out_p[block], out_r[block], out_z[block] = z["p"], z["r"], z["z"]
                continue
        specs = []
        for i in block:
            specs += cv_specs(subjects, lab_perm[i], tg_perm[i], seed_list, tag=f"{scheme}:{i}")
        res = train_eval(dd, data, head, specs, steps)
        sc = collect([{**r, "seed": (r["tag"], r["seed"])} for r in res], subjects)
        for i in block:
            for si, s in enumerate(seed_list):
                out_p[i, si], out_r[i, si], out_z[i, si] = sc[(head, (f"{scheme}:{i}", s))]
        if f is not None:
            np.savez(f, p=out_p[block], r=out_r[block], z=out_z[block])
        done += 1
        if log is not None:
            el = time.perf_counter() - t0
            left = len(blocks) - j
            log(f"    permutáció {head}/{scheme}: {block[-1] + 1}/{n} ({el / 60:.1f} perc, hátra "
                f"~{el / done * left / 60:.1f} perc)")
    return out_p, out_r, out_z


def null_stats(out_p, out_r, out_z, lab_perm, tg_perm, n_seeds):
    """Permutációnként az első n_seeds mag együttesének statisztikái a permutált célokkal (ρ a standardizált
    becslésen, MAE a HAM-D-skálán, mint a megfigyeltnél)."""
    rows = []
    for i in range(len(lab_perm)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            p, r, z = (np.nanmean(o[i, :n_seeds], axis=0) for o in (out_p, out_r, out_z))
        y, t = lab_perm[i], tg_perm[i]
        pat = y == 1
        rows.append({"permutacio": i, "auc": ml.auc(y, p), "rho_mind": S.spearman(z, t), "mae_mind": S.mae(r, t),
                     "rho_beteg": S.spearman(z[pat], t[pat]), "mae_beteg": S.mae(r[pat], t[pat]),
                     "rho_mind_hamd_skala": S.spearman(r, t), "rho_beteg_hamd_skala": S.spearman(r[pat], t[pat])})
    return pd.DataFrame(rows)


def perm_p_hi(null, observed):
    """(1 + #{null ≥ megfigyelt}) / (1 + n); NaN null → nem számít találatnak."""
    null = np.asarray(null, float)
    if not len(null) or not np.isfinite(observed):
        return np.nan
    return float((1 + np.sum(np.nan_to_num(null, nan=-np.inf) >= observed - 1e-12)) / (1 + len(null)))


def perm_p_lo(null, observed):
    null = np.asarray(null, float)
    if not len(null) or not np.isfinite(observed):
        return np.nan
    return float((1 + np.sum(np.nan_to_num(null, nan=np.inf) <= observed + 1e-12)) / (1 + len(null)))


# ------------------------------------------------------------------ összehasonlítási alapok
def group_estimate(P, y, hamd, pairs):
    """Csoportbecslő pontszám a háló P(beteg)-éből: P · (a tanító fold betegeinek átlaga) + (1 − P) · (a
    kontrolljaié); és a csoport-orákulum (a valódi csoport tanító fold-átlaga), mint a B (a)-ban (S.group_model)."""
    y, hamd, pairs = np.asarray(y, int), np.asarray(hamd, float), np.asarray(pairs).astype(str)
    score, oracle, base_pat = (np.full(len(y), np.nan) for _ in range(3))
    for g in ml._sorted_groups(pairs):
        test = pairs == g
        tr = ~test
        m1, m0 = hamd[tr & (y == 1)].mean(), hamd[tr & (y == 0)].mean()
        score[test] = P[test] * m1 + (1 - P[test]) * m0
        oracle[test] = np.where(y[test] == 1, m1, m0)
        base_pat[test] = m1
    return score, oracle, base_pat


def quality_models(windows_bias, subjects, y, hamd, n_perm=N_PERM_QUALITY, n_boot=ml.N_BOOT, n_jobs=1,
                   cache_dir=None, tasks=TASKS, seed=RANDOM_SEED, log=print):
    """A csak-minőség modellek a 2. és a 4. feladat QC-mutatóiból (ml.qc_matrix), ugyanazokon az alanyokon és párokon:
    - osztályozás: L2 logisztikus regresszió (nn.matched_quality: beágyazott LOPO, 1000 páron belüli permutáció);
    - regresszió: ridge a HAM-D-re (S.nested_cv, a B (a) rácsa), P1-null (páron belüli csere) és P2-null (a betegek
      közötti szabad keverés; a betegeken belüli ρ-ra), n_perm-mel.
    Változatonként (nyers, illesztett). Visszaad: {"osztalyozas": {változat: eredmény}, "regresszio": {...}}."""
    pairs = subjects["par"].astype(str).to_numpy()
    cls = nn.matched_quality(windows_bias, subjects, y, pairs, n_perm, n_boot, n_jobs, tasks=tasks)
    idx1, exact1 = S.within_pair_permutations(y, pairs, n_perm, seed)
    pat = np.flatnonzero(np.asarray(y) == 1)
    rng = np.random.default_rng(seed + 2)
    idx2 = np.tile(np.arange(len(y)), (n_perm, 1))
    for i in range(n_perm):
        idx2[i, pat] = pat[rng.permutation(len(pat))]
    reg = {}
    for variant in ("nyers", "illesztett"):
        Xq, names = ml.qc_matrix(windows_bias, subjects, variant, tasks=tasks)
        pred, _ = S.nested_cv(Xq, hamd, pairs, "ridge", "a", ml.INNER_K, seed)
        null1 = S.permutation_null(Xq, hamd, idx1, pairs, "ridge", "a", ml.INNER_K, seed, n_jobs, cache_dir) \
            if n_perm else np.zeros((0, 2))
        null2 = patient_null(Xq, hamd, idx2, pairs, pat, seed, n_jobs, cache_dir) if n_perm else np.zeros((0,))
        reg[variant] = {"pred": pred, "null1": null1, "null2": null2, "n_bemenet": len(names)}
        if log is not None:
            log(f"  csak-minőség ridge ({variant}): ρ = {S.spearman(pred, hamd):.2f}, betegeken "
                f"{S.spearman(pred[pat], hamd[pat]):.2f}")
    return {"osztalyozas": cls, "regresszio": reg}


def _patient_null_chunk(X, y, idx, groups, pat, seed):
    out = []
    for ix in idx:
        yy = y[ix]
        p, _ = S.nested_cv(X, yy, groups, "ridge", "a", ml.INNER_K, seed)
        out.append(S.spearman(p[pat], yy[pat]))
    return out


def patient_null(X, y, idx, groups, pat, seed=RANDOM_SEED, n_jobs=1, cache_dir=None):
    """A ridge P2-nullja: a HAM-D a betegek között keverve, a teljes beágyazott CV a 38 alanyon újrafut, a ρ a
    betegeken."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    path = None
    if cache_dir is not None:
        h = hashlib.sha1()
        for part in (np.nan_to_num(np.ascontiguousarray(X), nan=-9.87e300).tobytes(), y.tobytes(),
                     np.ascontiguousarray(idx).tobytes(), "|".join(map(str, groups)).encode(),
                     f"p2|{seed}|{json.dumps(S.grid('ridge', 'a'))}|{CACHE_VERSION}".encode()):
            h.update(part)
        path = Path(cache_dir) / f"null_p2_ridge_{h.hexdigest()[:16]}.npy"
        if path.exists():
            return np.load(path)
    if n_jobs == 1 or len(idx) < 2:
        null = np.array(_patient_null_chunk(X, y, idx, groups, pat, seed))
    else:
        from joblib import Parallel, delayed, effective_n_jobs
        chunks = np.array_split(np.arange(len(idx)), min(len(idx), 4 * effective_n_jobs(n_jobs)))
        parts = Parallel(n_jobs=n_jobs)(delayed(_patient_null_chunk)(X, y, idx[c], groups, pat, seed) for c in chunks)
        null = np.array([r for part in parts for r in part])
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, null)
    return null


def b_references(subjects, hamd, ref_dir=REF_SULYOSSAG, blind=False):
    """A B elemzés HAM-D-becslései (a_becslesek.csv, b_becslesek.csv) az alanyok sorrendjében, és a közölt permutációs
    p-értékeik (vak futásban nincs p). A metrikákat mindig újraszámoljuk a mostani célváltozón (valódi futásban ez
    a közölt értékeket adja vissza: ellenőrzés). Visszaad: lista (címke, becslés-vektor, P-vektor vagy None, perm. p a
    minden alanyon mért ρ-ra, perm. p a betegeken, csak betegek-e)."""
    ref_dir = Path(ref_dir)
    out = []
    pa = ref_dir / "a_becslesek.csv"
    if not pa.exists():
        return out
    rd = lambda p: pd.read_csv(p, dtype={"alany": str, "par": str})  # noqa: E731
    e = rd(pa)
    e = e[e["pontszam"] == "HAM-D"].drop_duplicates("alany").set_index("alany").reindex(subjects["alany"])
    if e["valodi"].isna().any():
        return out
    if not blind and not np.allclose(e["valodi"].to_numpy(float), hamd):
        raise ValueError("a B elemzés HAM-D értékei eltérnek az alanytábláétól")
    res = rd(ref_dir / "a_eredmenyek.csv") if (ref_dir / "a_eredmenyek.csv").exists() else pd.DataFrame()
    res = res[res["pontszam"] == "HAM-D"] if len(res) else res

    def p_of(becslo, modell):
        if blind or not len(res):
            return np.nan
        r = res[(res["becslo"] == becslo) & (res["modell"] == modell)]
        return float(r["perm_p_rho"].iloc[0]) if len(r) and np.isfinite(r["perm_p_rho"].iloc[0]) else np.nan

    P = e["p_beteg"].to_numpy(float) if "p_beteg" in e else None
    for col, label, becslo, modell in (
            ("becsles_ridge", "B (a): ridge, mozgás + demográfia (elsődleges)", "mozgás + demográfia", "ridge"),
            ("becsles_rf", "B (a): random forest, mozgás + demográfia", "mozgás + demográfia", "rf"),
            ("becsles_csoportbecslo", "B (a): csoportbecslő (logreg → pontszám)", "csoportbecslő", "logreg → pontszám"),
            ("becsles_orakulum", "B (a): csoport-orákulum (a valódi csoport)", "csoport-orákulum", "valódi csoport"),
            ("becsles_demografia", "B (a): csak demográfia (ridge)", "csak demográfia", "ridge")):
        if col in e:
            out.append({"modell": label, "becsles": e[col].to_numpy(float),
                        "p_beteg": P if col == "becsles_csoportbecslo" else None,
                        "perm_p_mind": p_of(becslo, modell), "perm_p_beteg": np.nan, "csak_beteg": False})
    pb = ref_dir / "b_becslesek.csv"
    if pb.exists():
        b = rd(pb)
        b = b[b["pontszam"] == "HAM-D"].drop_duplicates("alany").set_index("alany")
        rb = rd(ref_dir / "b_eredmenyek.csv") if (ref_dir / "b_eredmenyek.csv").exists() else pd.DataFrame()
        pr = np.nan
        if len(rb) and not blind:
            x = rb[(rb["pontszam"] == "HAM-D") & (rb["bemenet"] == "mozgás + demográfia") & (rb["modell"] == "ridge")]
            pr = float(x["perm_p_rho"].iloc[0]) if len(x) else np.nan
        v = b["becsles_ridge"].reindex(subjects["alany"]).to_numpy(float)
        out.append({"modell": "B (b): ridge, csak a betegeken (leave-one-out)", "becsles": v, "p_beteg": None,
                    "perm_p_mind": np.nan, "perm_p_beteg": pr, "csak_beteg": True})
    return out


def szogek_reference(subjects, ref_dir=REF_SZOGEK):
    """A szögháló (a) változatának alanyszintű pontszáma (1–4. feladat, 17 párcsoport; leíró kontextus)."""
    p = Path(ref_dir) / "alanyok.csv"
    if not p.exists():
        return None
    a = pd.read_csv(p, dtype={"alany": str, "par": str, "mag": str})
    a = a[(a["kiertekeles"] == "finom") & (a["mag"] == "együttes")]
    v = a.drop_duplicates("alany").set_index("alany")["pontszam"].reindex(subjects["alany"]).to_numpy(float)
    return v if np.isfinite(v).all() else None


# ------------------------------------------------------------------ metrikák, kategóriák
def _ci(v):
    return S._ci(v)


def reg_metrics(pred, hamd, y, pairs, n_boot=ml.N_BOOT, seed=RANDOM_SEED, rank=None):
    """ρ és MAE minden alanyon (pár-bootstrap) és a betegeken (alany-bootstrap a betegek között), a kontrollokon
    leíró ρ. pred: a becslés a HAM-D skáláján (MAE); rank: a rangsorolás alapja (ρ; alapból pred; a hálónál a
    standardizált kimenet). A ρ a HAM-D-skálájú becslésen is (leíró)."""
    pred, hamd, y = np.asarray(pred, float), np.asarray(hamd, float), np.asarray(y, int)
    rank = pred if rank is None else np.asarray(rank, float)
    pat = y == 1
    b_all = S.bootstrap(hamd, [rank], pairs, n_boot, seed)[:, 0]
    b_pat = S.bootstrap(hamd[pat], [rank[pat]], np.asarray(subjects_index(pat)), n_boot, seed)[:, 0]
    lo, hi = _ci(b_all[:, 0])
    plo, phi = _ci(b_pat[:, 0])
    return {"rho_mind": S.spearman(rank, hamd), "rho_mind_also": lo, "rho_mind_felso": hi,
            "mae_mind": S.mae(pred, hamd), "rho_beteg": S.spearman(rank[pat], hamd[pat]), "rho_beteg_also": plo,
            "rho_beteg_felso": phi, "mae_beteg": S.mae(pred[pat], hamd[pat]),
            "rho_kontroll": S.spearman(rank[~pat], hamd[~pat]),
            "rho_mind_hamd_skala": S.spearman(pred, hamd), "rho_beteg_hamd_skala": S.spearman(pred[pat], hamd[pat])}


def subjects_index(mask):
    return [str(i) for i in range(int(np.sum(mask)))]


def delta_rho(pred1, pred2, hamd, y, pairs, n_boot=ml.N_BOOT, seed=RANDOM_SEED):
    """Δρ = ρ(pred1) − ρ(pred2) páros bootstrappal: minden alanyon (pár) és a betegeken (alany)."""
    pred1, pred2, hamd, y = (np.asarray(v, float) for v in (pred1, pred2, hamd, y))
    pat = y == 1
    b = S.bootstrap(hamd, [pred1, pred2], pairs, n_boot, seed)
    bp = S.bootstrap(hamd[pat], [pred1[pat], pred2[pat]], np.asarray(subjects_index(pat)), n_boot, seed)
    lo, hi = _ci(b[:, 0, 0] - b[:, 1, 0])
    plo, phi = _ci(bp[:, 0, 0] - bp[:, 1, 0])
    return {"delta_rho_mind": S.spearman(pred1, hamd) - S.spearman(pred2, hamd), "delta_rho_mind_also": lo,
            "delta_rho_mind_felso": hi,
            "delta_rho_beteg": S.spearman(pred1[pat], hamd[pat]) - S.spearman(pred2[pat], hamd[pat]),
            "delta_rho_beteg_also": plo, "delta_rho_beteg_felso": phi}


def category_cls(perm_p, delta_lo):
    """Osztályozás (a terv 5.2, leíró): érdemi / jelzésértékű / nem eredmény."""
    return nn.nn_category(perm_p, delta_lo)


def category_all(perm_p, delta_lo):
    """Súlyosság minden alanyon (a B 5.4 szabálya, leíró): nem eredmény / csoport-elkülönítés / a csoporton túli többlet
    (jelzés); a Δρ a háló saját osztályozó fejéből képzett csoportbecslőhöz képest."""
    return S.category_a(perm_p, delta_lo)


def category_patients(perm_p, rho, m, m_base, qc_flag):
    """Súlyosság a betegeken belül (a B 5.5 szabálya, leíró)."""
    return S.category_b(perm_p, rho, m, m_base, qc_flag)


def overall(cat_all, cat_pat):
    """Az előre rögzített olvasat (a B 5.8 mintájára): a súlyosság a háló szerint csak akkor becsülhető, ha mindkettő
    teljesül."""
    if cat_all == "a csoporton túli többlet (jelzés)" and cat_pat == "becsülhető a betegeken belül (hipotézis)":
        return "a háló szerint a súlyosság becsülhető (leíró, hipotézis)"
    if cat_all in ("csoport-elkülönítés", "a csoporton túli többlet (jelzés)") and \
            cat_pat != "becsülhető a betegeken belül (hipotézis)":
        return "a háló a csoportot ismeri fel, a súlyosságot a betegeken belül nem"
    return "a súlyosság a hálóval nem becsülhető"


# ------------------------------------------------------------------ minőség
def qc_table(subjects, data, tech=None, qct=None, cam=None):
    """Alanyonkénti minőségi mutatók: a B elemzés mutatói (S.qc_subjects; 1–4. feladat) és a háló felvételeinek
    megbízható aránya (a 2. és a 4. feladat átlaga, recs)."""
    q = pd.DataFrame({"alany": list(subjects["alany"])})
    if tech is not None and qct is not None and cam is not None:
        q = S.qc_subjects(tech, qct, cam, subjects["alany"])
    r = data["recs"]
    q["megbizhato_arany_2_4"] = q["alany"].map(r.groupby("alany")["megbizhato_arany"].mean())
    return q


def qc_check(preds, hamd, y, qcs, rho_max=QC_RHO):
    """A becslések (és a valódi HAM-D) Spearman-ρ-ja a minőségi mutatókkal: mindenki, a csoportokon belül és a
    csoporttal illesztve (rangokon). Gyanú: a betegeken belüli vagy a csoporttal illesztett |ρ| ≥ rho_max."""
    q = qcs.set_index("alany")
    y = np.asarray(y, int)
    rows = []
    for name, v in list(preds.items()) + [("valódi HAM-D", np.asarray(hamd, float))]:
        v = np.asarray(v, float)
        for col in [c for c in q.columns]:
            qq = q[col].to_numpy(float)
            row = {"becsles": name, "mutato": col, "rho_mind": S.spearman(v, qq),
                   "rho_kontroll": S.spearman(v[y == 0], qq[y == 0]), "rho_beteg": S.spearman(v[y == 1], qq[y == 1]),
                   "rho_csoporttal_illesztve": S._partial_group(v, qq, y)}
            keys = [row["rho_beteg"], row["rho_csoporttal_illesztve"]]
            row["gyanu"] = bool(name != "valódi HAM-D" and any(np.isfinite(k) and abs(k) >= rho_max for k in keys))
            rows.append(row)
    return pd.DataFrame(rows)


def balance(data, subjects):
    """Az ablak-kizárás (a legalább 50%-ban megbízható ablakok) feladatonként és csoportonként (nn.balance_table a 2. és
    a 4. feladatra)."""
    b = nn.balance_table(data, subjects)
    return b[b["feladat"].isin(TASKS)].reset_index(drop=True)


# ------------------------------------------------------------------ a teljes elemzés
def run(data, alanyok, device, heads=HEAD_ORDER, n_seeds=nn.N_SEEDS, n_seeds_var=nn.N_SEEDS_VAR, n_perm=N_PERM,
        n_perm_quality=N_PERM_QUALITY, steps=nn.STEPS, max_models=nn.MAX_MODELS, windows_bias=None, qc_inputs=None,
        ref_dir=REF_SULYOSSAG, ref_szogek=REF_SZOGEK, cache_dir=None, n_jobs=1, n_boot=ml.N_BOOT, blind_seed=None,
        log=print):
    """A teljes elemzés. blind_seed: vak próbafutás (a csoport és a HAM-D együtt, páron belül összekeverve; a kimenet
    nem eredmény). Visszaad: táblák (dict)."""
    t_all = time.perf_counter()
    timing = {}
    subjects = subject_targets(data, alanyok)
    pairs = subjects["par"].astype(str).to_numpy()
    y_true = (subjects["csoport"] == "beteg").to_numpy(int)
    h_true = subjects[TARGET].to_numpy(float)
    if blind_seed is not None:
        lb, tb, _ = joint_permutations(y_true, h_true, pairs, 1, blind_seed)
        y, hamd = lb[0], tb[0]
    else:
        y, hamd = y_true, h_true
    subjects = subjects.assign(cimke=y, celvaltozo=hamd)
    pat = y == 1
    if len(set(pairs)) != len(pairs) // 2 or any((pairs == g).sum() != 2 for g in set(pairs)):
        raise ValueError("nem 1:1 párok")
    seed_var = nn.seeds(max(n_seeds_var, n_seeds))
    seed_main = seed_var[:n_seeds]
    dd = nn.device_data(data, device)
    log(f"kétfejű háló: {len(subjects)} alany, {len(set(pairs))} pár, {len(data['recs'])} felvétel "
        f"(feladat: {', '.join(TASKS)}), {int(data['windows']['b_ervenyes'].sum())}/{len(data['windows'])} érvényes "
        f"ablak; eszköz: {device}; fejek: {', '.join(heads)}; magok: {len(seed_var)} (együttes: {n_seeds}); "
        f"permutáció: {n_perm} + {n_perm}" + ("; VAK PRÓBAFUTÁS" if blind_seed is not None else ""))

    # 1. megfigyelt keresztvalidáció
    t0 = time.perf_counter()
    results = {}
    for h in heads:
        results[h] = run_specs(dd, data, h, cv_specs(subjects, y, hamd, seed_var), max_models, steps, True, log)
    timing["megfigyelt_s"] = time.perf_counter() - t0
    split = nn.split_check_results([r for h in heads for r in results[h]], subjects)
    scores = {}
    for h in heads:
        scores.update(collect(results[h], subjects))

    # 2. szivárgás-próba (az elsődleges fej első menete)
    t0 = time.perf_counter()
    first = cv_specs(subjects, y, hamd, seed_var)[:max_models]
    flipped = train_eval(dd, data, heads[0], [{**s, "flip_test": True} for s in first], steps)
    leak = leakage_rows(results[heads[0]][:len(first)], flipped)
    timing["szivargas_s"] = time.perf_counter() - t0
    log(f"  felosztás: átfedés 0 ({len(split)} modell); szivárgás-próba: {int(leak['rendben'].sum())}/{len(leak)} "
        f"rendben")

    # 3. permutáció (csak az elsődleges fej): P1 és P2
    t0 = time.perf_counter()
    nulls = {}
    if n_perm and PRIMARY in heads:
        for scheme, (lp, tp, _) in (("p1", joint_permutations(y, hamd, pairs, n_perm)),
                                    ("p2", patient_permutations(y, hamd, n_perm))):
            op, orr, oz = permutation_scores(dd, data, subjects, PRIMARY, scheme, lp, tp, seed_main, steps,
                                             max_models, cache_dir, log)
            nulls[scheme] = null_stats(op, orr, oz, lp, tp, n_seeds).assign(sema=scheme)
    timing["permutacio_s"] = time.perf_counter() - t0

    # 4. csak-minőség modellek, a B referenciái, minőség
    t0 = time.perf_counter()
    qm = quality_models(windows_bias, subjects, y, hamd, n_perm_quality, n_boot, n_jobs,
                        None if cache_dir is None else Path(cache_dir) / "minoseg", log=log) \
        if windows_bias is not None else None
    timing["minoseg_s"] = time.perf_counter() - t0
    brefs = b_references(subjects, hamd, ref_dir, blind_seed is not None)
    szog = szogek_reference(subjects, ref_szogek)
    qcs = qc_table(subjects, data, *(qc_inputs or (None, None, None)))

    tables = summarize(subjects, y, hamd, pairs, heads, results, scores, nulls, seed_main, seed_var, qm, brefs, szog,
                       qcs, n_boot)
    tables["felosztas_ellenorzes"] = split
    tables["szivargas_ellenorzes"] = leak
    tables["ablak_egyensuly"] = balance(data, subjects)
    tables["felvetelek"] = data["recs"]
    timing["osszesen_s"] = time.perf_counter() - t_all
    tables["_meta"] = {"ido": timing, "vak": blind_seed is not None, "vak_mag": blind_seed, "n_perm": n_perm,
                       "n_perm_minoseg": n_perm_quality if qm else 0, "n_seeds": n_seeds,
                       "n_seeds_var": len(seed_var), "magok": seed_var, "steps": steps, "max_models": max_models,
                       "fejek": list(heads), "feladatok": list(TASKS), "jeloles": JELOLES,
                       "parameterek": nn.n_params(nn.n_inputs(INPUT_VARIANT)) + nn.HIDDEN + len(nn.TASKS) + 1,
                       **nn.device_info(device)}
    return tables


def summarize(subjects, y, hamd, pairs, heads, results, scores, nulls, seed_main, seed_var, qm, brefs, szog, qcs,
              n_boot=ml.N_BOOT):
    """Az összes kimeneti tábla."""
    pat = np.asarray(y) == 1
    ens = {h: ensemble(scores, h, seed_main) for h in heads}
    n1, n2 = nulls.get("p1"), nulls.get("p2")

    # csak-minőség alapok
    q_cls_best, q_reg_best = None, None
    if qm:
        qc_ = qm["osztalyozas"]
        q_cls_best = max(qc_, key=lambda v: qc_[v]["auc"])
        qr_ = qm["regresszio"]
        q_reg_best = max(qr_, key=lambda v: S.spearman(qr_[v]["pred"], hamd))
    s_qc = qm["osztalyozas"][q_cls_best]["scores"] if qm else None
    s_qr = qm["regresszio"][q_reg_best]["pred"] if qm else None

    # a háló fejei
    rows, seed_rows, subj_rows, loss_rows = [], [], [], []
    for h in heads:
        P, R, Z = ens[h]
        w_cls, w_reg = HEADS[h]["w_cls"], HEADS[h]["w_reg"]
        g_score, oracle, base_pat = group_estimate(P, y, hamd, pairs)
        row = {"fej": h, "nev": head_label(h), "w_cls": w_cls, "w_reg": w_reg, "n_alany": len(y),
               "n_par": len(set(pairs)), "n_ablak_nelkul": int(sum(r["n_ablak_nelkul"] for r in results[h]
                                                                    if r["seed"] == seed_main[0]))}
        if w_cls:
            ev = nn.evaluate(y, P, pairs, n_boot)
            row.update({k: v for k, v in ev.items() if k != "folds"})
            if h == PRIMARY and n1 is not None:
                row.update({"perm_p_auc": perm_p_hi(n1["auc"], ev["auc"]), "null_auc_p95": n1["auc"].quantile(.95)})
            if s_qc is not None:
                d, lo, hi = nn.delta_auc(y, P, s_qc, pairs, n_boot)
                row.update({"auc_minoseg": ml.auc(y, s_qc), "delta_auc_minoseg": d, "delta_auc_minoseg_also": lo,
                            "delta_auc_minoseg_felso": hi})
            row["kategoria_osztalyozas"] = category_cls(row.get("perm_p_auc", np.nan),
                                                        row.get("delta_auc_minoseg_also", np.nan))
        if w_reg:
            row.update(reg_metrics(R, hamd, y, pairs, n_boot, rank=Z))
            row["mae_beteg_alap"] = S.mae(base_pat[pat], hamd[pat])
            row["auc_hamd_becsles"] = ml.auc(y, Z)
            if w_cls:
                d = delta_rho(Z, g_score, hamd, y, pairs, n_boot)
                row.update({"rho_csoportbecslo": S.spearman(g_score, hamd), "rho_orakulum": S.spearman(oracle, hamd),
                            "delta_rho_csoportbecslo": d["delta_rho_mind"],
                            "delta_rho_csoportbecslo_also": d["delta_rho_mind_also"],
                            "delta_rho_csoportbecslo_felso": d["delta_rho_mind_felso"]})
            if h == PRIMARY and n1 is not None:
                row.update({"perm_p_rho_mind": perm_p_hi(n1["rho_mind"], row["rho_mind"]),
                            "perm_p_mae_mind": perm_p_lo(n1["mae_mind"], row["mae_mind"]),
                            "null_rho_mind_p95": n1["rho_mind"].quantile(.95)})
            if h == PRIMARY and n2 is not None:
                row.update({"perm_p_rho_beteg": perm_p_hi(n2["rho_beteg"], row["rho_beteg"]),
                            "perm_p_mae_beteg": perm_p_lo(n2["mae_beteg"], row["mae_beteg"]),
                            "null_rho_beteg_p95": n2["rho_beteg"].quantile(.95)})
            if s_qr is not None:
                d = delta_rho(Z, s_qr, hamd, y, pairs, n_boot)
                row.update({f"{k}_minoseg": v for k, v in d.items()})
        rows.append(row)
        for s in seed_var:
            p_s, _, z_s = scores[(h, s)]
            seed_rows.append({"fej": h, "mag": s, "egyuttesben": s in seed_main,
                              "auc": ml.auc(y, p_s) if w_cls else np.nan,
                              "rho_mind": S.spearman(z_s, hamd) if w_reg else np.nan,
                              "rho_beteg": S.spearman(z_s[pat], hamd[pat]) if w_reg else np.nan})
        subj_rows.append(subjects[["par", "alany", "csoport", "cimke", "celvaltozo"]].assign(
            fej=h, p_beteg=P, becsles_hamd=R, becsles_z=Z, csoportbecslo_hamd=g_score))
        for r in results[h]:
            for i, l in enumerate(r["loss"]):
                loss_rows.append({"fej": h, "mag": r["seed"], "teszt_par": r["group"], "lepes": (i + 1) * nn.LOSS_BLOCK,
                                  "veszteseg": float(l[0]), "bce": float(l[1]), "mse_z": float(l[2])})
    res_t = pd.DataFrame(rows)
    rp = res_t.set_index("fej")
    mt = PRIMARY if PRIMARY in heads else heads[0]
    x = rp.loc[mt]

    # olvasat (előre rögzítve, 83.)
    qc_preds = {f"{head_label(h)}: HAM-D-becslés": ens[h][2] for h in heads if HEADS[h]["w_reg"]}
    qc_preds.update({f"{head_label(h)}: P(beteg)": ens[h][0] for h in heads if HEADS[h]["w_cls"]})
    qct = qc_check(qc_preds, hamd, y, qcs)
    # a betegeken belüli kategória minőségi gyanúja: a betegeken belüli |ρ| ≥ QC_RHO (mint a B 5.7 (b)-ben)
    qm_ = qct[qct["becsles"] == f"{head_label(mt)}: HAM-D-becslés"]
    flag = bool((qm_["rho_beteg"].abs() >= QC_RHO).any()) if HEADS[mt]["w_reg"] else False
    reading = {}
    if HEADS[mt]["w_reg"] and HEADS[mt]["w_cls"]:
        ca = category_all(x.get("perm_p_rho_mind", np.nan), x.get("delta_rho_csoportbecslo_also", np.nan))
        cp = category_patients(x.get("perm_p_rho_beteg", np.nan), x["rho_beteg"], x["mae_beteg"],
                               x["mae_beteg_alap"], flag)
        reading = {"kategoria_osztalyozas": x.get("kategoria_osztalyozas"), "kategoria_mind": ca,
                   "kategoria_beteg": cp, "minosegi_gyanu": flag, "olvasat": overall(ca, cp)}
        res_t.loc[res_t["fej"] == mt, "kategoria_mind"] = ca
        res_t.loc[res_t["fej"] == mt, "kategoria_beteg"] = cp
        res_t.loc[res_t["fej"] == mt, "minosegi_gyanu"] = flag

    # a többfeladatos tanulás haszna (leíró): kétfejű vs egyfejű
    mtl = []
    if "cls" in heads and mt in heads:
        d, lo, hi = nn.delta_auc(y, ens[mt][0], ens["cls"][0], pairs, n_boot)
        mtl.append({"kerdes": "segít-e a HAM-D-fej az osztályozásnak? AUC (a) − (k1)", "delta": d, "also": lo,
                    "felso": hi, "olvasat": nn.verdict(lo, hi)})
    if "reg" in heads and mt in heads:
        d = delta_rho(ens[mt][2], ens["reg"][2], hamd, y, pairs, n_boot)
        mtl.append({"kerdes": "segít-e a csoport-fej a súlyosságnak? ρ minden alanyon, (a) − (k2)",
                    "delta": d["delta_rho_mind"], "also": d["delta_rho_mind_also"],
                    "felso": d["delta_rho_mind_felso"],
                    "olvasat": nn.verdict(d["delta_rho_mind_also"], d["delta_rho_mind_felso"])})
        mtl.append({"kerdes": "ugyanez a betegeken, (a) − (k2)", "delta": d["delta_rho_beteg"],
                    "also": d["delta_rho_beteg_also"], "felso": d["delta_rho_beteg_felso"],
                    "olvasat": nn.verdict(d["delta_rho_beteg_also"], d["delta_rho_beteg_felso"])})

    # összevető táblázat: háló, B klasszikus modelljei, csak-minőség, szögháló
    comp = []

    def add(group, model, P=None, R=None, perm_auc=np.nan, perm_mind=np.nan, perm_beteg=np.nan, only_pat=False,
            note="", Z=None):
        # R: becslés a HAM-D skáláján (MAE); Z: a rangsorolás alapja (a hálónál a standardizált kimenet)
        Z = R if Z is None else Z
        r = {"csoport_tipus": group, "modell": model, "megjegyzes": note}
        if P is not None:
            ev = nn.evaluate(y, P, pairs, n_boot)
            r.update({"auc": ev["auc"], "auc_also": ev["auc_also"], "auc_felso": ev["auc_felso"],
                      "perm_p_auc": perm_auc})
            if s_qc is not None and P is not s_qc:
                d, lo, hi = nn.delta_auc(y, P, s_qc, pairs, n_boot)
                r.update({"delta_auc_minoseg": d, "delta_auc_minoseg_also": lo, "delta_auc_minoseg_felso": hi})
        if R is not None:
            m = reg_metrics(R, hamd, y, pairs, n_boot, rank=Z)
            if only_pat:
                m = {k: (v if "beteg" in k else np.nan) for k, v in m.items()}
            r.update(m)
            r.update({"perm_p_rho_mind": perm_mind, "perm_p_rho_beteg": perm_beteg})
            if HEADS[mt]["w_reg"] and Z is not ens[mt][2]:
                d = delta_rho(ens[mt][2], Z, hamd, y, pairs, n_boot)
                r.update({"halo_minus_ez_rho_mind": np.nan if only_pat else d["delta_rho_mind"],
                          "halo_minus_ez_rho_mind_also": np.nan if only_pat else d["delta_rho_mind_also"],
                          "halo_minus_ez_rho_mind_felso": np.nan if only_pat else d["delta_rho_mind_felso"],
                          "halo_minus_ez_rho_beteg": d["delta_rho_beteg"],
                          "halo_minus_ez_rho_beteg_also": d["delta_rho_beteg_also"],
                          "halo_minus_ez_rho_beteg_felso": d["delta_rho_beteg_felso"]})
        comp.append(r)

    for h in heads:
        P, R, Z = ens[h]
        xr = rp.loc[h]
        add("neurális háló (kétfejű, szögek, 2. és 4. feladat)", head_label(h),
            P if HEADS[h]["w_cls"] else None, R if HEADS[h]["w_reg"] else None,
            xr.get("perm_p_auc", np.nan), xr.get("perm_p_rho_mind", np.nan), xr.get("perm_p_rho_beteg", np.nan),
            note="ρ a standardizált kimeneten" + ("" if h == PRIMARY else "; leíró, permutáció nélkül"),
            Z=Z if HEADS[h]["w_reg"] else None)
    if HEADS[mt]["w_cls"]:
        g_score, oracle, _ = group_estimate(ens[mt][0], y, hamd, pairs)
        add("neurális háló (kétfejű, szögek, 2. és 4. feladat)", f"{head_label(mt)}: csoportbecslő a P(beteg)-ből",
            None, g_score, note="P · betegátlag + (1 − P) · kontrollátlag (a tanító foldból)")
    for b in brefs:
        add("B elemzés (klasszikus, 23 bemenet)", b["modell"], b["p_beteg"], b["becsles"],
            perm_mind=b["perm_p_mind"], perm_beteg=b["perm_p_beteg"], only_pat=b["csak_beteg"],
            note="perm. p a közölt futásból (outputs/sulyossag/)")
    if qm:
        for v, r in qm["osztalyozas"].items():
            add("csak-minőség (QC, 2. és 4. feladat)", f"L2 logisztikus regresszió ({v})"
                + (" — az osztályozás alapja" if v == q_cls_best else ""), r["scores"], None, r["perm_p"])
        for v, r in qm["regresszio"].items():
            add("csak-minőség (QC, 2. és 4. feladat)", f"ridge a HAM-D-re ({v})"
                + (" — a regresszió alapja" if v == q_reg_best else ""), None, r["pred"],
                perm_mind=S.perm_p_rho(r["null1"], S.spearman(r["pred"], hamd)) if len(r["null1"]) else np.nan,
                perm_beteg=perm_p_hi(r["null2"], S.spearman(r["pred"][pat], hamd[pat])) if len(r["null2"]) else np.nan)
    if szog is not None:
        add("kontextus (más felállás)", "szögháló (a), csak csoport (1–4. feladat, 17 párcsoport; outputs/nn_szogek)",
            szog, None, note="más keresztvalidáció és feladatok: csak tájékoztató")
    comp_t = pd.DataFrame(comp)

    null_t = pd.concat([n for n in (n1, n2) if n is not None], ignore_index=True) if (n1 is not None or n2 is not None) \
        else pd.DataFrame()
    return {"eredmenyek": res_t, "osszevetes": comp_t, "tobbfeladatos": pd.DataFrame(mtl),
            "magok": pd.DataFrame(seed_rows), "alanyok": pd.concat(subj_rows, ignore_index=True),
            "minoseg": qct, "minoseg_alanyok": qcs, "null": null_t, "tanitas_veszteseg": pd.DataFrame(loss_rows),
            "_olvasat": reading}


# ------------------------------------------------------------------ kimenet
_f, _fp = nn._f, nn._fp


def _ci_txt(v, lo, hi, sign=False):
    return f"{_f(v, sign=sign)} [{_f(lo, sign=sign)}; {_f(hi, sign=sign)}]"


def short_summary(t):
    """Röviden: a rögzített olvasati szabályok sablonmondatokkal."""
    r = t["eredmenyek"].set_index("fej")
    o = t.get("_olvasat", {})
    L = ["## Röviden (automatikusan, a rögzített szabályokból; feltáró)", ""]
    if PRIMARY in r.index:
        x = r.loc[PRIMARY]
        L.append(f"- **Osztályozás ({head_label(PRIMARY)}):** AUC {_ci_txt(x.auc, x.auc_also, x.auc_felso)}, perm. p = "
                 f"{_fp(x.get('perm_p_auc', np.nan))}; a csak-minőség modellhez képest "
                 f"{nn.verdict(x.get('delta_auc_minoseg_also', np.nan), x.get('delta_auc_minoseg_felso', np.nan))} "
                 f"(ΔAUC {_ci_txt(x.get('delta_auc_minoseg', np.nan), x.get('delta_auc_minoseg_also', np.nan), x.get('delta_auc_minoseg_felso', np.nan), True)}); "
                 f"kategória: {o.get('kategoria_osztalyozas', '–')}.")
        L.append(f"- **Súlyosság minden alanyon:** ρ = {_ci_txt(x.rho_mind, x.rho_mind_also, x.rho_mind_felso)}, "
                 f"perm. p (P1) = {_fp(x.get('perm_p_rho_mind', np.nan))}; MAE {_f(x.mae_mind, 1)}; a saját "
                 f"csoportbecslőhöz (ρ = {_f(x.get('rho_csoportbecslo', np.nan))}) képest Δρ = "
                 f"{_ci_txt(x.get('delta_rho_csoportbecslo', np.nan), x.get('delta_rho_csoportbecslo_also', np.nan), x.get('delta_rho_csoportbecslo_felso', np.nan), True)}; "
                 f"kategória: {o.get('kategoria_mind', '–')}.")
        L.append(f"- **Súlyosság a betegeken belül:** ρ = {_ci_txt(x.rho_beteg, x.rho_beteg_also, x.rho_beteg_felso)}, "
                 f"perm. p (P2) = {_fp(x.get('perm_p_rho_beteg', np.nan))}; MAE {_f(x.mae_beteg, 1)} (a tanító "
                 f"betegátlag: {_f(x.mae_beteg_alap, 1)}); minőségi gyanú: {'igen' if o.get('minosegi_gyanu') else 'nem'}; "
                 f"kategória: {o.get('kategoria_beteg', '–')}.")
        L.append(f"- **Olvasat:** {o.get('olvasat', '–')}.")
    for m in t.get("tobbfeladatos", pd.DataFrame()).itertuples():
        L.append(f"- {m.kerdes}: {m.olvasat} ({_ci_txt(m.delta, m.also, m.felso, True)}).")
    L += ["- A neurális háló a terv 5.2 szerint nem alapja következtetésnek; minden kategória leíró.", ""]
    return L


def summary_md(t, meta):
    L = ["# Kétfejű szögháló (csoport + HAM-D): generált, táblás összefoglaló", ""]
    if meta.get("vak"):
        L += ["> **VAK PRÓBAFUTÁS**: a csoport és a HAM-D páron belül össze van keverve; a számok NEM eredmények.", ""]
    L += [f"*{JELOLES} · futás: {meta.get('idopont', '')} · eszköz: {meta.get('eszkoz')} ({meta.get('gpu', 'CPU')}) · "
          f"{meta.get('n_seeds')} mag együttese ({meta.get('n_seeds_var')} mag a változékonysághoz) · "
          f"{meta.get('n_perm')} + {meta.get('n_perm')} permutáció (P1, P2) · {meta.get('steps')} lépés*", ""]
    L += short_summary(t)
    c = t["osszevetes"]
    L += ["## Összevetés", "",
          "| csoport | modell | AUC [95%] | perm. p (AUC) | ρ minden alanyon [95%] | perm. p | ρ a betegeken [95%] | "
          "perm. p | MAE (mind / beteg) | háló − ez: Δρ betegeken [95%] |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    g = lambda r, k: r.get(k, np.nan) if isinstance(r, dict) else getattr(r, k, np.nan)  # noqa: E731
    for r in c.to_dict("records"):
        L.append(f"| {r['csoport_tipus']} | {r['modell']} | "
                 f"{_ci_txt(g(r, 'auc'), g(r, 'auc_also'), g(r, 'auc_felso')) if np.isfinite(g(r, 'auc')) else '–'} | "
                 f"{_fp(g(r, 'perm_p_auc'))} | "
                 f"{_ci_txt(g(r, 'rho_mind'), g(r, 'rho_mind_also'), g(r, 'rho_mind_felso')) if np.isfinite(g(r, 'rho_mind')) else '–'} | "
                 f"{_fp(g(r, 'perm_p_rho_mind'))} | "
                 f"{_ci_txt(g(r, 'rho_beteg'), g(r, 'rho_beteg_also'), g(r, 'rho_beteg_felso')) if np.isfinite(g(r, 'rho_beteg')) else '–'} | "
                 f"{_fp(g(r, 'perm_p_rho_beteg'))} | {_f(g(r, 'mae_mind'), 1)} / {_f(g(r, 'mae_beteg'), 1)} | "
                 f"{_ci_txt(g(r, 'halo_minus_ez_rho_beteg'), g(r, 'halo_minus_ez_rho_beteg_also'), g(r, 'halo_minus_ez_rho_beteg_felso'), True) if np.isfinite(g(r, 'halo_minus_ez_rho_beteg')) else '–'} |")
    m = t["magok"]
    L += ["", "## A magok (10)", "", "| fej | AUC (min–max) | ρ minden alanyon (min–max) | ρ a betegeken (min–max) |",
          "|---|---|---|---|"]
    rng_ = lambda s: "–" if not np.isfinite(s.min()) else f"{_f(s.min())} … {_f(s.max())}"  # noqa: E731
    for h, d in m.groupby("fej", sort=False):
        L.append(f"| {head_label(h)} | {rng_(d.auc)} | {rng_(d.rho_mind)} | {rng_(d.rho_beteg)} |")
    q = t["minoseg"]
    q = q[q["gyanu"] | (q["becsles"] == "valódi HAM-D")]
    L += ["", "## Minőségi mutatók (gyanú: |ρ| ≥ 0,3 a betegeken belül vagy a csoporttal illesztve)", "",
          "| becslés | mutató | ρ mind | ρ betegek | ρ csoporttal illesztve | gyanú |", "|---|---|---|---|---|---|"]
    for r in q.itertuples():
        L.append(f"| {r.becsles} | {r.mutato} | {_f(r.rho_mind)} | {_f(r.rho_beteg)} | "
                 f"{_f(r.rho_csoporttal_illesztve)} | {'igen' if r.gyanu else '–'} |")
    b = t.get("ablak_egyensuly", pd.DataFrame())
    if len(b):
        L += ["", "## Ablak-kizárás (érvényes: legalább 50%-ban megbízható)", "",
              "| feladat | érvényes ablak, kontroll | beteg | különbség (pp) | jelzett |", "|---|---|---|---|---|"]
        for r in b.itertuples():
            L.append(f"| {r.feladat}. | {_f(r.ervenyes_ablak_kontroll_pct, 0)}% | {_f(r.ervenyes_ablak_beteg_pct, 0)}% | "
                     f"{_f(r.ablak_kulonbseg_pp, 0, True)} | {'igen' if r.jelzett else '–'} |")
    lk, sp = t["szivargas_ellenorzes"], t["felosztas_ellenorzes"]
    L += ["", f"Ellenőrzés: felosztás {len(sp)} modell, átfedés 0; szivárgás-próba {int(lk['rendben'].sum())}/{len(lk)} "
              f"rendben.", ""]
    return "\n".join(L)


def figure(t, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    a = t["alanyok"]
    a = a[a["fej"] == PRIMARY]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    for grp, col in (("kontroll", "tab:blue"), ("beteg", "tab:red")):
        d = a[a["cimke"] == (1 if grp == "beteg" else 0)]
        ax[0].scatter(d["celvaltozo"], d["becsles_hamd"], c=col, label=grp, s=28)
        ax[1].scatter(d["celvaltozo"], d["p_beteg"], c=col, label=grp, s=28)
    ax[0].set(xlabel="valódi HAM-D", ylabel="becsült HAM-D (foldon kívül)", title="regressziós fej")
    ax[1].set(xlabel="valódi HAM-D", ylabel="P(beteg) (foldon kívül)", title="osztályozó fej")
    for x in ax:
        x.legend(frameon=False)
    fig.suptitle("Kétfejű szögháló (feltáró)")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_outputs(t, out_dir, meta, fig=True):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for k, df in t.items():
        if k.startswith("_") or not isinstance(df, pd.DataFrame):
            continue
        p = out_dir / f"{k}.csv"
        df.to_csv(p, index=False, encoding="utf-8")
        paths.append(p)
    p = out_dir / "futas_adatai.json"
    p.write_text(json.dumps({**meta, "olvasat": t.get("_olvasat", {})}, ensure_ascii=False, indent=2, default=str),
                 encoding="utf-8")
    paths.append(p)
    p = out_dir / "tablazatos_osszefoglalo.md"
    p.write_text(summary_md(t, meta), encoding="utf-8")
    paths.append(p)
    if fig:
        p = out_dir / "abrak" / "becsles_vs_valodi.png"
        figure(t, p)
        paths.append(p)
    return paths
