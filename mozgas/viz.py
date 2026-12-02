"""Rajzoló és animáló függvények.

Ábrázoláshoz a kamera-tengelyeket átforgatjuk: ábra-x = x (jobbra), ábra-y = z (mélység),
ábra-z = −y (felfelé), így az ember állva látszik.

Minden ábra PNG-ben is mentődik az outputs/figures/ alá (save=False: nem ment; save="név": más fájlnév).
Az FPS a felvétel szótárából jön (rec["fps"], a mozgas.io.load tölti ki).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import animation
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy.signal import welch

from .cleaning import runs
from .config import DEFAULT
from .io import OUT_DIR
from .skeleton import (BODY, BODY_EDGES, EDGE_GROUPS, EDGES, GROUP_COLORS, HANDS, HIP_MID, KP, KP_NAMES,
                       TREE_NAMES, bone_lengths, joint_speed, tpose_mask, tpose_score, tree_lengths,
                       with_root)

FIG_DIR = OUT_DIR / "figures"
TREMOR_BAND = (4.0, 12.0)
MOTION_BAND = (0.2, 3.0)


def _slug(text):
    keep = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(text))
    return "_".join(filter(None, keep.split("_")))


def _finish(fig, save, default_name, fig_dir=FIG_DIR, show=True):
    # PNG mentés az outputs/figures/ alá (save="qc/név": alkönyvtárba), majd megjelenítés vagy bezárás
    if save:
        name = Path(default_name if save is True else save)
        target = Path(fig_dir) / name.parent / f"{_slug(name.name)}.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=120, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


# ------------------------------------------------------------------ alapelemek
def to_plot(kp):
    # kamera tengelyek (x jobbra, y le, z előre) -> ábra tengelyek (x, mélység, fel)
    return np.stack([kp[..., 0], kp[..., 2], -kp[..., 1]], axis=-1)


class Skeleton3D:
    def __init__(self, ax, hands=False, lw=2):
        self.edges = [(a, b, g) for (a, b), g in zip(EDGES, EDGE_GROUPS) if hands or g < 3]
        self.idx = BODY + (HANDS if hands else [])
        self.lines = [ax.plot([], [], [], color=GROUP_COLORS[g], lw=lw if g < 3 else lw / 2)[0]
                      for _, _, g in self.edges]
        self.dots, = ax.plot([], [], [], "o", ms=2, color="k")

    def update(self, kp):
        p = to_plot(kp)
        for line, (a, b, _) in zip(self.lines, self.edges):
            line.set_data_3d(*p[[a, b]].T)
        self.dots.set_data_3d(*p[self.idx].T)


class Skeleton2D:
    def __init__(self, ax, hands=False, lw=2):
        self.edges = [(a, b, g) for (a, b), g in zip(EDGES, EDGE_GROUPS) if hands or g < 3]
        self.idx = BODY + (HANDS if hands else [])
        self.lines = [ax.plot([], [], color=GROUP_COLORS[g], lw=lw if g < 3 else lw / 2)[0]
                      for _, _, g in self.edges]
        self.dots, = ax.plot([], [], "o", ms=2, color="k")

    def update(self, kp):
        for line, (a, b, _) in zip(self.lines, self.edges):
            line.set_data(*kp[[a, b]].T)
        self.dots.set_data(*kp[self.idx].T)


def setup_3d(ax, center, radius, title=""):
    for set_lim, c in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), center):
        set_lim(c - radius, c + radius)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("x [m]"); ax.set_ylabel("z (mélység) [m]"); ax.set_zlabel("−y (fel) [m]")
    ax.view_init(elev=15, azim=-60)
    ax.set_title(title, fontsize=10)


def setup_2d(ax, img_size, title="képsík (kp2d)"):
    ax.set_xlim(0, img_size[0]); ax.set_ylim(img_size[1], 0)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=10)


def cam_limits(kp_cam):
    p = to_plot(kp_cam[:, BODY]).reshape(-1, 3)
    lo, hi = np.nanpercentile(p, 1, 0), np.nanpercentile(p, 99, 0)
    return (lo + hi) / 2, (hi - lo).max() / 2 + 0.2


# ------------------------------------------------------------------ váz és animáció
def plot_frame(rec, i, hands=False, save=True):
    fig = plt.figure(figsize=(14, 4.8))
    ax1 = fig.add_subplot(131, projection="3d")
    ax2 = fig.add_subplot(132, projection="3d")
    ax3 = fig.add_subplot(133)
    setup_3d(ax1, (0, 0, 0.9), 1.0, "test-koordináták (kp3d)")
    setup_3d(ax2, *cam_limits(rec["kp_cam"]), "kamera-koordináták (kp3d + cam_t)")
    setup_2d(ax3, rec["img_size"])
    Skeleton3D(ax1, hands).update(rec["kp3d"][i])
    Skeleton3D(ax2, hands).update(rec["kp_cam"][i])
    Skeleton2D(ax3, hands).update(rec["kp2d"][i])
    fig.suptitle(f"{rec['name']}  frame {i}  t = {rec['t'][i]:.2f} s")
    _finish(fig, save, f"{rec['name']}_frame{i}{'_kez' if hands else ''}")


def animate(rec, start=0, stop=None, step=2, hands=False, dpi=70):
    # három nézet: test-koordináták, kamera-koordináták (szürkével a csípőközép pályája), képsík
    stop = len(rec["t"]) if stop is None else min(stop, len(rec["t"]))
    fig = plt.figure(figsize=(14, 4.8), dpi=dpi)
    ax1 = fig.add_subplot(131, projection="3d")
    ax2 = fig.add_subplot(132, projection="3d")
    ax3 = fig.add_subplot(133)
    setup_3d(ax1, (0, 0, 0.9), 1.0, "test-koordináták (kp3d)")
    setup_3d(ax2, *cam_limits(rec["kp_cam"][start:stop]), "kamera-koordináták")
    setup_2d(ax3, rec["img_size"])
    s1, s2, s3 = Skeleton3D(ax1, hands), Skeleton3D(ax2, hands), Skeleton2D(ax3, hands)
    hip = to_plot(rec["kp_cam"][:, [KP["left_hip"], KP["right_hip"]]].mean(1))
    trail, = ax2.plot([], [], [], color="0.6", lw=1)
    title = fig.suptitle("")

    def update(i):
        s1.update(rec["kp3d"][i])
        s2.update(rec["kp_cam"][i])
        s3.update(rec["kp2d"][i])
        trail.set_data_3d(*hip[start:i + 1].T)
        title.set_text(f"{rec['name']}  frame {i}  t = {rec['t'][i]:.2f} s")

    anim = animation.FuncAnimation(fig, update, frames=range(start, stop, step),
                                   interval=1000 * step / rec["fps"])
    plt.close(fig)
    return anim


def animate_compare(rec, start=0, stop=None, step=2, dpi=70):
    # nyers és tisztított váz egymás mellett; a megbízhatatlan szakaszon a cím piros
    stop = len(rec["t"]) if stop is None else min(stop, len(rec["t"]))
    fig = plt.figure(figsize=(11, 5), dpi=dpi)
    skeletons = []
    for k, title in enumerate(("nyers", "tisztított")):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        setup_3d(ax, (0, 0, 0.9), 1.0, title)
        skeletons.append(Skeleton3D(ax))
    title = fig.suptitle("")

    def update(i):
        skeletons[0].update(rec["kp3d"][i])
        skeletons[1].update(rec["kp3d_clean"][i])
        ok = rec["frame_ok"][i]
        title.set_text(f"{rec['name']}  frame {i}  t = {rec['t'][i]:.2f} s" + ("" if ok else "  [NEM MEGBÍZHATÓ]"))
        title.set_color("k" if ok else "tab:red")

    anim = animation.FuncAnimation(fig, update, frames=range(start, stop, step), interval=1000 * step / rec["fps"])
    plt.close(fig)
    return anim


def save_animation(anim, name, fps, out_dir=OUT_DIR):
    # GIF mentés; fps: a lejátszás sebessége
    path = Path(out_dir) / f"{name}.gif"
    path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(path, writer="pillow", fps=fps)
    return path


# ------------------------------------------------------------------ idősorok
def plot_joints(rec, joints=("nose", "left_wrist", "right_wrist", "left_ankle", "right_ankle"), key="kp3d", save=True):
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(13, 7))
    for ax, c, lab in zip(axes, range(3), ("x (jobbra)", "y (le)", "z (előre)")):
        for j in joints:
            ax.plot(rec["t"], rec[key][:, KP[j], c], lw=0.9, label=j)
        ax.set_ylabel(f"{lab} [m]")
        ax.grid(alpha=0.3)
    axes[0].legend(ncol=len(joints), fontsize=8, loc="upper right")
    axes[-1].set_xlabel("idő [s]")
    fig.suptitle(f"{rec['name']} – ízületek ({key})")
    _finish(fig, save, f"{rec['name']}_izuletek_{key}")


def plot_cam_t(rec, save=True):
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(13, 5))
    for c, lab in zip(range(3), ("x", "y", "z (mélység)")):
        axes[0].plot(rec["t"], rec["cam_t"][:, c], lw=0.9, label=lab)
    axes[0].set_ylabel("cam_t [m]"); axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)
    speed = np.linalg.norm(np.diff(rec["cam_t"], axis=0), axis=-1) * rec["fps"]
    axes[1].plot(rec["t"][1:], speed, lw=0.8, color="k")
    axes[1].axhline(2.0, color="r", ls="--", lw=0.8, label="2 m/s (gyors járás)")
    axes[1].set_ylabel("|Δcam_t| · FPS [m/s]"); axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
    axes[-1].set_xlabel("idő [s]")
    fig.suptitle(f"{rec['name']} – a test helye a kamerához képest")
    _finish(fig, save, f"{rec['name']}_cam_t")


# ------------------------------------------------------------------ hibák keresése
def plot_speed_heatmap(rec, key="kp3d", save=True):
    v = joint_speed(rec[key][:, BODY], rec["fps"])
    fig, ax = plt.subplots(figsize=(13, 6))
    im = ax.imshow(v.T, aspect="auto", cmap="magma", interpolation="nearest",
                   vmax=np.nanpercentile(v, 99.5),
                   extent=[rec["t"][1], rec["t"][-1], len(BODY) - 0.5, -0.5])
    ax.set_yticks(range(len(BODY)), [KP_NAMES[i] for i in BODY], fontsize=7)
    ax.set_xlabel("idő [s]")
    fig.colorbar(im, label="sebesség [m/s]")
    ax.set_title(f"{rec['name']} – ízületsebesség ({key})")
    _finish(fig, save, f"{rec['name']}_sebesseg_hoterkep_{key}")


def top_jumps(rec, n=10, key="kp3d"):
    v = joint_speed(rec[key][:, BODY], rec["fps"])
    flat = np.argsort(v, axis=None)[::-1][:n]
    fr, jj = np.unravel_index(flat, v.shape)
    return pd.DataFrame({"frame": fr + 1, "ízület": [KP_NAMES[BODY[j]] for j in jj],
                         "sebesség [m/s]": v[fr, jj].round(2)})


def inspect_jump(rec, frame, joint, window=20, key="kp3d", save=True):
    j = KP[joint]
    sl = slice(max(frame - window, 0), min(frame + window, len(rec["t"])))
    fig = plt.figure(figsize=(15, 4))
    ax = fig.add_subplot(141)
    for c, lab in zip(range(3), "xyz"):
        ax.plot(rec["frame"][sl], rec[key][sl, j, c], ".-", lw=0.8, ms=3, label=lab)
    ax.axvline(frame, color="r", lw=0.8)
    ax.set_title(f"{joint} ({key})", fontsize=10); ax.set_xlabel("frame"); ax.legend(fontsize=8)
    for k, i in enumerate((frame - 1, frame, frame + 1)):
        a = fig.add_subplot(1, 4, k + 2, projection="3d")
        setup_3d(a, (0, 0, 0.9), 1.0, f"frame {i}")
        Skeleton3D(a).update(rec[key][i])
        a.plot(*to_plot(rec[key][i, j])[:, None], "o", color="r", ms=6)
    plt.tight_layout()
    _finish(fig, save, f"{rec['name']}_ugras_{frame}_{joint}")


def plot_bone_lengths(rec, show=("left_elbow–left_wrist", "right_elbow–right_wrist", "left_knee–left_ankle",
                                 "right_knee–right_ankle", "left_hip–left_knee", "left_shoulder–right_shoulder"),
                      save=True):
    # a rajzolási élek hossza időben (nyers adat)
    L = bone_lengths(rec["kp3d"])
    names = [f"{KP_NAMES[a]}–{KP_NAMES[b]}" for a, b in BODY_EDGES]
    fig, ax = plt.subplots(figsize=(13, 4))
    for s in show:
        if s in names:
            ax.plot(rec["t"], 100 * L[:, names.index(s)], lw=0.9, label=s)
    ax.set_xlabel("idő [s]"); ax.set_ylabel("hossz [cm]"); ax.grid(alpha=0.3)
    ax.legend(ncol=3, fontsize=8)
    ax.set_title(f"{rec['name']} – csonthosszak időben")
    _finish(fig, save, f"{rec['name']}_csonthosszak")


# ------------------------------------------------------------------ csonthossz-referencia
def plot_tpose(rec, cfg=DEFAULT, save=True):
    score, m = tpose_score(rec["kp3d"]), tpose_mask(rec["kp3d"], rec["fps"], cfg)
    fig = plt.figure(figsize=(14, 3.8))
    ax = fig.add_subplot(1, 3, (1, 2))
    ax.plot(rec["t"], score, lw=0.9, color="k")
    ax.axhline(cfg.TPOSE_MAX_DEG, color="r", ls="--", lw=0.8, label="küszöb")
    ax.fill_between(rec["t"], 0, score.max(), where=m, color="tab:green", alpha=0.3, label="T-pose frame")
    ax.set_xlabel("idő [s]"); ax.set_ylabel("eltérés a T-pose-tól [°]"); ax.legend(fontsize=8)
    ax.set_title(f"{rec['name']} – T-pose keresés", fontsize=10)
    if m.any():
        i = np.where(m)[0][np.argmin(score[m])]
        a = fig.add_subplot(1, 3, 3, projection="3d")
        setup_3d(a, (0, 0, 0.9), 1.0, f"legjobb T-pose: frame {i}")
        Skeleton3D(a).update(rec["kp3d"][i])
    fig.tight_layout()
    _finish(fig, save, f"{rec['name']}_tpose")


def plot_bones_before_after(rec, fixed_key="kp3d_clean",
                            bones=("left_elbow–left_wrist", "left_shoulder–left_elbow",
                                   "left_knee–left_ankle", "neck–left_shoulder", "hip_mid–neck"), save=True):
    L0, L1 = tree_lengths(rec["kp3d"]), tree_lengths(rec[fixed_key])
    fig, ax = plt.subplots(figsize=(13, 4))
    for b in bones:
        j = TREE_NAMES.index(b)
        line, = ax.plot(rec["t"], 100 * L0[:, j], lw=0.8, alpha=0.7, label=b)
        ax.plot(rec["t"], 100 * L1[:, j], lw=1.8, color=line.get_color())
    ax.set_xlabel("idő [s]"); ax.set_ylabel("hossz [cm]"); ax.grid(alpha=0.3)
    ax.legend(ncol=3, fontsize=8)
    ax.set_title(f"{rec['name']} – csonthosszak: vékony = nyers, vastag = fix")
    _finish(fig, save, f"{rec['name']}_csonthossz_elotte_utana")


def compare_frame(rec, i, fixed_key="kp3d_clean", save=True):
    # nyers (szürke) és fix csonthosszú (színes) váz egymáson
    fig = plt.figure(figsize=(10, 4.8))
    for k, (azim, title) in enumerate(((-90, "szemből"), (0, "oldalról"))):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        setup_3d(ax, (0, 0, 0.9), 1.0, title)
        ax.view_init(elev=10, azim=azim)
        raw = Skeleton3D(ax, lw=4)
        for line in raw.lines:
            line.set_color("0.8")
        raw.dots.set_visible(False)
        raw.update(rec["kp3d"][i])
        Skeleton3D(ax, lw=1.5).update(rec[fixed_key][i])
    fig.suptitle(f"{rec['name']} frame {i} – szürke: nyers, színes: fix csonthossz")
    _finish(fig, save, f"{rec['name']}_osszevetes_frame{i}")


# ------------------------------------------------------------------ tisztítás
def plot_mask(rec, cfg=DEFAULT, save=True, show=True):
    # felül a test "összemenése", pirossal a megbízhatatlan szakaszok; alul ízületenként
    # narancs = rövid kiesés (interpolálva), piros = hosszú kiesés (megtartva, jelölve)
    M = rec["mask"]
    state = np.zeros(M["bad"].shape, dtype=int)
    state[M["short"]] = 1
    state[M["long"]] = 2
    t = rec["t"]
    fig, (ax0, ax1) = plt.subplots(2, 1, sharex=True, figsize=(13, 7.5), gridspec_kw={"height_ratios": [1, 4]})
    ax0.plot(t, 100 * M["shrink"], color="k", lw=0.8)
    ax0.axhline(100 * cfg.FRAME_TOL, color="r", ls="--", lw=0.8)
    lo, hi = ax0.get_ylim()
    ax0.fill_between(t, lo, hi, where=~rec["frame_ok"], color="tab:red", alpha=0.15, lw=0)
    ax0.set_ylim(lo, hi)
    ax0.set_ylabel("test-rövidülés [%]")
    ax0.set_title(f"{rec['name']} – megbízhatóság (piros sáv: nem megbízható frame)", fontsize=10)
    ax1.imshow(state[:, BODY].T, aspect="auto", interpolation="nearest", vmin=0, vmax=2,
               cmap=ListedColormap(["white", "tab:orange", "tab:red"]),
               extent=[t[0], t[-1], len(BODY) - 0.5, -0.5])
    ax1.set_yticks(range(len(BODY)), [KP_NAMES[i] for i in BODY], fontsize=7)
    ax1.set_xlabel("idő [s]")
    ax1.legend(handles=[Patch(color="tab:orange", label="rövid kiesés → interpolálva"),
                        Patch(color="tab:red", label="hosszú kiesés → megtartva, jelölve")],
               loc="upper right", fontsize=8)
    fig.tight_layout()
    _finish(fig, save, f"{rec['name']}_megbizhatosag", show=show)


def plot_cleaning(rec, joint, t0=None, t1=None, cfg=DEFAULT, save=True):
    # szürke: nyers; pöttyök: gyanús nyers értékek; kék: interpolált (és simított); fekete: végső
    j, t, M = KP[joint], rec["t"], rec["mask"]
    sel = (t >= (t[0] if t0 is None else t0)) & (t <= (t[-1] if t1 is None else t1))
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(13, 7))
    for c, ax in enumerate(axes):
        ax.plot(t[sel], rec["kp3d"][sel, j, c], color="0.65", lw=0.8, label="nyers")
        for key, color, lab in (("short", "tab:orange", "nyers, interpolálva"), ("long", "tab:red", "nyers, hosszú kiesés")):
            m = sel & M[key][:, j]
            ax.plot(t[m], rec["kp3d"][m, j, c], "o", ms=3, color=color, label=lab)
        ax.plot(t[sel], rec["stages"]["smooth"][sel, j, c], color="tab:blue", lw=1.2,
                label="interpolált" if cfg.CUTOFF_HZ is None else f"interpolált + simított ({cfg.CUTOFF_HZ:g} Hz)")
        ax.plot(t[sel], rec["kp3d_clean"][sel, j, c], color="k", lw=1.5, label="végső (fix csonthossz)")
        ax.set_ylabel(f"{'xyz'[c]} [m]")
        ax.grid(alpha=0.3)
    axes[0].legend(ncol=5, fontsize=8, loc="upper left")
    axes[-1].set_xlabel("idő [s]")
    fig.suptitle(f"{rec['name']} – {joint}")
    fig.tight_layout()
    _finish(fig, save, f"{rec['name']}_tisztitas_{joint}")


def plot_speed_compare(rec, save=True):
    # ízületsebesség előtte és utána, közös színskálán
    v0, v1 = joint_speed(rec["kp3d"][:, BODY], rec["fps"]), joint_speed(rec["kp3d_clean"][:, BODY], rec["fps"])
    vmax = np.percentile(v0, 99.5)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True)
    for ax, v, title in zip(axes, (v0, v1), ("nyers", "tisztított")):
        im = ax.imshow(v.T, aspect="auto", cmap="magma", vmin=0, vmax=vmax, interpolation="nearest",
                       extent=[rec["t"][1], rec["t"][-1], len(BODY) - 0.5, -0.5])
        ax.set_title(f"{rec['name']} – {title}", fontsize=10)
        ax.set_xlabel("idő [s]")
    axes[0].set_yticks(range(len(BODY)), [KP_NAMES[i] for i in BODY], fontsize=7)
    fig.colorbar(im, ax=axes, label="sebesség [m/s]", fraction=0.03)
    _finish(fig, save, f"{rec['name']}_sebesseg_elotte_utana")


def plot_cam_clean(rec, save=True):
    # a test pályája: nyers, kiugrók, tisztított
    t, m = rec["t"], rec["mask"]["cam"]
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(13, 6))
    for c, (ax, lab) in enumerate(zip(axes, ("x", "y", "z (mélység)"))):
        ax.plot(t, rec["cam_t"][:, c], color="0.65", lw=0.8, label="nyers")
        ax.plot(t[m], rec["cam_t"][m, c], "o", ms=3, color="tab:orange", label="kiugró")
        ax.plot(t, rec["cam_t_clean"][:, c], color="k", lw=1.4, label="tisztított")
        ax.set_ylabel(f"{lab} [m]")
        ax.grid(alpha=0.3)
    axes[0].legend(ncol=3, fontsize=8)
    axes[-1].set_xlabel("idő [s]")
    fig.suptitle(f"{rec['name']} – cam_t")
    fig.tight_layout()
    _finish(fig, save, f"{rec['name']}_cam_t_tisztitas")


# ------------------------------------------------------------------ QC
QC_PLOT_METRICS = (("megbizhato_arany", "megbízható képkockák aránya"),
                   ("interpolalt_arany", "interpolált pontok aránya"),
                   ("sebesseg_p99_ms", "ízületsebesség p99, nyers [m/s]"),
                   ("cam_z_szoras_m", "cam_t z szórása [m]"))


def plot_task_qc(qc, pair, metrics=QC_PLOT_METRICS, min_reliable=0.70, save=True):
    # egy párcsoport alanyainak QC-mutatói feladatonként, oszlopdiagramon (statisztikai próba nélkül);
    # pair: egy elem az io.pair_groups() listájából
    subjects = [(s, "kontroll") for s in pair["kontroll"]] + [(s, "beteg") for s in pair["beteg"]]
    tasks = sorted(qc.loc[qc["alany"].isin([s for s, _ in subjects]), "feladat"].unique())
    x = np.arange(len(tasks))
    width = 0.8 / len(subjects)
    shades = {"kontroll": plt.cm.Greens(np.linspace(0.55, 0.85, len(pair["kontroll"]) or 1)),
              "beteg": plt.cm.Purples(np.linspace(0.55, 0.85, len(pair["beteg"]) or 1))}
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 3.6))
    for ax, (col, label) in zip(np.atleast_1d(axes), metrics):
        for k, (subj, grp) in enumerate(subjects):
            val = qc[qc["alany"] == subj].set_index("feladat")[col].reindex(tasks)
            color = shades[grp][pair[grp].index(subj)]
            ax.bar(x + (k - (len(subjects) - 1) / 2) * width, val, width=width, color=color, label=f"{subj} ({grp})")
        if col == "megbizhato_arany":
            ax.axhline(min_reliable, color="r", ls="--", lw=0.8, label=f"{min_reliable:.0%} küszöb")
        ax.set_xticks(x, tasks)
        ax.set_xlabel("feladat")
        ax.set_title(label, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    np.atleast_1d(axes)[0].legend(fontsize=8)
    fig.suptitle(f"{pair['pair_group']}: {' – '.join(s for s, _ in subjects)}, QC feladatonként")
    fig.tight_layout()
    _finish(fig, save, f"qc/{pair['pair_group']}_qc_feladatonkent")


def plot_qc_groups(qc, min_reliable=0.70, exclude=0.50, save=True, show=True):
    """Csoportonként és feladatonként: bal: a megbízható arány felvételenként (pont), a csoport mediánja
    (vonal) és a küszöbök; jobb: a problémás felvételek aránya (oszlop, fölötte a darabszám). Leíró ábra."""
    tasks = sorted(qc["feladat"].astype(str).unique(), key=lambda t: (not t.isdigit(), t))
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14, 4.4), gridspec_kw={"width_ratios": [1.5, 1]})
    rng = np.random.default_rng(0)
    for k, task in enumerate(tasks):
        for off, (g, c) in zip((-0.18, 0.18), GROUP_HUE.items()):
            d = qc[(qc["feladat"].astype(str) == task) & (qc["csoport"] == g)]
            if d.empty:
                continue
            ax0.scatter(k + off + rng.uniform(-0.07, 0.07, len(d)), 100 * d["megbizhato_arany"], s=18, color=c,
                        alpha=0.75, linewidths=0)
            ax0.plot([k + off - 0.12, k + off + 0.12], [100 * d["megbizhato_arany"].median()] * 2, color=c, lw=2)
            share = d["problemas"].mean()
            ax1.bar(k + off, 100 * share, width=0.34, color=c, alpha=0.8)
            ax1.annotate(f"{int(d['problemas'].sum())}/{len(d)}", (k + off, 100 * share), ha="center", fontsize=8,
                         xytext=(0, 2), textcoords="offset points")
    ax0.axhline(100 * min_reliable, color="r", ls="--", lw=0.8, label=f"{min_reliable:.0%}: problémás")
    ax0.axhline(100 * exclude, color="k", ls=":", lw=0.8, label=f"{exclude:.0%}: kizárási javaslat")
    for ax in (ax0, ax1):
        ax.set_xticks(range(len(tasks)), tasks); ax.set_xlabel("feladat"); ax.grid(axis="y", alpha=0.3)
    ax0.set_ylabel("megbízható képkockák [%]"); ax0.set_title("Megbízható arány felvételenként (vonal: medián)",
                                                               fontsize=10)
    ax1.set_ylabel("problémás felvételek [%]"); ax1.set_title("Problémás felvételek aránya (szám: problémás / összes)",
                                                              fontsize=10)
    handles = [Patch(color=c, label=g) for g, c in GROUP_HUE.items()]
    ax0.legend(handles=handles + ax0.get_legend_handles_labels()[0], fontsize=8, loc="lower left")
    fig.tight_layout()
    _finish(fig, save, "qc/csoport_feladat", show=show)


# ------------------------------------------------------------------ becslési zaj
AXIS_COLORS ={"x": "tab:blue", "y": "tab:orange", "z": "tab:green", "kep_x": "lightsteelblue", "kep_y": "navajowhite"}


def plot_noise_methods(floor, reference="kvazistat", others=("diff2", "diff2_kvazistat", "diff2_korr"), save=True):
    # a módszerek összevetése a kvázi-statikus becsléssel, felvétel × ízület × tengely pontokként (log-log)
    d = floor[floor["adat"] == "nyers3d"].pivot_table(index=["felvetel", "izulet", "tengely"], columns="modszer",
                                                       values="ertek").reset_index()
    fig, axes = plt.subplots(1, len(others), figsize=(4.6 * len(others), 4.4), sharex=True, sharey=True)
    for ax, m in zip(np.atleast_1d(axes), others):
        for axis, g in d.groupby("tengely"):
            ax.scatter(g[reference], g[m], s=8, alpha=0.5, color=AXIS_COLORS[axis], label=axis)
        lim = [0.2, 40]
        ax.plot(lim, lim, color="k", lw=0.8)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel(f"{reference} [mm]"); ax.set_title(m, fontsize=10); ax.grid(alpha=0.3, which="both")
    np.atleast_1d(axes)[0].set_ylabel("becslés [mm]")
    np.atleast_1d(axes)[0].legend(fontsize=8, title="tengely")
    fig.suptitle("Zajbecslések összevetése (fekete vonal: egyezés)")
    fig.tight_layout()
    _finish(fig, save, "noise/modszerek_osszevetese")


def plot_noise_heatmap(floor, method="diff2", adat="nyers3d", save=True):
    # ízület × felvétel hőtérkép tengelyenként (log színskála)
    from matplotlib.colors import LogNorm
    from .noise import AXES, BODY_NAMES
    d = floor[(floor["modszer"] == method) & (floor["adat"] == adat)]
    recs = sorted(d["felvetel"].unique())
    fig, axes = plt.subplots(1, 3, figsize=(15, 7.5), sharey=True)
    vals = d["ertek"][d["ertek"] > 0]
    norm = LogNorm(vmin=vals.quantile(0.02), vmax=vals.quantile(0.98))
    for ax, axis in zip(axes, AXES):
        m = d[d["tengely"] == axis].pivot_table(index="izulet", columns="felvetel", values="ertek")
        m = m.reindex(index=BODY_NAMES, columns=recs)
        im = ax.imshow(m.to_numpy(), aspect="auto", cmap="viridis", norm=norm, interpolation="nearest")
        ax.set_xticks(range(len(recs)), recs, rotation=90, fontsize=8)
        ax.set_title(f"tengely: {axis}", fontsize=10)
    axes[0].set_yticks(range(len(BODY_NAMES)), BODY_NAMES, fontsize=7)
    fig.colorbar(im, ax=axes, label="σ [mm]", fraction=0.03)
    fig.suptitle(f"Becslési zaj ({method}, {adat}) ízületenként és felvételenként")
    _finish(fig, save, f"noise/hoterkep_{method}_{adat}")


def plot_noise_acf(acf, save=True):
    # a kvázi-statikus reziduális autokorrelációja ízületcsoportonként; szaggatott: fehér zaj (nullreferencia)
    from .noise import AXES, GROUP_ORDER
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for ax, axis in zip(axes, AXES):
        d = acf[acf["tengely"] == axis]
        for g in GROUP_ORDER:
            s = d[d["izulet_csoport"] == g].groupby("lag")["acf"].median()
            ax.plot(s.index, s.values, "o-", ms=3, lw=1.2, label=g)
        null = d.groupby("lag")["acf_null"].median()
        ax.plot(null.index, null.values, "k--", lw=1.2, label="fehér zaj (null)")
        ax.axhline(0, color="0.6", lw=0.8)
        ax.set_xlabel("késleltetés [képkocka]"); ax.set_title(f"tengely: {axis}", fontsize=10); ax.grid(alpha=0.3)
    axes[0].set_ylabel("autokorreláció (medián)")
    axes[0].legend(fontsize=8)
    fig.suptitle("A zaj időbeli szerkezete (kvázi-statikus szakaszok)")
    fig.tight_layout()
    _finish(fig, save, "noise/autokorrelacio")


def plot_2d_vs_3d(table, save=True):
    # ízületcsoportonként a 3D x, y, z és a képsík x, y zaja [mm] (noise.compare_2d_3d kimenete)
    cols = ["x", "y", "z", "kep_x", "kep_y"]
    labels = {"x": "3D x", "y": "3D y", "z": "3D z (mélység)", "kep_x": "2D x (képsík)", "kep_y": "2D y (képsík)"}
    x = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(12, 4.2))
    for k, c in enumerate(cols):
        ax.bar(x + (k - 2) * 0.16, table[c], width=0.16, color=AXIS_COLORS[c], label=labels[c],
               edgecolor="0.3" if c.startswith("kep") else None)
    ax.set_xticks(x, table.index)
    ax.set_ylabel("σ [mm]"); ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=8, ncol=5)
    ax.set_title("2D (visszavetített képpontok, mm-re váltva) és 3D zaj, kvázi-statikus szakaszok", fontsize=10)
    fig.tight_layout()
    _finish(fig, save, "noise/2d_vs_3d")


def plot_noise_dependence(windows, save=True):
    # ablakonkénti Δ²-σ a kamera-távolság, az oldalnézet és a mozgásszint függvényében; vonal: binenkénti medián
    specs = (("kamera_z_m", "kamera-távolság (cam_t z) [m]", False),
             ("oldalnezet", "oldalnézet (0 = szemből, 1 = profil)", False),
             ("mozgas_cm_s", "mozgásszint (1 Hz-en simított sebesség) [cm/s]", True))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    for ax, (col, label, logx) in zip(axes, specs):
        for axis, g in windows.groupby("tengely"):
            ax.scatter(g[col], g["sigma_mm"], s=2, alpha=0.08, color=AXIS_COLORS[axis])
            v = np.log10(g[col]) if logx else g[col]
            bins = np.unique(np.quantile(v, np.linspace(0, 1, 11)))
            idx = np.clip(np.digitize(v, bins[1:-1]), 0, len(bins) - 2)
            med = g.groupby(idx).agg(c=(col, "median"), s=("sigma_mm", "median"))
            ax.plot(med["c"], med["s"], "o-", ms=3, color=AXIS_COLORS[axis], label=axis)
        if logx:
            ax.set_xscale("log")
        ax.set_yscale("log"); ax.set_xlabel(label); ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("Δ²-σ az ablakban [mm]")
    axes[0].legend(fontsize=8, title="tengely")
    fig.suptitle("Mitől függ a zaj? (4 s-os ablakok, minden ízület)")
    fig.tight_layout()
    _finish(fig, save, "noise/fugges")


def plot_noise_floor(floor, save=True):
    # 4–14 Hz-es zajpadló σ-egyenértékben: teljes frame_ok adat vs. nyugalmi szakaszok (tisztított adat)
    from .noise import AXES, GROUP_ORDER
    d = floor[floor["adat"] == "tisztitott3d"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    x = np.arange(len(GROUP_ORDER))
    for ax, axis in zip(axes, AXES):
        for k, (m, lab, col) in enumerate((("psd_szigma_ekv", "teljes frame_ok adat", "0.6"),
                                           ("psd_szigma_ekv_kvazistat", "nyugalmi szakaszok", "tab:purple"))):
            s = d[(d["modszer"] == m) & (d["tengely"] == axis)].groupby("izulet_csoport")["ertek"].median()
            ax.bar(x + (k - 0.5) * 0.38, s.reindex(GROUP_ORDER), width=0.38, color=col, label=lab)
        ax.set_xticks(x, GROUP_ORDER, rotation=30)
        ax.set_title(f"tengely: {axis}", fontsize=10); ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("σ-egyenérték a 4–14 Hz-es sávban [mm]")
    axes[0].legend(fontsize=8)
    fig.suptitle("Spektrális zajpadló (Welch, tisztított adat, medián a felvételeken)")
    fig.tight_layout()
    _finish(fig, save, "noise/zajpadlo")


# ------------------------------------------------------------------ szintetikus teszt
SYN_FIG_DIR = OUT_DIR / "synthetic" / "abrak"
AMP_COLORS = {1: "tab:gray", 2: "tab:blue", 5: "tab:green", 10: "tab:orange", 20: "tab:red"}


def plot_transfer_curves(sines, noise=None, fig_dir=SYN_FIG_DIR, save=True):
    """Megőrzött amplitúdó aránya a frekvencia függvényében, ízületcsoportonként és amplitúdónként (medián,
    sáv: 10–90%). Felül az összes megbízható képkocka, alul csak az ép (alapban nem interpolált) képkockák.
    A zajszint (noise: {csoport: σ mm}) alatti amplitúdók szaggatottak."""
    noise = noise or {}
    groups = list(dict.fromkeys(sines["izulet_csoport"]))
    fig, axes = plt.subplots(2, len(groups), figsize=(5.2 * len(groups), 7.5), sharex=True, sharey=True, squeeze=False)
    for row, (col, label) in enumerate((("megorzott_arany", "összes megbízható képkocka"),
                                        ("megorzott_arany_ep", "ép képkockák (a lánc saját hatása)"))):
        for ax, g in zip(axes[row], groups):
            d = sines[sines["izulet_csoport"] == g]
            sigma = noise.get(g)
            for amp, s in d.groupby("amplitudo_mm"):
                q = s.groupby("frekvencia_hz")[col].quantile([0.1, 0.5, 0.9]).unstack()
                below = sigma is not None and amp < sigma
                ax.plot(q.index, q[0.5], "o-" if not below else "o--", ms=3, color=AMP_COLORS.get(amp),
                        label=f"{amp:g} mm" + (" (< zaj)" if below else ""))
                ax.fill_between(q.index, q[0.1], q[0.9], color=AMP_COLORS.get(amp), alpha=0.08)
            ax.axhline(1.0, color="k", lw=0.8)
            ax.axhline(0.9, color="r", ls="--", lw=0.8)
            ax.set_xscale("log")
            ax.set_xticks([0.5, 1, 2, 4, 8, 12], ["0,5", "1", "2", "4", "8", "12"])
            ax.set_title(f"{g}" + (f" – zajszint σ ≈ {sigma:.1f} mm" if sigma else "") + f"\n{label}", fontsize=9)
            ax.grid(alpha=0.3, which="both")
            if row == 1:
                ax.set_xlabel("frekvencia [Hz]")
    for ax in axes[:, 0]:
        ax.set_ylabel("megőrzött amplitúdó aránya")
    axes[0, 0].set_ylim(0.6, 1.15)
    axes[0, 0].legend(fontsize=7, title="amplitúdó", title_fontsize=8)
    fig.suptitle("Átviteli görbék: injektált szinusz a tisztítás után (piros: 90%)")
    fig.tight_layout()
    _finish(fig, save, "atviteli_gorbek", fig_dir)


def plot_transfer_heatmap(sines, noise=None, quantile=0.1, fig_dir=SYN_FIG_DIR, save=True):
    """Az arány alsó (10%-os) kvantilise amplitúdó × frekvencia szerint; vízszintes vonal: zajszint."""
    noise = noise or {}
    groups = list(dict.fromkeys(sines["izulet_csoport"]))
    fig, axes = plt.subplots(1, len(groups), figsize=(5 * len(groups), 3.8), squeeze=False)
    for ax, g in zip(axes[0], groups):
        t = sines[sines["izulet_csoport"] == g].pivot_table(index="amplitudo_mm", columns="frekvencia_hz",
                                                             values="megorzott_arany",
                                                             aggfunc=lambda v: np.quantile(v, quantile))
        im = ax.imshow(t.to_numpy(), origin="lower", aspect="auto", cmap="RdYlGn", vmin=0.7, vmax=1.0)
        for (i, k), v in np.ndenumerate(t.to_numpy()):
            ax.text(k, i, f"{v:.2f}", ha="center", va="center", fontsize=7)
        ax.set_xticks(range(len(t.columns)), [f"{c:g}" for c in t.columns])
        ax.set_yticks(range(len(t.index)), [f"{a:g}" for a in t.index])
        if g in noise:   # a zajszint helye az amplitúdótengelyen (log-interpoláció a sorok között)
            y = np.interp(np.log(noise[g]), np.log(t.index.to_numpy(float)), np.arange(len(t.index)))
            ax.axhline(y, color="k", ls="--", lw=1.2)
            ax.text(len(t.columns) - 0.5, y + 0.1, f"zaj σ ≈ {noise[g]:.1f} mm", ha="right", va="bottom", fontsize=8)
        ax.set_xlabel("frekvencia [Hz]"); ax.set_title(g, fontsize=10)
    axes[0, 0].set_ylabel("amplitúdó [mm]")
    fig.colorbar(im, ax=axes, fraction=0.02, label=f"megőrzött arány, {int(quantile * 100)}%-os kvantilis")
    fig.suptitle("Megőrzés a szakaszok legalább 90%-ában")
    _finish(fig, save, "atvitel_hoterkep", fig_dir)


def plot_injection_example(s_in, s_out, fps, interp, title, fig_dir=SYN_FIG_DIR, save=True):
    # egy injektált jel és a tisztítás után megmaradt része; szürke sáv: az alapban már interpolált képkockák
    t = np.arange(len(s_in)) / fps
    fig, ax = plt.subplots(figsize=(13, 3.4))
    ax.fill_between(t, -1, 1, where=interp, transform=ax.get_xaxis_transform(), color="0.85", lw=0,
                    label="alapban interpolált")
    ax.plot(t, 1000 * s_in, color="k", lw=1.0, label="injektált")
    ax.plot(t, 1000 * s_out, color="tab:red", lw=1.0, alpha=0.8, label="tisztítás után (különbség)")
    ax.set_xlabel("idő [s]"); ax.set_ylabel("elmozdulás [mm]"); ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=3, loc="upper right"); ax.set_title(title, fontsize=10)
    fig.tight_layout()
    _finish(fig, save, "pelda_injektalas", fig_dir)


def plot_jerks(jerks, fig_dir=SYN_FIG_DIR, save=True):
    # rándulások: a csúcs megőrzött aránya hosszonként és amplitúdónként
    groups = list(dict.fromkeys(jerks["izulet_csoport"]))
    fig, axes = plt.subplots(1, len(groups), figsize=(4.6 * len(groups), 3.6), sharey=True, squeeze=False)
    for ax, g in zip(axes[0], groups):
        d = jerks[jerks["izulet_csoport"] == g]
        for amp, s in d.groupby("amplitudo_mm"):
            q = s.groupby("hossz_s")["csucs_arany"].quantile([0.1, 0.5, 0.9]).unstack()
            ax.errorbar(q.index + 0.006 * np.log2(amp), q[0.5], yerr=[q[0.5] - q[0.1], q[0.9] - q[0.5]],
                        fmt="o-", ms=3, capsize=2, color=AMP_COLORS.get(amp), label=f"{amp:g} mm")
        ax.axhline(1, color="k", lw=0.8); ax.axhline(0.9, color="r", ls="--", lw=0.8)
        ax.set_xlabel("rándulás hossza [s]"); ax.set_title(g, fontsize=10); ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel("a csúcs megőrzött aránya")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Rövid rándulások a tisztítás után (medián, 10–90%)")
    fig.tight_layout()
    _finish(fig, save, "randulasok", fig_dir)


def plot_error_detection(events, fig_dir=SYN_FIG_DIR, save=True):
    # hibatípusonként a találati arány a hiba hossza szerint, és a maradék hiba eloszlása
    types = [t for t in ("ugras", "eltolodas", "csere", "osszemenes") if t in set(events["tipus"])]
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14, 4.2))
    for t in types:
        d = events[events["tipus"] == t]
        if t == "csere":
            for limb, s in d.groupby("izulet"):
                r = s.groupby("hossz")["recall"].mean()
                ax0.plot(r.index, r.values, "o-", ms=4, label=f"csere ({limb})")
        else:
            r = d.groupby(pd.cut(d["hossz"], [0, 1, 2, 3, 4, 5, 7, 10, 20, 40]), observed=True)["recall"].mean()
            ax0.plot([iv.right for iv in r.index], r.values, "s" if t == "ugras" else "o-",
                     ms=9 if t == "ugras" else 4, mfc="none" if t == "ugras" else None, label=t)
    ax0.set_xscale("log"); ax0.set_xlabel("a hiba hossza [képkocka]"); ax0.set_ylabel("találati arány (recall)")
    ax0.axhline(0.9, color="r", ls="--", lw=0.8); ax0.grid(alpha=0.3, which="both"); ax0.legend(fontsize=8)
    ax0.set_title("A megbízhatósági maszk találati aránya", fontsize=10)
    data = [events.loc[events["tipus"] == t, col].clip(lower=0.1) for t in types for col in ("nyers_hiba_rms_mm", "maradek_rms_mm")]
    pos = [i + k * 0.38 for i in range(len(types)) for k in (0, 1)]
    bp = ax1.boxplot(data, positions=pos, widths=0.33, patch_artist=True, showfliers=True, flierprops={"ms": 2})
    for k, box in enumerate(bp["boxes"]):
        box.set_facecolor("0.8" if k % 2 == 0 else "tab:purple")
    ax1.set_xticks([i + 0.19 for i in range(len(types))], types)
    ax1.set_yscale("log"); ax1.set_ylabel("hiba RMS a hibás pontokon [mm]"); ax1.grid(alpha=0.3, which="both", axis="y")
    ax1.legend([bp["boxes"][0], bp["boxes"][1]], ["injektált (nyers)", "tisztítás után"], fontsize=8)
    ax1.set_title("Maradék hiba a tisztítás után", fontsize=10)
    fig.tight_layout()
    _finish(fig, save, "hibak", fig_dir)


# ------------------------------------------------------------------ beállítások összevetése
CMP_FIG_DIR = OUT_DIR / "compare" / "abrak"
METHOD_COLORS = {"nincs": "k", "butter": "tab:blue", "savgol": "tab:green", "median": "tab:brown",
                 "oneeuro": "tab:purple", "kalman": "tab:red", "maszk": "0.6"}


def _method_family(name):
    for fam in ("butter", "savgol", "median", "oneeuro", "kalman"):
        if name.startswith(fam):
            return fam
    return "nincs" if name.startswith("nincs") else "maszk"


def plot_tradeoff(summary, y="megorzes_magas", x="maradek_mm", label=True, highlight=(), title="",
                  name="tradeoff", fig_dir=CMP_FIG_DIR, save=True):
    """Trade-off: x = maradék hiba [mm] (kisebb a jobb), y = megőrzés (nagyobb a jobb); a Pareto-front kiemelve."""
    from .synthetic import pareto_front
    d = summary.reset_index(drop=True)
    front = pareto_front(d, x, y)
    fig, ax = plt.subplots(figsize=(9.5, 6))
    for fam, g in d.groupby(d["beallitas"].map(_method_family)):
        ax.scatter(g[x], g[y], s=28, color=METHOD_COLORS[fam], alpha=0.75, label=fam, zorder=2)
    f = d[front].sort_values(x)
    ax.plot(f[x], f[y], "-", color="gold", lw=6, alpha=0.5, zorder=1, label="Pareto-front")
    if label:
        for _, r in d[front | d["beallitas"].isin(highlight)].iterrows():
            ax.annotate(r["beallitas"], (r[x], r[y]), fontsize=7, xytext=(4, 3), textcoords="offset points")
    for h in highlight:
        r = d[d["beallitas"] == h]
        ax.scatter(r[x], r[y], s=160, facecolors="none", edgecolors="k", lw=1.5, zorder=3)
    ax.axhline(1.0, color="0.5", lw=0.8)
    ax.set_xlabel("maradék hiba a hibák környezetében [mm] (kisebb a jobb)")
    ax.set_ylabel({"megorzes_magas": "megőrzés 4–12 Hz, 5 mm (medián)",
                   "megorzes_alacsony": "megőrzés 0,5–3 Hz, 5 mm (medián)"}.get(y, y) + " (nagyobb a jobb)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    _finish(fig, save, name, fig_dir)


def plot_branch_timeseries(recs, joint, t0=None, t1=None, name=None, fig_dir=CMP_FIG_DIR, save=True):
    """Egy ízület idősora: nyers és a tisztítási ágak (recs: {ág neve: tisztított rec}), a medencéhez viszonyítva."""
    from .noise import pelvis_relative
    from .skeleton import BODY
    j = BODY.index(KP[joint])
    first = next(iter(recs.values()))
    t = first["t"]
    sel = (t >= (t[0] if t0 is None else t0)) & (t <= (t[-1] if t1 is None else t1))
    series = {"nyers": pelvis_relative(first["kp3d"])[:, j]}
    series.update({k: pelvis_relative(r["kp3d_clean"])[:, j] for k, r in recs.items()})
    colors = {"nyers": "0.6", "finom": "tab:blue", "kinematikai": "tab:red", "jelenlegi": "k"}
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(13, 6.5))
    for c, ax in enumerate(axes):
        for k, x in series.items():
            ax.plot(t[sel], x[sel, c], lw=0.8 if k == "nyers" else 1.2, color=colors.get(k), label=k)
        bad = ~first["frame_ok"] & sel
        if bad.any():
            ax.fill_between(t, 0, 1, where=bad, transform=ax.get_xaxis_transform(), color="tab:red", alpha=0.1, lw=0)
        ax.set_ylabel(f"{'xyz'[c]} [mm]"); ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, ncol=4, loc="upper right")
    axes[-1].set_xlabel("idő [s]")
    fig.suptitle(f"{first['name']} – {joint} (csípőközéphez viszonyítva; piros sáv: nem megbízható)")
    fig.tight_layout()
    _finish(fig, save, name or f"{first['name']}_{joint}_agak", fig_dir)


def plot_branch_speed(recs, name=None, fig_dir=CMP_FIG_DIR, save=True):
    """Ízületsebesség-hőtérkép: nyers és a tisztítási ágak, közös színskálán."""
    first = next(iter(recs.values()))
    panels = {"nyers": first["kp3d"], **{k: r["kp3d_clean"] for k, r in recs.items()}}
    v = {k: joint_speed(x[:, BODY], first["fps"]) for k, x in panels.items()}
    vmax = np.percentile(v["nyers"], 99.5)
    fig, axes = plt.subplots(1, len(v), figsize=(5.2 * len(v), 5.5), sharey=True)
    for ax, (k, s) in zip(axes, v.items()):
        im = ax.imshow(s.T, aspect="auto", cmap="magma", vmin=0, vmax=vmax, interpolation="nearest",
                       extent=[first["t"][1], first["t"][-1], len(BODY) - 0.5, -0.5])
        ax.set_title(f"{first['name']} – {k}", fontsize=10); ax.set_xlabel("idő [s]")
    axes[0].set_yticks(range(len(BODY)), [KP_NAMES[i] for i in BODY], fontsize=7)
    fig.colorbar(im, ax=axes, label="sebesség [m/s]", fraction=0.02)
    _finish(fig, save, name or f"{first['name']}_sebesseg_agak", fig_dir)


# ------------------------------------------------------------------ frekvenciatartalom
def band_rms(f, psd, band):
    m = (f >= band[0]) & (f <= band[1])
    return np.sqrt(np.trapezoid(psd[m], f[m]))


def plot_spectrum(recs, joints=("left_wrist", "right_wrist", "nose", "left_ankle"), key="kp3d_clean", save=True):
    # recs: tisztított felvételek listája; a leghosszabb megbízható szakasz PSD-je (Welch),
    # a medencéhez viszonyított pontokra; a táblázat a mozgás- és a remegés-sáv RMS-e
    fig, axes = plt.subplots(1, len(recs), figsize=(5.3 * len(recs), 4.2), sharey=True, squeeze=False)
    rows = []
    for ax, r in zip(axes[0], recs):
        name, fps = r["name"], r["fps"]
        a, b = max(runs(r["frame_ok"]), key=lambda ab: ab[1] - ab[0])   # leghosszabb megbízható szakasz
        x = r[key][a:b] - with_root(r[key][a:b])[:, [HIP_MID]]
        for joint in joints:
            f, p = welch(x[:, KP[joint]], fs=fps, nperseg=min(256, b - a), axis=0, detrend="linear")
            psd = p.sum(axis=1)                                          # x, y, z összege
            ax.semilogy(f, psd, lw=1.2, label=joint)
            rows.append({"felvétel": name, "pont": joint,
                         "mozgás-sáv RMS [mm]": 1000 * band_rms(f, psd, MOTION_BAND),
                         "remegés-sáv RMS [mm]": 1000 * band_rms(f, psd, TREMOR_BAND)})
        ax.axvspan(*TREMOR_BAND, color="tab:red", alpha=0.07)
        ax.set_title(f"{name} ({(b - a) / fps:.0f} s)", fontsize=10)
        ax.set_xlabel("frekvencia [Hz]")
        ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel("PSD [m²/Hz]")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    _finish(fig, save, "spektrum_" + "_".join(r["name"] for r in recs))
    return pd.DataFrame(rows).pivot(index="pont", columns="felvétel").round(1)


# ------------------------------------------------------------------ a becslő ellenőrzése (kontroll vs beteg)
BIAS_FIG_DIR = OUT_DIR / "bias" / "abrak"
GROUP_HUE = {"kontroll": "tab:blue", "beteg": "tab:red"}


def _hue_colors(df, hue):
    # alanyonként (vagy csoportonként) szín: a kontrollok kékes, a betegek pirosas árnyalatai
    if hue == "csoport":
        return dict(GROUP_HUE)
    first = df.groupby(hue)["csoport"].first()
    out = {}
    for grp, cmap in (("kontroll", plt.cm.Blues), ("beteg", plt.cm.Reds)):
        keys = sorted(first.index[first == grp])
        for k, key in enumerate(keys):
            out[key] = cmap(0.75 - 0.4 * k / max(len(keys) - 1, 1)) if len(keys) > 1 else GROUP_HUE[grp]
    return out


def _is_share(metric):
    return metric.endswith("_arany")


def plot_bias_curves(windows, metrics, conditions=None, hue="alany", name="hibak_korulmenyek",
                     fig_dir=BIAS_FIG_DIR, save=True, show=True, counts=None):
    """Hibamutatók a körülmények (mozgás, távolság, tájolás) sávjaiban, alanyonként külön görbével.

    Pont: ablak (halványan, szórva); vonal és marker: a sáv átlaga, mellette az ablakszám.
    Az arányok %-ban. counts=None: az ablakszám csak alanyonkénti színezésnél jelenik meg; csoportonként
    színezve elmarad, mert a mozgássávok ablakszáma a mozgásmennyiség csoportonkénti eloszlását mutatná.
    """
    counts = hue != "csoport" if counts is None else counts
    from .bias import BANDS, CONDITIONS, ERROR_METRICS
    conditions = list(conditions or CONDITIONS)
    colors = _hue_colors(windows, hue)
    keys = list(colors)
    fig, axes = plt.subplots(len(metrics), len(conditions), figsize=(4.6 * len(conditions), 2.7 * len(metrics)),
                             squeeze=False, sharey="row")
    rng = np.random.default_rng(0)
    for i, m in enumerate(metrics):
        scale = 100 if _is_share(m) else 1
        for j, cond in enumerate(conditions):
            ax, band = axes[i, j], BANDS[cond][0]
            cats = list(windows[band].cat.categories)
            for k, key in enumerate(keys):
                d = windows[(windows[hue] == key)].dropna(subset=[m, band])
                if d.empty:
                    continue
                off = (k - (len(keys) - 1) / 2) * 0.12
                pos = d[band].cat.codes.to_numpy() + off
                if counts:
                    ax.scatter(pos + rng.uniform(-0.04, 0.04, len(d)), scale * d[m], s=5, alpha=0.15, color=colors[key])
                g = d.groupby(band, observed=True)[m].agg(["mean", "size"])
                x = np.array([cats.index(c) for c in g.index]) + off
                ax.plot(x, scale * g["mean"], "o-", color=colors[key], ms=5, lw=1.5, label=key)
                for xx, yy, n in zip(x, scale * g["mean"], g["size"] if counts else []):
                    ax.annotate(str(n), (xx, yy), fontsize=6, xytext=(3, 3), textcoords="offset points",
                                color=colors[key])
            ax.set_xticks(range(len(cats)), cats, fontsize=8)
            ax.grid(alpha=0.3)
            if i == len(metrics) - 1:
                ax.set_xlabel(CONDITIONS[cond])
            if j == 0:
                label = ERROR_METRICS.get(m, m)
                ax.set_ylabel(label + (" [%]" if _is_share(m) else ""), fontsize=8)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Hibamutatók hasonló körülmények között (2 s-os ablakok; szám: ablakok a sávban)" if counts else
                 "Hibamutatók hasonló körülmények között (2 s-os ablakok; a sáv ablakainak átlaga csoportonként)")
    fig.tight_layout()
    _finish(fig, save, name, fig_dir, show)


def plot_bias_conditions(windows, hue="alany", name="korulmenyek", fig_dir=BIAS_FIG_DIR, save=True, show=True):
    """Hol és hogyan készültek a felvételek: a körülmények feladatonként (doboz) és a mozgás–távolság–tájolás tér.
    hue=None: minden ablak egy színnel (csoportbontás nélkül; a mozgásmennyiség csoportonkénti eloszlása
    mozgásjellemző-összevetés volna)."""
    from .bias import CONDITIONS
    colors = {"minden ablak": "0.45"} if hue is None else _hue_colors(windows, hue)
    keys = list(colors)

    def subset(key):
        return windows if hue is None else windows[windows[hue] == key]

    tasks = sorted(windows["feladat"].unique())
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    for ax, cond in zip(axes[0], CONDITIONS):
        for k, key in enumerate(keys):
            d = subset(key)
            data = [d.loc[d["feladat"] == t, cond].dropna() for t in tasks]
            pos = np.arange(len(tasks)) + (k - (len(keys) - 1) / 2) * 0.8 / len(keys)
            keep = [i for i, v in enumerate(data) if len(v)]
            if keep:
                bp = ax.boxplot([data[i] for i in keep], positions=pos[keep], widths=0.7 / len(keys), patch_artist=True,
                                showfliers=False, manage_ticks=False)
                for patch in bp["boxes"]:
                    patch.set(facecolor=colors[key], alpha=0.45)
            ax.plot([], [], "s", color=colors[key], alpha=0.6, label=key)
        ax.set_xticks(range(len(tasks)), tasks)
        ax.set_xlabel("feladat"); ax.set_ylabel(CONDITIONS[cond]); ax.grid(alpha=0.3)
        if cond == "mozgas_cm_s":
            ax.set_yscale("log")
    axes[0, 0].legend(fontsize=8)
    pairs_xy = (("mozgas_cm_s", "kamera_z_m"), ("tajolas_fok", "kamera_z_m"), ("mozgas_cm_s", "tajolas_fok"))
    for ax, (cx, cy) in zip(axes[1], pairs_xy):
        for key in keys:
            d = subset(key)
            ax.scatter(d[cx], d[cy], s=8 if hue else 4, alpha=0.4 if hue else 0.15, color=colors[key], label=key)
        if cx == "mozgas_cm_s":
            ax.set_xscale("log")
        ax.set_xlabel(CONDITIONS[cx]); ax.set_ylabel(CONDITIONS[cy]); ax.grid(alpha=0.3)
    fig.suptitle("Körülmények alanyonként (2 s-os ablakok): mennyire fedik egymást?" if hue else
                 "Körülmények (2 s-os ablakok, minden alany együtt): hol és hogyan készültek a felvételek?")
    fig.tight_layout()
    _finish(fig, save, name, fig_dir, show)


def plot_matched(matched, pair=None, name="illesztett_kulonbseg", fig_dir=BIAS_FIG_DIR, save=True, show=True):
    """Beteg − kontroll különbség mutatónként: nyers (üres kör) és illesztett (teli jelek, illesztésenként).

    Bal: arányok [százalékpont]; jobb: mm-ben mért mutatók. A jelmagyarázatban a közös cellákba eső
    ablakok aránya (kontroll / beteg) is szerepel.
    """
    from .bias import ERROR_METRICS
    d = matched if pair is None else matched[matched["par"] == pair]
    variants = list(dict.fromkeys(d["illesztes"]))
    markers = ["s", "D", "^", "v", "P"]
    groups = (("arányok [százalékpont]", [m for m in ERROR_METRICS if _is_share(m)], 100),
              ("mm-ben mért mutatók [mm]", [m for m in ERROR_METRICS if m.endswith("_mm")], 1))
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    for ax, (title, metrics, scale) in zip(axes, groups):
        metrics = [m for m in metrics if m in set(d["mutato"])]
        y = np.arange(len(metrics))
        raw = d.drop_duplicates("mutato").set_index("mutato")
        ax.scatter(scale * raw.loc[metrics, "kulonbseg_nyers"], y, s=70, facecolors="none", edgecolors="k",
                   zorder=3, label="nyers (minden ablak)")
        for k, v in enumerate(variants):
            g = d[d["illesztes"] == v].set_index("mutato").reindex(metrics)
            share = f"{100 * g['kontroll_kozos_arany'].median():.0f}% / {100 * g['beteg_kozos_arany'].median():.0f}%"
            ax.scatter(scale * g["kulonbseg_illesztett"], y + 0.12 * (k + 1), marker=markers[k % len(markers)], s=40,
                       label=f"illesztve: {v} ({share})")
        ax.axvline(0, color="0.4", lw=1)
        ax.set_yticks(y + 0.25, [ERROR_METRICS[m] for m in metrics], fontsize=8)
        ax.invert_yaxis(); ax.grid(alpha=0.3); ax.set_title(title, fontsize=10)
        ax.set_xlabel("beteg − kontroll")
    axes[1].legend(fontsize=7, loc="lower right")
    fig.suptitle("Különbség a két alany között nyersen és hasonló körülmények között (zárójelben: közös cellákba eső "
                 "ablakok aránya, kontroll / beteg)", fontsize=10)
    fig.tight_layout()
    _finish(fig, save, name, fig_dir, show)


def plot_technical(tech, name="technikai", fig_dir=BIAS_FIG_DIR, save=True, show=True):
    """Bal: a referencia-csonthosszak alanyonként; jobb: kamera-távolság és 1 képpont mérete a testen
    felvételenként."""
    from .bias import REF_BONES
    subj = tech.groupby("alany").first()
    colors = _hue_colors(tech, "alany")
    bones = [*REF_BONES, "boka_orr_lanc_cm"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1.6, 1]})
    x = np.arange(len(bones))
    for k, (s, r) in enumerate(subj.iterrows()):
        off = (k - (len(subj) - 1) / 2) * 0.8 / len(subj)
        axes[0].bar(x + off, r[bones].to_numpy(float), width=0.8 / len(subj), color=colors[s], alpha=0.8, label=s)
    axes[0].set_xticks(x, [b.replace("_cm", "") for b in bones], rotation=30, fontsize=8)
    axes[0].set_ylabel("referencia-hossz [cm]"); axes[0].grid(alpha=0.3, axis="y"); axes[0].legend(fontsize=8)
    axes[0].set_title("Testméret: T-pose referencia-csonthosszak", fontsize=10)
    ax = axes[1]
    for _, r in tech.iterrows():
        ax.scatter(r["kamera_z_median_m"], r["mm_per_px"], s=60, color=colors[r["alany"]],
                   marker="o" if r["kep_magassag_px"] <= 720 else "*")
        ax.annotate(f"{r['feladat']}", (r["kamera_z_median_m"], r["mm_per_px"]), fontsize=8,
                    xytext=(4, 3), textcoords="offset points")
    ax.set_xlabel("kamera-távolság, medián [m]"); ax.set_ylabel("1 képpont a test távolságában [mm]")
    ax.set_title("Felvételenként (címke: feladat; csillag: 1920×1080)", fontsize=10); ax.grid(alpha=0.3)
    fig.tight_layout()
    _finish(fig, save, name, fig_dir, show)


REL_FIG_DIR = OUT_DIR / "features" / "abrak"
FEATURE_GROUP_MARKERS = {"mozgasmennyiseg": "o", "mikromozgas": "s", "simasag": "^", "testtartas": "D",
                         "fej": "P", "szimmetria": "v", "globalis": "X"}


def plot_reliability_overview(rank, highlight=(), thresholds=None, name="megbizhatosag_attekintes",
                              fig_dir=REL_FIG_DIR, save=True, show=True):
    """Jellemző × ízületcsoport: x = stabilitás (ICC, a kisebbik az ülő felvétellel és nélküle), y = tisztítás-
    érzékenység (|Δ| / a felvételek közötti szórás), szín = QC-érzékenység (max |ρ|). Szaggatott vonal: a
    küszöbök; bekarikázva: highlight ((jellemző, ízületcsoport) párok, pl. a javasolt lista)."""
    from .reliability import THRESHOLDS
    th = thresholds or THRESHOLDS
    d = rank.dropna(subset=["icc_min", "tisztitas_pont"])
    fig, ax = plt.subplots(figsize=(11, 7))
    for grp, g in d.groupby("jellemzocsoport"):
        sc = ax.scatter(g["icc_min"], g["tisztitas_pont"].clip(upper=2), c=g["qc_max_abs_rho"], cmap="viridis_r",
                        vmin=0, vmax=0.6, marker=FEATURE_GROUP_MARKERS.get(grp, "o"), s=45, edgecolors="0.3",
                        lw=0.4, label=grp)
    hl = d.set_index(["jellemzo", "izuletcsoport"]).reindex(list(highlight)).dropna(subset=["icc_min"])
    ax.scatter(hl["icc_min"], hl["tisztitas_pont"].clip(upper=2), s=170, facecolors="none", edgecolors="tab:red",
               lw=1.5, label="javasolt")
    for (n, p), r in hl.iterrows():
        ax.annotate(f"{n} ({p})", (r["icc_min"], min(r["tisztitas_pont"], 2)), fontsize=6.5, xytext=(5, 3),
                    textcoords="offset points")
    ax.axvline(th["icc"], color="0.4", ls="--", lw=1)
    ax.axhline(th["tisztitas"], color="0.4", ls="--", lw=1)
    fig.colorbar(sc, ax=ax, label="QC-érzékenység: max |ρ| (megbízható arány, távolság, tájolás)")
    ax.set_xlabel("stabilitás: ICC(1) a felvételekre (a kisebbik: minden felvétel / ülés nélkül)")
    ax.set_ylabel("tisztítás-érzékenység: |Δ| / felvételek közti szórás (2-nél levágva)")
    ax.legend(fontsize=7, loc="upper left", ncol=2)
    ax.grid(alpha=0.3)
    ax.set_title("Jellemzők megbízhatósága a példaadaton (jobbra lent: stabil és robusztus)", fontsize=10)
    fig.tight_layout()
    _finish(fig, save, name, fig_dir, show)


def plot_qc_correlations(rank, name="qc_korrelaciok", fig_dir=REL_FIG_DIR, save=True, show=True):
    """Hőtérkép: jellemzőnként (az ízületcsoportok mediánja) a felvételen belüli Spearman-ρ a QC-mutatókkal."""
    from .reliability import QC_COLS
    cols = [f"rho_{c}" for c in QC_COLS]
    t = rank.groupby("jellemzo", sort=False)[cols].median()
    fig, ax = plt.subplots(figsize=(7.5, 0.28 * len(t) + 1.5))
    im = ax.imshow(t.to_numpy(float), cmap="RdBu_r", vmin=-0.8, vmax=0.8, aspect="auto")
    ax.set_xticks(range(len(cols)), list(QC_COLS.values()), rotation=25, ha="right", fontsize=8)
    ax.set_yticks(range(len(t)), t.index, fontsize=7)
    for i in range(len(t)):
        for j in range(len(cols)):
            v = t.iat[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6,
                        color="w" if abs(v) > 0.5 else "k")
    fig.colorbar(im, ax=ax, label="felvételen belüli Spearman-ρ (az ízületcsoportok mediánja)")
    ax.set_title("QC-érzékenység ablakonként (üres: a QC-mutató a felvételeken belül nem változik)", fontsize=9)
    fig.tight_layout()
    _finish(fig, save, name, fig_dir, show)


def plot_window_values(win, items, name="ablakok_szemleltetes", fig_dir=REL_FIG_DIR, save=True, show=True):
    """SZEMLÉLTETÉS, NEM EREDMÉNY: a kiválasztott jellemzők ablakonkénti értékei felvételenként (feladat
    szerint rendezve), alanyonként színezve. Megmutatja a felvételen belüli szórást és a két alany ablakszintű
    eloszlását ugyanabban a feladatban; egy párból csoportkülönbségre nem következtethetünk."""
    colors = _hue_colors(win, "alany")
    recs = (win[["felvetel", "feladat", "alany"]].drop_duplicates()
            .sort_values(["feladat", "alany"]).reset_index(drop=True))
    ncol = 3
    nrow = int(np.ceil(len(items) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(15, 2.9 * nrow), squeeze=False)
    rng = np.random.default_rng(0)
    for ax, (feat, part) in zip(axes.flat, items):
        d = win[(win["jellemzo"] == feat) & (win["izuletcsoport"] == part)]
        unit = d["mertekegyseg"].iloc[0] if len(d) else ""
        for i, r in recs.iterrows():
            v = d.loc[d["felvetel"] == r["felvetel"], "ertek"].dropna()
            if len(v):
                ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=10, alpha=0.6, color=colors[r["alany"]])
                ax.plot([i - 0.3, i + 0.3], [v.median()] * 2, color=colors[r["alany"]], lw=2)
        ax.set_xticks(range(len(recs)), [f"{f}\n{a}" for f, a in zip(recs["feladat"], recs["alany"])], fontsize=6.5)
        ax.set_title(f"{feat} ({part}) [{unit}]", fontsize=8)
        ax.grid(alpha=0.3, axis="y")
    for ax in axes.flat[len(items):]:
        ax.axis("off")
    fig.suptitle("SZEMLÉLTETÉS – NEM EREDMÉNY: a javasolt jellemzők 15 s-os ablakokon, felvételenként "
                 "(vonal: medián; egy pár, csoportkülönbségre nem következtethetünk)", fontsize=10, color="tab:red")
    fig.tight_layout()
    _finish(fig, save, name, fig_dir, show)


def plot_classifier_null(result, name="osztalyozo_null", fig_dir=BIAS_FIG_DIR, save=True, show=True):
    """A csak-minőség osztályozó AUC-ja és a párokon belüli címkecserés permutációs null-eloszlás."""
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.hist(result["null_auc"], bins=30, color="0.7", edgecolor="0.4")
    ax.axvline(result["auc"], color="tab:red", lw=2, label=f"megfigyelt AUC = {result['auc']:.2f}")
    ax.axvline(0.5, color="k", lw=0.8, ls="--")
    ax.set_xlabel("alanyszintű AUC (leave-one-pair-out)"); ax.set_ylabel("permutációk")
    ax.set_title(f"{result['n_par']} pár; permutációs p = {result['perm_p']:.3g}"
                 f"{' (egzakt)' if result['perm_egzakt'] else ''}", fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    _finish(fig, save, name, fig_dir, show)


def plot_feature_differences(pairs, results, name="paros_kulonbsegek", fig_dir=FIG_DIR, save=True, show=True):
    """A terv jellemzői: párcsoportonként a beteg − kontroll különbség (pontok), a medián (vízszintes vonal) és a
    0 (szürke); a cím a jellemző, az ízületcsoport, a feladat és a terv szerinti kategória."""
    feats = list(dict.fromkeys(results["mutato"]))
    ncol = 4
    nrow = int(np.ceil(len(feats) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.3 * ncol, 2.7 * nrow), squeeze=False)
    rng = np.random.default_rng(0)
    res = results.set_index("mutato")
    for ax, m in zip(axes.flat, feats):
        d = pairs[pairs["mutato"] == m].dropna(subset=["kulonbseg"])
        r = res.loc[m]
        ax.scatter(rng.uniform(-0.15, 0.15, len(d)), d["kulonbseg"], s=16, color="0.35", zorder=3)
        if len(d):
            ax.hlines(d["kulonbseg"].median(), -0.3, 0.3, color="tab:red", lw=2, zorder=4)
        ax.axhline(0, color="0.5", lw=0.8)
        ax.set_xlim(-0.5, 0.5)
        ax.set_xticks([])
        ax.grid(alpha=0.3, axis="y")
        ax.set_title(f"{r['jellemzo']} ({r['izuletcsoport']}, {r['feladat']}.)\n{r['kategoria']}", fontsize=8)
    for ax in list(axes.flat)[len(feats):]:
        ax.axis("off")
    fig.suptitle("Párcsoportonkénti különbség (beteg − kontroll); piros vonal: medián", fontsize=10)
    fig.tight_layout()
    _finish(fig, save, name, fig_dir, show)


# ------------------------------------------------------------------ csoport-összevetés: ábrák
# színek: a validált kategorikus paletta 1–2. helye a két csoportnak; a szöveg és a keret tinta- és szürke tónusú
GROUP_COLORS = {"kontroll": "#2a78d6", "beteg": "#eb6834"}
INK, INK2, MUTED, GRID_C, AXIS_C, BAND_C = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#d9d8d1"
# az érzékenységi változatok: szín ÉS jelalak (a szín nem egyedül azonosít)
VARIANT_STYLE = {"elsődleges": (INK, "o"), "É2": ("#1baf7a", "^"), "É3": ("#6250d6", "s"), "É4": ("#eda100", "D"),
                 "É5": ("#e87ba4", "v")}
VARIANT_LABEL = {"elsődleges": "elsődleges elemzés", "É2": "É2: 2. feladat a 70% alatti felvételek nélkül",
                 "É3": "É3: a keves_adat másik kezelése", "É4": "É4: kizárás nélkül", "É5": "É5: finom ág"}


def _fmt_p(p):
    if p is None or not np.isfinite(p):
        return "–"
    return f"{p:.3f}" if p >= 0.001 else f"{p:.1e}"


def _style_axes(ax):
    # visszafogott keret és rács
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS_C)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(color=GRID_C, lw=0.6)
    ax.set_axisbelow(True)


def _p_label(proba):
    return "p (egyoldali)" if "egyoldali" in str(proba) else "p"


def plot_subject_values(vals, results, task, family="elsődleges", name=None, fig_dir=FIG_DIR, save=True, show=True):
    """Az elemzésbe került alanyszintű értékek egy feladat terv szerinti jellemzőire: kontroll (bal) és beteg (jobb).

    A párcsoportokat szürke vonal köti össze (a 2 + 2-es párcsoportban a két csoportátlag között, szürke rombusszal);
    a fekete vízszintes vonal a párcsoport-szintű csoportmedián (ugyanaz, mint a próba táblájában). Üres jel: az
    alanynak nincs párja az adott elemzésben, a páros próbában nem szerepel; háromszög: kevés adatból
    (< 10 s felhasznált) számolt érték. A panel címe: Cliff-féle δ [95%], p, q és a terv szerinti kategória."""
    from matplotlib.lines import Line2D
    from .features import FELADATOK
    res = results[(results["feladat"].astype(str) == str(task)) & (results["csalad"] == family)].set_index("mutato")
    feats = list(res.index)
    if not feats:
        return
    ncol = min(len(feats), 5)
    nrow = int(np.ceil(len(feats) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.75 * ncol, 4.1 * nrow), squeeze=False)
    rng = np.random.default_rng(0)
    for ax, m in zip(axes.flat, feats):
        r = res.loc[m]
        d = vals[vals["mutato"] == m]
        s = d.groupby(["par", "alany", "csoport"], as_index=False).agg(ertek=("ertek", "median"),
                                                                       keves=("keves_adat", "any"))
        g = s.groupby(["par", "csoport"])["ertek"].mean().unstack().reindex(columns=list(GROUP_COLORS))
        paired = g.dropna()
        multi = s.groupby(["par", "csoport"]).size().unstack(fill_value=0).max(axis=1)
        for pid, row in paired.iterrows():
            ax.plot([0, 1], [row["kontroll"], row["beteg"]], color=AXIS_C, lw=1, zorder=1)
            if multi.get(pid, 1) > 1:
                ax.scatter([0, 1], [row["kontroll"], row["beteg"]], marker="D", s=20, color=MUTED, zorder=2)
        for x0, grp in enumerate(GROUP_COLORS):
            x = s[s["csoport"] == grp]
            jit = x0 + rng.uniform(-0.07, 0.07, len(x))
            has_pair = x["par"].isin(paired.index).to_numpy()
            low = x["keves"].to_numpy(bool)
            c = GROUP_COLORS[grp]
            for lmask, mk in ((~low, "o"), (low, "^")):
                for pmask, fill in ((has_pair, c), (~has_pair, "white")):
                    sel = lmask & pmask
                    if sel.any():
                        ax.scatter(jit[sel], x["ertek"].to_numpy()[sel], marker=mk, s=34, facecolors=fill,
                                   edgecolors=c, linewidths=1.2, zorder=3)
            med = r.get(f"{grp}_median", np.nan)
            if np.isfinite(med):
                ax.hlines(med, x0 - 0.24, x0 + 0.24, color=INK, lw=2.2, zorder=4)
        n = s.groupby("csoport")["alany"].nunique()
        ax.set_xticks([0, 1], [f"kontroll\n(n = {n.get('kontroll', 0)})", f"beteg\n(n = {n.get('beteg', 0)})"])
        ax.set_xlim(-0.45, 1.45)
        unit = d["mertekegyseg"].dropna().iloc[0] if "mertekegyseg" in d and d["mertekegyseg"].notna().any() else ""
        ax.set_ylabel(unit, fontsize=8, color=INK2)
        _style_axes(ax)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"{r['jellemzo']} ({r['izuletcsoport']})\n"
                     f"δ = {r['cliff_delta']:+.2f} [{r['cliff_also']:+.2f}; {r['cliff_felso']:+.2f}]\n"
                     f"{_p_label(r['proba'])} = {_fmt_p(r['p'])}, q = {_fmt_p(r['q_bh'])}\n{r['kategoria']}",
                     fontsize=8, color=INK)
    for ax in list(axes.flat)[len(feats):]:
        ax.axis("off")
    handles = [Line2D([], [], marker="o", ls="", color=GROUP_COLORS["kontroll"], label="kontroll"),
               Line2D([], [], marker="o", ls="", color=GROUP_COLORS["beteg"], label="beteg"),
               Line2D([], [], color=INK, lw=2.2, label="csoportmedián (párcsoport-szinten)"),
               Line2D([], [], color=AXIS_C, lw=1, label="párcsoport"),
               Line2D([], [], marker="D", ls="", color=MUTED, label="2 + 2-es párcsoport csoportátlaga"),
               Line2D([], [], marker="o", ls="", mfc="white", mec=INK2, label="pár nélkül (nincs a páros próbában)"),
               Line2D([], [], marker="^", ls="", color=INK2, label="kevés adat (< 10 s felhasznált)")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8, frameon=False)
    desc = FELADATOK.get(str(task), {}).get("leiras", "")
    fig.suptitle(f"{task}. feladat ({desc}): {family} jellemzők, alanyszintű értékek (elsődleges kizárásokkal)",
                 fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.09, 1, 0.97))
    _finish(fig, save, name or f"alanyok_{task}_feladat", fig_dir, show)


def plot_effect_forest(results, name="hatasnagysag_forest", fig_dir=FIG_DIR, save=True, show=True):
    """Cliff-féle δ (beteg vs kontroll, párcsoport-szinten) 95%-os bootstrap intervallummal a terv jellemzőire:
    felül az elsődleges (BH, m = 10), alul a másodlagos család (BH, m = 3). Teli jel: q < 0,05; üres: q ≥ 0,05.
    Szaggatott vonal: Romano és mtsai (2006) határai (0,147; 0,33; 0,474). Jobb oldalt a p, a q és a kategória."""
    from matplotlib.lines import Line2D
    fams = [f for f in ("elsődleges", "másodlagos") if (results["csalad"] == f).any()]
    rows, heads, y = [], [], 0.0
    for f in fams:
        heads.append((y, f, int((results["csalad"] == f).sum())))
        y += 1
        for r in results[results["csalad"] == f].itertuples():
            rows.append((y, r))
            y += 1
        y += 0.5
    fig, ax = plt.subplots(figsize=(12, 0.4 * y + 1.6))
    for lim in (0.147, 0.33, 0.474):
        for sgn in (-1, 1):
            ax.axvline(sgn * lim, color=GRID_C, lw=0.9, ls="--", zorder=0)
    ax.axvline(0, color=AXIS_C, lw=1.2, zorder=1)
    for x, t in ((0, "elhanyagolható"), (0.24, "kicsi"), (-0.24, "kicsi"), (0.40, "közepes"), (-0.40, "közepes"),
                 (0.74, "nagy"), (-0.74, "nagy")):
        ax.text(x, 1.01, t, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7, color=MUTED)
    ticks, labels = [], []
    for yy, r in rows:
        col = INK if r.csalad == "elsődleges" else MUTED
        if np.isfinite(r.cliff_delta):
            ax.hlines(yy, r.cliff_also, r.cliff_felso, color=col, lw=2, zorder=2)
            sig = np.isfinite(r.q_bh) and r.q_bh < 0.05
            ax.scatter(r.cliff_delta, yy, s=60, facecolors=col if sig else "white", edgecolors=col, linewidths=1.5,
                       zorder=3)
        ticks.append(yy)
        labels.append(f"{r.jellemzo} ({r.izuletcsoport}), {r.feladat}. f.")
        ax.text(1.03, yy, f"{_p_label(r.proba)} = {_fmt_p(r.p)};  q = {_fmt_p(r.q_bh)};  {r.kategoria}",
                transform=ax.get_yaxis_transform(), va="center", fontsize=8, color=INK2)
    for yy, f, m in heads:
        ax.text(-1.0, yy, f"{f} család (BH, m = {m})", fontsize=9, fontweight="bold", color=INK, va="center")
    ax.set_yticks(ticks, labels, fontsize=8)
    ax.set_ylim(y - 0.3, -0.7)
    ax.set_xlim(-1.02, 1.02)
    _style_axes(ax)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Cliff-féle δ (beteg vs kontroll; + = a betegeknél nagyobb), 95%-os bootstrap intervallum",
                  fontsize=9, color=INK2)
    handles = [Line2D([], [], marker="o", ls="", color=INK, label="q < 0,05"),
               Line2D([], [], marker="o", ls="", mfc="white", mec=INK, label="q ≥ 0,05"),
               Line2D([], [], color=MUTED, lw=2, label="másodlagos család (szürke)")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, -0.09), ncol=3, fontsize=8, frameon=False)
    fig.subplots_adjust(left=0.27, right=0.66, top=0.94, bottom=0.14)
    _finish(fig, save, name, fig_dir, show)


def plot_sensitivity_deltas(results, sens, e5=None, e6=None, name="hatasnagysag_erzekenyseg", fig_dir=FIG_DIR,
                            save=True, show=True):
    """A Cliff-féle δ a terv jellemzőire az elsődleges elemzésben és az érzékenységvizsgálatokban (É2–É5; színnel és
    jelalakkal). A szürke sáv az É6: a δ tartománya egy-egy párcsoport kihagyásakor. Az É1 (kevert modell) nyers
    egységben becsül, ezért nincs ezen a skálán: a jobb oldali felirat az előjelét, a p-jét és az e1_eltunik jelzőt
    adja; mellette az É6 stabilitása."""
    from matplotlib.lines import Line2D
    feats = list(results["mutato"])
    y = np.arange(len(feats), dtype=float)
    deltas = {"elsődleges": results.set_index("mutato")["cliff_delta"]}
    for key in ("É2", "É3", "É4"):
        d = sens[sens["valtozat"].str.startswith(key) & (sens["modszer"] == "páros próba")]
        deltas[key] = d.set_index("mutato")["cliff_delta"]
    if e5 is not None and len(e5):
        deltas["É5"] = e5.set_index("mutato")["cliff_delta"]
    fig, ax = plt.subplots(figsize=(12, 0.42 * len(feats) + 1.8))
    if e6 is not None and len(e6) and "delta_min" in e6:
        r6 = e6.set_index("mutato").reindex(feats)
        ax.hlines(y, r6["delta_min"], r6["delta_max"], color=BAND_C, lw=10, zorder=0)
    ax.axvline(0, color=AXIS_C, lw=1.2, zorder=1)
    keys = list(deltas)
    for k, key in enumerate(keys):
        col, mk = VARIANT_STYLE[key]
        off = (k - (len(keys) - 1) / 2) * 0.13
        v = deltas[key].reindex(feats).to_numpy(float)
        ok = np.isfinite(v)
        ax.scatter(v[ok], (y + off)[ok], marker=mk, s=34, color=col, edgecolors="white", linewidths=0.6, zorder=3)
    res = results.set_index("mutato")
    for yy, m in zip(y, feats):
        r = res.loc[m]
        e1 = "–" if not np.isfinite(r["e1_becsles"]) else (f"{'+' if r['e1_becsles'] > 0 else '−'} "
                                                          f"(p = {_fmt_p(r['e1_p'])})")
        gone = "; eltűnik" if r.get("e1_eltunik") == "igen" else ""
        stab = r.get("e6_stabilitas", "–")
        ax.text(1.03, yy, f"É1: {e1}{gone}   É6: {stab}", transform=ax.get_yaxis_transform(), va="center",
                fontsize=8, color=INK2)
    ax.set_yticks(y, [f"{res.loc[m, 'jellemzo']} ({res.loc[m, 'izuletcsoport']}), {res.loc[m, 'feladat']}. f."
                      + ("" if res.loc[m, "csalad"] == "elsődleges" else " [m]") for m in feats], fontsize=8)
    ax.set_ylim(len(feats) - 0.4, -0.6)
    ax.set_xlim(-1.02, 1.02)
    _style_axes(ax)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Cliff-féle δ (beteg vs kontroll; + = a betegeknél nagyobb)   [m] = másodlagos család",
                  fontsize=9, color=INK2)
    handles = [Line2D([], [], marker=VARIANT_STYLE[k][1], ls="", color=VARIANT_STYLE[k][0], label=VARIANT_LABEL[k])
               for k in keys]
    handles.append(Line2D([], [], color=BAND_C, lw=8, label="É6: δ tartománya egy párcsoport kihagyásakor"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, -0.1), ncol=3, fontsize=8, frameon=False)
    fig.subplots_adjust(left=0.27, right=0.66, top=0.97, bottom=0.2)
    _finish(fig, save, name, fig_dir, show)


def _forest(ax, table, est, lo, hi, strata, metrics, labels, ref=0.0, q_col=None):
    # mutatónként egy sor, rétegenként eltolt jel a 95%-os intervallummal; teli jel: q < 0,05
    markers = ["o", "s", "D", "^", "v", "P", "X"]
    y = np.arange(len(metrics))
    for k, s in enumerate(strata):
        d = table[table["_reteg"] == s].set_index("mutato").reindex(metrics)
        off = (k - (len(strata) - 1) / 2) * 0.8 / max(len(strata), 1)
        ax.errorbar(d[est], y + off, xerr=[d[est] - d[lo], d[hi] - d[est]], fmt="none", ecolor=f"C{k}", lw=1, alpha=0.8)
        sig = (d[q_col] < 0.05).to_numpy() if q_col else np.zeros(len(d), bool)
        ax.scatter(d[est][~sig], (y + off)[~sig], marker=markers[k % len(markers)], s=28, facecolors="white",
                   edgecolors=f"C{k}", zorder=3, label=str(s))
        ax.scatter(d[est][sig], (y + off)[sig], marker=markers[k % len(markers)], s=28, color=f"C{k}", zorder=3)
    ax.axvline(ref, color="0.3", lw=1)
    ax.set_yticks(y, [labels.get(m, m) for m in metrics], fontsize=8)
    ax.invert_yaxis(); ax.grid(alpha=0.3, axis="x")


def plot_qc_paired(paired, name="paros_qc", fig_dir=BIAS_FIG_DIR, save=True, show=True):
    """Páros összevetés feladatonként: Cliff-féle delta (beteg vs kontroll, alanyszinten) a párcsoportokat
    mintavételező bootstrap 95%-os intervallummal. Teli jel: BH q < 0,05 (páros Wilcoxon)."""
    from .bias import ERROR_METRICS
    t = paired.assign(_reteg=paired["feladat"].astype(str) + ". feladat")
    metrics = list(dict.fromkeys(t["mutato"]))
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(metrics) + 1.6))
    _forest(ax, t, "cliff_delta", "cliff_also", "cliff_felso", list(dict.fromkeys(t["_reteg"])), metrics,
            ERROR_METRICS | {"interpolalt_arany": "interpolált pont"}, q_col="q_bh")
    ax.set_xlim(-1.05, 1.05)
    ax.set_xlabel("Cliff-féle delta (> 0: a betegnél nagyobb)")
    ax.legend(fontsize=8, loc="lower right", title="üres: q ≥ 0,05", title_fontsize=7)
    ax.set_title("Páros összevetés feladatonként (alanyszint; párcsoportonként a csoport átlaga)", fontsize=10)
    fig.tight_layout()
    _finish(fig, save, name, fig_dir, show)


def plot_qc_models(models, name="kevert_modell_qc", fig_dir=BIAS_FIG_DIR, save=True, show=True):
    """A kevert modellek csoporthatása (beteg vs kontroll) szorzóként: zaj: arány, arány-mutató: esélyhányados,
    95%-os intervallummal, log skálán; rétegenként (összes feladat, illetve feladatonként). Teli jel: q < 0,05."""
    from .bias import ERROR_METRICS
    t = models[models["hiba"].fillna("") == ""].copy()
    for c in ("becsles", "ci_also", "ci_felso"):
        t[f"exp_{c}"] = np.exp(t[f"csoport_{c}"])
    t["_reteg"] = t["reteg"].astype(str).map(lambda s: s if s == "összes" else f"{s}. feladat")
    metrics = list(dict.fromkeys(t["mutato"]))
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(metrics) + 1.6))
    _forest(ax, t, "exp_becsles", "exp_ci_also", "exp_ci_felso", list(dict.fromkeys(t["_reteg"])), metrics,
            ERROR_METRICS | {"interpolalt_arany": "interpolált pont"}, ref=1.0, q_col="q_bh")
    ax.set_xscale("log")
    ax.set_xlabel("csoporthatás (beteg / kontroll): zajnál arány, arány-mutatónál esélyhányados; log skála")
    ax.legend(fontsize=8, loc="lower right", title="üres: q ≥ 0,05", title_fontsize=7)
    ax.set_title("Kevert modell: QC ~ csoport + mozgás + távolság + tájolás + feladat + felbontás + (1 | alany)",
                 fontsize=10)
    fig.tight_layout()
    _finish(fig, save, name, fig_dir, show)


def plot_reliability_by_task(rank, rows, name="megbizhatosag_feladatonkent", fig_dir=None, save=True, show=True):
    """Jellemző × feladat rács a teljes adat megbízhatóságáról (csoportcímke nélkül). Szín: zöld = átmegy,
    világoszöld = átmegy, de a QC nem értékelhető, piros = bukik (ICC, tisztítás, QC vagy sok NaN), szürke = nem
    értékelhető; üres = a feladatnál nem számoljuk. A cellában az alanyok közti ICC és a NaN-arány.
    rows: [(jellemző, ízületcsoport), ...] a megjelenítés sorrendjében."""
    tasks =[t for t in ("1", "2", "3", "4", "5", "sitting") if (rank["feladat"].astype(str) == t).any()]
    r = rank.assign(feladat=rank["feladat"].astype(str)).set_index(["jellemzo", "izuletcsoport", "feladat"])
    fig, ax = plt.subplots(figsize=(2 + 1.25 * len(tasks), 0.36 * len(rows) + 1.4))
    colors = {"pass": "#4caf50", "pass_noqc": "#b5dfb0", "fail": "#e57373", "na": "#d9d9d9"}
    for i, (j, p) in enumerate(rows):
        for k, task in enumerate(tasks):
            if (j, p, task) not in r.index:
                continue
            x = r.loc[(j, p, task)]
            if x["atmegy"]:
                c = colors["pass_noqc"] if "nem értékelhető" in str(x["statusz"]) else colors["pass"]
            elif str(x["statusz"]).endswith("nem értékelhető") and not any(
                    s in str(x["statusz"]) for s in ("ICC <", "érzékeny", "sok NaN")):
                # csak hiányzó adat miatt nem értékelhető (pl. sitting: egyetlen felvétel)
                c = colors["na"]
            else:
                c = colors["fail"]
            ax.add_patch(plt.Rectangle((k, i), 1, 1, color=c, ec="white"))
            icc = "–" if pd.isna(x["icc"]) else f"{x['icc']:.2f}".replace(".", ",")
            ax.text(k + 0.5, i + 0.5, f"{icc}\n{x['nan_arany']:.0%} NaN" if x["nan_arany"] > 0 else icc,
                    ha="center", va="center", fontsize=6.5)
    ax.set_xlim(0, len(tasks)); ax.set_ylim(len(rows), 0)
    ax.set_xticks(np.arange(len(tasks)) + 0.5, [f"{t}." if t.isdigit() else t for t in tasks])
    ax.set_yticks(np.arange(len(rows)) + 0.5, [f"{j} ({p})" for j, p in rows], fontsize=7)
    ax.xaxis.tick_top()
    handles = [Patch(color=colors["pass"], label="átmegy"), Patch(color=colors["pass_noqc"],
               label="átmegy, a QC nem értékelhető"), Patch(color=colors["fail"], label="bukik"),
               Patch(color=colors["na"], label="nem értékelhető")]
    ax.legend(handles=handles, fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.set_title("Megbízhatóság feladatonként (cellában: az alanyok közti ICC; csoportcímke nélkül)", fontsize=9,
                 pad=22)
    fig.tight_layout()
    _finish(fig, save, name, fig_dir or REL_FIG_DIR, show)


# ------------------------------------------------------------------ új adatok átvétele (mozgas/intake.py)
INTAKE_DIR = "intake"


def plot_task_check(s, row, probes=None, save=True, show=True):
    """Egy feladat-ellenőrzésen fennakadt felvétel: a cam_t pálya felülnézetből és időben, a törzs
    elfordulása, és a testpontok sebességének hőtérképe (2 Hz, csípőközéphez képest)."""
    t, cam = s["t"], s["cam"]
    fig = plt.figure(figsize=(14, 8.5))
    gs = fig.add_gridspec(3, 2, width_ratios=(1, 2.4), height_ratios=(1, 1, 1.6))
    ax0 = fig.add_subplot(gs[:2, 0])
    sc = ax0.scatter(cam[:, 0], cam[:, 2], c=t, s=3, cmap="viridis")
    ax0.plot(cam[0, 0], cam[0, 2], "o", ms=8, mfc="none", mec="k", label="kezdet")
    ax0.set_xlabel("x [m] (jobbra)"); ax0.set_ylabel("z [m] (mélység)")
    ax0.set_aspect("equal", adjustable="datalim"); ax0.grid(alpha=0.3); ax0.legend(fontsize=8)
    ax0.set_title("cam_t pálya felülről (2 Hz)", fontsize=10)
    fig.colorbar(sc, ax=ax0, label="idő [s]", shrink=0.8)
    ax1 = fig.add_subplot(gs[0, 1])
    for c, lab, col in ((0, "x", "tab:blue"), (2, "z (mélység)", "tab:green")):
        ax1.plot(t, cam[:, c] - np.median(cam[:, c]), lw=1, color=col, label=lab)
    ax1.set_ylabel("cam_t − medián [m]"); ax1.grid(alpha=0.3); ax1.legend(fontsize=8, loc="upper right")
    ax2 = fig.add_subplot(gs[1, 1], sharex=ax1)
    ax2.plot(t, s["yaw_deg"], lw=1, color="0.3")
    ax2.set_ylabel("törzs-elfordulás [°]\n(0 = szemből)"); ax2.grid(alpha=0.3)
    ax3 = fig.add_subplot(gs[2, :])
    v = s["speed"]
    im = ax3.imshow(v.T, aspect="auto", cmap="magma", interpolation="nearest", vmin=0,
                    vmax=max(np.nanpercentile(v, 99), 1), extent=[t[0], t[-1], len(BODY) - 0.5, -0.5])
    ax3.set_yticks(range(len(BODY)), [KP_NAMES[i] for i in BODY], fontsize=6)
    ax3.set_xlabel("idő [s]")
    fig.colorbar(im, ax=ax3, label="sebesség [cm/s]", pad=0.01)
    ax3.set_title("testpontok sebessége a csípőközéphez képest (5 képkockás medián + 2 Hz)", fontsize=10)
    fig.suptitle(f"{row['felvetel']} ({row['pair_group']}, {row['csoport']}, {row['feladat']}. feladat) – "
                 f"eltérés: {row['elteres']}", fontsize=10)
    fig.tight_layout()
    _finish(fig, save, f"{INTAKE_DIR}/feladat_ellenorzes_{row['felvetel']}", show=show)


def plot_task_matrix(have, dur, save=True, show=True):
    """Alany × feladat mátrix: a cella a felvétel hossza [s], a hiányzó feladat szürke "–"."""
    tasks = [c for c in dur.columns if c not in ("alany", "pair_group", "csoport")]
    d = dur.set_index("alany")[tasks].to_numpy(float)
    groups = dur["csoport"].to_numpy()
    fig, ax = plt.subplots(figsize=(1.0 * len(tasks) + 3.2, 0.26 * len(dur) + 1.4))
    rgb = np.ones((*d.shape, 3)) * 0.92
    for g, col in GROUP_HUE.items():
        # halvány kitöltés (a csoport színe 45%-ban fehérrel keverve), hogy a szám olvasható legyen
        light = 1 - 0.45 * (1 - np.array(plt.matplotlib.colors.to_rgb(col)))
        rgb[(groups == g)[:, None] & ~np.isnan(d)] = light
    ax.imshow(rgb, aspect="auto", interpolation="nearest")
    for i in range(d.shape[0]):
        for j in range(d.shape[1]):
            ax.text(j, i, "–" if np.isnan(d[i, j]) else f"{d[i, j]:.0f}", ha="center", va="center",
                    fontsize=7, color="0.45" if np.isnan(d[i, j]) else "k")
    labels = [f"{r.pair_group} · {r.alany}" for r in dur.itertuples()]
    ax.set_yticks(range(len(dur)), labels, fontsize=7)
    ax.set_xticks(range(len(tasks)), tasks)
    ax.set_xlabel("feladat")
    edges = np.flatnonzero(dur["pair_group"].to_numpy()[1:] != dur["pair_group"].to_numpy()[:-1]) + 0.5
    for e in edges:
        ax.axhline(e, color="w", lw=2)
    ax.legend(handles=[Patch(color=c, alpha=0.45, label=g) for g, c in GROUP_HUE.items()]
              + [Patch(color="0.92", label="nincs felvétel")], fontsize=8, loc="upper left",
              bbox_to_anchor=(1.01, 1))
    n = have[tasks].sum()
    ax.set_title("Alany × feladat (a cellában a felvétel hossza [s]); felvételek: "
                 + ", ".join(f"{t}: {n[t]}" for t in tasks), fontsize=9)
    fig.tight_layout()
    _finish(fig, save, f"{INTAKE_DIR}/alany_feladat_matrix", show=show)


def plot_technical_balance(checks, save=True, show=True):
    """Feladatonként a felvételhossz és a kamera-távolság, kontroll és beteg külön (alanyonként egy pont,
    a vonal a csoport mediánja); a felbontás a marker alakja."""
    tasks = [t for t in ("1", "2", "3", "4", "5") if (checks["feladat"] == t).any()]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    rng = np.random.default_rng(0)
    markers = {"1920x1080": "o", "1280x720": "s"}
    for ax, col, label in zip(axes, ("hossz_s", "kamera_z_median_m"), ("felvételhossz [s]", "kamera-távolság [m]")):
        for k, task in enumerate(tasks):
            for off, (g, c) in zip((-0.18, 0.18), GROUP_HUE.items()):
                x = checks[(checks["feladat"] == task) & (checks["csoport"] == g)]
                for res, m in markers.items():
                    xx = x[x["kepmeret"] == res]
                    ax.scatter(k + off + rng.uniform(-0.07, 0.07, len(xx)), xx[col], s=16, marker=m, color=c,
                               alpha=0.75, linewidths=0)
                if len(x):
                    ax.plot([k + off - 0.12, k + off + 0.12], [x[col].median()] * 2, color=c, lw=2)
        ax.set_xticks(range(len(tasks)), [f"{t}." for t in tasks]); ax.set_xlabel("feladat")
        ax.set_ylabel(label); ax.grid(axis="y", alpha=0.3)
        if col == "hossz_s":
            ax.set_yscale("log")
    handles = [Patch(color=c, label=g) for g, c in GROUP_HUE.items()]
    handles += [plt.Line2D([], [], marker=m, ls="", color="0.4", label=r) for r, m in markers.items()]
    axes[1].legend(handles=handles, fontsize=8, loc="upper right")
    fig.suptitle("Technikai egyensúly: kontroll és beteg feladatonként (vonal: csoportmedián)", fontsize=10)
    fig.tight_layout()
    _finish(fig, save, f"{INTAKE_DIR}/technikai_egyensuly", show=show)

# ------------------------------------------------------------------ gépi tanulás: kiegészítő elemzés (outputs/ml)
ML_FIG_DIR = OUT_DIR / "ml" / "abrak"
# a modellek: a validált kategorikus paletta 1–3. helye, rögzített sorrendben, jelalakkal is (a szín nem egyedül azonosít)
MODEL_STYLE = {"logreg": ("#2a78d6", "o", "L2 logisztikus regresszió"),
               "svm": ("#eb6834", "^", "lineáris SVM"),
               "rf": ("#1baf7a", "s", "random forest")}


def plot_ml_auc(comp, elemzesek, labels=None, title="", name="ml_auc_attekintes", fig_dir=ML_FIG_DIR, save=True,
                show=True):
    """AUC 95%-os bootstrap intervallummal elemzésenként és modellenként (szín és jelalak); teli jel: permutációs
    p < 0,05, üres: p ≥ 0,05 vagy nincs permutációs teszt. Szürke üres rombusz: a csak-minőség alap AUC-ja
    ugyanazokon az alanyokon, ugyanazzal a modellel. Jobb oldalt a logisztikus regresszió permutációs p-je, a ΔAUC
    (mozgás − csak-minőség) intervalluma és a terv 5.2 szerinti kategória."""
    from matplotlib.lines import Line2D
    rows = [e for e in elemzesek if (comp["elemzes"] == e).any()]
    labels = labels or {}
    fig, ax = plt.subplots(figsize=(14, 0.62 * len(rows) + 1.9))
    off = {"logreg": -0.22, "svm": 0.0, "rf": 0.22}
    ax.axvline(0.5, color=AXIS_C, lw=1.2, zorder=1)
    for i, e in enumerate(rows):
        d = comp[comp["elemzes"] == e].set_index("modell")
        for m, (c, mk, _) in MODEL_STYLE.items():
            if m not in d.index:
                continue
            r = d.loc[m]
            yy = i + off[m]
            ax.hlines(yy, r["auc_also"], r["auc_felso"], color=c, lw=2, zorder=2)
            sig = np.isfinite(r["perm_p"]) and r["perm_p"] < 0.05
            ax.scatter(r["auc_mozgas"], yy, marker=mk, s=64, facecolors=c if sig else "white", edgecolors=c,
                       linewidths=1.5, zorder=4)
            if np.isfinite(r.get("auc_minoseg", np.nan)):
                ax.scatter(r["auc_minoseg"], yy, marker="D", s=36, facecolors="white", edgecolors=MUTED,
                           linewidths=1.2, zorder=3)
        if "logreg" in d.index:
            r = d.loc["logreg"]
            delta = (f"ΔAUC {r['delta_auc']:+.2f} [{r['delta_also']:+.2f}; {r['delta_felso']:+.2f}]"
                     if np.isfinite(r.get("delta_auc", np.nan)) else "ΔAUC –")
            ax.text(1.02, i, f"logreg: p = {_fmt_p(r['perm_p'])};  {delta};  {r['kategoria']}",
                    transform=ax.get_yaxis_transform(), va="center", fontsize=8, color=INK2)
    ax.set_yticks(range(len(rows)), [labels.get(e, e) for e in rows], fontsize=8)
    ax.set_ylim(len(rows) - 0.5, -0.6)
    ax.set_xlim(0, 1.01)
    _style_axes(ax)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("AUC az összegyűjtött foldon kívüli pontszámokon (leave-one-pair-group-out), 95%-os bootstrap "
                  "intervallum; 0,5: véletlen", fontsize=9, color=INK2)
    handles = [Line2D([], [], marker=mk, ls="-", color=c, label=lab) for c, mk, lab in MODEL_STYLE.values()]
    handles += [Line2D([], [], marker="D", ls="", mfc="white", mec=MUTED, label="csak-minőség alap"),
                Line2D([], [], marker="o", ls="", mfc="white", mec=INK2,
                       label="üres jel: perm. p ≥ 0,05 vagy nincs permutáció")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, -0.11 if len(rows) > 6 else -0.2), ncol=3,
              fontsize=8, frameon=False)
    if title:
        ax.set_title(title, fontsize=10, color=INK, loc="left")
    fig.subplots_adjust(left=0.27, right=0.63, top=0.93, bottom=0.2 if len(rows) > 6 else 0.32)
    _finish(fig, save, name, fig_dir, show)


def plot_ml_roc(roc, comp, elemzesek=("A", "B"), titles=None, name="ml_roc", fig_dir=ML_FIG_DIR, save=True,
                show=True):
    """ROC-görbék az összegyűjtött foldon kívüli pontszámokból, elemzésenként egy panel: a három modell és (szürke
    szaggatott) a logisztikus regresszió csak-minőség alapja. A foldok pontszámai együtt rangsorolódnak, ezért a görbe
    a foldok közti kalibrációs eltérést is tartalmazza (a párcsoporton belüli helyes sorrend ettől független)."""
    titles = titles or {}
    fig, axes = plt.subplots(1, len(elemzesek), figsize=(5.4 * len(elemzesek), 5.2), squeeze=False)
    for ax, e in zip(axes.flat, elemzesek):
        d = comp[comp["elemzes"] == e].set_index("modell")
        ax.plot([0, 1], [0, 1], color=AXIS_C, lw=1, ls=":", zorder=1)
        for m, (c, mk, lab) in MODEL_STYLE.items():
            p = roc[(roc["elemzes"] == e) & (roc["modell"] == m)]
            if len(p) and m in d.index:
                ax.plot(p["fpr"], p["tpr"], color=c, lw=2, zorder=3, label=f"{lab}: AUC {d.loc[m, 'auc_mozgas']:.2f}")
        if "logreg" in d.index and isinstance(d.loc["logreg"].get("minoseg_elemzes"), str):
            r = d.loc["logreg"]
            q = roc[(roc["elemzes"] == r["minoseg_elemzes"]) & (roc["modell"] == "logreg")]
            ax.plot(q["fpr"], q["tpr"], color=MUTED, lw=1.5, ls="--", zorder=2,
                    label=f"csak-minőség ({r['minoseg_valtozat']}, logreg): AUC {r['auc_minoseg']:.2f}")
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.01)
        ax.set_aspect("equal")
        _style_axes(ax)
        ax.set_xlabel("1 − specificitás (téves pozitív arány)", fontsize=9, color=INK2)
        ax.set_ylabel("érzékenység (valódi pozitív arány)", fontsize=9, color=INK2)
        ax.set_title(titles.get(e, e), fontsize=9, color=INK, loc="left")
        ax.legend(fontsize=7.5, loc="lower right", frameon=False)
    fig.tight_layout()
    _finish(fig, save, name, fig_dir, show)


def plot_ml_null(null, results, elemzesek=("A", "B"), titles=None, name="ml_null", fig_dir=ML_FIG_DIR, save=True,
                 show=True):
    """A párcsoporton belüli címkecserés permutációs null-eloszlás (szürke) elemzésenként és modellenként, a megfigyelt
    AUC (a modell színével) és a null 95. percentilise (szaggatott)."""
    titles = titles or {}
    mods = list(MODEL_STYLE)
    fig, axes = plt.subplots(len(elemzesek), len(mods), figsize=(4.2 * len(mods), 2.9 * len(elemzesek)),
                             squeeze=False, sharex=True)
    for i, e in enumerate(elemzesek):
        for j, m in enumerate(mods):
            ax = axes[i, j]
            _style_axes(ax)
            r = results[(results["elemzes"] == e) & (results["modell"] == m)]
            nl = null[(null["elemzes"] == e) & (null["modell"] == m)]["null_auc"] if len(null) else []
            c = MODEL_STYLE[m][0]
            if not len(r):
                ax.axis("off")
                continue
            r = r.iloc[0]
            if len(nl):
                ax.hist(nl, bins=30, range=(0, 1), color=BAND_C, edgecolor="white", linewidth=0.5)
                ax.axvline(np.percentile(nl, 95), color=INK2, lw=1, ls="--")
                sub = f"p = {_fmt_p(r['perm_p'])}, null 95. pc. {np.percentile(nl, 95):.2f}"
            else:
                sub = "nincs permutációs teszt"
            ax.axvline(r["auc"], color=c, lw=2)
            ax.axvline(0.5, color=AXIS_C, lw=0.8)
            ax.set_title(f"{titles.get(e, e)} · {MODEL_STYLE[m][2]}\nAUC {r['auc']:.2f}; {sub}", fontsize=8,
                         color=INK, loc="left")
            if i == len(elemzesek) - 1:
                ax.set_xlabel("AUC (leave-one-pair-group-out)", fontsize=8, color=INK2)
            if j == 0:
                ax.set_ylabel("permutációk", fontsize=8, color=INK2)
    fig.tight_layout()
    _finish(fig, save, name, fig_dir, show)


def plot_ml_importance(imp, coefs, rows, title="", name="ml_fontossag", fig_dir=ML_FIG_DIR, save=True, show=True):
    """Jellemzőfontosság egy elemzésben. rows: [(felirat, bemenet)] fentről lefelé (None: elválasztó). Bal panel: a
    logisztikus regresszió standardizált együtthatója (a külső foldok átlaga ± szórása; + = a nagyobb érték a beteg
    felé húz; csoportos elemnél nincs). Jobb panel: permutációs fontosság (a foldon kívüli AUC csökkenése keveréskor,
    átlag ± szórás) a három modellre."""
    from matplotlib.lines import Line2D
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12.5, 0.34 * len(rows) + 1.9), sharey=True,
                                   gridspec_kw={"width_ratios": [1, 1.35]})
    off = {"logreg": -0.2, "svm": 0.0, "rf": 0.2}
    cf = coefs[coefs["modell"] == "logreg"].set_index("bemenet") if len(coefs) else pd.DataFrame()
    ticks, labs = [], []
    for i, row in enumerate(rows):
        if row is None:
            ax0.axhline(i, color=GRID_C, lw=0.8)
            ax1.axhline(i, color=GRID_C, lw=0.8)
            continue
        lab, b = row
        ticks.append(i)
        labs.append(lab)
        if b in cf.index:
            r = cf.loc[b]
            c = MODEL_STYLE["logreg"][0]
            ax0.hlines(i, r["egyutthato_atlag"] - r["egyutthato_szoras"], r["egyutthato_atlag"] + r["egyutthato_szoras"],
                       color=c, lw=2)
            ax0.scatter(r["egyutthato_atlag"], i, s=60, color=c, zorder=3)
        for m, (c, mk, _) in MODEL_STYLE.items():
            d = imp[(imp["modell"] == m) & (imp["bemenet"] == b)]
            if not len(d):
                continue
            d = d.iloc[0]
            yy = i + off[m]
            ax1.hlines(yy, d["auc_csokkenes_atlag"] - d["auc_csokkenes_szoras"],
                       d["auc_csokkenes_atlag"] + d["auc_csokkenes_szoras"], color=c, lw=1.6)
            ax1.scatter(d["auc_csokkenes_atlag"], yy, marker=mk, s=50, color=c, zorder=3)
    for ax in (ax0, ax1):
        ax.axvline(0, color=AXIS_C, lw=1.2, zorder=1)
        _style_axes(ax)
        ax.grid(axis="y", visible=False)
    ax0.set_yticks(ticks, labs, fontsize=8)
    ax0.set_ylim(len(rows) - 0.5, -0.6)
    ax0.set_xlabel("standardizált együttható (logreg; foldok átlaga ± szórás)\n+ : a nagyobb érték a beteg felé húz",
                   fontsize=8.5, color=INK2)
    ax1.set_xlabel("permutációs fontosság: az AUC csökkenése keveréskor (átlag ± szórás)", fontsize=8.5, color=INK2)
    handles = [Line2D([], [], marker=mk, ls="-", color=c, label=lab) for c, mk, lab in MODEL_STYLE.values()]
    fig.legend(handles=handles, loc="lower right", ncol=3, fontsize=8, frameon=False)
    if title:
        fig.suptitle(title, fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _finish(fig, save, name, fig_dir, show)
