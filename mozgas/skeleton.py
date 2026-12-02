"""Az MHR70 váz: kulcspont-indexek, élek, a csonthossz-fa és a T-pose referencia.

70 kulcspont:
- 0–20: test és lábfej (orr, szemek, fülek, vállak, könyökök, csípők, térdek, bokák, lábujjak, sarkak)
- 21–41: jobb kéz (41 = jobb csukló), 42–62: bal kéz (62 = bal csukló)
- 63–69: olecranon, könyökhajlat, acromion, nyak

A nevek és az élek ugyanazok, mint a pózbecslő kimenetében (az .npz fájlokban is ezek vannak;
a mozgas.io.load ellenőrzi az egyezést).
"""
import numpy as np

# ------------------------------------------------------------------ kulcspontok
KP_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_hip", "right_hip", "left_knee", "right_knee",
    "left_ankle", "right_ankle",
    "left_big_toe", "left_small_toe", "left_heel",
    "right_big_toe", "right_small_toe", "right_heel",
]
for _side in ("right", "left"):
    for _finger in ("thumb", "forefinger", "middle_finger", "ring_finger", "pinky_finger"):
        KP_NAMES += [f"{_side}_{_finger}4", f"{_side}_{_finger}3",
                     f"{_side}_{_finger}2", f"{_side}_{_finger}_third_joint"]
    KP_NAMES.append(f"{_side}_wrist")
KP_NAMES += ["left_olecranon", "right_olecranon",
             "left_cubital_fossa", "right_cubital_fossa",
             "left_acromion", "right_acromion", "neck"]
assert len(KP_NAMES) == 70

KP = {n: i for i, n in enumerate(KP_NAMES)}
R_WRIST, L_WRIST = KP["right_wrist"], KP["left_wrist"]
BODY = list(range(21)) + [R_WRIST, L_WRIST] + list(range(63, 70))
HANDS = [i for i in range(21, 63) if i not in (R_WRIST, L_WRIST)]

# ízületcsoportok (összesítéshez és a csoportonkénti zajszinthez)
GROUP_ORDER = ["fej", "törzs", "könyök", "csukló", "térd", "boka", "lábfej"]
_GROUP_OF = {
    "fej": ("nose", "left_eye", "right_eye", "left_ear", "right_ear"),
    "törzs": ("left_shoulder", "right_shoulder", "left_acromion", "right_acromion", "neck", "left_hip", "right_hip"),
    "könyök": ("left_elbow", "right_elbow", "left_olecranon", "right_olecranon",
               "left_cubital_fossa", "right_cubital_fossa"),
    "csukló": ("left_wrist", "right_wrist"),
    "térd": ("left_knee", "right_knee"),
    "boka": ("left_ankle", "right_ankle"),
    "lábfej": ("left_big_toe", "left_small_toe", "left_heel", "right_big_toe", "right_small_toe", "right_heel"),
}
JOINT_GROUP = {n: g for g, names in _GROUP_OF.items() for n in names}
assert set(JOINT_GROUP) == {KP_NAMES[i] for i in BODY}

# ------------------------------------------------------------------ rajzolási élek
# (a, b, csoport); csoport: 0 = közép, 1 = bal test, 2 = jobb test, 3 = bal kéz, 4 = jobb kéz
_EDGES = [
    (0, 1, 0), (0, 2, 0), (1, 3, 0), (2, 4, 0), (0, 69, 0),
    (69, 5, 1), (5, 7, 1), (7, L_WRIST, 1),
    (69, 6, 2), (6, 8, 2), (8, R_WRIST, 2),
    (5, 9, 1), (6, 10, 2), (9, 10, 0),
    (9, 11, 1), (11, 13, 1), (13, 15, 1), (13, 16, 1), (13, 17, 1), (15, 16, 1),
    (10, 12, 2), (12, 14, 2), (14, 18, 2), (14, 19, 2), (14, 20, 2), (18, 19, 2),
]
for _wrist, _start, _grp in ((R_WRIST, 21, 4), (L_WRIST, 42, 3)):
    for _f in range(5):
        _tip = _start + 4 * _f            # ...4 = ujjhegy, ..._third_joint = ujjtő
        _EDGES += [(_wrist, _tip + 3, _grp), (_tip + 3, _tip + 2, _grp),
                   (_tip + 2, _tip + 1, _grp), (_tip + 1, _tip, _grp)]
EDGES = np.array([(a, b) for a, b, _ in _EDGES], dtype=np.int32)
EDGE_GROUPS = np.array([g for _, _, g in _EDGES], dtype=np.int8)
GROUP_COLORS = ["0.3", "tab:orange", "tab:blue", "navajowhite", "lightskyblue"]  # bal = narancs, jobb = kék
BODY_EDGES = [(a, b) for (a, b), g in zip(EDGES, EDGE_GROUPS) if g < 3]

# ------------------------------------------------------------------ csonthossz-fa
# A rajzolási élek között kör is van (váll–csípő–csípő–váll–nyak), ezért az újraépítéshez
# egy fát használunk, a gyökér a csípőközép.
HIP_MID = 70   # virtuális pont: a két csípő közepe
KPX = {**KP, "hip_mid": HIP_MID}

TREE = [("hip_mid", "left_hip"), ("hip_mid", "right_hip"), ("hip_mid", "neck"),
        ("neck", "left_shoulder"), ("neck", "right_shoulder"), ("neck", "nose"),
        ("nose", "left_eye"), ("nose", "right_eye"), ("left_eye", "left_ear"), ("right_eye", "right_ear")]
for _s in ("left", "right"):
    TREE += [(f"{_s}_shoulder", f"{_s}_elbow"), (f"{_s}_elbow", f"{_s}_wrist"),
             (f"{_s}_hip", f"{_s}_knee"), (f"{_s}_knee", f"{_s}_ankle"),
             (f"{_s}_ankle", f"{_s}_heel"), (f"{_s}_ankle", f"{_s}_big_toe"), (f"{_s}_ankle", f"{_s}_small_toe")]
TREE_IDX = [(KPX[p], KPX[c]) for p, c in TREE]
TREE_NAMES = [f"{p}–{c}" for p, c in TREE]

# a fába nem tartozó pontok a szülőjükkel együtt mozognak, eltolással
ATTACHED = {"left_olecranon": "left_elbow", "right_olecranon": "right_elbow",
            "left_cubital_fossa": "left_elbow", "right_cubital_fossa": "right_elbow",
            "left_acromion": "left_shoulder", "right_acromion": "right_shoulder"}
ATTACHED_IDX = [(KP[c], KP[p]) for c, p in ATTACHED.items()]
ATTACHED_IDX += [(i, R_WRIST) for i in range(21, 41)] + [(i, L_WRIST) for i in range(42, 62)]

# bal <-> jobb párok a szimmetrizáláshoz
MIRROR = [TREE_NAMES.index(n.replace("left", "@").replace("right", "left").replace("@", "right")) for n in TREE_NAMES]


# ------------------------------------------------------------------ geometria
def joint_speed(kp, fps):
    # (T, J, 3) -> (T-1, J) sebesség [m/s]
    return np.linalg.norm(np.diff(kp, axis=0), axis=-1) * fps


def bone_lengths(kp):
    # a rajzolási élek (testrész) hossza frame-enként
    return np.stack([np.linalg.norm(kp[:, a] - kp[:, b], axis=-1) for a, b in BODY_EDGES], axis=1)


def with_root(kp):
    hip_mid = kp[:, [KP["left_hip"], KP["right_hip"]]].mean(axis=1, keepdims=True)
    return np.concatenate([kp, hip_mid], axis=1)


def tree_lengths(kp):
    x = with_root(kp)
    return np.stack([np.linalg.norm(x[:, c] - x[:, p], axis=-1) for p, c in TREE_IDX], axis=1)


def direction_step_deg(kp, bone):
    # a csont irányának szögváltozása két egymást követő frame között
    p, c = TREE_IDX[TREE_NAMES.index(bone)]
    x = with_root(kp)
    d = x[:, c] - x[:, p]
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    return np.degrees(np.arccos(np.clip(np.sum(d[1:] * d[:-1], axis=-1), -1, 1)))


def angle_deg(u, v):
    c = np.sum(u * v, -1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1))
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


# ------------------------------------------------------------------ T-pose
def tpose_score(kp):
    # frame-enként a legrosszabb eltérés a T-pose-tól [°]: kar vízszintes? könyök nyújtva?
    down = np.array([0.0, 1.0, 0.0])          # y lefelé mutat
    dev = []
    for s in ("left", "right"):
        sh, el, wr = (kp[:, KP[f"{s}_{j}"]] for j in ("shoulder", "elbow", "wrist"))
        dev.append(np.abs(angle_deg(el - sh, down) - 90))   # kar vízszintes?
        dev.append(180 - angle_deg(sh - el, wr - el))       # könyök nyújtva?
    return np.max(dev, axis=0)


def tpose_mask(kp, fps, cfg):
    wrist_speed = np.r_[0, joint_speed(kp[:, [L_WRIST, R_WRIST]], fps).max(axis=1)]
    return (tpose_score(kp) < cfg.TPOSE_MAX_DEG) & (wrist_speed < cfg.TPOSE_MAX_SPEED)


MIN_TPOSE_FRAMES = 5   # ennél kevesebb T-pose frame esetén a teljes felvétel mediánja a referencia


def reference_lengths(kp, fps, cfg):
    # T-pose frame-ek medián csonthossza, bal-jobb átlagolva; ha nincs T-pose, a teljes felvétel mediánja
    m = tpose_mask(kp, fps, cfg)
    L = tree_lengths(kp[m] if m.sum() >= MIN_TPOSE_FRAMES else kp)
    ref = np.median(L, axis=0)
    return (ref + ref[MIRROR]) / 2, int(m.sum())


# ------------------------------------------------------------------ fix csonthossz
def fix_bone_lengths(kp, ref):
    # gyökértől kifelé: szülő_új + L_ref · (gyerek − szülő) / |gyerek − szülő|; az irány marad, a hossz fix
    x = with_root(kp)
    out = x.copy()
    for (p, c), length in zip(TREE_IDX, ref):        # a TREE sorrendje garantálja, hogy a szülő már kész
        d = x[:, c] - x[:, p]
        out[:, c] = out[:, p] + length * d / np.linalg.norm(d, axis=-1, keepdims=True)
    for c, p in ATTACHED_IDX:                          # a fához nem tartozó pontok a szülővel tolódnak
        out[:, c] = x[:, c] + (out[:, p] - x[:, p])
    return out[:, :70]
