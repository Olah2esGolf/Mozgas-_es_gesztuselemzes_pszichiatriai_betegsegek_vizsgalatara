"""Az alanyok demográfiai és klinikai adatai (alanytáblázat, xlsx).

ÉRZÉKENY ADAT. A táblázat és minden belőle készült fájl (alanyok.csv, eltérések, párillesztés, demográfia)
csak az outputs/ alá kerül. A pairs.csv csak alanykódot, csoportot és párt tartalmaz.

A lapok:
    Párok            – a hivatalos 1:1 párosítás (pár, kontroll, beteg; fejléc nélkül)
    Kontrollcsoport  – kód, nem, kor, végzettség, magasság, testsúly, BMI, BMI-kategória, BDI, SCL-90, HAM-D, …
    Betegcsoport     – ugyanez SCL-90 nélkül, diagnózissal, gyógyszerekkel és azzal, hogy mióta szedi
Az SCL-90-et és a végzettséget nem olvassuk be; a kovariánsok: kor, nem, BMI.

Az xlsx-et a standard könyvtárral olvassuk (zip + XML), hogy ne kelljen új csomag (openpyxl).
"""
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import io

XLSX_FILE = io.FILES_DIR / "alanyok.xlsx"
OUT_DIR = io.OUT_DIR / "intake"
SHEET_PAIRS, SHEET_CONTROL, SHEET_PATIENT = "Párok", "Kontrollcsoport", "Betegcsoport"
GROUP_SHEET = {"kontroll": SHEET_CONTROL, "beteg": SHEET_PATIENT}

# a lapok oszlopai -> belső nevek (a többi oszlop – végzettség, SCL-90 – szándékosan kimarad)
COLUMNS = {"Kód": "alany", "Nem": "nem", "Kor": "kor", "Magasság (m)": "magassag_m", "Testsúly (kg)": "testsuly_kg",
           "BMI": "bmi_tabla", "BMI category": "bmi_kategoria_tabla", "BDI": "bdi", "HAM-D": "hamd",
           "Diagnózis": "diagnozis", "Gyógyszerek": "gyogyszerek", "Amióta szedi": "gyogyszer_ota",
           "Megjegyzés": "megjegyzes_tabla", "Pár": "par_tabla"}
NUMERIC = ("kor", "magassag_m", "testsuly_kg", "bmi_tabla", "bdi", "hamd")
NO_PAIR = "nincs párja"

# ismert adathibák: {alany: {"csere": (oszlop_a, oszlop_b)}}, ahol a magasság cellában a testsúly (kg), a testsúly
# cellában a magasság (cm) áll. A javítás csak akkor fut, ha az érték valóban a hibás alakú (a „magasság” > 3), így
# egy már javított táblázatot nem ront el; a cm-ben megadott magasságot m-re váltja. A subject_table fixes
# paramétere felülírja.
KNOWN_FIXES = {}

BMI_TOL = 0.05                       # a táblázat BMI-je és a testsúly / magasság² közti megengedett eltérés
BMI_CATEGORIES = ((18.5, "underweight"), (25.0, "healthy weight"), (30.0, "overweight"),
                  (35.0, "class 1 obesity"), (40.0, "class 2 obesity"), (np.inf, "class 3 obesity"))
RANGES = {"kor": (16, 90), "magassag_m": (1.40, 2.10), "testsuly_kg": (35, 200), "bdi": (0, 63), "hamd": (0, 52)}
HAMD_NORMAL_MAX = 7                  # HAM-D 0–7: nincs depresszió (betegnél megfigyelés)
BDI_MILD_MIN = 14                    # BDI ≥ 14: legalább enyhe depresszió (kontrollnál megfigyelés)
MEDS_NONE = {"-", "–", "—", "nincs", "0"}

ELTERES_COLUMNS = ["tipus", "alany", "lap", "mezo", "tabla_erteke", "megjegyzes"]
ALANY_COLUMNS = ["alany", "csoport", "par", "pair_group", "felvetel", "kor", "nem", "bmi", "hamd", "bdi",
                 "diagnozis", "gyogyszeres", "megjegyzes", "magassag_m", "testsuly_kg"]


# ------------------------------------------------------------------ xlsx olvasás (standard könyvtár)
_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
_R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"


def _col_index(ref):
    # "AB12" -> 27 (0-tól)
    n = 0
    for ch in re.match(r"[A-Z]+", ref).group(0):
        n = n * 26 + ord(ch) - 64
    return n - 1


def _sheet_paths(z):
    # {lapnév: a lap XML-je a zipben}, a munkafüzet sorrendjében
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
    target = {r.get("Id"): r.get("Target") for r in rels}
    out = {}
    for sh in wb.find("m:sheets", _NS):
        t = target[sh.get(_R)].lstrip("/")
        out[sh.get("name")] = t if t.startswith("xl/") else "xl/" + t
    return out


def read_xlsx(path=XLSX_FILE):
    """{lapnév: [[cellaérték (str vagy None), …], …]}: a lapok sorai, a cellák szövegként (a számok is)."""
    with zipfile.ZipFile(path) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", _NS):
                shared.append("".join(t.text or "" for t in si.iter(f"{{{_NS['m']}}}t")))
        sheets = {}
        for name, part in _sheet_paths(z).items():
            rows = []
            for row in ET.fromstring(z.read(part)).iter(f"{{{_NS['m']}}}row"):
                cells = {}
                for c in row.findall("m:c", _NS):
                    t, v = c.get("t"), c.find("m:v", _NS)
                    if t == "s" and v is not None:
                        val = shared[int(v.text)]
                    elif t == "inlineStr":
                        val = "".join(x.text or "" for x in c.iter(f"{{{_NS['m']}}}t"))
                    elif t == "b" and v is not None:
                        val = "TRUE" if v.text == "1" else "FALSE"
                    else:
                        val = v.text if v is not None else None
                    cells[_col_index(c.get("r"))] = val
                if cells:
                    rows.append([cells.get(i) for i in range(max(cells) + 1)])
            sheets[name] = rows
    return sheets


def read_comments(path=XLSX_FILE):
    """A cellamegjegyzések: [{lap, cella, szoveg}] (a szálas megjegyzésnél csak a szöveg, a kísérőszöveg nélkül)."""
    out = []
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        for sheet, part in _sheet_paths(z).items():
            rel = part.replace("worksheets/", "worksheets/_rels/") + ".rels"
            if rel not in names:
                continue
            for r in ET.fromstring(z.read(rel)):
                if not r.get("Type", "").endswith("/comments"):
                    continue
                cpart = str(Path(part).parent.joinpath(r.get("Target")).as_posix())
                cpart = re.sub(r"[^/]+/\.\./", "", cpart)
                for c in ET.fromstring(z.read(cpart)).iter(f"{{{_NS['m']}}}comment"):
                    text = "".join(t.text or "" for t in c.iter(f"{{{_NS['m']}}}t"))
                    text = text.split("Comment:", 1)[-1].strip()
                    out.append({"lap": sheet, "cella": c.get("ref"), "szoveg": text})
    return out


# ------------------------------------------------------------------ segédfüggvények
def _num(v):
    if v is None:
        return np.nan
    try:
        return float(str(v).strip().replace(",", "."))
    except ValueError:
        return np.nan


def _text(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    return str(v).strip()


def norm_sex(v):
    return {"nő": "nő", "no": "nő", "férfi": "férfi", "ferfi": "férfi"}.get(_text(v).lower(), "")


def medicated(v):
    """'igen' / 'nem' / '' (nincs adat) a Gyógyszerek mezőből ('-' = nem szed)."""
    s = _text(v)
    if not s:
        return ""
    return "nem" if s.lower() in MEDS_NONE else "igen"


def bmi_category(b):
    if not np.isfinite(b):
        return ""
    return next(name for limit, name in BMI_CATEGORIES if b < limit)


def norm_category(v):
    return _text(v).rstrip(".").strip().lower()


def _issue(kind, subject, sheet, field, value, note):
    return {"tipus": kind, "alany": subject, "lap": sheet, "mezo": field, "tabla_erteke": _text(value),
            "megjegyzes": note}


def sheet_frame(rows):
    """Egy fejléces lap DataFrame-ként (a COLUMNS szerinti belső oszlopnevekkel; üres sorok nélkül)."""
    header = [_text(h) for h in rows[0]]
    recs = []
    for r in rows[1:]:
        r = list(r) + [None] * (len(header) - len(r))
        if not _text(r[0]):
            continue
        recs.append({COLUMNS[h]: r[i] for i, h in enumerate(header) if h in COLUMNS})
    df = pd.DataFrame(recs)
    for c in COLUMNS.values():
        if c not in df:
            df[c] = None
    df["alany"] = df["alany"].map(_text)
    return df


def pair_sheet(rows):
    """A Párok lap: [{par, kontroll, beteg}] (fejléc nélküli, három oszlopos lap)."""
    out = []
    for r in rows:
        r = list(r) + [None] * 3
        if _text(r[0]):
            out.append({"par": _text(r[0]), "kontroll": _text(r[1]), "beteg": _text(r[2])})
    return out


# ------------------------------------------------------------------ 1. alanyok
def subject_table(sheets, recorded=(), folder_pairs=None, comments=(), fixes=None):
    """Az alanyok táblája (ALANY_COLUMNS) és az eltérések listája (ELTERES_COLUMNS).

    recorded: a felvétellel rendelkező alanyok kódjai; folder_pairs: {alany: párcsoport-mappa} (a pairs.csv-ből).
    A javítás (KNOWN_FIXES) és minden ellenőrzés itt történik; a táblázat értékét a tabla_erteke őrzi."""
    recorded, folder_pairs = set(recorded), dict(folder_pairs or {})
    issues = []
    pairs = pair_sheet(sheets[SHEET_PAIRS])
    par_of, partner = {}, {}
    for p in pairs:
        for role, other in (("kontroll", "beteg"), ("beteg", "kontroll")):
            s = p[role]
            if not s:
                continue
            if s in par_of:
                issues.append(_issue("hiba", s, SHEET_PAIRS, "pár", p["par"], f"többször szerepel ({par_of[s]})"))
            par_of[s], partner[s] = p["par"], p[other]
            if io.group_of_subject(s) != role:
                issues.append(_issue("hiba", s, SHEET_PAIRS, role, s, f"a kód szerint {io.group_of_subject(s)}"))

    frames = []
    for group, sheet in GROUP_SHEET.items():
        df = sheet_frame(sheets[sheet])
        df["csoport"], df["lap"] = group, sheet
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    raw = df.copy()
    for c in NUMERIC:
        df[c] = df[c].map(_num)

    dup = df["alany"][df["alany"].duplicated()].tolist()
    for s in dup:
        issues.append(_issue("hiba", s, "", "kód", s, "többször szerepel a csoportlapokon"))
    for r in df.itertuples():
        if io.group_of_subject(r.alany) != r.csoport:
            issues.append(_issue("hiba", r.alany, r.lap, "kód", r.alany, f"a kód szerint {io.group_of_subject(r.alany)}"))

    # ismert javítás (a magasság és a testsúly fel van cserélve)
    notes = {s: [] for s in df["alany"]}
    for s, fix in (KNOWN_FIXES if fixes is None else fixes).items():
        i = df.index[df["alany"] == s]
        if not len(i):
            continue
        i = i[0]
        a, b = fix["csere"]
        if df.at[i, a] > 3:
            height, weight = df.at[i, b], df.at[i, a]
            height = height / 100 if height > 3 else height          # cm -> m
            issues.append(_issue("javítva", s, df.at[i, "lap"], f"{a}, {b}",
                                 f"{_text(raw.at[i, a])}; {_text(raw.at[i, b])}",
                                 f"a két érték fel volt cserélve (a magasság cm-ben); javítva: {height:.2f} m, "
                                 f"{weight:g} kg"))
            df.at[i, a], df.at[i, b] = height, weight
            notes[s].append("a táblázatban a magasság és a testsúly fel volt cserélve, javítva")
        else:
            issues.append(_issue("megfigyelés", s, df.at[i, "lap"], f"{a}, {b}", "",
                                 "az ismert csere már nem áll fenn a táblázatban; nem javítottunk"))

    # BMI = testsúly / magasság², a táblázat BMI-jével és kategóriájával összevetve
    df["bmi"] = df["testsuly_kg"] / df["magassag_m"] ** 2
    for i, r in df.iterrows():
        s = r["alany"]
        for c, (lo, hi) in RANGES.items():
            v = r[c]
            if not np.isfinite(v):
                issues.append(_issue("hiányzó adat", s, r["lap"], c, raw.at[i, c], "üres vagy nem szám"))
            elif not lo <= v <= hi:
                issues.append(_issue("hiba", s, r["lap"], c, raw.at[i, c], f"valószínűtlen érték (várt: {lo}–{hi})"))
        if np.isfinite(r["bmi"]) and np.isfinite(r["bmi_tabla"]) and abs(r["bmi"] - r["bmi_tabla"]) > BMI_TOL:
            issues.append(_issue("hiba", s, r["lap"], "BMI", raw.at[i, "bmi_tabla"],
                                 f"testsúly / magasság² = {r['bmi']:.2f}"))
        cat, given = bmi_category(r["bmi"]), norm_category(r["bmi_kategoria_tabla"])
        if given and cat:
            if given.replace("overweigth", "overweight") != cat:
                issues.append(_issue("hiba", s, r["lap"], "BMI category", raw.at[i, "bmi_kategoria_tabla"],
                                     f"a számolt BMI ({r['bmi']:.1f}) szerint: {cat}"))
            elif "overweigth" in given:
                issues.append(_issue("elírás", s, r["lap"], "BMI category", raw.at[i, "bmi_kategoria_tabla"],
                                     "helyesen: Overweight (a kategória egyezik)"))
        if not norm_sex(raw.at[i, "nem"]):
            issues.append(_issue("hiányzó adat", s, r["lap"], "nem", raw.at[i, "nem"], "ismeretlen érték"))

        # pár: a csoportlap Pár oszlopa és a Párok lap
        ptab = _text(raw.at[i, "par_tabla"])
        if s in par_of:
            if ptab != partner[s]:
                issues.append(_issue("hiba", s, r["lap"], "Pár", ptab,
                                     f"a Párok lap szerint a párja {partner[s] or '–'} ({par_of[s]})"))
        elif ptab.lower() == NO_PAIR:
            notes[s].append("nincs párja (táblázat)")
        else:
            issues.append(_issue("hiba", s, r["lap"], "Pár", ptab, "nem szerepel a Párok lapon"))

        # klinikai mezők (csak megfigyelés, nem javítunk)
        if r["csoport"] == "beteg":
            dg = _text(raw.at[i, "diagnozis"])
            if not dg:
                issues.append(_issue("hiányzó adat", s, r["lap"], "Diagnózis", dg, "üres"))
            elif dg in MEDS_NONE:
                issues.append(_issue("megfigyelés", s, r["lap"], "Diagnózis", dg, "nincs diagnózis megadva"))
            elif "depressz" not in dg.lower():
                issues.append(_issue("megfigyelés", s, r["lap"], "Diagnózis", dg,
                                     "a diagnózisban nem szerepel depresszió"))
            if dg.lower().startswith("kénszer"):
                issues.append(_issue("elírás", s, r["lap"], "Diagnózis", dg, "helyesen: Kényszerbetegség"))
            if not _text(raw.at[i, "gyogyszerek"]):
                issues.append(_issue("hiányzó adat", s, r["lap"], "Gyógyszerek", "", "üres"))
            if np.isfinite(r["hamd"]) and r["hamd"] <= HAMD_NORMAL_MAX:
                issues.append(_issue("megfigyelés", s, r["lap"], "HAM-D", raw.at[i, "hamd"],
                                     f"a normál tartományban (0–{HAMD_NORMAL_MAX})"))
        else:
            if np.isfinite(r["bdi"]) and r["bdi"] >= BDI_MILD_MIN:
                issues.append(_issue("megfigyelés", s, r["lap"], "BDI", raw.at[i, "bdi"],
                                     f"kontrollnál ≥ {BDI_MILD_MIN} (legalább enyhe)"))
            if np.isfinite(r["hamd"]) and r["hamd"] > HAMD_NORMAL_MAX:
                issues.append(_issue("megfigyelés", s, r["lap"], "HAM-D", raw.at[i, "hamd"],
                                     f"kontrollnál > {HAMD_NORMAL_MAX}"))
        mt = _text(raw.at[i, "megjegyzes_tabla"])
        if mt:
            notes[s].insert(0, mt)

    # a Párok lap alanyai a csoportlapokon; a felvételek alanyai a táblázatban
    listed = set(df["alany"])
    for s in sorted(set(par_of) - listed, key=io.natural_key):
        issues.append(_issue("hiba", s, SHEET_PAIRS, "kód", s, "nincs a csoportlapon"))
    for s in sorted(recorded - listed, key=io.natural_key):
        issues.append(_issue("hiba", s, "", "kód", s, "van felvétele, de nincs a táblázatban"))
    for s in sorted(recorded - set(par_of), key=io.natural_key):
        issues.append(_issue("hiba", s, SHEET_PAIRS, "kód", s, "van felvétele, de nincs a Párok lapon"))
    for prefix in ("C", "DEP"):
        nums = sorted(int(s[len(prefix):]) for s in listed | set(par_of) if re.fullmatch(prefix + r"\d+", s))
        width = 3
        for k in sorted(set(range(1, max(nums) + 1)) - set(nums)) if nums else []:
            code = f"{prefix}{k:0{width}d}"
            issues.append(_issue("megfigyelés", code, "", "kód", "", "a kód egyik lapon sem szerepel (kihagyott sorszám)"))
    # az 1:1 pár két tagja ugyanabban a párcsoport-mappában van-e
    for p in pairs:
        k, b = p["kontroll"], p["beteg"]
        if k in folder_pairs and b in folder_pairs and folder_pairs[k] != folder_pairs[b]:
            issues.append(_issue("hiba", f"{k}, {b}", SHEET_PAIRS, "pár", p["par"],
                                 f"a két alany más mappában van ({folder_pairs[k]}, {folder_pairs[b]})"))
    for c in comments:
        issues.append(_issue("megfigyelés", "", c["lap"], f"megjegyzés ({c['cella']})", c["szoveg"],
                             "cellamegjegyzés a Párok lapon, a pár nevéhez fűzve; nem derül ki, melyik alanyra "
                             "vonatkozik" if c["lap"] == SHEET_PAIRS else "cellamegjegyzés a táblázatban"))

    out = pd.DataFrame({
        "alany": df["alany"], "csoport": df["csoport"], "par": df["alany"].map(par_of).fillna(""),
        "pair_group": df["alany"].map(folder_pairs).fillna(""), "felvetel": df["alany"].isin(recorded),
        "kor": df["kor"], "nem": raw["nem"].map(norm_sex), "bmi": df["bmi"].round(2), "hamd": df["hamd"],
        "bdi": df["bdi"], "diagnozis": raw["diagnozis"].map(_text),
        "gyogyszeres": [medicated(v) if g == "beteg" else "" for v, g in zip(raw["gyogyszerek"], df["csoport"])],
        "megjegyzes": df["alany"].map(lambda s: "; ".join(notes[s])), "magassag_m": df["magassag_m"],
        "testsuly_kg": df["testsuly_kg"]})
    order = sorted(range(len(out)), key=lambda i: (out.at[i, "csoport"] != "kontroll", io.natural_key(out.at[i, "alany"])))
    out = out.iloc[order].reset_index(drop=True)
    iss = pd.DataFrame(issues, columns=ELTERES_COLUMNS)
    iss["felvetel"] = iss["alany"].map(lambda s: "" if not s or "," in s else ("van" if s in recorded else "nincs"))
    return out[ALANY_COLUMNS], iss


# ------------------------------------------------------------------ 2. párok
def pair_table(sheets, recorded=(), folder_pairs=None):
    """A Párok lap minden párja a felvételi állapottal: par, kontroll, beteg, pair_group (mappa), felvetel
    (teljes / csak kontroll / csak beteg / nincs), hianyzik (a felvétel nélküli tag(ok))."""
    recorded, folder_pairs = set(recorded), dict(folder_pairs or {})
    rows = []
    for p in pair_sheet(sheets[SHEET_PAIRS]):
        k, b = p["kontroll"] in recorded, p["beteg"] in recorded
        state = {(True, True): "teljes", (True, False): "csak kontroll", (False, True): "csak beteg",
                 (False, False): "nincs"}[(k, b)]
        groups = sorted({folder_pairs[s] for s in (p["kontroll"], p["beteg"]) if s in folder_pairs}, key=io.natural_key)
        rows.append({**p, "pair_group": ", ".join(groups), "felvetel": state,
                     "hianyzik": ", ".join(s for s, ok in ((p["kontroll"], k), (p["beteg"], b)) if not ok)})
    return pd.DataFrame(rows, columns=["par", "kontroll", "beteg", "pair_group", "felvetel", "hianyzik"])


def pairs_csv_rows(pairs, folder_rows):
    """A pairs.csv új változata (par, alany, csoport, pair_group): a mappa szerinti alanyok (folder_rows:
    io.load_pairs), mindegyik a Párok lap szerinti 1:1 párjával. Hibát ad, ha egy alanynak nincs párja."""
    par_of = {s: r.par for r in pairs.itertuples() for s in (r.kontroll, r.beteg) if s}
    missing = [r["alany"] for r in folder_rows if r["alany"] not in par_of]
    if missing:
        raise ValueError(f"nincs a Párok lapon: {', '.join(missing)}")
    rows = [{"par": par_of[r["alany"]], "alany": r["alany"], "csoport": r["csoport"], "pair_group": r["pair_group"]}
            for r in folder_rows]
    return sorted(rows, key=lambda r: (io.natural_key(r["par"]), r["csoport"] != "kontroll", r["alany"]))


# ------------------------------------------------------------------ 3. párillesztés
def matching_table(subjects, pairs):
    """Páronként a kor, a nem és a BMI (kontroll, beteg, különbség = beteg − kontroll)."""
    s = subjects.set_index("alany")
    rows = []
    for p in pairs.itertuples():
        r = {"par": p.par, "pair_group": p.pair_group, "felvetel": p.felvetel, "kontroll": p.kontroll,
             "beteg": p.beteg}
        for c in ("kor", "nem", "bmi"):
            vk = s[c].get(p.kontroll, np.nan) if p.kontroll else np.nan
            vb = s[c].get(p.beteg, np.nan) if p.beteg else np.nan
            r[f"{c}_kontroll"], r[f"{c}_beteg"] = vk, vb
            if c == "nem":
                r["nem_egyezik"] = (vk == vb) if (isinstance(vk, str) and vk and isinstance(vb, str) and vb) else np.nan
            else:
                r[f"{c}_kulonbseg"] = vb - vk
        rows.append(r)
    return pd.DataFrame(rows)


def matching_summary(match):
    """A párokon belüli különbségek összesítése: a felvételes (teljes) párokon és minden páron."""
    rows = []
    for label, d in (("teljes (felvételes) párok", match[match["felvetel"] == "teljes"]),
                     ("a Párok lap minden párja", match)):
        for c, unit in (("kor", "év"), ("bmi", "kg/m²")):
            x = d[f"{c}_kulonbseg"].dropna().to_numpy(float)
            if not len(x):
                continue
            try:
                p = float(stats.wilcoxon(x).pvalue) if np.any(x != 0) else np.nan
            except ValueError:
                p = np.nan
            rows.append({"parok": label, "valtozo": c, "egyseg": unit, "n_par": len(x),
                         "kulonbseg_atlag": x.mean(), "kulonbseg_sd": x.std(ddof=1) if len(x) > 1 else np.nan,
                         "kulonbseg_median": np.median(x), "kulonbseg_min": x.min(), "kulonbseg_max": x.max(),
                         "abs_median": np.median(np.abs(x)), "abs_max": np.abs(x).max(),
                         "beteg_nagyobb": int((x > 0).sum()), "wilcoxon_p": p, "nem_egyezik": np.nan})
        e = d["nem_egyezik"].dropna()
        rows.append({"parok": label, "valtozo": "nem", "egyseg": "", "n_par": len(e),
                     "nem_egyezik": int(e.astype(bool).sum())})
    return pd.DataFrame(rows)


def group_demographics(subjects, pairs=None):
    """Csoportonkénti leíró adatok (kor, nem, BMI, BDI, HAM-D, gyógyszer); pairs megadásakor csak a felvételes,
    teljes párok alanyain."""
    d = subjects
    if pairs is not None:
        keep = pairs[pairs["felvetel"] == "teljes"]
        d = d[d["alany"].isin(set(keep["kontroll"]) | set(keep["beteg"]))]
    rows = []
    for g in ("kontroll", "beteg"):
        x = d[d["csoport"] == g]
        r = {"csoport": g, "n": len(x), "no_n": int((x["nem"] == "nő").sum())}
        for c in ("kor", "bmi", "bdi", "hamd"):
            v = x[c].dropna()
            r.update({f"{c}_median": v.median(), f"{c}_q1": v.quantile(0.25), f"{c}_q3": v.quantile(0.75),
                      f"{c}_atlag": v.mean(), f"{c}_sd": v.std(ddof=1), f"{c}_n": len(v)})
        if g == "beteg":
            r["gyogyszeres_igen"] = int((x["gyogyszeres"] == "igen").sum())
            r["gyogyszeres_nem"] = int((x["gyogyszeres"] == "nem").sum())
            r["gyogyszeres_nincs_adat"] = int((x["gyogyszeres"] == "").sum())
            r["diagnozis_depresszio"] = int(x["diagnozis"].str.lower().str.contains("depressz").sum())
        rows.append(r)
    return pd.DataFrame(rows)
