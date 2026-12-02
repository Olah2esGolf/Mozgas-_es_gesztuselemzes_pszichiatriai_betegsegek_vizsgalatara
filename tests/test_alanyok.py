"""Az alanytáblázat átvétele (mozgas/alanyok.py) és az 1:1 párok (io.load_pairs_1to1) kitalált adaton.

Minden alanykód és érték kitalált; valódi táblázatot a tesztek nem olvasnak.
"""
import zipfile
from xml.sax.saxutils import escape

import pandas as pd
import pytest

from mozgas import alanyok as A
from mozgas import io

CONTROL_HEADER = ["Kód", "Nem", "Kor", "Iskolai végzettség", "Magasság (m)", "Testsúly (kg)", "BMI", "BMI category",
                  "BDI", "SCL-90", "HAM-D", "Megjegyzés", "Pár"]
PATIENT_HEADER = ["Kód", "Nem", "Kor", "Iskolai végzettség", "Magasság (m)", "Testsúly (kg)", "BMI", "BMI category",
                  "Diagnózis", "Gyógyszerek", "Amióta szedi", "HAM-D", "BDI", "Megjegyzés", "Pár"]


def _col(i):
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


def make_xlsx(path, sheets):
    """Minimális xlsx (inline szövegek, számok), csak a beolvasónak szükséges részekkel."""
    names = list(sheets)
    wb = ('<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
          'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>'
          + "".join(f'<sheet name="{escape(n)}" sheetId="{i + 1}" r:id="rId{i + 1}"/>' for i, n in enumerate(names))
          + "</sheets></workbook>")
    rels = ('<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            + "".join(f'<Relationship Id="rId{i + 1}" Type="x/worksheet" Target="worksheets/sheet{i + 1}.xml"/>'
                      for i in range(len(names))) + "</Relationships>")
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/workbook.xml", wb)
        z.writestr("xl/_rels/workbook.xml.rels", rels)
        for i, n in enumerate(names):
            rows = []
            for ri, row in enumerate(sheets[n]):
                cells = []
                for ci, v in enumerate(row):
                    ref = f"{_col(ci)}{ri + 1}"
                    if v is None:
                        continue
                    if isinstance(v, (int, float)):
                        cells.append(f'<c r="{ref}"><v>{v}</v></c>')
                    else:
                        cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{escape(v)}</t></is></c>')
                rows.append(f'<row r="{ri + 1}">{"".join(cells)}</row>')
            z.writestr(f"xl/worksheets/sheet{i + 1}.xml",
                       '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
                       + "".join(rows) + "</sheetData></worksheet>")


def sheets(c918_height=68, c918_weight=172):
    return {
        A.SHEET_PAIRS: [["Pair1", "C911", "DEP911"], ["Pair2", "C912", "DEP912"], ["Pair3", "C918", "DEP913"]],
        A.SHEET_CONTROL: [CONTROL_HEADER,
                          ["C911", "nő", 30, "x", 1.70, 65, 22.49, "Healthy Weight.", 1, 5, 0, None, "DEP911"],
                          ["C912", "férfi", 40, "x", 1.80, 81, 30.0, "Overweigth", 2, 3, 1, None, "DEP912"],
                          ["C918", "nő", 27, "x", c918_height, c918_weight, 22.99, "Healthy Weight.", 2, 17, 3, None,
                           "DEP913"]],
        A.SHEET_PATIENT: [PATIENT_HEADER,
                          ["DEP911", "Nő", 32, "x", 1.60, 60, 23.44, "Healthy Weight", "Depresszió", "-", "-", 20, 30,
                           None, "C911"],
                          ["DEP912", "Férfi", 41, "x", 1.75, 70, 22.86, "Healthy Weight", None, None, None, 6, 20, None,
                           "C919"],
                          ["DEP913", "Nő", 20, "x", 1.65, 55, 20.20, "Healthy Weight", "Borderline", "Rexetin", "1 éve",
                           15, 28, None, "C918"]],
    }


FIXES = {"C918": {"csere": ("magassag_m", "testsuly_kg")}}
RECORDED = {"C911", "DEP911", "C918", "DEP913", "C919"}
FOLDERS = {"C911": "PairA", "DEP911": "PairA", "C918": "PairB", "DEP913": "PairC", "C919": "PairD"}


def _has(iss, kind, subject, text):
    d = iss[(iss["tipus"] == kind) & (iss["alany"] == subject)]
    return d["megjegyzes"].str.contains(text, regex=False).any() or d["mezo"].str.contains(text, regex=False).any()


def test_read_xlsx_roundtrip(tmp_path):
    p = tmp_path / "a.xlsx"
    make_xlsx(p, sheets())
    s = A.read_xlsx(p)
    assert list(s) == [A.SHEET_PAIRS, A.SHEET_CONTROL, A.SHEET_PATIENT]
    assert s[A.SHEET_PAIRS][2] == ["Pair3", "C918", "DEP913"]
    assert s[A.SHEET_CONTROL][1][:5] == ["C911", "nő", "30", "x", "1.7"]
    assert s[A.SHEET_PATIENT][2][8] is None                                  # üres cella


def test_subject_table_fix_and_checks(tmp_path):
    p = tmp_path / "a.xlsx"
    make_xlsx(p, sheets())
    subj, iss = A.subject_table(A.read_xlsx(p), RECORDED, FOLDERS, fixes=FIXES)
    s = subj.set_index("alany")
    # C918: a magasság (cm) és a testsúly fel van cserélve -> javítva, a BMI így egyezik
    assert s.loc["C918", "magassag_m"] == pytest.approx(1.72) and s.loc["C918", "testsuly_kg"] == 68
    assert s.loc["C918", "bmi"] == pytest.approx(22.99, abs=0.01)
    assert _has(iss, "javítva", "C918", "fel volt cserélve")
    assert not ((iss["alany"] == "C918") & (iss["tipus"] == "hiba")).any()
    # BMI-eltérés és kategória-elírás
    assert _has(iss, "hiba", "C912", "BMI") and _has(iss, "elírás", "C912", "Overweight")
    # pár: a csoportlap Pár oszlopa eltér a Párok laptól
    assert _has(iss, "hiba", "DEP912", "a Párok lap szerint a párja C912")
    # hiányzó diagnózis és gyógyszer; gyógyszeres-e
    assert _has(iss, "hiányzó adat", "DEP912", "Diagnózis") and _has(iss, "hiányzó adat", "DEP912", "Gyógyszerek")
    assert s.loc["DEP911", "gyogyszeres"] == "nem" and s.loc["DEP913", "gyogyszeres"] == "igen"
    assert s.loc["DEP912", "gyogyszeres"] == "" and s.loc["C911", "gyogyszeres"] == ""
    assert _has(iss, "megfigyelés", "DEP913", "nem szerepel depresszió")
    assert _has(iss, "megfigyelés", "DEP912", "normál tartományban")
    # kódok: felvétel, de nincs a táblázatban; az 1:1 pár két mappában
    assert _has(iss, "hiba", "C919", "nincs a táblázatban")
    assert _has(iss, "hiba", "C918, DEP913", "más mappában")
    # nem: egységes kisbetűs; felvétel jelző és pár
    assert set(subj["nem"]) == {"nő", "férfi"}
    assert s.loc["C918", "par"] == "Pair3" and bool(s.loc["C918", "felvetel"]) and not bool(s.loc["C912", "felvetel"])
    assert list(subj.columns) == A.ALANY_COLUMNS


def test_fix_not_reapplied_on_corrected_table(tmp_path):
    p = tmp_path / "a.xlsx"
    make_xlsx(p, sheets(c918_height=1.72, c918_weight=68))
    subj, iss = A.subject_table(A.read_xlsx(p), RECORDED, FOLDERS, fixes=FIXES)
    assert subj.set_index("alany").loc["C918", "magassag_m"] == pytest.approx(1.72)
    assert not (iss["tipus"] == "javítva").any()
    assert _has(iss, "megfigyelés", "C918", "nem javítottunk")


def test_pairs_and_matching(tmp_path):
    p = tmp_path / "a.xlsx"
    make_xlsx(p, sheets())
    sh = A.read_xlsx(p)
    pairs = A.pair_table(sh, RECORDED, FOLDERS)
    assert dict(zip(pairs["par"], pairs["felvetel"])) == {"Pair1": "teljes", "Pair2": "nincs", "Pair3": "teljes"}
    assert pairs.set_index("par").loc["Pair2", "hianyzik"] == "C912, DEP912"
    folder_rows = [{"pair_group": "PairA", "alany": "DEP911", "csoport": "beteg"},
                   {"pair_group": "PairA", "alany": "C911", "csoport": "kontroll"}]
    rows = A.pairs_csv_rows(pairs, folder_rows)
    assert [(r["par"], r["alany"], r["pair_group"]) for r in rows] == [("Pair1", "C911", "PairA"),
                                                                       ("Pair1", "DEP911", "PairA")]
    with pytest.raises(ValueError, match="C919"):
        A.pairs_csv_rows(pairs, folder_rows + [{"pair_group": "PairD", "alany": "C919", "csoport": "kontroll"}])
    subj, _ = A.subject_table(sh, RECORDED, FOLDERS, fixes=FIXES)
    m = A.matching_table(subj, pairs).set_index("par")
    assert m.loc["Pair1", "kor_kulonbseg"] == 2                               # beteg − kontroll
    assert bool(m.loc["Pair1", "nem_egyezik"])
    assert m.loc["Pair3", "bmi_kulonbseg"] == pytest.approx(20.20 - 22.99, abs=0.01)
    summ = A.matching_summary(m.reset_index())
    t = summ[(summ["parok"].str.startswith("teljes")) & (summ["valtozo"] == "kor")].iloc[0]
    assert t["n_par"] == 2 and t["kulonbseg_max"] == 2
    demo = A.group_demographics(subj, pairs)
    assert demo.set_index("csoport").loc["kontroll", "n"] == 2


def test_load_pairs_1to1(tmp_path):
    p = tmp_path / "pairs.csv"
    p.write_text("par,alany,csoport,pair_group\nP1,C911,kontroll,G1\nP1,DEP911,beteg,G1\n"
                 "P2,C912,kontroll,G1\nP2,DEP912,beteg,G1\nP3,C913,kontroll,G2\n", encoding="utf-8")
    rows = io.load_pairs_1to1(p)
    assert [r["par"] for r in rows] == ["P1", "P1", "P2", "P2", "P3"]
    assert io.load_pairs(p)[0] == {"pair_group": "G1", "alany": "C911", "csoport": "kontroll"}   # a régi út változatlan
    groups = {g["pair_group"]: g for g in io.pair_groups(io.load_pairs(p))}
    assert groups["G1"]["kontroll"] == ["C911", "C912"]                                          # 2 + 2-es párcsoport
    p.write_text("par,alany,csoport,pair_group\nP1,C911,kontroll,G1\nP1,C912,kontroll,G1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="nem 1:1"):
        io.load_pairs_1to1(p)
    p.write_text("par,alany,csoport,pair_group\nP1,C911,kontroll,G1\nP1,DEP911,beteg,G2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="más párcsoportban"):
        io.load_pairs_1to1(p)
    p.write_text("pair_group,alany,csoport\nG1,C911,kontroll\n", encoding="utf-8")
    with pytest.raises(ValueError, match="nincs 'par' oszlop"):
        io.load_pairs_1to1(p)

