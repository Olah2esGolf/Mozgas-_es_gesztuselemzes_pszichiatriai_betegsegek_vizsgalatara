"""A kiegészítő érzékenységvizsgálat változatai (mozgas/erzekenyseg.py): kitalált táblákon."""
import pandas as pd

from mozgas import erzekenyseg as E
from mozgas import qc


def _inputs():
    tech = pd.DataFrame({"felvetel": ["C1_1", "C1_2", "D1_1", "D1_2", "C2_2"], "alany": ["C1", "C1", "D1", "D1", "C2"],
                         "feladat": ["1", "2", "1", "2", "2"], "kep_szelesseg_px": [1280, 1280, 1920, 1920, 1920]})
    q = tech.assign(megbizhato_arany=[1.0, 0.55, 0.65, 0.95, 0.40])
    check = pd.DataFrame({"felvetel": ["C1_1", "D1_2"], "megfelel": [True, False]})
    return {"tech": tech, "qc": q, "check": check}


def test_variant_specs():
    D = _inputs()
    assert E.variant_spec("S1", D)["alanyok"] == {"C1"}
    assert E.variant_spec("S2a", D)["felvetelek"] == {"C1_2", "C2_2"}
    assert E.variant_spec("S2b", D)["felvetelek"] == {"C1_2", "D1_1", "C2_2"}
    s = E.variant_spec("S2c", D)
    assert s["k1"] == 0.0 and s["k3"] is False
    assert E.variant_spec("S3", D)["feladatok"] == {"5"}
    assert E.variant_spec("S4", D)["felvetelek"] == {"D1_2"}
    a = E.variant_spec("alap", D)
    assert not (a["alanyok"] or a["felvetelek"] or a["feladatok"]) and a["k1"] is None


def test_apply_and_k1_override():
    D = _inputs()
    feat = D["qc"].assign(keves_adat=True)
    out = E.apply(feat, E.variant_spec("S2a", D))
    assert set(out["felvetel"]) == {"C1_1", "D1_1", "D1_2"}
    assert len(E.apply(feat, E.variant_spec("S2a", D), recordings=False)) == len(feat)
    assert not E.apply(feat, E.variant_spec("S2c", D))["keves_adat"].any()
    assert set(E.apply(feat, E.variant_spec("S1", D))["alany"]) == {"D1", "C2"}
    old = qc.EXCLUDE_RELIABLE
    with E.k1_threshold(0.0):
        assert qc.EXCLUDE_RELIABLE == 0.0
    assert qc.EXCLUDE_RELIABLE == old
    with E.k1_threshold(None):
        assert qc.EXCLUDE_RELIABLE == old
