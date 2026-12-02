"""Mozgáselemzés SAM 3D Body kulcspontokból (C* kontroll, DEP* beteg).

Modulok:
- config:   a tisztítás paraméterei (CleanConfig), DEFAULT_FPS
- io:       felvételek listázása, betöltés, alany/feladat/csoport a fájlnévből
- skeleton: MHR70 indexek, csonthossz-fa, T-pose referencia, fix csonthossz
- cleaning: megbízhatósági maszk, pótlás, simítás, a teljes tisztítási lánc, mentés
- qc:       felvételenkénti minőségmutatók, feladatonkénti összevetés
- noise:    becslési zaj ízületenként és tengelyenként, autokorreláció, spektrális zajpadló
- synthetic: szintetikus teszt a tisztításhoz (ismert mozgások és hibák injektálása, megőrzés és találat mérése)
- bias:     a becslő ellenőrzése kontroll vs beteg (2 s-os ablakok, illesztett összevetés; páros próba,
            kevert modell és csak-minőség osztályozó a csoport-összevetéshez)
- features: az első mozgásjellemző-készlet (mozgásmennyiség, mikromozgás, simaság, testtartás, fej,
            szimmetria, globális), feladatfüggően, tidy táblában
- reliability: a jellemzők megbízhatósága (ablakos stabilitás, tisztítás- és QC-érzékenység), rangsor,
            javasolt lista
- pipeline: a teljes futtatás egy paranccsal (scripts/run_all.py): lépések, ellenőrzések, anomáliák, futásidő
- foproba:  főpróba-adatkészlet kitalált párokkal (scripts/make_foproba.py)
- viz:      ábrák és animációk (matplotlib)
"""
from .config import DEFAULT, DEFAULT_FPS, RANDOM_SEED, CleanConfig

__all__ = ["CleanConfig", "DEFAULT", "DEFAULT_FPS", "RANDOM_SEED"]
