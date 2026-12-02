# Leírás

Mozgáselemzés 3D pózbecslésből. A csomag a SAM 3D Body pózbecslő felvételenkénti kimenetét (`.npz`, 70 kulcspont
képkockánként) dolgozza fel:

- **tisztítás:** megbízhatósági maszk (csonthossz-eltérés, Hampel-szűrő), rövid kiesések pótlása, opcionális
  simítás, fix csonthossz; két beállítás (`configs/finom.json`, `configs/kinematikai.json`);
- **minőségellenőrzés:** felvételenkénti QC-mutatók, becslési zaj, a becslő torzításának ellenőrzése csoportonként;
- **mozgásjellemzők:** testtartás, sebesség, simaság, ritmus, koordináció, mikromozgás, ízületi szögek;
- **statisztika és gépi tanulás:** páros csoport-összevetés (Wilcoxon, Cliff-féle δ, BH-korrekció, kevert modell),
  logisztikus regresszió, SVM, random forest és neurális háló csoportosított keresztvalidációval és permutációs
  teszttel.

## Telepítés

Python 3.10 vagy újabb kell.

```
python -m pip install -r requirements.txt
```

A neurális hálókhoz (`mozgas/nn*.py`, `scripts/neuralis_halo*.py`) a PyTorch is kell (lásd a `requirements.txt`
végét).

## Adatok

**Az adatok nincsenek a repóban.** A felvételeket egy adatgyökér alá kell tenni (alapból `data/`, vagy a
`MOZGAS_DATA` környezeti változó, illetve a scriptek `--data` kapcsolója adja meg). A fájlnév
`<alany>_<feladat>.npz`; az alanykód eleje adja a csoportot (`C…` = kontroll, `DEP…` = beteg). Az adatgyökér
alatti első szintű mappa a párcsoport. Minden kimenet az `outputs/` alá kerül.

## Futtatás

A projekt gyökeréből:

```
python scripts/make_pairs.py      # pairs.csv a mappaszerkezetből
python scripts/run_all.py         # leltár, tisztítás, QC, becslő-ellenőrzés, jellemzők, csoport-összevetés
```

Az egyes lépések külön is futtathatók (`scripts/clean_all.py`, `qc_metrics.py`, `bias_check.py`,
`compute_features.py`, `csoport_osszevetes.py`, `gepi_tanulas.py`, `neuralis_halo.py` stb.); a kapcsolókat a
`--help` írja ki.

## Tesztek

```
python -m pytest
```

A tesztek többsége kitalált adaton fut. A valódi felvételt igénylő tesztek kimaradnak, ha nincs adat; futtatásukhoz
add meg az adatgyökeret (`MOZGAS_DATA`) és egy kontroll és egy beteg alany kódját (`MOZGAS_PELDA_KONTROLL`,
`MOZGAS_PELDA_BETEG`).
