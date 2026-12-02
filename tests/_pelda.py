"""A valódi adattól függő tesztek példaalanyai.

Ezek a tesztek egy kontroll és egy beteg alany felvételeit használják az adatgyökérből (io.DATA_DIR, a
MOZGAS_DATA környezeti változóval állítható). Az alanyok kódját a MOZGAS_PELDA_KONTROLL és a MOZGAS_PELDA_BETEG
környezeti változó adja (pl. C101 és DEP201). Ha nincs megadva, vagy a szükséges felvétel hiányzik, a tesztek
kimaradnak.
"""
import os

import pytest

from mozgas import io

K = os.environ.get("MOZGAS_PELDA_KONTROLL", "")
B = os.environ.get("MOZGAS_PELDA_BETEG", "")


def have(*names):
    """Megvannak-e a felvételek az adatgyökérben (a nevek a példaalanyok kódjával)."""
    if not (K and B):
        return False
    try:
        return all(io.has_recording(n) for n in names)
    except (OSError, ValueError):
        return False


def needs(*names):
    """pytest-jelölő: a teszt kimarad, ha a felvételek nincsenek meg."""
    return pytest.mark.skipif(not have(*names), reason="nincs példaadat (MOZGAS_PELDA_KONTROLL / _BETEG, MOZGAS_DATA)")
