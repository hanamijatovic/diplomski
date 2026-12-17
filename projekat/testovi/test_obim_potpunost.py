"""Testovi za analiza/obim.py (racunanje broja poslova) - cista matematika,
bez I/O zavisnosti na stvarne CSV tabele. NAPISANO, NE POKRENUTO u ovoj
sesiji (staticka revizija - izvrsavanje testova je van obima)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from analiza.obim import proceni_obim


def test_broj_poslova_bez_napada(monkeypatch):
    # Zaobilazi citanje stvarnog priprema.csv - testira samo aritmetiku.
    import analiza.obim as obim_modul
    monkeypatch.setattr(obim_modul, "_broj_dostupnih_varijanti", lambda klipovi_filter: 4)

    procena = proceni_obim("test", None, ["aware", "wavmark"], napadi=[])
    assert procena.broj_ugradnji == 4 * 2 * 1  # varijante x metode x poruke
    assert procena.broj_oznacenih_napadnutih == 0
    assert procena.broj_detekcija == procena.broj_ugradnji * 2  # samo "bez napada" (oznaceni+cist)


def test_broj_poslova_sa_napadima(monkeypatch):
    import analiza.obim as obim_modul
    monkeypatch.setattr(obim_modul, "_broj_dostupnih_varijanti", lambda klipovi_filter: 2)

    procena = proceni_obim("test", None, ["aware"], napadi=["no_attack", "mp3_q3"])
    broj_ugradnji = 2 * 1 * 1
    assert procena.broj_ugradnji == broj_ugradnji
    assert procena.broj_oznacenih_napadnutih == broj_ugradnji * 2
    assert procena.broj_cistih_kontrola == broj_ugradnji * 2
    ocekivano_detekcija = (broj_ugradnji * 2) + (broj_ugradnji * 2 + broj_ugradnji * 2)
    assert procena.broj_detekcija == ocekivano_detekcija


def test_procena_vremena_koristi_samo_poznate_metode(monkeypatch):
    import analiza.obim as obim_modul
    monkeypatch.setattr(obim_modul, "_broj_dostupnih_varijanti", lambda klipovi_filter: 1)

    procena = proceni_obim("test", None, ["aware", "nepostojeca_metoda"], napadi=[])
    assert procena.procenjeno_vreme_sec is None
    assert "nepostojeca_metoda" in procena.procena_nepouzdana_za


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
