"""Klijentska strana za primenu napada (korak 5) - tanak omotac oko
KlijentRadnika("deepmark") (isti mehanizam kao i za pet watermarking
metoda). Jedan dugotrajan radnik proces po pozivaocu; modeli/engine-i
(npr. EncodecEngine) se ucitavaju samo jednom unutar radnika.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from adapteri.klijent import KlijentRadnika

_klijent: Optional[KlijentRadnika] = None


def _dobij_klijent() -> KlijentRadnika:
    global _klijent
    if _klijent is None:
        _klijent = KlijentRadnika("deepmark")
    return _klijent


def primeni_napad(napad_id: str, ulazna_putanja: str, izlazna_putanja: str, seed: Optional[int] = None) -> dict:
    """Vraca radnikov odgovor (status/ok/greska + meta polja). NE baca
    izuzetak za poznate/ocekivane greske napada - vraca status="greska" sa
    razlogom; baca GreskaRadnika samo ako je sam radnik proces prestao da
    radi (vidi adapteri/klijent.py)."""
    Path(izlazna_putanja).parent.mkdir(parents=True, exist_ok=True)
    odgovor = _dobij_klijent().posalji(
        "apply", napad_id=napad_id,
        ulazna_putanja=str(ulazna_putanja), izlazna_putanja=str(izlazna_putanja),
        seed=seed,
    )
    if not odgovor.get("ok", True) and "status" not in odgovor:
        return {"status": "greska", "razlog": odgovor.get("greska", "nepoznata greska radnika")}
    return odgovor


def zatvori() -> None:
    global _klijent
    if _klijent is not None:
        _klijent.zatvori()
        _klijent = None
