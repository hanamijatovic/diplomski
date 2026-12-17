"""Zajednicke mere za poredjenje ocekivane i dekodirane poruke (bitovi).

Koristi se iz ugradnja/ (odmah posle embed-a), robusnost/ (bez napada i posle
napada) - da bi definicija BER/tacnog poklapanja bila IDENTICNA na sva tri
mesta.
"""

from __future__ import annotations

from typing import Optional, Sequence


def ber(ocekivano: Sequence[int], dekodirano: Optional[Sequence[int]]) -> Optional[float]:
    """Bit Error Rate. Vraca None ako dekodiranje nije dalo poruku (npr.
    WavMark vraca None kad ne prepozna fiksni obrazac) ili ako se duzine ne
    poklapaju - None znaci "nije izracunljivo", NIKAD se ne zamenjuje sa 0
    ili 1 (eksplicitan zahtev: ne popunjavati nedostajuce rezultate nulom).
    """
    if dekodirano is None:
        return None
    if len(dekodirano) != len(ocekivano):
        return None
    if len(ocekivano) == 0:
        return None
    greske = sum(1 for a, b in zip(ocekivano, dekodirano) if int(a) != int(b))
    return greske / len(ocekivano)


def ber_sistem(ocekivano: Sequence[int], dekodirano: Optional[Sequence[int]]) -> float:
    """BER_sistem: nedostajuca/pogresno-duga poruka se tretira kao 100%
    pogresnih bitova (sistemska greska detekcije se kaznjava, ne izbacuje
    se iz uzorka). Uvek vraca broj (nikad None) - to je bas svrha ove mere,
    za razliku od ber() koja vraca None kad nema sta da se poredi.
    """
    if dekodirano is None or len(dekodirano) != len(ocekivano):
        return 1.0
    if len(ocekivano) == 0:
        return 1.0
    greske = sum(1 for a, b in zip(ocekivano, dekodirano) if int(a) != int(b))
    return greske / len(ocekivano)


def tacan_oporavak(ocekivano: Sequence[int], dekodirano: Optional[Sequence[int]]) -> bool:
    """Exact Match Rate (EMR) na nivou jednog uzorka: True samo ako je CELA
    poruka tacno vracena."""
    b = ber(ocekivano, dekodirano)
    return b is not None and b == 0.0
