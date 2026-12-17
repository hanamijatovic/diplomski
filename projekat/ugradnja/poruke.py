"""Deterministicko generisanje poruka za ugradnju (korak 2).

Pravilo iz uputstva: "Isti klip na razlicitim RMS nivoima koristi istu
poruku za datu metodu." - zato seme NE ukljucuje variant_id, samo
collection_id + clip_id + metoda + poruka_br. Ovo je stabilno izmedju
pokretanja (ne zavisi od redosleda obrade ni od Python hash-a stringova,
koji je nasumican po procesu bez PYTHONHASHSEED).
"""

from __future__ import annotations

import hashlib

import numpy as np

DUZINA_PORUKE_BITA = {
    "aware": 20,
    "audioseal": 16,
    "wavmark": 16,
    "timbre": 10,
    "wmcodec": 16,
}


def _seme(collection_id: str, clip_id: str, metoda: str, poruka_br: int) -> int:
    kljuc = f"{collection_id}|{clip_id}|{metoda}|{poruka_br}".encode("utf-8")
    # Prvih 8 bajtova sha256 digest-a kao 64-bitni nepotpisani ceo broj -
    # deterministicki nezavisno od Python procesa/platforme.
    digest = hashlib.sha256(kljuc).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False) % (2**32 - 1)


def generisi_poruku(collection_id: str, clip_id: str, metoda: str, poruka_br: int = 0) -> list[int]:
    """Vraca listu 0/1 bitova, duzine specificne za metodu."""
    n_bita = DUZINA_PORUKE_BITA[metoda]
    seme = _seme(collection_id, clip_id, metoda, poruka_br)
    rng = np.random.RandomState(seme)
    return [int(b) for b in rng.randint(0, 2, size=n_bita)]


def poruka_u_string(poruka_bita: list[int]) -> str:
    return "".join(str(b) for b in poruka_bita)


def string_u_poruku(s: str) -> list[int]:
    return [int(c) for c in s]
