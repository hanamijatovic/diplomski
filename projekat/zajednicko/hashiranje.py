"""Hesiranje sadrzaja i stabilno izvodjenje identifikatora klipova."""

from __future__ import annotations

import hashlib
from pathlib import Path


def sha256_fajla(putanja: Path, velicina_bloka: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(putanja, "rb") as f:
        while True:
            blok = f.read(velicina_bloka)
            if not blok:
                break
            h.update(blok)
    return h.hexdigest()


def clip_id_iz_relativne_putanje(relativna_putanja: str) -> str:
    """Stabilan clip_id izveden iz relativne putanje unutar kolekcije.

    Koristimo citljivu verziju putanje (separatori -> "__", bez ekstenzije)
    kao primarni identifikator, jer olaksava rucnu proveru rezultata, uz
    napomenu da razliciti fajlovi iz razlicitih foldera imaju razlicite
    relativne putanje i time razlicite clip_id-eve cak i kada se imena
    fajlova poklapaju.
    """
    p = Path(relativna_putanja.replace("\\", "/"))
    bez_ekstenzije = p.with_suffix("")
    return "__".join(bez_ekstenzije.parts)


def seme_iz_niski(*delovi: str) -> int:
    """Deterministicko celobrojno seme izvedeno iz proizvoljnog broja
    tekstualnih delova (npr. collection_id, clip_id, metoda, poruka_br)."""
    spojeno = "|".join(str(d) for d in delovi)
    digest = hashlib.sha256(spojeno.encode("utf-8")).hexdigest()
    return int(digest[:16], 16)
