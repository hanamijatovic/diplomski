"""Izvoz skupa za ucenje (korak 8, dodatna faza): spaja osobine.csv (9
ulaznih osobina) sa robusnost.csv (BER_sistem po napadu - izlazi) za
odredjenu watermarking metodu.

Jedan red izvezenog skupa = jedna (collection_id, clip_id, variant_id,
poruka_br) kombinacija; kolone = 9 osobina + BER_sistem po svakom
izabranom napadu (napad_id) + source_id (za podelu train/val/test).

NIJE pokrenuto u ovoj sesiji (iskljuceno iz obima po uputstvu: "NEMOJ
pokretati trening ili praviti izmisljene modele. Samo napisi i povezi
kod."). Funkcije ovde citaju iz postojecih CSV tabela preko standard
biblioteke (csv) - BEZ dodatnih zavisnosti mimo onih vec u
requirements-obrada.txt.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from typing import Optional

import config

DEVET_OSOBINA = list(config.DEVET_OSNOVNIH_OSOBINA)


@dataclass
class SkupZaUcenje:
    metoda: str
    napadi: list[str]
    redovi: list[dict] = field(default_factory=list)  # svaki red: {..osobine.., source_id, napad_id: ber_sistem}

    def kolone(self) -> list[str]:
        return (
            ["collection_id", "clip_id", "variant_id", "poruka_br", "source_id", "source_id_poznat"]
            + DEVET_OSOBINA + [f"ber_sistem__{n}" for n in self.napadi]
        )

    def sacuvaj_csv(self, putanja) -> None:
        kolone = self.kolone()
        with open(putanja, "w", newline="", encoding="utf-8") as f:
            pisac = csv.DictWriter(f, fieldnames=kolone)
            pisac.writeheader()
            for red in self.redovi:
                pisac.writerow({k: red.get(k, "") for k in kolone})


def _ucitaj_csv(putanja) -> list[dict]:
    if not putanja.exists():
        return []
    with open(putanja, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def izvezi_skup(metoda: str, napadi: Optional[list[str]] = None) -> SkupZaUcenje:
    """Spaja osobine.csv (osobine se mere na 'base' pripremljenom signalu,
    PRE ugradnje - isto za sve metode/napade istog klipa, u skladu sa
    uputstvom "osobine nemaju potrebu da se ponovo racunaju posle svakog
    napada") sa robusnost.csv (slucaj='oznaceni', metoda=<metoda>).

    Spajanje ide preko (collection_id, clip_id, variant_id) - JEDINSTVENOG
    kljuca u osobine.csv (uz proveru da taj kljuc tamo stvarno jeste
    jedinstven, inace baca gresku umesto da tiho uzme "prvi" red).
    """
    osobine = _ucitaj_csv(config.TABELA_OSOBINE)
    osobine_po_kljucu: dict[tuple, dict] = {}
    for r in osobine:
        kljuc = (r["collection_id"], r["clip_id"], r["variant_id"])
        if kljuc in osobine_po_kljucu:
            raise ValueError(
                f"osobine.csv ima VISE OD JEDNOG reda za kljuc {kljuc} - ocekivana jedinstvenost "
                f"(collection_id, clip_id, variant_id) je narusena, proveri priprema/osobine korake."
            )
        osobine_po_kljucu[kljuc] = r

    robusnost = [r for r in _ucitaj_csv(config.TABELA_ROBUSNOST)
                 if r.get("metoda") == metoda and r.get("slucaj") == "oznaceni" and r.get("status") == "ok"]

    napadi_dostupni = sorted({r["napad_id"] for r in robusnost})
    napadi = napadi or napadi_dostupni
    nepoznati = [n for n in napadi if n not in napadi_dostupni]
    if nepoznati:
        raise ValueError(f"Napadi {nepoznati} nemaju nijedan validan red u robusnost.csv za metodu '{metoda}'.")

    # Grupisanje po (collection_id, clip_id, variant_id, poruka_br) -> {napad_id: ber_sistem}
    grupe: dict[tuple, dict] = {}
    for r in robusnost:
        if r["napad_id"] not in napadi:
            continue
        kljuc = (r["collection_id"], r["clip_id"], r["variant_id"], r["poruka_br"])
        grupe.setdefault(kljuc, {})[r["napad_id"]] = r.get("ber_sistem")

    skup = SkupZaUcenje(metoda=metoda, napadi=napadi)
    for (collection_id, clip_id, variant_id, poruka_br), ber_po_napadu in grupe.items():
        kljuc_osobina = (collection_id, clip_id, variant_id)
        if kljuc_osobina not in osobine_po_kljucu:
            continue  # osobine nisu izmerene za ovu varijantu - preskace se (ne izmisljamo)
        if len(ber_po_napadu) != len(napadi):
            continue  # nepotpun red (neki napad jos nema rezultat) - ne ukljucuje se u izvoz

        o = osobine_po_kljucu[kljuc_osobina]
        red: dict = {
            "collection_id": collection_id, "clip_id": clip_id, "variant_id": variant_id,
            "poruka_br": poruka_br, "source_id": o.get("source_id"),
            "source_id_poznat": o.get("source_id_poznat"),
        }
        for osobina in DEVET_OSOBINA:
            red[osobina] = o.get(osobina)
        for napad_id in napadi:
            red[f"ber_sistem__{napad_id}"] = ber_po_napadu[napad_id]
        skup.redovi.append(red)

    return skup


def podeli_po_source_id(
    skup: SkupZaUcenje, udeli: tuple[float, float, float] = (0.70, 0.15, 0.15), seme: int = 42,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Deli redove na trening/validaciju/test TAKO DA svi redovi istog
    source_id zavrse u istom delu (uputstvo: "Sve varijante istog klipa
    moraju biti u istom delu skupa" - ovde prosireno na source_id, jer RMS
    varijante i razliciti poruka_br ISTOG klipa dele source_id kad je poznat;
    ako source_id nije poznat, koristi se clip_id kao zamena - svaki
    nepoznat izvor se tada tretira kao sopstveni nezavisni izvor, konzistentno
    sa priprema/skeniranje.py konvencijom).
    """
    import hashlib

    izvori = sorted({r["source_id"] if r.get("source_id") else r["clip_id"] for r in skup.redovi})

    def _udeo(izvor: str) -> float:
        h = hashlib.sha256(f"{seme}|{izvor}".encode("utf-8")).hexdigest()
        return int(h[:8], 16) / 0xFFFFFFFF

    trening_izvori, validacija_izvori, test_izvori = set(), set(), set()
    for izvor in izvori:
        u = _udeo(izvor)
        if u < udeli[0]:
            trening_izvori.add(izvor)
        elif u < udeli[0] + udeli[1]:
            validacija_izvori.add(izvor)
        else:
            test_izvori.add(izvor)

    def _pripada(red: dict, skup_izvora: set) -> bool:
        izvor = red["source_id"] if red.get("source_id") else red["clip_id"]
        return izvor in skup_izvora

    trening = [r for r in skup.redovi if _pripada(r, trening_izvori)]
    validacija = [r for r in skup.redovi if _pripada(r, validacija_izvori)]
    test = [r for r in skup.redovi if _pripada(r, test_izvori)]
    return trening, validacija, test
