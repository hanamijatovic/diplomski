"""Provera POTPUNOSTI rezultata (korak 2/5 - deo 14 iz uputstva za nastavak).

Racuna OCEKIVANE kombinacije iz manifesta pripreme (+ registra napada za
robusnost) i poredi ih sa POSTOJECIM, VALIDNIM redovima u izlaznim tabelama.
Broj redova sam po sebi NE dokazuje kompletnost - ovde se eksplicitno
proveravaju kljucevi, status i duplikati.

Ova funkcija se NE poziva automatski - main.py je zove samo kad korisnik
izabere odgovarajucu stavku menija (koraci 2 i 5), kao informativni pregled
PRE nego sto odluci sta dalje pokrenuti.
"""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

import config


@dataclass
class IzvestajPotpunosti:
    naziv_tabele: str
    ocekivano: int = 0
    zavrseno: int = 0
    nedostaje: int = 0
    odbijeno: int = 0
    greska: int = 0
    duplikat: int = 0
    primeri_nedostaje: list = field(default_factory=list)

    def ispisi(self) -> str:
        return (
            f"[{self.naziv_tabele}] ocekivano={self.ocekivano} "
            f"zavrseno(ok)={self.zavrseno} nedostaje={self.nedostaje} "
            f"odbijeno={self.odbijeno} greska={self.greska} duplikat={self.duplikat}"
        )


def _ucitaj_csv(putanja) -> list[dict]:
    if not putanja.exists():
        return []
    with open(putanja, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _grupisi_po_kljucu(redovi: list[dict], kljucne_kolone: list[str]) -> dict[tuple, list[dict]]:
    grupe: dict[tuple, list[dict]] = {}
    for r in redovi:
        kljuc = tuple(r.get(k, "") for k in kljucne_kolone)
        grupe.setdefault(kljuc, []).append(r)
    return grupe


def potpunost_ugradnje(
    klipovi_filter: Optional[set[str]] = None,
    metode: Optional[list[str]] = None,
    poruka_brojevi: Optional[list[int]] = None,
) -> IzvestajPotpunosti:
    """Ocekivane kombinacije: svaki (collection_id, clip_id, variant_id) iz
    priprema.csv (status=ok) x svaka izabrana metoda x svaki poruka_br."""
    from ugradnja.pokreni import METODE as SVE_METODE

    metode = metode or list(SVE_METODE)
    poruka_brojevi = poruka_brojevi or [0]
    kljucne = ["collection_id", "clip_id", "variant_id", "metoda", "poruka_br"]

    priprema = [r for r in _ucitaj_csv(config.TABELA_PRIPREMA) if r.get("status") == "ok"]
    if klipovi_filter is not None:
        priprema = [r for r in priprema if r["clip_id"] in klipovi_filter]

    ocekivani_kljucevi = set()
    for r in priprema:
        for metoda in metode:
            for poruka_br in poruka_brojevi:
                ocekivani_kljucevi.add((r["collection_id"], r["clip_id"], r["variant_id"], metoda, str(poruka_br)))

    manifest = _ucitaj_csv(config.TABELA_MANIFEST_UGRADNJE)
    grupe = _grupisi_po_kljucu(manifest, kljucne)

    izv = IzvestajPotpunosti(naziv_tabele="manifest_ugradnje.csv", ocekivano=len(ocekivani_kljucevi))
    for kljuc in ocekivani_kljucevi:
        redovi_za_kljuc = grupe.get(kljuc, [])
        if len(redovi_za_kljuc) == 0:
            izv.nedostaje += 1
            if len(izv.primeri_nedostaje) < 20:
                izv.primeri_nedostaje.append(kljuc)
        elif len(redovi_za_kljuc) > 1:
            izv.duplikat += 1
        else:
            status = redovi_za_kljuc[0].get("status")
            if status == "ok":
                izv.zavrseno += 1
            elif status == "odbijeno":
                izv.odbijeno += 1
            else:
                izv.greska += 1
    return izv


def potpunost_robusnost(
    klipovi_filter: Optional[set[str]] = None,
    metode: Optional[list[str]] = None,
    napad_id_filter: Optional[list[str]] = None,
) -> IzvestajPotpunosti:
    """Ocekivane kombinacije: svaki VALIDAN (status=ok) red manifest_ugradnje.csv
    x svaki izabrani napad x 2 slucaja (oznaceni/cist) - tacno sta
    robusnost/sa_napadima.py stvarno generise."""
    from napadi.registar import svi as svi_napadi
    from ugradnja.pokreni import METODE as SVE_METODE

    metode = metode or list(SVE_METODE)
    napadi = [n.id for n in svi_napadi() if napad_id_filter is None or n.id in napad_id_filter]
    kljucne = ["collection_id", "clip_id", "variant_id", "metoda", "poruka_br", "napad_id", "slucaj"]

    manifest = [r for r in _ucitaj_csv(config.TABELA_MANIFEST_UGRADNJE) if r.get("status") == "ok"]
    if klipovi_filter is not None:
        manifest = [r for r in manifest if r["clip_id"] in klipovi_filter]
    manifest = [r for r in manifest if r["metoda"] in metode]

    ocekivani_kljucevi = set()
    for r in manifest:
        for napad_id in napadi:
            for slucaj in ("oznaceni", "cist"):
                ocekivani_kljucevi.add((
                    r["collection_id"], r["clip_id"], r["variant_id"], r["metoda"],
                    r["poruka_br"], napad_id, slucaj,
                ))

    robusnost = _ucitaj_csv(config.TABELA_ROBUSNOST)
    grupe = _grupisi_po_kljucu(robusnost, kljucne)

    izv = IzvestajPotpunosti(naziv_tabele="robusnost.csv", ocekivano=len(ocekivani_kljucevi))
    for kljuc in ocekivani_kljucevi:
        redovi_za_kljuc = grupe.get(kljuc, [])
        if len(redovi_za_kljuc) == 0:
            izv.nedostaje += 1
            if len(izv.primeri_nedostaje) < 20:
                izv.primeri_nedostaje.append(kljuc)
        elif len(redovi_za_kljuc) > 1:
            izv.duplikat += 1
        else:
            status = redovi_za_kljuc[0].get("status")
            if status == "ok":
                izv.zavrseno += 1
            elif status == "odbijeno":
                izv.odbijeno += 1
            else:
                izv.greska += 1
    return izv


def proveri_duplikate_kljuceva(putanja, kljucne_kolone: list[str]) -> Counter:
    """Vraca Counter{kljuc: broj_pojavljivanja} ogranicen na kljuceve koji se
    pojavljuju VISE OD JEDNOM - koristan nezavisan sanity-check da append-only
    CSV upis (uz zakljucavanje) nije negde ipak proizveo duplikat (npr. zbog
    konkurentnog pokretanja van ocekivanog toka)."""
    redovi = _ucitaj_csv(putanja)
    brojac = Counter(tuple(r.get(k, "") for k in kljucne_kolone) for r in redovi)
    return Counter({k: v for k, v in brojac.items() if v > 1})
