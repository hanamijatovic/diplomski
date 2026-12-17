"""Korak 4: detekcija BEZ napada.

Za svaki red manifest_ugradnje.csv (status=ok) proverava dva slucaja:
  - "oznaceni": oznaceni signal (izlazna_putanja) - ocekivana detekcija je
    POZITIVNA (poruka prisutna), poredi se dekodirano sa ugradjenom porukom;
  - "cist": odgovarajuci CIST signal bez ziga - za AWARE/AudioSeal/WavMark
    to je originalni ulaz pre ugradnje (stvarna_referenca_putanja, koja se
    za te tri metode poklapa sa ulaznim fajlom); za Timbre/WMCodec je to
    NJIHOVA interno resample-ovana referenca (stvarna_referenca_putanja je
    za te dve metode poseban fajl) - ovo je ispravan "cist" signal jer je u
    TACNO istom formatu/frekvenciji koju detektor te metode ocekuje, pa se
    eventualna lazna detekcija ne moze pripisati neslaganju formata.
    Ocekivana detekcija je NEGATIVNA (odsustvo ziga); BER u odnosu na
    izvorno ugradjenu poruku ovde NIJE prava mera greske vec kontrola
    laznog otkrivanja (false positive) - jasno obelezeno u koloni "slucaj".

Za metode bez izvorne odluke o prisustvu ziga (Timbre, WMCodec - detektor
samo vraca dekodiranu poruku, ne i verovatnocu/odluku), ima_izvornu_odluku
je False i izvorna_odluka/izvorni_skor ostaju prazni (ne pretpostavljamo
odluku iz BER-a).

GRESKA PROGRAMA (radnik crash, izuzetak) se upisuje kao status="greska" i
NIKAD se ne tumaci kao "poruka nije pronadjena" (status="ok",
dekodirana_poruka_bita=None je legitiman ishod detekcije, razlicit od
greske).
"""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Optional

import config
from adapteri.klijent import GreskaRadnika, KlijentRadnika
from ugradnja.pokreni import METODE
from ugradnja.poruke import string_u_poruku
from zajednicko.io_atomic import dodaj_csv_red, obezbedi_csv_zaglavlje, procitaj_postojece_kljuceve
from zajednicko.mere import ber, ber_sistem, tacan_oporavak

ZAGLAVLJE_DETEKCIJA = [
    "collection_id", "dataset", "clip_id", "variant_id", "metoda", "poruka_br", "slucaj",
    "putanja", "dekodirana_poruka_bita", "ber", "ber_sistem", "tacan_oporavak",
    "ima_izvornu_odluku", "izvorna_odluka", "izvorni_skor",
    "status", "razlog", "vreme_obrade",
]

KLJUCNE_KOLONE = ["collection_id", "clip_id", "variant_id", "metoda", "poruka_br", "slucaj"]


def _ucitaj_manifest(klipovi_filter: Optional[set[str]] = None) -> list[dict]:
    if not config.TABELA_MANIFEST_UGRADNJE.exists():
        raise FileNotFoundError("manifest_ugradnje.csv ne postoji - pokreni korak 2 prvo.")
    with open(config.TABELA_MANIFEST_UGRADNJE, "r", newline="", encoding="utf-8") as f:
        redovi = [r for r in csv.DictReader(f) if r.get("status") == "ok"]
    if klipovi_filter is not None:
        redovi = [r for r in redovi if r["clip_id"] in klipovi_filter]
    return redovi


def _detektuj(klijent: KlijentRadnika, putanja: str, poruka_bita: list[int], red_osnova: dict,
              slucaj: str) -> dict:
    izlaz = dict(red_osnova)
    izlaz.update({"slucaj": slucaj, "putanja": putanja, "vreme_obrade": time.time()})
    try:
        d = klijent.posalji("detect", putanja=putanja)
    except GreskaRadnika as e:
        izlaz.update({"status": "greska", "razlog": f"radnik: {e}"})
        return izlaz

    if not d.get("ok", True) and "status" not in d:
        izlaz.update({"status": "greska", "razlog": d.get("greska", "nepoznata greska radnika")})
        return izlaz

    status = d.get("status", "greska")
    if status != "ok":
        izlaz.update({"status": "odbijeno", "razlog": d.get("razlog", "")})
        return izlaz

    dekodirano = d.get("dekodirana_poruka_bita")
    izvorna_odluka = d.get("izvorna_odluka")
    izvorni_skor = d.get("izvorni_skor")
    izlaz.update({
        "status": "ok", "razlog": "",
        "dekodirana_poruka_bita": "".join(str(b) for b in dekodirano) if dekodirano else "",
        "ber": ber(poruka_bita, dekodirano),
        "ber_sistem": ber_sistem(poruka_bita, dekodirano),
        "tacan_oporavak": tacan_oporavak(poruka_bita, dekodirano),
        "ima_izvornu_odluku": izvorna_odluka is not None,
        "izvorna_odluka": izvorna_odluka,
        "izvorni_skor": izvorni_skor,
    })
    return izlaz


def pokreni_detekciju_bez_napada(
    klipovi_filter: Optional[set[str]] = None,
    metode: Optional[list[str]] = None,
    logger=None,
) -> dict:
    config.obezbedi_rezultate_foldere()
    obezbedi_csv_zaglavlje(config.TABELA_DETEKCIJA_BEZ_NAPADA, ZAGLAVLJE_DETEKCIJA)
    postojeci = procitaj_postojece_kljuceve(config.TABELA_DETEKCIJA_BEZ_NAPADA, KLJUCNE_KOLONE)

    metode = metode or list(METODE)

    def zapisi(poruka: str) -> None:
        if logger:
            logger.info(poruka)
        else:
            print(poruka)

    redovi = [r for r in _ucitaj_manifest(klipovi_filter) if r["metoda"] in metode]
    zapisi(f"[detekcija_bez_napada] {len(redovi)} redova iz manifest_ugradnje.csv (metode={metode})")

    brojaci = {"obradjeno": 0, "preskoceno": 0, "greska": 0}
    klijenti: dict[str, KlijentRadnika] = {}

    try:
        for red in redovi:
            metoda = red["metoda"]
            if metoda not in klijenti:
                klijenti[metoda] = KlijentRadnika(metoda)

            poruka_bita = string_u_poruku(red["poruka_bita"])
            red_osnova = {
                "collection_id": red["collection_id"], "dataset": red["dataset"],
                "clip_id": red["clip_id"], "variant_id": red["variant_id"],
                "metoda": metoda, "poruka_br": red["poruka_br"],
            }

            for slucaj, putanja in (
                ("oznaceni", red["izlazna_putanja"]),
                ("cist", red["stvarna_referenca_putanja"]),
            ):
                kljuc = (red["collection_id"], red["clip_id"], red["variant_id"], metoda, red["poruka_br"], slucaj)
                if kljuc in postojeci:
                    brojaci["preskoceno"] += 1
                    continue
                if not Path(putanja).exists():
                    izlaz = dict(red_osnova)
                    izlaz.update({
                        "slucaj": slucaj, "putanja": putanja, "status": "greska",
                        "razlog": "fajl ne postoji", "vreme_obrade": time.time(),
                    })
                    dodaj_csv_red(config.TABELA_DETEKCIJA_BEZ_NAPADA, ZAGLAVLJE_DETEKCIJA, izlaz)
                    brojaci["greska"] += 1
                    continue

                try:
                    izlaz = _detektuj(klijenti[metoda], putanja, poruka_bita, red_osnova, slucaj)
                except Exception as e:  # noqa: BLE001 - greska se belezi, ne obara ceo korak
                    izlaz = dict(red_osnova)
                    izlaz.update({
                        "slucaj": slucaj, "putanja": putanja, "status": "greska",
                        "razlog": f"{type(e).__name__}: {e}", "vreme_obrade": time.time(),
                    })
                    klijenti[metoda] = KlijentRadnika(metoda)

                dodaj_csv_red(config.TABELA_DETEKCIJA_BEZ_NAPADA, ZAGLAVLJE_DETEKCIJA, izlaz)
                if izlaz["status"] == "ok":
                    brojaci["obradjeno"] += 1
                else:
                    brojaci["greska"] += 1
    finally:
        for k in klijenti.values():
            k.zatvori()

    zapisi(f"[detekcija_bez_napada] Zavrseno: {brojaci}")
    return brojaci
