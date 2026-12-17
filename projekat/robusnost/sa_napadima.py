"""Korak 5-6: primena napada na oznaceni signal i na odgovarajucu cistu
kontrolu istog para, pa detekcija posle napada (robusnost.csv).

Za svaki red manifest_ugradnje.csv (status=ok) i svaki izabrani napad iz
napadi/registar.py:
  - napad se primenjuje NEZAVISNO na oznaceni signal i na cist signal
    (stvarna_referenca_putanja) - ista funkcija, ista parametri;
  - za napade koji koriste slucajnost (sum, echo, crop_random), koristi se
    ISTI seed za oznaceni i cist iz istog para (izveden iz
    collection_id+clip_id+variant_id+metoda+napad_id) - ista realizacija
    suma/pozicije, kako trazi uputstvo;
  - posle napada, radnik odgovarajuce WATERMARKING metode (ne DeepMark)
    pokusava detekciju na napadnutom fajlu;
  - BER (None ako nema dekodirane poruke odgovarajuce duzine), BER_sistem
    (nedostajuca poruka = 100% gresaka, uvek broj), tacan oporavak, izvorna
    odluka/skor GDE POSTOJE, i odvojeno pravilo k-od-n (ovde: ber_sistem <=
    prag -> pozitivna odluka) - "izvorna_odluka" i "odluka_kodn" su UVEK
    odvojene kolone, nikad pomesane.

GRESKA PROGRAMA (napad ili radnik watermarking metode se srusi) se belezi
kao status="greska" i NIKAD se ne racuna kao "neuspesna detekcija"
(razlikuje se eksplicitno od status="ok" sa tacan_oporavak=False).
"""

from __future__ import annotations

import csv
import hashlib
import time
from pathlib import Path
from typing import Optional

import config
from adapteri.klijent import GreskaRadnika, KlijentRadnika
from napadi.primeni import primeni_napad
from napadi.registar import Napad, svi as svi_napadi
from ugradnja.pokreni import METODE
from ugradnja.poruke import string_u_poruku
from zajednicko.io_atomic import dodaj_csv_red, obezbedi_csv_zaglavlje, procitaj_postojece_kljuceve
from zajednicko.mere import ber, ber_sistem, tacan_oporavak

PRAG_KODN_BER_SISTEM = 0.2  # <=20% pogresnih bitova -> pozitivna odluka po k-od-n pravilu

ZAGLAVLJE_ROBUSNOST = [
    "collection_id", "dataset", "clip_id", "variant_id", "metoda", "poruka_br",
    "napad_id", "napad_naziv", "napad_kategorija", "slucaj",
    "napad_status", "napad_razlog",
    "ulazna_duzina_uzoraka", "izlazna_duzina_uzoraka", "trajanje_izlaza_sec",
    "napad_meta_json",
    "dekodirana_poruka_bita", "ber", "ber_sistem", "tacan_oporavak",
    "ima_izvornu_odluku", "izvorna_odluka", "izvorni_skor",
    "odluka_kodn", "prag_kodn_ber_sistem",
    "status", "razlog", "vreme_obrade",
]

KLJUCNE_KOLONE = ["collection_id", "clip_id", "variant_id", "metoda", "poruka_br", "napad_id", "slucaj"]


def _seme_napada(collection_id: str, clip_id: str, variant_id: str, metoda: str, napad_id: str) -> int:
    kljuc = f"napad|{collection_id}|{clip_id}|{variant_id}|{metoda}|{napad_id}".encode("utf-8")
    digest = hashlib.sha256(kljuc).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False) % (2**32 - 1)


def _ucitaj_manifest(klipovi_filter: Optional[set[str]] = None) -> list[dict]:
    if not config.TABELA_MANIFEST_UGRADNJE.exists():
        raise FileNotFoundError("manifest_ugradnje.csv ne postoji - pokreni korak 2 prvo.")
    with open(config.TABELA_MANIFEST_UGRADNJE, "r", newline="", encoding="utf-8") as f:
        redovi = [r for r in csv.DictReader(f) if r.get("status") == "ok"]
    if klipovi_filter is not None:
        redovi = [r for r in redovi if r["clip_id"] in klipovi_filter]
    return redovi


def _napadnuta_putanja(napad_id: str, slucaj: str, metoda: str, collection_id: str, clip_id: str,
                        variant_id: str, poruka_br) -> Path:
    d = config.DIR_NAPADNUTI / napad_id / metoda / collection_id
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{clip_id}__{variant_id}__msg{poruka_br}__{slucaj}.wav"


def pokreni_robusnost(
    klipovi_filter: Optional[set[str]] = None,
    metode: Optional[list[str]] = None,
    napad_id_filter: Optional[list[str]] = None,
    logger=None,
) -> dict:
    config.obezbedi_rezultate_foldere()
    obezbedi_csv_zaglavlje(config.TABELA_ROBUSNOST, ZAGLAVLJE_ROBUSNOST)
    postojeci = procitaj_postojece_kljuceve(config.TABELA_ROBUSNOST, KLJUCNE_KOLONE)

    metode = metode or list(METODE)
    napadi: list[Napad] = [n for n in svi_napadi() if napad_id_filter is None or n.id in napad_id_filter]

    def zapisi(poruka: str) -> None:
        if logger:
            logger.info(poruka)
        else:
            print(poruka)

    redovi = [r for r in _ucitaj_manifest(klipovi_filter) if r["metoda"] in metode]
    zapisi(f"[robusnost] {len(redovi)} redova x {len(napadi)} napada x 2 slucaja (metode={metode})")

    brojaci = {"obradjeno": 0, "preskoceno": 0, "odbijeno": 0, "greska": 0}
    klijenti: dict[str, KlijentRadnika] = {}

    try:
        for red in redovi:
            metoda = red["metoda"]
            if metoda not in klijenti:
                klijenti[metoda] = KlijentRadnika(metoda)
            poruka_bita = string_u_poruku(red["poruka_bita"])

            for napad in napadi:
                seed = _seme_napada(red["collection_id"], red["clip_id"], red["variant_id"], metoda, napad.id)

                for slucaj, ulazna_putanja in (
                    ("oznaceni", red["izlazna_putanja"]),
                    ("cist", red["stvarna_referenca_putanja"]),
                ):
                    kljuc = (red["collection_id"], red["clip_id"], red["variant_id"], metoda,
                             red["poruka_br"], napad.id, slucaj)
                    if kljuc in postojeci:
                        brojaci["preskoceno"] += 1
                        continue

                    red_izlaz = {
                        "collection_id": red["collection_id"], "dataset": red["dataset"],
                        "clip_id": red["clip_id"], "variant_id": red["variant_id"],
                        "metoda": metoda, "poruka_br": red["poruka_br"],
                        "napad_id": napad.id, "napad_naziv": napad.naziv, "napad_kategorija": napad.kategorija,
                        "slucaj": slucaj, "prag_kodn_ber_sistem": PRAG_KODN_BER_SISTEM,
                        "vreme_obrade": time.time(),
                    }

                    napadnuta_putanja = _napadnuta_putanja(
                        napad.id, slucaj, metoda, red["collection_id"], red["clip_id"],
                        red["variant_id"], red["poruka_br"])

                    try:
                        napad_rezultat = primeni_napad(
                            napad.id, ulazna_putanja, str(napadnuta_putanja),
                            seed=seed if napad.koristi_slucajnost else None,
                        )
                    except GreskaRadnika as e:
                        red_izlaz.update({"status": "greska", "razlog": f"deepmark radnik: {e}"})
                        dodaj_csv_red(config.TABELA_ROBUSNOST, ZAGLAVLJE_ROBUSNOST, red_izlaz)
                        brojaci["greska"] += 1
                        continue

                    napad_status = napad_rezultat.get("status", "greska")
                    red_izlaz["napad_status"] = napad_status
                    if napad_status != "ok":
                        red_izlaz.update({
                            "napad_razlog": napad_rezultat.get("razlog", ""),
                            "status": "odbijeno", "razlog": f"napad nije uspeo: {napad_rezultat.get('razlog', '')}",
                        })
                        dodaj_csv_red(config.TABELA_ROBUSNOST, ZAGLAVLJE_ROBUSNOST, red_izlaz)
                        brojaci["odbijeno"] += 1
                        continue

                    meta_polja = {k: v for k, v in napad_rezultat.items()
                                  if k not in ("id", "ok", "status")}
                    import json
                    red_izlaz.update({
                        "ulazna_duzina_uzoraka": napad_rezultat.get("ulazna_duzina_uzoraka"),
                        "izlazna_duzina_uzoraka": napad_rezultat.get("izlazna_duzina_uzoraka"),
                        "trajanje_izlaza_sec": napad_rezultat.get("trajanje_izlaza_sec"),
                        "napad_meta_json": json.dumps(meta_polja, ensure_ascii=False),
                    })

                    try:
                        detekcija = klijenti[metoda].posalji("detect", putanja=str(napadnuta_putanja))
                    except GreskaRadnika as e:
                        red_izlaz.update({"status": "greska", "razlog": f"watermarking radnik: {e}"})
                        dodaj_csv_red(config.TABELA_ROBUSNOST, ZAGLAVLJE_ROBUSNOST, red_izlaz)
                        brojaci["greska"] += 1
                        klijenti[metoda] = KlijentRadnika(metoda)
                        continue

                    det_status = detekcija.get("status", "greska" if not detekcija.get("ok", True) else "ok")
                    if det_status != "ok":
                        red_izlaz.update({
                            "status": "odbijeno",
                            "razlog": detekcija.get("razlog", detekcija.get("greska", "detekcija odbijena")),
                        })
                        dodaj_csv_red(config.TABELA_ROBUSNOST, ZAGLAVLJE_ROBUSNOST, red_izlaz)
                        brojaci["odbijeno"] += 1
                        continue

                    dekodirano = detekcija.get("dekodirana_poruka_bita")
                    bs = ber_sistem(poruka_bita, dekodirano)
                    red_izlaz.update({
                        "dekodirana_poruka_bita": "".join(str(b) for b in dekodirano) if dekodirano else "",
                        "ber": ber(poruka_bita, dekodirano),
                        "ber_sistem": bs,
                        "tacan_oporavak": tacan_oporavak(poruka_bita, dekodirano),
                        "ima_izvornu_odluku": detekcija.get("izvorna_odluka") is not None,
                        "izvorna_odluka": detekcija.get("izvorna_odluka"),
                        "izvorni_skor": detekcija.get("izvorni_skor"),
                        "odluka_kodn": bs <= PRAG_KODN_BER_SISTEM,
                        "status": "ok", "razlog": "",
                    })
                    dodaj_csv_red(config.TABELA_ROBUSNOST, ZAGLAVLJE_ROBUSNOST, red_izlaz)
                    brojaci["obradjeno"] += 1

            zapisi(f"[robusnost] {metoda}/{red['clip_id']}/{red['variant_id']} zavrseno. Brojaci: {brojaci}")
    finally:
        for k in klijenti.values():
            k.zatvori()
        from napadi.primeni import zatvori as zatvori_deepmark
        zatvori_deepmark()

    zapisi(f"[robusnost] Zavrseno: {brojaci}")
    return brojaci
