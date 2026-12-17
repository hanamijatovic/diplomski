"""Orkestracija koraka 2: ugradnja vodenih zigova (korak 2 iz menija).

Za svaki pripremljeni klip (iz rezultati/tabele/priprema.csv, status=ok) i
RMS varijantu, za svaku od pet metoda:
  1. ucita ulaz iz manifesta pripreme (putanja_pripremljenog_fajla);
  2. posalje ga radniku odgovarajuce metode (format/frekvenciju/mono
     proverava i prilagodjava sam radnik - videti adapteri/radnici/);
  3. sacuva tacnu referencu pre ugradnje (polje "stvarna_referenca_putanja"
     koje vraca radnik - za AWARE/AudioSeal/WavMark je to isti fajl kao
     ulaz; za Timbre/WMCodec je to resample-ovana verzija na internu
     frekvenciju metode, koju radnik vec cuva kao poseban fajl);
  4. ugradi DETERMINISTICKI generisanu poruku (ugradnja/poruke.py - ista
     poruka za isti (collection_id, clip_id, metoda, poruka_br) nezavisno
     od RMS varijante);
  5. sacuva izlaz u rezultati/oznaceni/<metoda>/...;
  6. PONOVO UCITA izlaz sa diska (ne koristi signal iz memorije radnika) i
     pozove detect - ovo je namerna dvostruka provera da li je fajl na
     disku stvarno citljiv i dekodira se tacno, ne samo da je embed()
     vratio "ok";
  7. upise red u rezultati/tabele/manifest_ugradnje.csv.

Kljuc reda: (collection_id, clip_id, variant_id, metoda, poruka_br) - tacno
kako trazi uputstvo.

Namerno NE obradjuje celu kolekciju automatski - poziva se sa eksplicitnom
listom clip_id vrednosti (pilot) ili bez filtera ako korisnik to eksplicitno
zatrazi preko menija (main.py se pita za ogranicenje, isto kao koraci 0-1).
"""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Optional

import soundfile as sf

import config
from adapteri.klijent import GreskaRadnika, KlijentRadnika
from ugradnja.poruke import generisi_poruku, poruka_u_string
from zajednicko.io_atomic import dodaj_csv_red, obezbedi_csv_zaglavlje, procitaj_postojece_kljuceve
from zajednicko.mere import ber, tacan_oporavak

METODE = ("aware", "audioseal", "wavmark", "timbre", "wmcodec")

ZAGLAVLJE_MANIFEST = [
    "collection_id", "dataset", "clip_id", "variant_id", "source_id", "source_id_poznat",
    "metoda", "poruka_br", "poruka_bita", "broj_bita",
    "ulazna_putanja", "sample_rate_ulaza",
    "izlazna_putanja", "stvarna_referenca_putanja",
    "status", "razlog",
    "dekodirana_poruka_bita_odmah", "ber_odmah", "tacan_oporavak_odmah",
    "izvorna_odluka_odmah", "izvorni_skor_odmah",
    "trajanje_obrade_sec", "vreme_obrade",
]

KLJUCNE_KOLONE = ["collection_id", "clip_id", "variant_id", "metoda", "poruka_br"]


def _izlazna_putanja(metoda: str, collection_id: str, clip_id: str, variant_id: str, poruka_br: int) -> Path:
    d = config.DIR_OZNACENI / metoda / collection_id
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{clip_id}__{variant_id}__msg{poruka_br}.wav"


def ucitaj_pripremljene_redove(klipovi_filter: Optional[set[str]] = None) -> list[dict]:
    if not config.TABELA_PRIPREMA.exists():
        raise FileNotFoundError("priprema.csv ne postoji - pokreni korak 0 prvo.")
    with open(config.TABELA_PRIPREMA, "r", newline="", encoding="utf-8") as f:
        redovi = [r for r in csv.DictReader(f) if r.get("status") == "ok"]
    if klipovi_filter is not None:
        redovi = [r for r in redovi if r["clip_id"] in klipovi_filter]
    return redovi


def pokreni_ugradnju(
    klipovi_filter: Optional[set[str]] = None,
    metode: Optional[list[str]] = None,
    poruka_brojevi: Optional[list[int]] = None,
    logger=None,
) -> dict:
    config.obezbedi_rezultate_foldere()
    obezbedi_csv_zaglavlje(config.TABELA_MANIFEST_UGRADNJE, ZAGLAVLJE_MANIFEST)
    postojeci = procitaj_postojece_kljuceve(config.TABELA_MANIFEST_UGRADNJE, KLJUCNE_KOLONE)

    metode = metode or list(METODE)
    poruka_brojevi = poruka_brojevi or [0]

    def zapisi(poruka: str) -> None:
        if logger:
            logger.info(poruka)
        else:
            print(poruka)

    redovi = ucitaj_pripremljene_redove(klipovi_filter)
    zapisi(f"[ugradnja] {len(redovi)} pripremljenih (status=ok) redova za obradu, metode={metode}")

    brojaci = {"obradjeno": 0, "preskoceno": 0, "odbijeno": 0, "greska": 0}
    klijenti: dict[str, KlijentRadnika] = {}

    try:
        for metoda in metode:
            klijenti[metoda] = KlijentRadnika(metoda)

            for red in redovi:
                collection_id, clip_id, variant_id = red["collection_id"], red["clip_id"], red["variant_id"]
                ulazna_putanja = Path(red["putanja_pripremljenog_fajla"]).resolve()

                for poruka_br in poruka_brojevi:
                    kljuc = (collection_id, clip_id, variant_id, metoda, str(poruka_br))
                    if kljuc in postojeci:
                        brojaci["preskoceno"] += 1
                        continue

                    poruka_bita = generisi_poruku(collection_id, clip_id, metoda, poruka_br)
                    izlazna_putanja = _izlazna_putanja(metoda, collection_id, clip_id, variant_id, poruka_br)

                    osnovni_red = {
                        "collection_id": collection_id, "dataset": red["dataset"],
                        "clip_id": clip_id, "variant_id": variant_id,
                        "source_id": red["source_id"], "source_id_poznat": red["source_id_poznat"],
                        "metoda": metoda, "poruka_br": poruka_br,
                        "poruka_bita": poruka_u_string(poruka_bita), "broj_bita": len(poruka_bita),
                        "ulazna_putanja": str(ulazna_putanja),
                        "sample_rate_ulaza": red["sample_rate_pripremljen"],
                        "izlazna_putanja": str(izlazna_putanja),
                        "vreme_obrade": time.time(),
                    }

                    t0 = time.monotonic()
                    try:
                        rezultat = klijenti[metoda].posalji(
                            "embed",
                            ulazna_putanja=str(ulazna_putanja),
                            poruka_bita=poruka_bita,
                            izlazna_putanja=str(izlazna_putanja),
                        )
                    except GreskaRadnika as e:
                        # Greska programa (radnik je crash-ovao) NIJE isto sto i
                        # "odbijeno" (poznato ogranicenje metode, npr. VAD) -
                        # obe grane se belezi, ali razlicito oznacene.
                        osnovni_red.update({
                            "status": "greska", "razlog": f"radnik: {e}",
                            "trajanje_obrade_sec": time.monotonic() - t0,
                        })
                        dodaj_csv_red(config.TABELA_MANIFEST_UGRADNJE, ZAGLAVLJE_MANIFEST, osnovni_red)
                        brojaci["greska"] += 1
                        zapisi(f"[ugradnja] GRESKA radnika {metoda}/{clip_id}/{variant_id}: {e}")
                        # Radnik se restartuje sam pri sledecem slanju (klijent to radi
                        # interno), ali ponovo kreiramo klijenta da izbegnemo zastareli ref.
                        klijenti[metoda] = KlijentRadnika(metoda)
                        continue

                    if not rezultat.get("ok", True) and "status" not in rezultat:
                        # Nepredvidjena interna greska radnika (exception u rukovaocu).
                        osnovni_red.update({
                            "status": "greska", "razlog": rezultat.get("greska", "nepoznata greska radnika"),
                            "trajanje_obrade_sec": time.monotonic() - t0,
                        })
                        dodaj_csv_red(config.TABELA_MANIFEST_UGRADNJE, ZAGLAVLJE_MANIFEST, osnovni_red)
                        brojaci["greska"] += 1
                        continue

                    status = rezultat.get("status", "greska")
                    if status != "ok":
                        osnovni_red.update({
                            "status": "odbijeno", "razlog": rezultat.get("razlog", ""),
                            "trajanje_obrade_sec": time.monotonic() - t0,
                        })
                        dodaj_csv_red(config.TABELA_MANIFEST_UGRADNJE, ZAGLAVLJE_MANIFEST, osnovni_red)
                        brojaci["odbijeno"] += 1
                        continue

                    stvarna_referenca_putanja = rezultat.get("stvarna_referenca_putanja", str(ulazna_putanja))
                    osnovni_red["stvarna_referenca_putanja"] = stvarna_referenca_putanja

                    # Korak 6: PONOVO ucitaj izlaz sa diska (ne iz memorije radnika)
                    # i proveri dekodiranje - nezavisna provera da je fajl na disku
                    # stvarno ispravan.
                    if not Path(izlazna_putanja).exists():
                        osnovni_red.update({
                            "status": "greska", "razlog": "izlazni fajl ne postoji posle embed-a (ok=True)",
                            "trajanje_obrade_sec": time.monotonic() - t0,
                        })
                        dodaj_csv_red(config.TABELA_MANIFEST_UGRADNJE, ZAGLAVLJE_MANIFEST, osnovni_red)
                        brojaci["greska"] += 1
                        continue

                    try:
                        # sf.read ovde samo potvrdjuje da je fajl citljiv odvojeno
                        # od radnika (razlicit proces/interpreter nego onaj koji ga
                        # je upravo napisao) - stvarni signal za detect cita radnik
                        # sam iz "putanja" parametra (to je i "ponovno ucitavanje"
                        # koje uputstvo trazi: detektor nikad ne koristi signal iz
                        # memorije embed-a, uvek fajl sa diska).
                        sf.read(str(izlazna_putanja), dtype="float32")
                        detekcija = klijenti[metoda].posalji("detect", putanja=str(izlazna_putanja))
                    except (GreskaRadnika, Exception) as e:  # noqa: BLE001 - namerno siroko, greska se belezi
                        osnovni_red.update({
                            "status": "greska", "razlog": f"reload/detect odmah posle embed-a: {e}",
                            "trajanje_obrade_sec": time.monotonic() - t0,
                        })
                        dodaj_csv_red(config.TABELA_MANIFEST_UGRADNJE, ZAGLAVLJE_MANIFEST, osnovni_red)
                        brojaci["greska"] += 1
                        klijenti[metoda] = KlijentRadnika(metoda)
                        continue

                    dekodirano = detekcija.get("dekodirana_poruka_bita")
                    osnovni_red.update({
                        "status": "ok", "razlog": "",
                        "dekodirana_poruka_bita_odmah": poruka_u_string(dekodirano) if dekodirano else "",
                        "ber_odmah": ber(poruka_bita, dekodirano),
                        "tacan_oporavak_odmah": tacan_oporavak(poruka_bita, dekodirano),
                        "izvorna_odluka_odmah": detekcija.get("izvorna_odluka"),
                        "izvorni_skor_odmah": detekcija.get("izvorni_skor"),
                        "trajanje_obrade_sec": time.monotonic() - t0,
                    })
                    dodaj_csv_red(config.TABELA_MANIFEST_UGRADNJE, ZAGLAVLJE_MANIFEST, osnovni_red)
                    brojaci["obradjeno"] += 1

            zapisi(f"[ugradnja] Metoda '{metoda}' zavrsena. Brojaci do sada: {brojaci}")
    finally:
        for k in klijenti.values():
            k.zatvori()

    zapisi(f"[ugradnja] Zavrseno: {brojaci}")
    return brojaci
