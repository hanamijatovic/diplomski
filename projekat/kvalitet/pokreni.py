"""Orkestracija koraka 3: kvalitet posle ugradnje.

Cita rezultati/tabele/manifest_ugradnje.csv (status=ok), za svaki red:
  - ucita TACNU referencu (stvarna_referenca_putanja) i oznaceni signal
    (izlazna_putanja) - oba sa diska, u frekvenciji u kojoj su sacuvani;
  - poravna ih (kvalitet/poravnanje.py, +-200 uzoraka unakrsna korelacija);
  - izracuna SNR, SI-SNR, SNR sa izjednacenim nivoom, promenu amplitude,
    LSD, PESQ (govor), STOI/ESTOI (govor), ViSQOL (nije dostupan - razlog
    upisan u napomenu);
  - upise red u rezultati/tabele/kvalitet.csv.

Za NEGOVORNI sadrzaj (collection_id != "speech") PESQ/STOI/ESTOI se i dalje
racunaju (numericki su definisani za bilo koji signal), ali se kolona
pouzdano_pesq_stoi postavlja na False - obe mere su kalibrisane i validirane
iskljucivo na govoru, pa njihove vrednosti za muziku/pevanje/okolinu NE
predstavljaju pouzdanu ocenu percepltivnog kvaliteta (eksplicitan zahtev
uputstva - "za muziku ne predstavljaj PESQ/STOI kao pouzdane ocene kvaliteta").
"""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Optional

import soundfile as sf

import config
from kvalitet import metrike
from kvalitet.poravnanje import poravnaj
from zajednicko.io_atomic import dodaj_csv_red, obezbedi_csv_zaglavlje, procitaj_postojece_kljuceve

ZAGLAVLJE_KVALITET = [
    "collection_id", "dataset", "clip_id", "variant_id", "metoda", "poruka_br",
    "sample_rate", "pomeraj_uzoraka", "duzina_poredjenja_sec",
    "snr_db", "si_snr_db", "snr_izjednaceni_nivo_db", "promena_amplitude_db", "lsd_db",
    "pesq", "pesq_napomena", "stoi", "stoi_napomena", "estoi", "estoi_napomena",
    "visqol", "visqol_napomena",
    "pouzdano_pesq_stoi", "status", "razlog", "vreme_obrade",
]

KLJUCNE_KOLONE = ["collection_id", "clip_id", "variant_id", "metoda", "poruka_br"]


def _ucitaj_manifest(klipovi_filter: Optional[set[str]] = None) -> list[dict]:
    if not config.TABELA_MANIFEST_UGRADNJE.exists():
        raise FileNotFoundError("manifest_ugradnje.csv ne postoji - pokreni korak 2 prvo.")
    with open(config.TABELA_MANIFEST_UGRADNJE, "r", newline="", encoding="utf-8") as f:
        redovi = [r for r in csv.DictReader(f) if r.get("status") == "ok"]
    if klipovi_filter is not None:
        redovi = [r for r in redovi if r["clip_id"] in klipovi_filter]
    return redovi


def izmeri_kvalitet(klipovi_filter: Optional[set[str]] = None, logger=None) -> dict:
    config.obezbedi_rezultate_foldere()
    obezbedi_csv_zaglavlje(config.TABELA_KVALITET, ZAGLAVLJE_KVALITET)
    postojeci = procitaj_postojece_kljuceve(config.TABELA_KVALITET, KLJUCNE_KOLONE)

    def zapisi(poruka: str) -> None:
        if logger:
            logger.info(poruka)
        else:
            print(poruka)

    redovi = _ucitaj_manifest(klipovi_filter)
    zapisi(f"[kvalitet] {len(redovi)} redova (status=ok) iz manifest_ugradnje.csv")

    brojaci = {"obradjeno": 0, "preskoceno": 0, "greska": 0}

    for red in redovi:
        kljuc = (red["collection_id"], red["clip_id"], red["variant_id"], red["metoda"], red["poruka_br"])
        if kljuc in postojeci:
            brojaci["preskoceno"] += 1
            continue

        osnovni_red = {
            "collection_id": red["collection_id"], "dataset": red["dataset"],
            "clip_id": red["clip_id"], "variant_id": red["variant_id"],
            "metoda": red["metoda"], "poruka_br": red["poruka_br"],
            "vreme_obrade": time.time(),
        }

        try:
            ref, sr_ref = sf.read(red["stvarna_referenca_putanja"], dtype="float32")
            test, sr_test = sf.read(red["izlazna_putanja"], dtype="float32")
            if ref.ndim > 1:
                ref = ref.mean(axis=1)
            if test.ndim > 1:
                test = test.mean(axis=1)
            if sr_ref != sr_test:
                osnovni_red.update({
                    "status": "greska",
                    "razlog": f"referenca ({sr_ref}Hz) i oznaceni signal ({sr_test}Hz) nemaju istu frekvenciju",
                })
                dodaj_csv_red(config.TABELA_KVALITET, ZAGLAVLJE_KVALITET, osnovni_red)
                brojaci["greska"] += 1
                continue
            sr = sr_ref

            poravnanje = poravnaj(ref, test, sr)
            a, b = poravnanje.ref, poravnanje.test

            pesq_vr, pesq_nap = metrike.pesq_metrika(a, b, sr)
            stoi_vr, stoi_nap = metrike.stoi_metrika(a, b, sr, extended=False)
            estoi_vr, estoi_nap = metrike.stoi_metrika(a, b, sr, extended=True)
            # ViSQOL rezim prema sadrzaju: "speech" (16kHz) za govor, "audio"
            # (48kHz) za muziku/pevanje/okolinu - videti kvalitet/metrike.py
            # (resample na tacno zahtevanu frekvenciju se radi unutar funkcije).
            visqol_rezim = "speech" if red["collection_id"] == "speech" else "audio"
            visqol_vr, visqol_nap = metrike.visqol_metrika(a, b, sr, rezim=visqol_rezim)

            osnovni_red.update({
                "sample_rate": sr,
                "pomeraj_uzoraka": poravnanje.pomeraj_uzoraka,
                "duzina_poredjenja_sec": poravnanje.duzina_poredjenja_sec,
                "snr_db": metrike.snr(a, b),
                "si_snr_db": metrike.si_snr(a, b),
                "snr_izjednaceni_nivo_db": metrike.snr_izjednaceni_nivo(a, b),
                "promena_amplitude_db": metrike.promena_amplitude_db(a, b),
                "lsd_db": metrike.lsd(a, b, sr),
                "pesq": pesq_vr, "pesq_napomena": pesq_nap,
                "stoi": stoi_vr, "stoi_napomena": stoi_nap,
                "estoi": estoi_vr, "estoi_napomena": estoi_nap,
                "visqol": visqol_vr, "visqol_napomena": visqol_nap,
                "pouzdano_pesq_stoi": red["collection_id"] == "speech",
                "status": "ok", "razlog": "",
            })
            dodaj_csv_red(config.TABELA_KVALITET, ZAGLAVLJE_KVALITET, osnovni_red)
            brojaci["obradjeno"] += 1
        except Exception as e:  # noqa: BLE001 - greska se belezi u tabelu, ne obara ceo korak
            osnovni_red.update({"status": "greska", "razlog": f"{type(e).__name__}: {e}"})
            dodaj_csv_red(config.TABELA_KVALITET, ZAGLAVLJE_KVALITET, osnovni_red)
            brojaci["greska"] += 1
            zapisi(f"[kvalitet] GRESKA {red['metoda']}/{red['clip_id']}/{red['variant_id']}: {e}")

    zapisi(f"[kvalitet] Zavrseno: {brojaci}")
    return brojaci
