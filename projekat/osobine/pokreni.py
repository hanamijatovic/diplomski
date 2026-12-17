"""Orkestracija koraka 1: cita rezultati/tabele/priprema.csv (status=ok),
racuna devet osobina za svaku pripremljenu verziju i upisuje
rezultati/tabele/osobine.csv (kljuc: collection_id + clip_id + variant_id).
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import soundfile as sf

import config
from osobine.merenje import izracunaj_osobine, proveri_zbir_opsega
from zajednicko.io_atomic import dodaj_csv_red, obezbedi_csv_zaglavlje, procitaj_postojece_kljuceve

ZAGLAVLJE_OSOBINE = [
    "collection_id", "dataset", "clip_id", "variant_id", "source_id", "source_id_poznat",
    "sample_rate", "frame_length", "hop_length", "n_fft",
    "rms_dbfs", "silence_pct", "energy_low", "energy_mid", "energy_high",
    "centroid_hz", "spectral_flux", "spectral_flatness", "crest_db",
    "broj_okvira", "broj_aktivnih_okvira", "threshold_dbfs",
    "zbir_opsega_ok", "napomena", "vreme_obrade",
]

KLJUCNE_KOLONE = ["collection_id", "clip_id", "variant_id"]


def ucitaj_pripremljene_redove() -> list[dict]:
    if not config.TABELA_PRIPREMA.exists():
        raise FileNotFoundError(
            "rezultati/tabele/priprema.csv ne postoji - pokreni korak 0 (priprema) prvo."
        )
    with open(config.TABELA_PRIPREMA, "r", newline="", encoding="utf-8") as f:
        return [red for red in csv.DictReader(f) if red.get("status") == "ok"]


def izmeri_osobine(logger=None, ogranicenje: int | None = None) -> dict:
    config.obezbedi_rezultate_foldere()
    obezbedi_csv_zaglavlje(config.TABELA_OSOBINE, ZAGLAVLJE_OSOBINE)
    postojeci = procitaj_postojece_kljuceve(config.TABELA_OSOBINE, KLJUCNE_KOLONE)

    def zapisi(poruka: str) -> None:
        if logger:
            logger.info(poruka)
        else:
            print(poruka)

    redovi = ucitaj_pripremljene_redove()
    if ogranicenje is not None:
        redovi = redovi[:ogranicenje]

    brojaci = {"obradjeno": 0, "preskoceno": 0, "greska": 0}

    for red in redovi:
        kljuc = (red["collection_id"], red["clip_id"], red["variant_id"])
        if kljuc in postojeci:
            brojaci["preskoceno"] += 1
            continue

        putanja = Path(red["putanja_pripremljenog_fajla"])
        if not putanja.exists():
            zapisi(f"[osobine] Nedostaje pripremljen fajl: {putanja}")
            brojaci["greska"] += 1
            continue

        try:
            signal, sr = sf.read(str(putanja), dtype="float32")
            osobine = izracunaj_osobine(signal, sample_rate=sr)
            zbir_ok = proveri_zbir_opsega(osobine)

            dodaj_csv_red(config.TABELA_OSOBINE, ZAGLAVLJE_OSOBINE, {
                "collection_id": red["collection_id"], "dataset": red["dataset"],
                "clip_id": red["clip_id"], "variant_id": red["variant_id"],
                "source_id": red["source_id"], "source_id_poznat": red["source_id_poznat"],
                "sample_rate": sr,
                "frame_length": config.OSOBINE_PARAMETRI.frame_length,
                "hop_length": config.OSOBINE_PARAMETRI.hop_length,
                "n_fft": config.OSOBINE_PARAMETRI.n_fft,
                "rms_dbfs": osobine.rms_dbfs, "silence_pct": osobine.silence_pct,
                "energy_low": osobine.energy_low, "energy_mid": osobine.energy_mid,
                "energy_high": osobine.energy_high, "centroid_hz": osobine.centroid_hz,
                "spectral_flux": osobine.spectral_flux,
                "spectral_flatness": osobine.spectral_flatness,
                "crest_db": osobine.crest_db,
                "broj_okvira": osobine.broj_okvira,
                "broj_aktivnih_okvira": osobine.broj_aktivnih_okvira,
                "threshold_dbfs": osobine.threshold_dbfs,
                "zbir_opsega_ok": zbir_ok, "napomena": osobine.napomena,
                "vreme_obrade": time.time(),
            })
            brojaci["obradjeno"] += 1
        except Exception as e:
            zapisi(f"[osobine] GRESKA pri merenju {red['clip_id']}/{red['variant_id']}: {e}")
            brojaci["greska"] += 1

    zapisi(f"[osobine] Zavrseno: {brojaci}")
    return brojaci
