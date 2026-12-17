"""Orkestracija koraka 0: skeniranje -> zajednicka priprema -> RMS varijante.

Rezultat je rezultati/tabele/priprema.csv (jedan red po collection_id +
clip_id + variant_id) i pripremljeni WAV fajlovi u rezultati/priprema/.
Nastavak rada nakon prekida: redovi se preskacu ako vec postoje u tabeli sa
istim kljucem I istim sha256 originala; ako se originalni fajl promeni,
sha256 se razlikuje i red se ponovo obradjuje.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Iterable, Optional

import config
from priprema.obrada import pripremi_zajednicki_signal, sacuvaj_wav_float32
from priprema.rms_varijante import generisi_sve_varijante
from priprema.skeniranje import skeniraj_kolekciju
from zajednicko.io_atomic import dodaj_csv_red, obezbedi_csv_zaglavlje, procitaj_postojece_kljuceve

ZAGLAVLJE_PRIPREMA = [
    "collection_id", "dataset", "clip_id", "variant_id",
    "source_id", "source_id_poznat",
    "relativna_putanja", "originalna_putanja", "sha256_original",
    "trajanje_original_sec", "sample_rate_original", "kanali_original",
    "mono_konverzija_izvrsena", "sumnjivo_ponistavanje",
    "pocetak_sec", "kraj_sec", "odbijeno", "razlog_odbijanja",
    "sample_rate_pripremljen", "putanja_pripremljenog_fajla",
    "ciljni_rms_dbfs", "gain", "ostvareni_rms_dbfs", "vrsna_amplituda",
    "clipping", "dostupno_za_glavni_eksperiment", "sadrzi_nan_ili_inf",
    "status", "vreme_obrade",
]

KLJUCNE_KOLONE = ["collection_id", "clip_id", "variant_id", "sha256_original"]


def _putanja_pripremljenog_fajla(collection_id: str, clip_id: str, variant_id: str) -> Path:
    return config.DIR_PRIPREMA / collection_id / f"{clip_id}__{variant_id}.wav"


def pripremi_kolekciju(
    collection_id: str,
    logger=None,
    ogranicenje_broja_klipova: Optional[int] = None,
) -> dict:
    """Obradjuje jednu kolekciju. Vraca sumarne brojace za izvestaj u konzoli."""
    config.obezbedi_rezultate_foldere()
    obezbedi_csv_zaglavlje(config.TABELA_PRIPREMA, ZAGLAVLJE_PRIPREMA)
    postojeci_kljucevi = procitaj_postojece_kljuceve(config.TABELA_PRIPREMA, KLJUCNE_KOLONE)

    brojaci = {"obradjeno": 0, "preskoceno": 0, "odbijeno": 0, "greska": 0}

    def zapisi(poruka: str) -> None:
        if logger:
            logger.info(poruka)
        else:
            print(poruka)

    koren = config.KOLEKCIJE[collection_id]
    klipovi = list(skeniraj_kolekciju(collection_id, koren, config.PODRZANI_FORMATI))
    if ogranicenje_broja_klipova is not None:
        klipovi = klipovi[:ogranicenje_broja_klipova]

    zapisi(f"[priprema] Kolekcija '{collection_id}': pronadjeno {len(klipovi)} klipova.")

    for meta in klipovi:
        # "base" varijanta prvo odredjuje da li je klip uopste upotrebljiv
        # (dovoljno dugacak, bez NaN/Inf).
        kljuc_base = (collection_id, meta.clip_id, "base", meta.sha256)
        svi_vec_odradjeni = all(
            (collection_id, meta.clip_id, vid, meta.sha256) in postojeci_kljucevi
            for vid in config.RMS_VARIJANTE
        )
        if svi_vec_odradjeni:
            brojaci["preskoceno"] += len(config.RMS_VARIJANTE)
            continue

        try:
            rezultat_pripreme = pripremi_zajednicki_signal(Path(meta.originalna_putanja))
        except Exception as e:
            zapisi(f"[priprema] GRESKA pri pripremi {meta.clip_id}: {e}")
            for variant_id in config.RMS_VARIJANTE:
                dodaj_csv_red(config.TABELA_PRIPREMA, ZAGLAVLJE_PRIPREMA, {
                    "collection_id": collection_id, "dataset": meta.dataset,
                    "clip_id": meta.clip_id, "variant_id": variant_id,
                    "source_id": meta.source_id, "source_id_poznat": meta.source_id_poznat,
                    "relativna_putanja": meta.relativna_putanja,
                    "originalna_putanja": meta.originalna_putanja,
                    "sha256_original": meta.sha256,
                    "trajanje_original_sec": meta.trajanje_sec,
                    "sample_rate_original": meta.sample_rate, "kanali_original": meta.kanali,
                    "status": "greska", "razlog_odbijanja": str(e),
                    "vreme_obrade": time.time(),
                })
            brojaci["greska"] += len(config.RMS_VARIJANTE)
            continue

        if rezultat_pripreme.odbijeno:
            for variant_id in config.RMS_VARIJANTE:
                dodaj_csv_red(config.TABELA_PRIPREMA, ZAGLAVLJE_PRIPREMA, {
                    "collection_id": collection_id, "dataset": meta.dataset,
                    "clip_id": meta.clip_id, "variant_id": variant_id,
                    "source_id": meta.source_id, "source_id_poznat": meta.source_id_poznat,
                    "relativna_putanja": meta.relativna_putanja,
                    "originalna_putanja": meta.originalna_putanja,
                    "sha256_original": meta.sha256,
                    "trajanje_original_sec": meta.trajanje_sec,
                    "sample_rate_original": meta.sample_rate, "kanali_original": meta.kanali,
                    "mono_konverzija_izvrsena": rezultat_pripreme.mono_konverzija_izvrsena,
                    "odbijeno": True, "razlog_odbijanja": rezultat_pripreme.razlog_odbijanja,
                    "status": "odbijeno", "vreme_obrade": time.time(),
                })
            brojaci["odbijeno"] += len(config.RMS_VARIJANTE)
            continue

        if rezultat_pripreme.sadrzi_nan_ili_inf:
            zapisi(f"[priprema] UPOZORENJE: {meta.clip_id} sadrzi NaN/Inf posle pripreme - preskoceno.")
            brojaci["greska"] += len(config.RMS_VARIJANTE)
            continue

        varijante = generisi_sve_varijante(rezultat_pripreme.signal)
        for varijanta in varijante:
            kljuc = (collection_id, meta.clip_id, varijanta.variant_id, meta.sha256)
            if kljuc in postojeci_kljucevi:
                brojaci["preskoceno"] += 1
                continue

            red = {
                "collection_id": collection_id, "dataset": meta.dataset,
                "clip_id": meta.clip_id, "variant_id": varijanta.variant_id,
                "source_id": meta.source_id, "source_id_poznat": meta.source_id_poznat,
                "relativna_putanja": meta.relativna_putanja,
                "originalna_putanja": meta.originalna_putanja,
                "sha256_original": meta.sha256,
                "trajanje_original_sec": meta.trajanje_sec,
                "sample_rate_original": meta.sample_rate, "kanali_original": meta.kanali,
                "mono_konverzija_izvrsena": rezultat_pripreme.mono_konverzija_izvrsena,
                "sumnjivo_ponistavanje": rezultat_pripreme.sumnjivo_ponistavanje,
                "pocetak_sec": rezultat_pripreme.pocetak_sec,
                "kraj_sec": rezultat_pripreme.kraj_sec,
                "odbijeno": False, "razlog_odbijanja": "",
                "sample_rate_pripremljen": rezultat_pripreme.sample_rate,
                "ciljni_rms_dbfs": varijanta.ciljni_rms_dbfs,
                "gain": varijanta.gain,
                "ostvareni_rms_dbfs": varijanta.ostvareni_rms_dbfs,
                "vrsna_amplituda": varijanta.vrsna_amplituda,
                "clipping": varijanta.clipping,
                "dostupno_za_glavni_eksperiment": varijanta.dostupno_za_glavni_eksperiment,
                "sadrzi_nan_ili_inf": rezultat_pripreme.sadrzi_nan_ili_inf,
                "vreme_obrade": time.time(),
            }

            if varijanta.signal is not None:
                izlazna_putanja = _putanja_pripremljenog_fajla(collection_id, meta.clip_id, varijanta.variant_id)
                sacuvaj_wav_float32(izlazna_putanja, varijanta.signal, rezultat_pripreme.sample_rate)
                red["putanja_pripremljenog_fajla"] = str(izlazna_putanja)
                red["status"] = "ok"
            else:
                red["putanja_pripremljenog_fajla"] = ""
                red["status"] = "odbijeno" if varijanta.clipping else "greska"
                if varijanta.clipping:
                    red["razlog_odbijanja"] = (
                        f"ciljni nivo {varijanta.ciljni_rms_dbfs} dBFS zahteva clipping "
                        f"(vrh={varijanta.vrsna_amplituda:.3f}) - nedostupno za glavni eksperiment"
                    )
                else:
                    red["razlog_odbijanja"] = "RMS skaliranje nedefinisano (tih signal, deljenje nulom)"

            dodaj_csv_red(config.TABELA_PRIPREMA, ZAGLAVLJE_PRIPREMA, red)
            brojaci["obradjeno"] += 1

    zapisi(f"[priprema] Kolekcija '{collection_id}' zavrsena: {brojaci}")
    return brojaci
