"""Korak 1: merenje devet osnovnih energetskih i spektralnih osobina.

Parametri: sample_rate=16000, frame_length=512, hop_length=256, n_fft=512,
prozor Hann (32 ms okvir / 16 ms pomeraj na 16 kHz).

Napomena o agregaciji (eksplicitno nije data u uputstvu za sve osobine, pa je
ovde dokumentovano):
  - energy_low/mid/high: udeo ukupne spektralne snage AKTIVNIH okvira
    (snaga sabrana preko aktivnih okvira pre racunanja udela), jer bi
    ukljucivanje tisine razblazilo spektralni sadrzaj bez informativne
    vrednosti.
  - centroid_hz, spectral_flatness: medijana po aktivnim okvirima (eksplicitno
    trazeno uputstvom).
  - spectral_flux: prosek razlika normalizovanih spektara PAROVA susednih
    aktivnih okvira (eksplicitno trazeno uputstvom; okviri koji nisu
    susedni u originalnom nizu, ili gde je bilo koji od njih tih, se ne
    uparuju).
  - crest_db: racuna se nad celim pripremljenim signalom (standardna
    definicija crest factora), ne po okvirima.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

import config

EPS = 1e-12


@dataclass
class Osobine:
    rms_dbfs: Optional[float]
    silence_pct: Optional[float]
    energy_low: Optional[float]
    energy_mid: Optional[float]
    energy_high: Optional[float]
    centroid_hz: Optional[float]
    spectral_flux: Optional[float]
    spectral_flatness: Optional[float]
    crest_db: Optional[float]
    broj_okvira: int
    broj_aktivnih_okvira: int
    threshold_dbfs: Optional[float]
    napomena: str = ""


def _uokviri(signal: np.ndarray, frame_length: int, hop_length: int) -> np.ndarray:
    n = len(signal)
    if n < frame_length:
        return np.empty((0, frame_length), dtype=np.float32)
    broj_okvira = 1 + (n - frame_length) // hop_length
    okviri = np.empty((broj_okvira, frame_length), dtype=np.float32)
    for i in range(broj_okvira):
        pocetak = i * hop_length
        okviri[i] = signal[pocetak:pocetak + frame_length]
    return okviri


def _dbfs(rms: np.ndarray | float) -> np.ndarray | float:
    return 20.0 * np.log10(np.maximum(rms, EPS))


def izracunaj_osobine(
    signal: np.ndarray,
    sample_rate: int = config.OSOBINE_PARAMETRI.sample_rate,
    frame_length: int = config.OSOBINE_PARAMETRI.frame_length,
    hop_length: int = config.OSOBINE_PARAMETRI.hop_length,
    n_fft: int = config.OSOBINE_PARAMETRI.n_fft,
) -> Osobine:
    if signal.size == 0:
        return Osobine(
            rms_dbfs=None, silence_pct=None, energy_low=None, energy_mid=None,
            energy_high=None, centroid_hz=None, spectral_flux=None,
            spectral_flatness=None, crest_db=None, broj_okvira=0,
            broj_aktivnih_okvira=0, threshold_dbfs=None,
            napomena="prazan signal",
        )

    okviri = _uokviri(signal, frame_length, hop_length)
    if okviri.shape[0] == 0:
        return Osobine(
            rms_dbfs=None, silence_pct=None, energy_low=None, energy_mid=None,
            energy_high=None, centroid_hz=None, spectral_flux=None,
            spectral_flatness=None, crest_db=None, broj_okvira=0,
            broj_aktivnih_okvira=0, threshold_dbfs=None,
            napomena="signal kraci od frame_length - nema punih okvira",
        )

    prozor = np.hanning(frame_length).astype(np.float32)
    okviri_rms = np.sqrt(np.mean(np.square(okviri), axis=1))
    okviri_dbfs = _dbfs(okviri_rms)

    max_dbfs = float(np.max(okviri_dbfs))
    threshold_dbfs = max(max_dbfs - config.TISINA_RELATIVNI_OFSET_DB, config.TISINA_APSOLUTNI_POD_DB)

    aktivni_indeksi = np.where(okviri_dbfs >= threshold_dbfs)[0]
    broj_okvira = okviri.shape[0]
    broj_aktivnih = int(len(aktivni_indeksi))
    silence_pct = 100.0 * (broj_okvira - broj_aktivnih) / broj_okvira

    # rms_dbfs na nivou celog signala (ne po okviru) - globalna mera nivoa.
    rms_globalni = float(np.sqrt(np.mean(np.square(signal))))
    rms_dbfs_globalni = float(_dbfs(rms_globalni))

    vrh = float(np.max(np.abs(signal)))
    crest_db = float(_dbfs(vrh) - rms_dbfs_globalni) if rms_globalni > EPS else None

    if broj_aktivnih == 0:
        return Osobine(
            rms_dbfs=rms_dbfs_globalni, silence_pct=silence_pct,
            energy_low=None, energy_mid=None, energy_high=None,
            centroid_hz=None, spectral_flux=None, spectral_flatness=None,
            crest_db=crest_db, broj_okvira=broj_okvira, broj_aktivnih_okvira=0,
            threshold_dbfs=threshold_dbfs,
            napomena="nema aktivnih (ne-tihih) okvira - spektralne osobine nedefinisane",
        )

    aktivni_okviri = okviri[aktivni_indeksi] * prozor[None, :]
    spektri = np.fft.rfft(aktivni_okviri, n=n_fft, axis=1)
    snaga = np.abs(spektri) ** 2  # (broj_aktivnih, n_fft//2 + 1)
    frekvencije = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)

    # --- energetski opsezi (udeo u ukupnoj spektralnoj snazi aktivnih okvira) ---
    ukupna_snaga_po_opsegu = {}
    for naziv, (f_lo, f_hi) in config.ENERGETSKI_OPSEZI.items():
        maska = (frekvencije >= f_lo) & (frekvencije < f_hi)
        ukupna_snaga_po_opsegu[naziv] = float(np.sum(snaga[:, maska]))
    ukupna_snaga = sum(ukupna_snaga_po_opsegu.values())
    if ukupna_snaga > 0:
        energy_low = ukupna_snaga_po_opsegu["low"] / ukupna_snaga
        energy_mid = ukupna_snaga_po_opsegu["mid"] / ukupna_snaga
        energy_high = ukupna_snaga_po_opsegu["high"] / ukupna_snaga
    else:
        energy_low = energy_mid = energy_high = None

    # --- centroid (medijana po aktivnim okvirima) ---
    suma_snage_po_okviru = np.sum(snaga, axis=1)
    bezbedna_suma = np.where(suma_snage_po_okviru > 0, suma_snage_po_okviru, EPS)
    centroid_po_okviru = np.sum(snaga * frekvencije[None, :], axis=1) / bezbedna_suma
    centroid_hz = float(np.median(centroid_po_okviru))

    # --- spektralna ravnost (medijana po aktivnim okvirima), DC bin izuzet ---
    snaga_bez_dc = np.maximum(snaga[:, 1:], EPS)
    geo_sredina = np.exp(np.mean(np.log(snaga_bez_dc), axis=1))
    arit_sredina = np.mean(snaga_bez_dc, axis=1)
    flatness_po_okviru = geo_sredina / np.maximum(arit_sredina, EPS)
    spectral_flatness = float(np.median(flatness_po_okviru))

    # --- spektralni fluks (prosek preko susednih AKTIVNIH okvira) ---
    norm_spektri = snaga / bezbedna_suma[:, None]
    fluksevi = []
    for i in range(1, len(aktivni_indeksi)):
        if aktivni_indeksi[i] == aktivni_indeksi[i - 1] + 1:
            razlika = norm_spektri[i] - norm_spektri[i - 1]
            fluksevi.append(float(np.sqrt(np.sum(razlika ** 2))))
    spectral_flux = float(np.mean(fluksevi)) if fluksevi else None

    napomena = "" if fluksevi else "nema susednih aktivnih okvira - spectral_flux nedefinisan"

    return Osobine(
        rms_dbfs=rms_dbfs_globalni,
        silence_pct=silence_pct,
        energy_low=energy_low, energy_mid=energy_mid, energy_high=energy_high,
        centroid_hz=centroid_hz,
        spectral_flux=spectral_flux,
        spectral_flatness=spectral_flatness,
        crest_db=crest_db,
        broj_okvira=broj_okvira,
        broj_aktivnih_okvira=broj_aktivnih,
        threshold_dbfs=threshold_dbfs,
        napomena=napomena,
    )


def proveri_zbir_opsega(osobine: Osobine, tolerancija: float = 1e-6) -> bool:
    if osobine.energy_low is None:
        return True  # nedefinisano - nema sta da se proveri
    zbir = osobine.energy_low + osobine.energy_mid + osobine.energy_high
    return abs(zbir - 1.0) <= max(tolerancija, 1e-6) or abs(zbir - 1.0) < 1e-3
