"""Korak 0 (deo 2): priprema zajednickog signala - mono konverzija,
ponovno uzorkovanje na 16 kHz i rezanje na fiksno trajanje.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

from zajednicko.audio_io import (
    proveri_neobicno_ponistavanje,
    resample,
    sadrzi_nan_ili_inf,
    u_mono,
    ucitaj_audio,
    vrsna_amplituda,
)

import config


@dataclass
class RezultatPripreme:
    signal: Optional[np.ndarray]
    sample_rate: int
    pocetak_sec: float
    kraj_sec: float
    odbijeno: bool
    razlog_odbijanja: str
    mono_konverzija_izvrsena: bool
    sumnjivo_ponistavanje: bool
    sadrzi_nan_ili_inf: bool
    vrsna_amplituda: float


def pripremi_zajednicki_signal(
    originalna_putanja: Path,
    fiksno_trajanje_sec: float = config.FIKSNO_TRAJANJE_SEC,
    ciljna_frekvencija: int = config.ZAJEDNICKA_FREKVENCIJA,
    tolerancija_sec: float = 0.02,
) -> RezultatPripreme:
    ucitano = ucitaj_audio(originalna_putanja)
    mono = u_mono(ucitano.signal)
    provera = proveri_neobicno_ponistavanje(ucitano.signal, mono)

    trajanje_original_sec = len(mono) / ucitano.sample_rate if ucitano.sample_rate else 0.0

    if trajanje_original_sec + tolerancija_sec < fiksno_trajanje_sec:
        return RezultatPripreme(
            signal=None,
            sample_rate=ciljna_frekvencija,
            pocetak_sec=0.0,
            kraj_sec=trajanje_original_sec,
            odbijeno=True,
            razlog_odbijanja=(
                f"trajanje {trajanje_original_sec:.3f}s krace od fiksnog trajanja "
                f"{fiksno_trajanje_sec:.3f}s - odbijeno bez dopunjavanja tisinom"
            ),
            mono_konverzija_izvrsena=(ucitano.izvorni_kanali > 1),
            sumnjivo_ponistavanje=bool(provera.get("sumnjivo_ponistavanje", False)),
            sadrzi_nan_ili_inf=sadrzi_nan_ili_inf(mono),
            vrsna_amplituda=vrsna_amplituda(mono),
        )

    # Isecak od pocetka - zajednicke pripremljene verzije koriste prvih
    # fiksno_trajanje_sec sekundi. Pocetak/kraj isecka u originalu beleze se
    # radi sledljivosti.
    broj_uzoraka = int(round(fiksno_trajanje_sec * ucitano.sample_rate))
    isecen = mono[:broj_uzoraka]

    isecen_na_ciljnoj = resample(isecen, ucitano.sample_rate, ciljna_frekvencija)

    return RezultatPripreme(
        signal=isecen_na_ciljnoj,
        sample_rate=ciljna_frekvencija,
        pocetak_sec=0.0,
        kraj_sec=fiksno_trajanje_sec,
        odbijeno=False,
        razlog_odbijanja="",
        mono_konverzija_izvrsena=(ucitano.izvorni_kanali > 1),
        sumnjivo_ponistavanje=bool(provera.get("sumnjivo_ponistavanje", False)),
        sadrzi_nan_ili_inf=sadrzi_nan_ili_inf(isecen_na_ciljnoj),
        vrsna_amplituda=vrsna_amplituda(isecen_na_ciljnoj),
    )


def sacuvaj_wav_float32(putanja: Path, signal: np.ndarray, sample_rate: int) -> None:
    from zajednicko.io_atomic import atomic_write_bytes
    import io
    putanja.parent.mkdir(parents=True, exist_ok=True)
    bafer = io.BytesIO()
    sf.write(bafer, signal, sample_rate, subtype="FLOAT", format="WAV")
    atomic_write_bytes(putanja, bafer.getvalue())
