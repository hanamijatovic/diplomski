"""Osnovne audio operacije koriscene u vise koraka: ucitavanje, mono
konverzija, ponovno uzorkovanje i provere kvaliteta konverzije.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf


@dataclass
class UcitaniSignal:
    signal: np.ndarray          # float32, oblik (n_uzoraka,) za mono
    sample_rate: int
    izvorni_kanali: int
    izvorni_sample_rate: int


def ucitaj_audio(putanja: Path) -> UcitaniSignal:
    podaci, sr = sf.read(str(putanja), dtype="float32", always_2d=True)
    kanali = podaci.shape[1]
    return UcitaniSignal(signal=podaci, sample_rate=sr, izvorni_kanali=kanali, izvorni_sample_rate=sr)


def u_mono(podaci: np.ndarray) -> np.ndarray:
    """mono = (left + right) / 2 za stereo; za vec mono signal vraca kopiju.

    Radi za proizvoljan broj kanala prosekom svih kanala, sto je uopstenje
    zadate formule za dva kanala.
    """
    if podaci.ndim == 1:
        return podaci.astype(np.float32, copy=True)
    return podaci.mean(axis=1).astype(np.float32)


def proveri_neobicno_ponistavanje(stereo: np.ndarray, mono: np.ndarray) -> dict:
    """Detektuje da li je mono konverzija proizvela neocekivano gusenje
    signala (npr. kanali u anti-fazi), sto bi ukazalo na problem sa
    izvornim snimkom a ne sa samom konverzijom.
    """
    if stereo.ndim == 1:
        return {"primenjivo": False}
    rms_stereo = float(np.sqrt(np.mean(np.square(stereo)))) if stereo.size else 0.0
    rms_mono = float(np.sqrt(np.mean(np.square(mono)))) if mono.size else 0.0
    odnos = (rms_mono / rms_stereo) if rms_stereo > 0 else float("nan")
    # Znacajno gusenje (mono rms mnogo manji od stereo rms) je sumnjivo;
    # prag od 0.2 je konzervativan heuristicki izbor koji hvata anti-faze
    # kanale a ne obicnu razliku u sadrzaju kanala.
    sumnjivo = bool(rms_stereo > 1e-6 and odnos < 0.2)
    return {"primenjivo": True, "rms_stereo": rms_stereo, "rms_mono": rms_mono,
            "odnos": odnos, "sumnjivo_ponistavanje": sumnjivo}


def resample(signal: np.ndarray, sr_iz: int, sr_u: int) -> np.ndarray:
    if sr_iz == sr_u:
        return signal.astype(np.float32, copy=True)
    import scipy.signal as sps
    from math import gcd
    g = gcd(sr_iz, sr_u)
    up, down = sr_u // g, sr_iz // g
    return sps.resample_poly(signal, up, down).astype(np.float32)


def vrsna_amplituda(signal: np.ndarray) -> float:
    if signal.size == 0:
        return 0.0
    return float(np.max(np.abs(signal)))


def sadrzi_nan_ili_inf(signal: np.ndarray) -> bool:
    return bool(np.isnan(signal).any() or np.isinf(signal).any())
