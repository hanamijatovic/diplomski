"""Vremensko poravnanje reference i oznacenog signala pre racunanja metrika
kvaliteta (korak 3).

Neke metode (Timbre, WMCodec) interno rade resampling/STFT-dekodiranje koje
moze uvesti mali celobrojni pomeraj uzoraka (koji NIJE isto sto i razlika u
frekvenciji uzorkovanja - frekvencija je vec izjednacena time sto se koristi
TACNA referenca koju je model stvarno dobio, iz manifest_ugradnje.csv kolone
stvarna_referenca_putanja). Poravnanje se radi unakrsnom korelacijom u malom
prozoru (podrazumevano +-200 uzoraka, ~12.5ms na 16kHz) - ovo NIJE
pretraga za proizvoljno kasnjenje (npr. kasnjenje kodeka od stotina ms bi
zahtevalo veci prozor; za MP3/AAC/Opus/EnCodec napade to se radi posebno u
napadi/ modulu gde je kasnjenje poznato/izmereno, ne pogadjano).

Posle poravnanja, oba signala se skrate na ZAJEDNICKU duzinu (min duzina
posle pomeraja) - ta duzina (u sekundama) se belezi u kvalitet.csv kao
duzina_poredjenja_sec, kako uputstvo trazi ("dokumentuj... duzinu
poredjenog intervala").
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RezultatPoravnanja:
    ref: np.ndarray
    test: np.ndarray
    pomeraj_uzoraka: int
    duzina_uzoraka: int
    duzina_poredjenja_sec: float


def poravnaj(ref: np.ndarray, test: np.ndarray, sr: int, max_pomeraj: int = 200) -> RezultatPoravnanja:
    ref = np.asarray(ref, dtype=np.float64).reshape(-1)
    test = np.asarray(test, dtype=np.float64).reshape(-1)

    pretraga = max(0, min(max_pomeraj, len(ref) - 1, len(test) - 1))

    def isecak(d: int) -> tuple[np.ndarray, np.ndarray]:
        # Poredi ref[i] sa test[i+d] za sve validne i (oba indeksa u opsegu).
        i0 = max(0, -d)
        i1 = min(len(ref), len(test) - d)
        if i1 <= i0:
            return ref[:0], test[:0]
        return ref[i0:i1], test[i0 + d:i1 + d]

    najbolji_pomeraj = 0
    najbolji_skor = -np.inf
    for d in range(-pretraga, pretraga + 1):
        a, b = isecak(d)
        if len(a) < 10:
            continue
        norma = np.linalg.norm(a) * np.linalg.norm(b)
        skor = float(np.dot(a, b) / norma) if norma > 0 else 0.0
        if skor > najbolji_skor:
            najbolji_skor = skor
            najbolji_pomeraj = d

    a, b = isecak(najbolji_pomeraj)
    n = len(a)
    a, b = a.astype(np.float32), b.astype(np.float32)

    return RezultatPoravnanja(
        ref=a, test=b, pomeraj_uzoraka=najbolji_pomeraj, duzina_uzoraka=n,
        duzina_poredjenja_sec=n / sr if sr else float("nan"),
    )
