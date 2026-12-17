"""Kontrolisani RMS eksperiment: base / rms_m30 / rms_m20 / rms_m10 verzije.

RMS(x) = sqrt(mean(x^2))
target_rms = 10^(target_dbfs / 20)
gain = target_rms / RMS(x)
y = gain * x
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

import config


@dataclass
class RezultatRmsVarijante:
    signal: Optional[np.ndarray]
    variant_id: str
    ciljni_rms_dbfs: Optional[float]
    gain: float
    ostvareni_rms_dbfs: float
    vrsna_amplituda: float
    clipping: bool
    dostupno_za_glavni_eksperiment: bool


def rms_signala(x: np.ndarray) -> float:
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(x))))


def rms_u_dbfs(rms: float) -> float:
    if rms <= 0.0:
        return float("-inf")
    return 20.0 * np.log10(rms)


def napravi_rms_varijantu(
    base_signal: np.ndarray,
    variant_id: str,
    ciljni_dbfs: Optional[float],
    peak_clip_prag: float = config.PEAK_CLIP_PRAG,
) -> RezultatRmsVarijante:
    if ciljni_dbfs is None:
        # "base" varijanta - originalni nivo pripremljenog signala, bez izmene.
        trenutni_rms = rms_signala(base_signal)
        vrh = float(np.max(np.abs(base_signal))) if base_signal.size else 0.0
        return RezultatRmsVarijante(
            signal=base_signal.astype(np.float32, copy=True),
            variant_id=variant_id,
            ciljni_rms_dbfs=None,
            gain=1.0,
            ostvareni_rms_dbfs=rms_u_dbfs(trenutni_rms),
            vrsna_amplituda=vrh,
            clipping=bool(vrh > peak_clip_prag),
            dostupno_za_glavni_eksperiment=bool(vrh <= peak_clip_prag),
        )

    trenutni_rms = rms_signala(base_signal)
    if trenutni_rms <= 0.0:
        # Potpuno tih signal - RMS skaliranje je nedefinisano (deljenje nulom).
        return RezultatRmsVarijante(
            signal=None,
            variant_id=variant_id,
            ciljni_rms_dbfs=ciljni_dbfs,
            gain=float("nan"),
            ostvareni_rms_dbfs=float("-inf"),
            vrsna_amplituda=0.0,
            clipping=False,
            dostupno_za_glavni_eksperiment=False,
        )

    ciljni_rms = 10.0 ** (ciljni_dbfs / 20.0)
    gain = ciljni_rms / trenutni_rms
    y = (gain * base_signal).astype(np.float32)
    vrh = float(np.max(np.abs(y))) if y.size else 0.0
    clipping = vrh > peak_clip_prag
    ostvareni_rms = rms_signala(y)

    return RezultatRmsVarijante(
        signal=None if clipping else y,
        variant_id=variant_id,
        ciljni_rms_dbfs=ciljni_dbfs,
        gain=float(gain),
        ostvareni_rms_dbfs=rms_u_dbfs(ostvareni_rms),
        vrsna_amplituda=vrh,
        # Varijanta koja bi zahtevala clipping se oznacava kao nedostupna za
        # glavni eksperiment bez neprimetnog odsecanja vrhova - signal se
        # NE cuva u tom slucaju (spec: "Ne odsecaj vrhove neprimetno.").
        clipping=clipping,
        dostupno_za_glavni_eksperiment=not clipping,
    )


def generisi_sve_varijante(base_signal: np.ndarray) -> list[RezultatRmsVarijante]:
    rezultati = []
    for variant_id, ciljni_dbfs in config.RMS_VARIJANTE.items():
        rezultati.append(napravi_rms_varijantu(base_signal, variant_id, ciljni_dbfs))
    return rezultati
