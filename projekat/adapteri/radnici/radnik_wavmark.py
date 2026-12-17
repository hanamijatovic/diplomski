"""Radnik proces za WavMark - pokrece se u envs/wavmark/.venv.

Stvarno testirano (ne samo import): ucitavanje modela, embed na pravom
pripremljenom govornom klipu iz audio_data, cuvanje, ponovno ucitavanje i
decode daje tacnu poruku (BER=0.0) - videti log sesije razvoja.

API (iz src/wavmark/__init__.py):
  load_model()                                -> model (16 kHz, mono)
  encode_watermark(model, signal, payload16)    -> (signal_wmd, info); interno
      dodaje 16-bitni fiksni "pattern" + 16-bitnu poruku = 32 bita ukupno
  decode_watermark(model, signal)               -> (payload16 ili None, info)
      None znaci da fiksni obrazac nije prepoznat - validan ishod detekcije,
      ne greska.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from protokol import pokreni_petlju  # noqa: E402

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import wavmark  # noqa: E402

import config  # noqa: E402

OCEKIVANA_FREKVENCIJA = 16000
DUZINA_PORUKE_BITA = 16

if config.OGRANICENJE_NITI_PO_RADNIKU is not None:
    # Namerno OPCIONO (podrazumevano None) - videti config.py docstring:
    # korisnik prvo treba da proveri potrosnju CPU/memorije pre povecanja
    # paralelizacije, ovo se ne menja automatski.
    torch.set_num_threads(config.OGRANICENJE_NITI_PO_RADNIKU)

_model = None


def _ucitaj_model():
    global _model
    if _model is None:
        _model = wavmark.load_model().to(torch.device("cpu"))
        _model.eval()
    return _model


def rukovalac(zahtev: dict) -> dict:
    akcija = zahtev["akcija"]

    if akcija == "info":
        return {
            "naziv": "WavMark",
            "verzija_ili_commit": wavmark.__dict__.get("__version__", "0.0.3"),
            "ocekivana_frekvencija": OCEKIVANA_FREKVENCIJA,
            "ocekivani_kanali": 1,
            "duzina_poruke_bita": DUZINA_PORUKE_BITA,
            "podrzani_detekcioni_izlazi": ["dekodirana_poruka_ili_none"],
            "ogranicenja_trajanja": "nema poznatog gornjeg ogranicenja; testirano na 5s klipovima",
        }

    if akcija == "embed":
        model = _ucitaj_model()
        signal, sr = sf.read(zahtev["ulazna_putanja"], dtype="float32")
        if sr != OCEKIVANA_FREKVENCIJA:
            return {"status": "odbijeno", "razlog": f"WavMark ocekuje {OCEKIVANA_FREKVENCIJA} Hz, dobijeno {sr} Hz"}
        if signal.ndim > 1:
            return {"status": "odbijeno", "razlog": "WavMark ocekuje mono signal"}

        poruka = np.array(zahtev["poruka_bita"], dtype=int)
        if len(poruka) != DUZINA_PORUKE_BITA:
            return {"status": "odbijeno", "razlog": f"poruka mora imati {DUZINA_PORUKE_BITA} bitova"}

        with torch.no_grad():
            oznaceni, info = wavmark.encode_watermark(model, signal, poruka, show_progress=False)

        sf.write(zahtev["izlazna_putanja"], oznaceni, sr)
        return {
            "status": "ok",
            "stvarna_referenca_putanja": zahtev["ulazna_putanja"],
            "snr_interno": float(info.get("snr", float("nan"))),
        }

    if akcija == "detect":
        model = _ucitaj_model()
        signal, sr = sf.read(zahtev["putanja"], dtype="float32")
        if sr != OCEKIVANA_FREKVENCIJA:
            return {"status": "odbijeno", "razlog": f"WavMark ocekuje {OCEKIVANA_FREKVENCIJA} Hz, dobijeno {sr} Hz"}
        if signal.ndim > 1:
            return {"status": "odbijeno", "razlog": "WavMark ocekuje mono signal"}

        with torch.no_grad():
            # decode_batch_size SAMO grupise iste sliding-window pozicije u
            # vece forward-pass pozive - ne menja koje se pozicije proveravaju
            # niti agregaciju rezultata (videti config.WAVMARK_DECODE_BATCH_SIZE
            # docstring). Cisto-performansna optimizacija za WavMark-ovu
            # poznatu sporost (~43s/slucaj u pilotu).
            payload, info = wavmark.decode_watermark(
                model, signal, show_progress=False,
                decode_batch_size=config.WAVMARK_DECODE_BATCH_SIZE,
            )

        if payload is None:
            return {
                "status": "ok", "dekodirana_poruka_bita": None,
                "izvorna_odluka": False, "izvorni_skor": None,
            }
        return {
            "status": "ok",
            "dekodirana_poruka_bita": [int(b) for b in payload],
            "izvorna_odluka": True,
            "izvorni_skor": None,  # API ne vraca kontinualan skor, samo poruku ili None
        }

    raise ValueError(f"nepoznata akcija: {akcija}")


if __name__ == "__main__":
    pokreni_petlju(rukovalac)
