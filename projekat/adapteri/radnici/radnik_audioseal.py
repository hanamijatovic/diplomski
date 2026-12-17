"""Radnik proces za AudioSeal - pokrece se u envs/audioseal/.venv.

Stvarno testirano na pravom pripremljenom govornom klipu: generator.get_watermark
+ detektor.detect_watermark daju detect_prob=1.0 i tacno dekodiranu poruku
(BER=0.0).

VAZNA NAPOMENA (otkriveno tokom razvoja): na ovoj masini (bez MSVC cl.exe)
torch 2.15+ pokusava da pokrene inductor/dynamo dry-compile proveru pri
pozivu generator/detector metoda, sto baca "InvalidCxxCompiler: cl is not
found". Zaobidjeno iskljucivanjem dynamo/inductor-a preko environment
promenljivih PRE uvoza torch-a - ovo ne menja numericki rezultat watermarking
operacije, samo onemogucava JIT optimizaciju bez C++ kompajlera.
"""

from __future__ import annotations

import os

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("TORCHINDUCTOR_DISABLE", "1")

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from protokol import pokreni_petlju  # noqa: E402

import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from audioseal import AudioSeal  # noqa: E402

OCEKIVANA_FREKVENCIJA = 16000
DUZINA_PORUKE_BITA = 16

_generator = None
_detektor = None


def _ucitaj_modele():
    global _generator, _detektor
    if _generator is None:
        _generator = AudioSeal.load_generator("audioseal_wm_16bits")
    if _detektor is None:
        _detektor = AudioSeal.load_detector("audioseal_detector_16bits")
    return _generator, _detektor


def rukovalac(zahtev: dict) -> dict:
    akcija = zahtev["akcija"]

    if akcija == "info":
        return {
            "naziv": "AudioSeal",
            "verzija_ili_commit": "0.2.1",
            "ocekivana_frekvencija": OCEKIVANA_FREKVENCIJA,
            "ocekivani_kanali": 1,
            "duzina_poruke_bita": DUZINA_PORUKE_BITA,
            "podrzani_detekcioni_izlazi": ["detect_prob", "dekodirana_poruka"],
            "ogranicenja_trajanja": "radi i sa drugim frekvencijama (24/44.1/48 kHz) ali 16 kHz je glavni profil",
        }

    if akcija == "embed":
        generator, _ = _ucitaj_modele()
        signal, sr = sf.read(zahtev["ulazna_putanja"], dtype="float32")
        if signal.ndim > 1:
            return {"status": "odbijeno", "razlog": "AudioSeal adapter ovde ocekuje mono signal"}

        x = torch.from_numpy(signal).unsqueeze(0).unsqueeze(0)
        poruka = torch.tensor([zahtev["poruka_bita"]], dtype=torch.int64)
        if poruka.shape[1] != DUZINA_PORUKE_BITA:
            return {"status": "odbijeno", "razlog": f"poruka mora imati {DUZINA_PORUKE_BITA} bitova"}

        with torch.no_grad():
            wm = generator.get_watermark(x, sample_rate=sr, message=poruka)
            oznaceno = x + wm

        sf.write(zahtev["izlazna_putanja"], oznaceno.squeeze().cpu().numpy(), sr)
        return {"status": "ok", "stvarna_referenca_putanja": zahtev["ulazna_putanja"]}

    if akcija == "detect":
        _, detektor = _ucitaj_modele()
        signal, sr = sf.read(zahtev["putanja"], dtype="float32")
        if signal.ndim > 1:
            return {"status": "odbijeno", "razlog": "AudioSeal adapter ovde ocekuje mono signal"}

        x = torch.from_numpy(signal).unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            detect_prob, dekodirana = detektor.detect_watermark(x, sample_rate=sr)

        return {
            "status": "ok",
            "dekodirana_poruka_bita": [int(b) for b in dekodirana.squeeze(0).tolist()],
            "izvorni_skor": float(detect_prob.item()),
            "izvorna_odluka": bool(detect_prob.item() > 0.5),
        }

    raise ValueError(f"nepoznata akcija: {akcija}")


if __name__ == "__main__":
    pokreni_petlju(rukovalac)
