"""Radnik proces za WMCodec - pokrece se u envs/wmcodec/.venv.

STATUS: napisano na osnovu analize inference-at.py (zvanicni inference
pipeline iz repozitorijuma) i preuzetog generator checkpoint-a (g_00150000,
12kbps, 4-cifreni heksadecimalni/16-bitni zig, sa HuggingFace zjzser/WMCodec).
Koristi se SAMO generator checkpoint (g_00150000) - diskriminator
(do_00150000, 1.83GB) namerno NIJE preuzet jer je potreban samo za trening,
ne za embed/detect inferencu.

Kljucne cinjenice iz koda (inference-at.py):
  - Model radi na config.json["sampling_rate"] = 24000 Hz.
  - Ulazni signal se NE deli sa MAX_WAV_VALUE kada je vec float32 u [-1,1]
    (originalni kod deli sa MAX_WAV_VALUE jer scipy.io.wavfile.read vraca
    sirove int16 vrednosti; nase pripremljene float32 datoteke su vec u
    [-1,1], pa se ta normalizacija ovde ne ponavlja).
  - Poruka je 4-cifreni broj osnove 16 (Random_watermark: 4 vrednosti
    0..15), sto odgovara 16 bitova. Ovaj adapter prima/vraca 16-bitnu
    poruku i interno je deli u 4 grupe po 4 bita.
  - Pipeline: watermark_encoder(sign) -> encoder(y, sign_en) ->
    quantizer_Audio(en_y) -> generator(q) = oznaceni audio.
  - Detekcija: mel_spectrogram(y_g_hat) -> watermark_decoder(mel) ->
    sign_g_hat (4 vrednosti 0..15).
"""

from __future__ import annotations

import sys
from pathlib import Path

import config as projekat_config

_WMCODEC_DIR = projekat_config.REPO_WMCODEC
sys.path.insert(0, str(_WMCODEC_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from protokol import pokreni_petlju  # noqa: E402

import json  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from scipy.signal import resample_poly  # noqa: E402

from env import AttrDict  # noqa: E402
from meldataset import mel_spectrogram  # noqa: E402
from models import Encoder, Generator, Quantizer  # noqa: E402
from watermark import Watermark_Decoder, Watermark_Encoder  # noqa: E402

CHECKPOINT_PUTANJA = projekat_config.DIPLOMSKI_ROOT / "envs" / "wmcodec" / "save_model" / "g_00150000"
CONFIG_PUTANJA = projekat_config.DIPLOMSKI_ROOT / "envs" / "wmcodec" / "save_model" / "config.json"

DUZINA_PORUKE_BITA = 16  # 4 heksadecimalne cifre x 4 bita

_h = None
_generator = None
_encoder = None
_quantizer = None
_watermark_encoder = None
_watermark_decoder = None


def _ucitaj_model():
    global _h, _generator, _encoder, _quantizer, _watermark_encoder, _watermark_decoder
    if _generator is not None:
        return

    with open(CONFIG_PUTANJA) as f:
        _h = AttrDict(json.loads(f.read()))

    device = torch.device("cpu")
    generator = Generator(_h).to(device)
    encoder = Encoder(_h).to(device)
    quantizer_audio = Quantizer(_h, "Audio").to(device)
    watermark_encoder = Watermark_Encoder(_h).to(device)
    watermark_decoder = Watermark_Decoder(_h).to(device)

    ckpt = torch.load(str(CHECKPOINT_PUTANJA), map_location=device, weights_only=False)
    generator.load_state_dict(ckpt["generator"])
    encoder.load_state_dict(ckpt["encoder"])
    quantizer_audio.load_state_dict(ckpt["quantizer_Audio"])
    watermark_encoder.load_state_dict(ckpt["watermark_encoder"])
    watermark_decoder.load_state_dict(ckpt["watermark_decoder"])

    generator.eval()
    generator.remove_weight_norm()
    encoder.eval()
    encoder.remove_weight_norm()
    watermark_encoder.eval()
    watermark_decoder.eval()

    _generator, _encoder, _quantizer = generator, encoder, quantizer_audio
    _watermark_encoder, _watermark_decoder = watermark_encoder, watermark_decoder


def _bitovi_u_heks(bitovi: list) -> torch.Tensor:
    vrednosti = []
    for i in range(0, DUZINA_PORUKE_BITA, 4):
        grupa = bitovi[i:i + 4]
        vrednost = int("".join(str(b) for b in grupa), 2)
        vrednosti.append(vrednost)
    return torch.tensor([vrednosti], dtype=torch.long)


def _heks_u_bitove(tensor_heks) -> list:
    bitovi = []
    for v in tensor_heks.squeeze(0).tolist():
        v = int(v)
        bitovi.extend([int(b) for b in format(v, "04b")])
    return bitovi


def _ucitaj_i_resempluj(putanja: str) -> np.ndarray:
    signal, sr = sf.read(putanja, dtype="float32")
    if signal.ndim > 1:
        signal = signal.mean(axis=1)
    if sr != _h.sampling_rate:
        from math import gcd
        g = gcd(sr, _h.sampling_rate)
        signal = resample_poly(signal, _h.sampling_rate // g, sr // g).astype(np.float32)
    return signal


def rukovalac(zahtev: dict) -> dict:
    akcija = zahtev["akcija"]

    if akcija == "info":
        _ucitaj_model()
        return {
            "naziv": "WMCodec",
            "verzija_ili_commit": "g_00150000 (12kbps, HuggingFace zjzser/WMCodec)",
            "ocekivana_frekvencija": _h.sampling_rate,
            "ocekivani_kanali": 1,
            "duzina_poruke_bita": DUZINA_PORUKE_BITA,
            "podrzani_detekcioni_izlazi": ["dekodirana_poruka"],
            "ogranicenja_trajanja": "ulaz kraci od 1.125s se odbacuje u originalnom kodu",
        }

    if akcija == "embed":
        _ucitaj_model()
        signal = _ucitaj_i_resempluj(zahtev["ulazna_putanja"])

        if len(signal) <= 1.125 * _h.sampling_rate:
            return {"status": "odbijeno", "razlog": "signal kraci od 1.125s (ogranicenje iz originalnog koda)"}

        poruka = list(zahtev["poruka_bita"])
        if len(poruka) != DUZINA_PORUKE_BITA:
            return {"status": "odbijeno", "razlog": f"poruka mora imati {DUZINA_PORUKE_BITA} bitova"}

        sign = _bitovi_u_heks(poruka)
        y = torch.from_numpy(signal).unsqueeze(0).unsqueeze(0)

        with torch.no_grad():
            sign_en = _watermark_encoder(sign)
            en_y = _encoder(y, sign_en)
            q, _, _ = _quantizer(en_y)
            y_g_hat = _generator(q)

        izlaz = y_g_hat.squeeze().detach().numpy()
        sf.write(zahtev["izlazna_putanja"], izlaz, _h.sampling_rate)

        stvarna_referenca_putanja = str(Path(zahtev["izlazna_putanja"]).with_name(
            Path(zahtev["izlazna_putanja"]).stem + "__referenca24k.wav"))
        sf.write(stvarna_referenca_putanja, signal, _h.sampling_rate)

        return {"status": "ok", "stvarna_referenca_putanja": stvarna_referenca_putanja}

    if akcija == "detect":
        _ucitaj_model()
        signal = _ucitaj_i_resempluj(zahtev["putanja"])
        y_g_hat = torch.from_numpy(signal).unsqueeze(0).unsqueeze(0)

        with torch.no_grad():
            mel = mel_spectrogram(
                y_g_hat.squeeze(1), _h.n_fft, _h.num_mels, _h.sampling_rate,
                _h.hop_size, _h.win_size, _h.fmin, _h.fmax_for_loss,
            )
            sign_score, sign_g_hat = _watermark_decoder(mel)

        bitovi = _heks_u_bitove(sign_g_hat)
        return {
            "status": "ok",
            "dekodirana_poruka_bita": bitovi,
            "izvorni_skor": None,
            "izvorna_odluka": None,
        }

    raise ValueError(f"nepoznata akcija: {akcija}")


if __name__ == "__main__":
    pokreni_petlju(rukovalac)
