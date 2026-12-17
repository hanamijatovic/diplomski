"""Radnik proces za Timbre Watermarking - pokrece se u envs/timbre/.venv.

STATUS: Napisano na osnovu analize koda (embed_and_save_with_strength.py,
model/conv2_mel_modules2.py) i stvarno preuzetog checkpoint-a
(model2-10bits, 10-bitna poruka, "strength factor" varijanta bez skip
konkatenacije - prepoznata po imenu fajla i potvrdjena poredjenjem sa
train_config["structure"] iz config/model.yaml: conv2mel=1, ab=0, sto u
embed_and_save_with_strength.py bira bas model.conv2_mel_modules2).

JOS NIJE potvrdjeno stvarnim embed/detect pozivom u ovoj sesiji (razlicito
od AWARE/AudioSeal/WavMark, koji JESU stvarno testirani) - potreban je
dodatni korak provere pre nego sto se rezultati ove metode uzmu kao pouzdani.

Kljucne cinjenice iz koda:
  - Model radi interno na 22050 Hz (process.yaml: audio.sample_rate), ne na
    or_sample_rate=16000. Ulazni signal se MORA resample-ovati na 22050 Hz
    pre poziva encoder-a/dekodera - stvarna referenca koju model dobija je
    taj resample-ovani signal, ne originalni 16 kHz ulaz.
  - Poruka se kodira bipolarno: msg_bipolarno = bitovi*2 - 1 (pre ulaza u
    encoder), a dekodovanje koristi prag na nuli: bit = 1 ako je
    decoder_izlaz >= 0, inace 0 (iz embed_and_save_with_strength.py:
    "decoder_acc = (decoded >= 0).eq(msg >= 0)").
  - Duzina poruke je 10 bitova (train.yaml: watermark.length, i potvrdjeno
    imenom checkpoint-a "model2-10bits").
  - Checkpoint format: dict sa kljucevima "encoder" i "decoder" (state_dict);
    decoder.load_state_dict(..., strict=False) u originalnom kodu (ne
    strict) - verovatno zbog self.dl (distortion) submodula koji postoji
    samo kada je model_config["robust"]=1; nase model.yaml ima robust=0.
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

import config as projekat_config

_WM_MODEL_DIR = projekat_config.REPO_TIMBRE / "watermarking_model"
sys.path.insert(0, str(_WM_MODEL_DIR))
# Poznata greska u originalnom repozitorijumu: distortions/mel_transform.py
# radi "from frequency import window_sumsquare" (ne "from distortions.frequency"),
# sto pretpostavlja da je sam folder distortions/ na sys.path (stari stil
# pokretanja skripti iz tog foldera). Ne menjamo kod klona - umesto toga
# dodajemo taj folder na sys.path, cime "frequency" postaje uvoziv kao
# samostalan modul. DeepMark CONSUMING.md nezavisno potvrdjuje da ovaj
# relativni uvoz zahteva "fix" za ugradnju kao paket.
sys.path.insert(0, str(_WM_MODEL_DIR / "distortions"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from protokol import pokreni_petlju  # noqa: E402

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from scipy.signal import resample_poly  # noqa: E402

CHECKPOINT_PUTANJA = (
    projekat_config.DIPLOMSKI_ROOT / "envs" / "timbre" / "checkpoints"
    / "model2-10bits_compressed_none-conv2_ep_20_2023-08-18_00_49_44.pth.tar"
)

DUZINA_PORUKE_BITA = 10
INTERNA_FREKVENCIJA = 22050  # process.yaml: audio.sample_rate

_encoder = None
_decoder = None


def _ucitaj_yaml(putanja: Path) -> dict:
    with open(putanja, "r") as f:
        return yaml.load(f, Loader=yaml.FullLoader)


def _ucitaj_model():
    global _encoder, _decoder
    if _encoder is not None and _decoder is not None:
        return _encoder, _decoder

    from model.conv2_mel_modules2 import Decoder, Encoder  # noqa: E402

    process_config = _ucitaj_yaml(_WM_MODEL_DIR / "config" / "process.yaml")
    model_config = _ucitaj_yaml(_WM_MODEL_DIR / "config" / "model.yaml")

    win_dim = int(process_config["mel"]["n_fft"] / 2) + 1
    embedding_dim = model_config["dim"]["embedding"]

    encoder = Encoder(
        process_config, model_config, DUZINA_PORUKE_BITA, win_dim, embedding_dim,
        nlayers_encoder=model_config["layer"]["nlayers_encoder"],
        attention_heads=model_config["layer"]["attention_heads_encoder"],
    )
    decoder = Decoder(
        process_config, model_config, DUZINA_PORUKE_BITA, win_dim, embedding_dim,
        nlayers_decoder=model_config["layer"]["nlayers_decoder"],
        attention_heads=model_config["layer"]["attention_heads_decoder"],
    )

    if not CHECKPOINT_PUTANJA.exists():
        raise FileNotFoundError(f"Checkpoint ne postoji: {CHECKPOINT_PUTANJA}")

    ckpt = torch.load(str(CHECKPOINT_PUTANJA), map_location="cpu", weights_only=False)
    encoder.load_state_dict(ckpt["encoder"])
    decoder.load_state_dict(ckpt["decoder"], strict=False)
    encoder.eval()
    decoder.eval()
    decoder.robust = False

    _encoder, _decoder = encoder, decoder
    return encoder, decoder


def _ucitaj_i_resempluj(putanja: str) -> np.ndarray:
    signal, sr = sf.read(putanja, dtype="float32")
    if signal.ndim > 1:
        signal = signal.mean(axis=1)
    if sr != INTERNA_FREKVENCIJA:
        from math import gcd
        g = gcd(sr, INTERNA_FREKVENCIJA)
        signal = resample_poly(signal, INTERNA_FREKVENCIJA // g, sr // g).astype(np.float32)
    return signal


def rukovalac(zahtev: dict) -> dict:
    akcija = zahtev["akcija"]

    if akcija == "info":
        return {
            "naziv": "Timbre Watermarking (model2, strength-factor varijanta)",
            "verzija_ili_commit": "c41e7d7 (TimbreWatermarking repo), checkpoint model2-10bits",
            "ocekivana_frekvencija": INTERNA_FREKVENCIJA,
            "ocekivani_kanali": 1,
            "duzina_poruke_bita": DUZINA_PORUKE_BITA,
            "podrzani_detekcioni_izlazi": ["dekodirana_poruka"],
            "ogranicenja_trajanja": "interno radi na 22050 Hz; ulaz se automatski resempluje",
        }

    if akcija == "embed":
        encoder, _ = _ucitaj_model()
        signal = _ucitaj_i_resempluj(zahtev["ulazna_putanja"])

        poruka = np.array(zahtev["poruka_bita"], dtype=np.float32)
        if len(poruka) != DUZINA_PORUKE_BITA:
            return {"status": "odbijeno", "razlog": f"poruka mora imati {DUZINA_PORUKE_BITA} bitova"}

        x = torch.from_numpy(signal).unsqueeze(0).unsqueeze(0)  # (1,1,N)
        msg = (torch.from_numpy(poruka).unsqueeze(0) * 2 - 1).unsqueeze(1)  # (1,1,10), bipolarno

        with torch.no_grad():
            encoded, _ = encoder.test_forward(x, msg, strength_factor=1.0)

        izlaz = encoded.squeeze(0).squeeze(0).detach().numpy()
        sf.write(zahtev["izlazna_putanja"], izlaz, INTERNA_FREKVENCIJA)

        # Stvarna referenca koju je model dobio (posle resample-a na 22050 Hz),
        # razlikuje se od originalnog ulaza - cuvamo je radi ispravnog
        # poredjenja kvaliteta u koraku 3.
        stvarna_referenca_putanja = str(Path(zahtev["izlazna_putanja"]).with_name(
            Path(zahtev["izlazna_putanja"]).stem + "__referenca22050.wav"))
        sf.write(stvarna_referenca_putanja, signal, INTERNA_FREKVENCIJA)

        return {"status": "ok", "stvarna_referenca_putanja": stvarna_referenca_putanja}

    if akcija == "detect":
        _, decoder = _ucitaj_model()
        signal = _ucitaj_i_resempluj(zahtev["putanja"])
        x = torch.from_numpy(signal).unsqueeze(0).unsqueeze(0)

        with torch.no_grad():
            dekodirano = decoder.test_forward(x)

        bitovi = (dekodirano.squeeze(0).squeeze(0) >= 0).int().tolist()
        return {
            "status": "ok",
            "dekodirana_poruka_bita": bitovi,
            "izvorni_skor": None,
            "izvorna_odluka": None,  # API ne vraca eksplicitnu odluku o prisustvu, samo poruku
        }

    raise ValueError(f"nepoznata akcija: {akcija}")


if __name__ == "__main__":
    pokreni_petlju(rukovalac)
