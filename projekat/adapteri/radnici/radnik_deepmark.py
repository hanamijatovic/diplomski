"""Radnik proces za DeepMark DSP/engine napade i preostale custom napade
(NoAttack, promena amplitude, Opus preko ffmpeg/libopus) - pokrece se u
envs/deepmark/.venv.

Jedan generican "apply" ulaz za SVIH 39 registrovanih napada
(napadi/registar.py) - tip API-ja (classic DeepMark attack.py, DeepMark
standalone inference.py Engine, ili custom) se cita iz registra po
napad_id, radnik samo dispecira.

Determinizam za napade koji koriste slucajnost (additive/gaussian/pink_noise,
echo, crop_random): zahtevaju "seed" parametar; radnik postavlja i
np.random.seed(seed) i random.seed(seed) NEPOSREDNO pre poziva .apply() -
isti seed za (oznaceni, cist) par iz iste (collection_id, clip_id,
variant_id, metoda, napad_id) kombinacije garantuje istu realizaciju suma/
pozicije (zahtev uputstva).
"""

from __future__ import annotations

import importlib
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from protokol import pokreni_petlju  # noqa: E402

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

import config  # noqa: E402
from napadi.registar import po_id  # noqa: E402

# ffmpeg staticki binarni fajl (preko pip paketa imageio-ffmpeg, kopiran
# ovde kao envs/deepmark/bin/ffmpeg.exe) - dodat SAMO na PATH ovog procesa,
# ne na sistemski PATH. Potreban za MP3/AAC (DeepMark attack.py pozivaju
# "ffmpeg" preko subprocess) i za custom Opus round-trip.
_FFMPEG_BIN_DIR = config.DIPLOMSKI_ROOT / "envs" / "deepmark" / "bin"
if _FFMPEG_BIN_DIR.exists():
    os.environ["PATH"] = str(_FFMPEG_BIN_DIR) + os.pathsep + os.environ.get("PATH", "")

_ENGINE_KES: dict = {}  # (modul, klasa, frozenset(parametri)) -> instanca (ucitana samo jednom)


def _ucitaj_klasu(modul: str, klasa: str):
    m = importlib.import_module(modul)
    return getattr(m, klasa)


def _primeni_classic(napad, signal: np.ndarray, sr: int, seed: int | None) -> np.ndarray:
    Klasa = _ucitaj_klasu(napad.deepmark_modul, napad.deepmark_klasa)
    instanca = Klasa()
    if napad.koristi_slucajnost:
        seed = seed if seed is not None else 0
        np.random.seed(seed)
        random.seed(seed)
    return np.asarray(instanca.apply(signal, sampling_rate=sr, **napad.parametri), dtype=np.float32)


def _primeni_engine(napad, signal: np.ndarray, sr: int) -> np.ndarray:
    Klasa = _ucitaj_klasu(napad.deepmark_modul, napad.deepmark_klasa)
    kljuc = (napad.deepmark_modul, napad.deepmark_klasa, tuple(sorted(napad.parametri.items())))
    if kljuc not in _ENGINE_KES:
        _ENGINE_KES[kljuc] = Klasa(dict(napad.parametri), device="cpu")
    engine = _ENGINE_KES[kljuc]
    izlaz = engine.apply(signal.tolist(), sampling_rate=sr)
    if isinstance(izlaz, tuple):
        izlaz = izlaz[0]
    return np.asarray(izlaz, dtype=np.float32)


def _ffmpeg_putanja() -> str:
    exe = _FFMPEG_BIN_DIR / "ffmpeg.exe"
    if not exe.exists():
        raise FileNotFoundError(
            f"ffmpeg.exe ne postoji na {exe} - pip install imageio-ffmpeg pa kopirati binarni "
            f"fajl kao envs/deepmark/bin/ffmpeg.exe (videti napadi/registar.py docstring)."
        )
    return str(exe)


def _primeni_opus_custom(signal: np.ndarray, sr: int, bitrate_kbps: int) -> np.ndarray:
    """Custom: Opus round-trip preko ffmpeg-ovog libopus enkodera/dekodera.
    NIJE DeepMark opus_codec (opusenc/opusdec) - videti napomenu u registru.
    """
    ffmpeg = _ffmpeg_putanja()
    with tempfile.TemporaryDirectory() as tmp:
        wav_in = str(Path(tmp) / "in.wav")
        ogg = str(Path(tmp) / "out.opus")
        wav_out = str(Path(tmp) / "out.wav")
        sf.write(wav_in, signal, sr)
        subprocess.run(
            [ffmpeg, "-y", "-i", wav_in, "-c:a", "libopus", "-b:a", f"{bitrate_kbps}k", ogg],
            capture_output=True, check=True,
        )
        subprocess.run([ffmpeg, "-y", "-i", ogg, wav_out], capture_output=True, check=True)
        izlaz, sr_izlaz = sf.read(wav_out, dtype="float32")
    if sr_izlaz != sr:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(sr_izlaz, sr)
        izlaz = resample_poly(izlaz, sr // g, sr_izlaz // g).astype(np.float32)
    # Zakljucano na duzinu ulaza - ffmpeg/libopus dodaje enkoder/dekoder
    # kasnjenje (kodek priming); za konzistentnost sa ostalim napadima koji
    # cuvaju duzinu ulaza, visak/manjak se belezi u meta polju pre ovoga.
    return izlaz.astype(np.float32)


def _crop_beginning_interval(total_samples: int, sr: int, procenat: float) -> tuple[float, float]:
    skinuto = int(total_samples * (procenat / 100.0))
    return skinuto / sr, total_samples / sr


def _crop_random_intervali(total_samples: int, sr: int, procenat: float, seed: int) -> dict:
    random.seed(seed)
    samples_to_crop = int(total_samples * (procenat / 100.0))
    max_start = total_samples - samples_to_crop
    start_index = random.randint(0, max_start)
    end_index = start_index + samples_to_crop
    return {
        "uklonjeno_pocetak_sec": start_index / sr, "uklonjeno_kraj_sec": end_index / sr,
        "zadrzano_segment1_sec": [0.0, start_index / sr],
        "zadrzano_segment2_sec": [end_index / sr, total_samples / sr],
    }


def rukovalac(zahtev: dict) -> dict:
    akcija = zahtev["akcija"]

    if akcija == "info":
        from napadi.registar import svi
        return {"broj_napada": len(svi()), "id_lista": [n.id for n in svi()]}

    if akcija == "apply":
        napad = po_id(zahtev["napad_id"])
        signal, sr = sf.read(zahtev["ulazna_putanja"], dtype="float32")
        if signal.ndim > 1:
            signal = signal.mean(axis=1)
        ulazna_duzina = len(signal)
        seed = zahtev.get("seed")

        meta: dict = {}

        if napad.id == "no_attack":
            izlaz = signal.copy()
        elif napad.api_tip == "custom" and napad.id.startswith("amplitude_"):
            gain_db = napad.parametri["gain_db"]
            izlaz = (signal * (10 ** (gain_db / 20))).astype(np.float32)
        elif napad.api_tip == "custom_ffmpeg":
            izlaz = _primeni_opus_custom(signal, sr, napad.parametri["bitrate_kbps"])
        elif napad.api_tip == "deepmark_engine":
            izlaz = _primeni_engine(napad, signal, sr)
        elif napad.api_tip == "deepmark_attack":
            if napad.id == "crop_beginning_10":
                pocetak, kraj = _crop_beginning_interval(
                    ulazna_duzina, sr, napad.parametri["crop_percentage_beginning"])
                meta["zadrzani_interval_sec"] = [pocetak, kraj]
            elif napad.id == "crop_random_10":
                meta.update(_crop_random_intervali(
                    ulazna_duzina, sr, napad.parametri["crop_percentage_random"], seed if seed is not None else 0))
            izlaz = _primeni_classic(napad, signal, sr, seed)
        else:
            raise ValueError(f"nepoznat api_tip za napad {napad.id}: {napad.api_tip}")

        izlazna_duzina = len(izlaz)
        sf.write(zahtev["izlazna_putanja"], izlaz, sr)

        return {
            "status": "ok",
            "ulazna_sr": sr, "izlazna_sr": sr,
            "ulazna_duzina_uzoraka": ulazna_duzina, "izlazna_duzina_uzoraka": izlazna_duzina,
            "trajanje_izlaza_sec": izlazna_duzina / sr,
            **meta,
        }

    raise ValueError(f"nepoznata akcija: {akcija}")


if __name__ == "__main__":
    pokreni_petlju(rukovalac)
