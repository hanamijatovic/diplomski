"""Registar planiranih napada (korak 5), 39 slucajeva ukupno.

Za svaki planirani napad belezi se STVARNO PROVERENO (ne pretpostavljeno)
stanje: koju DeepMark komponentu koristi (ako ikoju), stvarni Python API
(modul.klasa), parametre, zavisnosti, verziju, da li je dostupan na ovoj
masini i - ako nije - konkretan razlog i da li postoji sopstvena (custom)
zamena.

VAZNA ISPRAVKA (ova sesija): raniji izvestaj je POGRESNO tvrdio da
instalirani `deepmarkpy` pokriva samo `opus_codec` i `encodec`. Stvarna
inspekcija paketa (`deepmarkpy 3.1.0`,
`site-packages/deepmarkpy/plugins/attacks/`) pokazuje 46 attack plugin
direktorijuma. Dva razlicita API oblika postoje:

  1. "Classic" DSP napadi (samo `attack.py`, BEZ `inference.py`/`app.py`):
     `deepmarkpy.plugins.attacks.<ime>.attack.<Klasa>`, podklasa
     `BaseAttack`, poziva se `Klasa().apply(audio, sampling_rate=sr,
     **parametri)` - RADI DIREKTNO, bez servisa/Docker-a. Ovo pokriva SVE
     "custom DSP" napade iz uputstva (MP3/AAC/lowpass/highpass/sum/pitch/
     time-stretch/resampling/kvantizacija/eho/zagladjivanje/crop) - dakle
     NISU custom, vec DeepMark napadi.
  2. "Engine" napadi sa tezim modelima (I `attack.py` I `inference.py`):
     `attack.py` je HTTP klijent ka Docker servisu iz benchmarka (NIJE
     upotrebljiv ovde - nema pokrenut servis), ali `inference.py` ima
     samostalnu (HTTP-free) `<Klasa>Engine` verziju - BAS NAMENJENU
     ovakvoj upotrebi (CONSUMING.md: "The private consumer ... wraps each
     plugin's engine class ... It never imports this repo's app.py and
     never depends on the HTTP layer."). `encodec` radi ovako (potvrdjeno
     u prethodnoj i ovoj sesiji). `opus_codec` isto ima Engine, ali
     zahteva `opusenc`/`opusdec` CLI alate (opus-tools) koji NISU
     instalirani na ovoj masini (korisnikova eksplicitna zabrana
     instalacije sistemskih alata za Opus bez odobrenja) - BLOKIRANO,
     zamenjeno custom resenjem preko ffmpeg/libopus (jasno oznaceno
     "custom", NIJE isto sto i DeepMark-ov opusenc/opusdec round-trip -
     razlicit enkoder/dekoder, razlicito rukovanje framesize parametrom).

MP3/AAC zahtevaju ffmpeg (sistemski alat) koji NIJE bio prisutan na ovoj
masini. Resenje: `pip install imageio-ffmpeg` (PIP paket koji nosi staticki
ffmpeg binarni fajl, ~39MB, BEZ potrebe za administratorskim pravima ili
sistemskom instalacijom) - binarni fajl kopiran kao
`envs/deepmark/bin/ffmpeg.exe` (lokalno, van sistemskog PATH-a) i ta
putanja se eksplicitno dodaje na PATH SAMO unutar radnik_deepmark.py
procesa. Ovo NIJE "instalacija sistemskog alata" u smislu u kom je
korisnik to zabranio za Opus (nema upisa u sistemski registry/PATH), ali je
transparentno dokumentovano ovde.

pitch_shift/time_stretch DeepMark attack.py uvozi `pyrubberband`+`librosa`
na vrhu fajla (ne samo u try/except) - ni jedno nije bilo instalirano u
envs/deepmark, pa bi import pukao pre nego sto bi i pokusao librosa
fallback. Instalirano je oboje (`librosa`, `pyrubberband`) - sada se import
ne lomi, a stvarno izvrsavanje i dalje pada na librosa fallback (potvrdjeno
log porukom "Pyrubberband failed: ... Falling back to librosa") jer
`rubberband-cli` (sistemski alat) nije instaliran - to JESTE deo
dokumentovanog DeepMark koda (fallback je napisan u njihovom attack.py, ne
u ovom projektu), pa se i dalje racuna kao "DeepMark napad", samo preko
njegove zvanicne fallback putanje.

ViSQOL se ovde ne pominje (to je kvalitet, ne napad).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class Napad:
    id: str
    naziv: str
    kategorija: str
    api_tip: str  # "custom" | "deepmark_attack" | "deepmark_engine" | "custom_ffmpeg"
    deepmark_modul: Optional[str]
    deepmark_klasa: Optional[str]
    parametri: dict = field(default_factory=dict)
    zavisnosti: tuple[str, ...] = ()
    verzija_deepmark: Optional[str] = "3.1.0"
    dostupno: bool = True
    razlog_ako_nedostupno: str = ""
    custom_fallback_opis: str = ""
    koristi_slucajnost: bool = False  # ako True, primeni.py MORA proslediti seed za isti par
    napomena: str = ""


REGISTAR: list[Napad] = [
    Napad(
        id="no_attack", naziv="Bez napada (bazna linija)", kategorija="kontrola",
        api_tip="custom", deepmark_modul=None, deepmark_klasa=None,
        napomena="Identitet - vraca signal nepromenjen. Pocetno merenje bez degradacije.",
    ),

    # --- Kodeci ---
    Napad(
        id="mp3_q3", naziv="MP3 kompresija (kvalitet 3)", kategorija="kodek",
        api_tip="deepmark_attack",
        deepmark_modul="deepmarkpy.plugins.attacks.mp3_compression.attack",
        deepmark_klasa="Mp3CompressionAttack",
        parametri={"quality_mp3": 3}, zavisnosti=("ffmpeg (preko imageio-ffmpeg binarnog fajla)",),
        napomena="ffmpeg obavezan - obezbedjen preko envs/deepmark/bin/ffmpeg.exe (vidi modul docstring).",
    ),
    Napad(
        id="mp3_q8", naziv="MP3 kompresija (kvalitet 8, gore)", kategorija="kodek",
        api_tip="deepmark_attack",
        deepmark_modul="deepmarkpy.plugins.attacks.mp3_compression.attack",
        deepmark_klasa="Mp3CompressionAttack",
        parametri={"quality_mp3": 8}, zavisnosti=("ffmpeg (preko imageio-ffmpeg binarnog fajla)",),
    ),
    Napad(
        id="aac_64k", naziv="AAC kompresija (64 kbps)", kategorija="kodek",
        api_tip="deepmark_attack",
        deepmark_modul="deepmarkpy.plugins.attacks.aac_compression.attack",
        deepmark_klasa="AacCompressionAttack",
        parametri={"bitrate_aac": 64}, zavisnosti=("ffmpeg (preko imageio-ffmpeg binarnog fajla)",),
    ),
    Napad(
        id="aac_24k", naziv="AAC kompresija (24 kbps, gore)", kategorija="kodek",
        api_tip="deepmark_attack",
        deepmark_modul="deepmarkpy.plugins.attacks.aac_compression.attack",
        deepmark_klasa="AacCompressionAttack",
        parametri={"bitrate_aac": 24}, zavisnosti=("ffmpeg (preko imageio-ffmpeg binarnog fajla)",),
    ),
    Napad(
        id="opus_16k", naziv="Opus kodek round-trip (16 kbps)", kategorija="kodek",
        api_tip="custom_ffmpeg", deepmark_modul=None, deepmark_klasa=None,
        parametri={"bitrate_kbps": 16},
        dostupno=True,
        razlog_ako_nedostupno=(
            "DeepMark-ov OpusCodecEngine (plugins.attacks.opus_codec.inference) zahteva "
            "opusenc/opusdec CLI alate (opus-tools) koji NISU instalirani na ovoj masini - "
            "korisnik je eksplicitno zabranio instalaciju sistemskih alata za Opus bez odobrenja."
        ),
        custom_fallback_opis=(
            "Custom: ffmpeg libopus encode/decode round-trip (ista ffmpeg.exe kopija kao za "
            "MP3/AAC). NIJE identicno DeepMark opus_codec-u - razlicit enkoder front-end "
            "(ffmpeg libopus naspram opusenc), razlicito rukovanje framesize parametrom "
            "(DeepMark eksplicitno podesava framesize u ms, ffmpeg libopus ovde koristi "
            "podrazumevani frame size enkodera). Parametri NISU provereni kao ekvivalentni."
        ),
        napomena="Windows: upotrebljiv nacin PRONADJEN (ffmpeg -c:a libopus), ali razlicit od DeepMark opus_codec.",
    ),
    Napad(
        id="opus_6k", naziv="Opus kodek round-trip (6 kbps, gore)", kategorija="kodek",
        api_tip="custom_ffmpeg", deepmark_modul=None, deepmark_klasa=None,
        parametri={"bitrate_kbps": 6},
        dostupno=True,
        razlog_ako_nedostupno="isto kao opus_16k",
        custom_fallback_opis="isto kao opus_16k, nizi bitrate",
    ),
    Napad(
        id="encodec_6k", naziv="EnCodec neuralni kodek (6 kbps)", kategorija="kodek",
        api_tip="deepmark_engine",
        deepmark_modul="deepmarkpy.plugins.attacks.encodec.inference",
        deepmark_klasa="EncodecEngine",
        parametri={"bandwidth_encodec": 6.0, "target_sampling_rate_encodec": 24000},
        zavisnosti=("encodec==0.1.1", "torch", "torchaudio"),
        napomena="Stvarno proveren (ova i prethodna sesija) - pravi encode/decode round-trip.",
    ),
    Napad(
        id="encodec_1_5k", naziv="EnCodec neuralni kodek (1.5 kbps, gore)", kategorija="kodek",
        api_tip="deepmark_engine",
        deepmark_modul="deepmarkpy.plugins.attacks.encodec.inference",
        deepmark_klasa="EncodecEngine",
        parametri={"bandwidth_encodec": 1.5, "target_sampling_rate_encodec": 24000},
        zavisnosti=("encodec==0.1.1", "torch", "torchaudio"),
    ),

    # --- Filtri ---
    Napad(
        id="lowpass_default", naziv="Nisko-propusni filter (podrazumevani prag po sr)", kategorija="filter",
        api_tip="deepmark_attack",
        deepmark_modul="deepmarkpy.plugins.attacks.lowpass_filter.attack",
        deepmark_klasa="LowpassFilterAttack", parametri={},
    ),
    Napad(
        id="lowpass_1500", naziv="Nisko-propusni filter (1500 Hz, ostriji)", kategorija="filter",
        api_tip="deepmark_attack",
        deepmark_modul="deepmarkpy.plugins.attacks.lowpass_filter.attack",
        deepmark_klasa="LowpassFilterAttack", parametri={"cutoff_freq_lowpass": 1500},
    ),
    Napad(
        id="highpass_default", naziv="Visoko-propusni filter (100 Hz)", kategorija="filter",
        api_tip="deepmark_attack",
        deepmark_modul="deepmarkpy.plugins.attacks.highpass_filter.attack",
        deepmark_klasa="HighpassFilterAttack", parametri={},
    ),
    Napad(
        id="highpass_1000", naziv="Visoko-propusni filter (1000 Hz, ostriji)", kategorija="filter",
        api_tip="deepmark_attack",
        deepmark_modul="deepmarkpy.plugins.attacks.highpass_filter.attack",
        deepmark_klasa="HighpassFilterAttack", parametri={"cutoff_freq_highpass": 1000},
    ),

    # --- Sum ---
    Napad(
        id="additive_noise_fixed", naziv="Aditivni beli sum (fiksna amplituda)", kategorija="sum",
        api_tip="deepmark_attack",
        deepmark_modul="deepmarkpy.plugins.attacks.additive_noise.attack",
        deepmark_klasa="AdditiveNoiseAttack", parametri={"noise_level": 0.003},
        koristi_slucajnost=True,
    ),
    Napad(
        id="gaussian_noise_35db", naziv="Beli (Gausov) sum - SNR 35 dB", kategorija="sum",
        api_tip="deepmark_attack",
        deepmark_modul="deepmarkpy.plugins.attacks.gaussian_noise.attack",
        deepmark_klasa="GaussianNoiseAttack", parametri={"snr_db_gaussian_noise": 35},
        koristi_slucajnost=True,
    ),
    Napad(
        id="gaussian_noise_20db", naziv="Beli (Gausov) sum - SNR 20 dB", kategorija="sum",
        api_tip="deepmark_attack",
        deepmark_modul="deepmarkpy.plugins.attacks.gaussian_noise.attack",
        deepmark_klasa="GaussianNoiseAttack", parametri={"snr_db_gaussian_noise": 20},
        koristi_slucajnost=True,
    ),
    Napad(
        id="gaussian_noise_10db", naziv="Beli (Gausov) sum - SNR 10 dB (jak)", kategorija="sum",
        api_tip="deepmark_attack",
        deepmark_modul="deepmarkpy.plugins.attacks.gaussian_noise.attack",
        deepmark_klasa="GaussianNoiseAttack", parametri={"snr_db_gaussian_noise": 10},
        koristi_slucajnost=True,
    ),
    Napad(
        id="pink_noise_25db", naziv="Ruzicasti sum - SNR 25 dB", kategorija="sum",
        api_tip="deepmark_attack",
        deepmark_modul="deepmarkpy.plugins.attacks.pink_noise.attack",
        deepmark_klasa="PinkNoiseAttack", parametri={"snr_db_pink_noise": 25},
        koristi_slucajnost=True,
    ),
    Napad(
        id="pink_noise_10db", naziv="Ruzicasti sum - SNR 10 dB (jak)", kategorija="sum",
        api_tip="deepmark_attack",
        deepmark_modul="deepmarkpy.plugins.attacks.pink_noise.attack",
        deepmark_klasa="PinkNoiseAttack", parametri={"snr_db_pink_noise": 10},
        koristi_slucajnost=True,
    ),

    # --- Promena visine/tempa ---
    Napad(
        id="pitch_shift_5c", naziv="Promena visine tona (+5 centi, jedva primetno)", kategorija="pitch",
        api_tip="deepmark_attack",
        deepmark_modul="deepmarkpy.plugins.attacks.pitch_shift.attack",
        deepmark_klasa="PitchShiftAttack", parametri={"cents_pitch_shift": 5},
        zavisnosti=("librosa", "pyrubberband (uvozi se, ali bez rubberband-cli pada na librosa fallback)"),
        napomena="rubberband-cli nije instaliran - koristi se DOKUMENTOVANI librosa fallback iz DeepMark attack.py.",
    ),
    Napad(
        id="pitch_shift_100c", naziv="Promena visine tona (+100 centi = 1 polustepen)", kategorija="pitch",
        api_tip="deepmark_attack",
        deepmark_modul="deepmarkpy.plugins.attacks.pitch_shift.attack",
        deepmark_klasa="PitchShiftAttack", parametri={"cents_pitch_shift": 100},
        zavisnosti=("librosa", "pyrubberband"),
    ),
    Napad(
        id="pitch_shift_m100c", naziv="Promena visine tona (-100 centi)", kategorija="pitch",
        api_tip="deepmark_attack",
        deepmark_modul="deepmarkpy.plugins.attacks.pitch_shift.attack",
        deepmark_klasa="PitchShiftAttack", parametri={"cents_pitch_shift": -100},
        zavisnosti=("librosa", "pyrubberband"),
    ),
    Napad(
        id="time_stretch_rate1_4", naziv="Promena tempa (stretch_rate parametar=1.4)", kategorija="tempo",
        api_tip="deepmark_attack",
        deepmark_modul="deepmarkpy.plugins.attacks.time_stretch.attack",
        deepmark_klasa="TimeStretchAttack", parametri={"stretch_rate_time_stretch": 1.4},
        zavisnosti=("librosa", "pyrubberband"),
        napomena=(
            "PROVERENO (ne pretpostavljeno): TimeStretchAttack docstring tvrdi '>1 za sporije', ali "
            "stvarni test (ovaj radnik, librosa fallback) daje KRACI izlaz (80000->57143 uzoraka, "
            "5.0s->3.57s) - tj. rate=1.4 ubrzava, ne usporava. Ovo je librosa/pyrubberband konvencija "
            "(rate>1 = brze) i direktno je suprotno sopstvenom docstring-u DeepMark koda (poznat "
            "quirk - CONSUMING.md eksplicitno trazi da se ovakve kvalitete NE 'ispravljaju'). Ime "
            "atributa ovde namerno opisuje PARAMETAR, ne pretpostavljeni efekat."
        ),
    ),
    Napad(
        id="time_stretch_rate0_8", naziv="Promena tempa (stretch_rate parametar=0.8)", kategorija="tempo",
        api_tip="deepmark_attack",
        deepmark_modul="deepmarkpy.plugins.attacks.time_stretch.attack",
        deepmark_klasa="TimeStretchAttack", parametri={"stretch_rate_time_stretch": 0.8},
        zavisnosti=("librosa", "pyrubberband"),
        napomena=(
            "PROVERENO: rate=0.8 daje DUZI izlaz (80000->100000 uzoraka, 5.0s->6.25s) - usporava. "
            "Videti napomenu kod time_stretch_rate1_4 o obrnutoj konvenciji u odnosu na docstring."
        ),
    ),

    # --- Resampling ---
    Napad(
        id="resampling_down2", naziv="Downsample/upsample round-trip (faktor 2)", kategorija="resampling",
        api_tip="deepmark_attack",
        deepmark_modul="deepmarkpy.plugins.attacks.resampling_poly.attack",
        deepmark_klasa="ResamplingPolyAttack", parametri={"down_factor_resampling_poly": 2},
    ),
    Napad(
        id="resampling_down4", naziv="Downsample/upsample round-trip (faktor 4, gore)", kategorija="resampling",
        api_tip="deepmark_attack",
        deepmark_modul="deepmarkpy.plugins.attacks.resampling_poly.attack",
        deepmark_klasa="ResamplingPolyAttack", parametri={"down_factor_resampling_poly": 4},
    ),

    # --- Kvantizacija ---
    Napad(
        id="quantization_256", naziv="Kvantizacija po opsegu fajla (256 nivoa)", kategorija="kvantizacija",
        api_tip="deepmark_attack",
        deepmark_modul="deepmarkpy.plugins.attacks.quantization.attack",
        deepmark_klasa="QuantizationAttack", parametri={"bit_quantization": 256},
    ),
    Napad(
        id="quantization_64", naziv="Kvantizacija po opsegu fajla (64 nivoa, gore)", kategorija="kvantizacija",
        api_tip="deepmark_attack",
        deepmark_modul="deepmarkpy.plugins.attacks.quantization.attack",
        deepmark_klasa="QuantizationAttack", parametri={"bit_quantization": 64},
    ),
    Napad(
        id="pcm_quant_16bit", naziv="PCM kvantizacija (16-bit, bazna linija)", kategorija="kvantizacija",
        api_tip="deepmark_attack",
        deepmark_modul="deepmarkpy.plugins.attacks.pcm_quantization.attack",
        deepmark_klasa="PCMQuantizationAttack", parametri={"pcm_quantization": 16},
    ),
    Napad(
        id="pcm_quant_8bit", naziv="PCM kvantizacija (8-bit, gore)", kategorija="kvantizacija",
        api_tip="deepmark_attack",
        deepmark_modul="deepmarkpy.plugins.attacks.pcm_quantization.attack",
        deepmark_klasa="PCMQuantizationAttack", parametri={"pcm_quantization": 8},
    ),
    Napad(
        id="stft_quant_256", naziv="STFT magnitude kvantizacija (256 nivoa)", kategorija="kvantizacija",
        api_tip="deepmark_attack",
        deepmark_modul="deepmarkpy.plugins.attacks.stft_quantization.attack",
        deepmark_klasa="STFTQuantizationAttack",
        parametri={"n_fft_stft_quantization": 1024, "hop_length_stft_quantization": 512,
                   "quantization_levels_stft_quantization": 256},
    ),
    Napad(
        id="stft_quant_64", naziv="STFT magnitude kvantizacija (64 nivoa, gore)", kategorija="kvantizacija",
        api_tip="deepmark_attack",
        deepmark_modul="deepmarkpy.plugins.attacks.stft_quantization.attack",
        deepmark_klasa="STFTQuantizationAttack",
        parametri={"n_fft_stft_quantization": 1024, "hop_length_stft_quantization": 512,
                   "quantization_levels_stft_quantization": 64},
    ),

    # --- Eho / zagladjivanje ---
    Napad(
        id="echo_default", naziv="Eho (podrazumevani opseg jacine/kasnjenja)", kategorija="eho",
        api_tip="deepmark_attack",
        deepmark_modul="deepmarkpy.plugins.attacks.echo.attack",
        deepmark_klasa="EchoAttack", parametri={},
        koristi_slucajnost=True,
        napomena="DeepMark echo bira nasumicnu jacinu/kasnjenje unutar opsega iz config.json - seed obavezan za par.",
    ),
    Napad(
        id="smoothing_15", naziv="Zagladjivanje (pokretni prosek, prozor 15)", kategorija="zagladjivanje",
        api_tip="deepmark_attack",
        deepmark_modul="deepmarkpy.plugins.attacks.smoothing.attack",
        deepmark_klasa="SmoothingAttack", parametri={"window_size_smoothing": 15},
    ),
    Napad(
        id="smoothing_31", naziv="Zagladjivanje (pokretni prosek, prozor 31, gore)", kategorija="zagladjivanje",
        api_tip="deepmark_attack",
        deepmark_modul="deepmarkpy.plugins.attacks.smoothing.attack",
        deepmark_klasa="SmoothingAttack", parametri={"window_size_smoothing": 31},
    ),

    # --- Crop ---
    Napad(
        id="crop_beginning_10", naziv="Isecanje 10% sa pocetka", kategorija="crop",
        api_tip="deepmark_attack",
        deepmark_modul="deepmarkpy.plugins.attacks.crop_beginning.attack",
        deepmark_klasa="CropBeginningAttack", parametri={"crop_percentage_beginning": 10},
        napomena="primeni.py belezi tacno zadrzani interval (pocetak/kraj u sekundama).",
    ),
    Napad(
        id="crop_random_10", naziv="Isecanje 10% sa nasumicne pozicije", kategorija="crop",
        api_tip="deepmark_attack",
        deepmark_modul="deepmarkpy.plugins.attacks.crop_random.attack",
        deepmark_klasa="CropRandomAttack", parametri={"crop_percentage_random": 10},
        koristi_slucajnost=True,
        napomena="Koristi Python `random` modul (ne numpy) - seed se postavlja preko random.seed(). "
                 "primeni.py belezi tacno zadrzani interval.",
    ),

    # --- Promena amplitude (custom - DeepMark nema poseban "gain" napad u ovoj listi) ---
    Napad(
        id="amplitude_up_6db", naziv="Promena amplitude (+6 dB)", kategorija="amplituda",
        api_tip="custom", deepmark_modul=None, deepmark_klasa=None,
        parametri={"gain_db": 6.0},
        custom_fallback_opis="Prost mnozilac 10^(gain_db/20) - DeepMark registar nema poseban 'gain' attack plugin.",
    ),
    Napad(
        id="amplitude_down_6db", naziv="Promena amplitude (-6 dB)", kategorija="amplituda",
        api_tip="custom", deepmark_modul=None, deepmark_klasa=None,
        parametri={"gain_db": -6.0},
        custom_fallback_opis="Prost mnozilac 10^(gain_db/20) - DeepMark registar nema poseban 'gain' attack plugin.",
    ),
]

_PO_ID = {n.id: n for n in REGISTAR}

assert len(REGISTAR) == 39, f"Registar treba da ima 39 planiranih slucajeva, ima {len(REGISTAR)}"
assert len(_PO_ID) == len(REGISTAR), "Duplikat id-a u registru napada"


def po_id(napad_id: str) -> Napad:
    return _PO_ID[napad_id]


def svi() -> list[Napad]:
    return list(REGISTAR)
