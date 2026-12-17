"""Automatizovane provere matematike i rubnih slucajeva za korake 0 i 1.

Koristi SAMO sintetitcke signale za proveru formula (RMS, tisina, spektralni
udeli, NaN/Inf, mono konverzija, clipping). Ovo NIJE istrazivacki rezultat -
videti testovi/test_pilot_pravi_audio.py za proveru na stvarnim audio
fajlovima iz kolekcije.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from priprema.obrada import pripremi_zajednicki_signal, sacuvaj_wav_float32
from priprema.rms_varijante import napravi_rms_varijantu, rms_signala, rms_u_dbfs
from priprema.skeniranje import clip_id_iz_relativne_putanje, izvedi_source_id
from zajednicko.audio_io import proveri_neobicno_ponistavanje, sadrzi_nan_ili_inf, u_mono
from osobine.merenje import izracunaj_osobine, proveri_zbir_opsega


def test_rms_formula_sinusoida():
    sr = 16000
    t = np.arange(sr) / sr
    x = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    # RMS sinusoide amplitude A je A / sqrt(2).
    ocekivano = 1.0 / np.sqrt(2.0)
    assert abs(rms_signala(x) - ocekivano) < 1e-3


def test_rms_varijanta_pogadja_ciljni_nivo():
    rng = np.random.default_rng(0)
    x = (0.1 * rng.standard_normal(16000)).astype(np.float32)
    varijanta = napravi_rms_varijantu(x, "rms_m20", -20.0)
    assert varijanta.signal is not None
    assert abs(varijanta.ostvareni_rms_dbfs - (-20.0)) < 0.05


def test_rms_varijanta_clipping_oznacena_nedostupnom():
    x = np.ones(1000, dtype=np.float32) * 0.99  # skoro pun nivo, visok RMS vec
    varijanta = napravi_rms_varijantu(x, "rms_m10", -10.0)
    # Konstantan signal na nivou 0.99 vec ima RMS ~0dBFS; podizanje na -10dBFS cilj
    # bi ovde zapravo smanjilo nivo (ne klipuje). Zato posebno testiramo slucaj
    # koji garantovano klipuje: vrlo tih signal guran na glasan ciljni nivo sa
    # visokim krestom.
    impuls = np.zeros(16000, dtype=np.float32)
    impuls[::100] = 1.0  # visok crest factor -> mali RMS, veliki vrh
    varijanta2 = napravi_rms_varijantu(impuls, "rms_m10", -1.0)
    assert varijanta2.clipping is True
    assert varijanta2.signal is None
    assert varijanta2.dostupno_za_glavni_eksperiment is False


def test_rms_potpuno_tih_signal_nedefinisano():
    x = np.zeros(16000, dtype=np.float32)
    varijanta = napravi_rms_varijantu(x, "rms_m20", -20.0)
    assert varijanta.signal is None
    assert varijanta.dostupno_za_glavni_eksperiment is False


def test_mono_konverzija_prosek_kanala():
    left = np.array([1.0, 0.5, -1.0], dtype=np.float32)
    right = np.array([-1.0, 0.5, 1.0], dtype=np.float32)
    stereo = np.stack([left, right], axis=1)
    mono = u_mono(stereo)
    np.testing.assert_allclose(mono, (left + right) / 2, atol=1e-6)


def test_mono_anti_faza_oznacena_sumnjivom():
    left = np.ones(1000, dtype=np.float32)
    right = -np.ones(1000, dtype=np.float32)
    stereo = np.stack([left, right], axis=1)
    mono = u_mono(stereo)
    provera = proveri_neobicno_ponistavanje(stereo, mono)
    assert provera["sumnjivo_ponistavanje"] is True


def test_nan_inf_detekcija():
    x = np.array([0.1, float("nan"), 0.2], dtype=np.float32)
    assert sadrzi_nan_ili_inf(x) is True
    y = np.array([0.1, float("inf"), 0.2], dtype=np.float32)
    assert sadrzi_nan_ili_inf(y) is True
    z = np.array([0.1, 0.2, 0.3], dtype=np.float32)
    assert sadrzi_nan_ili_inf(z) is False


def test_zbir_spektralnih_opsega_priblizno_jedan():
    sr = 16000
    t = np.arange(sr) / sr
    x = (0.3 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    osobine = izracunaj_osobine(x, sample_rate=sr)
    assert osobine.energy_low is not None
    zbir = osobine.energy_low + osobine.energy_mid + osobine.energy_high
    assert abs(zbir - 1.0) < 1e-6
    assert proveri_zbir_opsega(osobine)


def test_ton_1000hz_dominantan_u_mid_opsegu():
    sr = 16000
    t = np.arange(sr) / sr
    x = (0.5 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    osobine = izracunaj_osobine(x, sample_rate=sr)
    assert osobine.energy_mid > 0.9
    assert abs(osobine.centroid_hz - 1000.0) < 50.0


def test_potpuno_tih_signal_sve_osobine_prazne_osim_tisine():
    x = np.zeros(16000, dtype=np.float32)
    osobine = izracunaj_osobine(x, sample_rate=16000)
    assert osobine.silence_pct == 100.0
    assert osobine.energy_low is None
    assert osobine.centroid_hz is None
    assert "nema aktivnih" in osobine.napomena


def test_kratak_signal_krace_od_frame_length():
    x = np.zeros(10, dtype=np.float32)
    osobine = izracunaj_osobine(x, sample_rate=16000)
    assert osobine.broj_okvira == 0
    assert osobine.rms_dbfs is None


def test_clip_id_stabilan_i_razlicit_za_razlicite_foldere():
    a = clip_id_iz_relativne_putanje("ears/emotion/ears_p001_o10376.wav")
    b = clip_id_iz_relativne_putanje("librispeech/female/ears_p001_o10376.wav")
    assert a != b
    # Isti ulaz uvek daje isti clip_id (stabilnost / ponovljivost).
    c = clip_id_iz_relativne_putanje("ears/emotion/ears_p001_o10376.wav")
    assert a == c


def test_izvodjenje_source_id_poznatih_korpusa():
    sid, poznat = izvedi_source_id("ears", "ears_p001_emo_amusement_freeform_o10376")
    assert poznat is True
    assert sid == "ears:p001"

    sid2, poznat2 = izvedi_source_id("librispeech", "librispeech_121-121726-0010_o3865")
    assert poznat2 is True
    assert sid2 == "librispeech:121"

    sid3, poznat3 = izvedi_source_id("musdb", "musdb_Al_James_-_Schoolboy_Facination_bass_o292")
    assert poznat3 is True
    assert "bass" not in sid3  # stem ne sme uci u source_id (iste pesme nisu nezavisne)


def test_nepoznat_dataset_source_id_ostaje_neoznacen_kao_poznat():
    sid, poznat = izvedi_source_id("nepostojeci_dataset", "neko_ime_o123")
    assert poznat is False
    assert sid == "neko_ime_o123"


def test_unicode_putanja_cuvanje_i_citanje(tmp_path):
    import soundfile as sf
    x = (0.1 * np.sin(2 * np.pi * 440 * np.arange(1600) / 16000)).astype(np.float32)
    putanja = tmp_path / "čćžšđ_тест_клип.wav"
    sacuvaj_wav_float32(putanja, x, 16000)
    procitano, sr = sf.read(str(putanja), dtype="float32")
    assert sr == 16000
    np.testing.assert_allclose(procitano, x, atol=1e-5)


def test_priprema_odbija_prekratak_signal(tmp_path):
    import soundfile as sf
    import config
    x = np.zeros(int(1.0 * 16000), dtype=np.float32)  # 1s, krace od FIKSNO_TRAJANJE_SEC
    putanja = tmp_path / "kratak.wav"
    sf.write(str(putanja), x, 16000)
    rezultat = pripremi_zajednicki_signal(putanja, fiksno_trajanje_sec=config.FIKSNO_TRAJANJE_SEC)
    assert rezultat.odbijeno is True
    assert "krace od fiksnog trajanja" in rezultat.razlog_odbijanja


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
