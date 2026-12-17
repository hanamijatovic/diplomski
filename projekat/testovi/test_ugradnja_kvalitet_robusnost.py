"""Automatizovane provere za module dodate u ovoj sesiji: mere (BER/EMR),
deterministicke poruke, poravnanje signala, metrike kvaliteta i registar
napada. Koristi SAMO sintetitcke signale i cisto racunske provere - bez
pokretanja stvarnih watermarking/DeepMark radnika (to je provereno rucno,
van automatizovanog test skupa, jer zahteva posebna virtuelna okruzenja).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from kvalitet.metrike import lsd, si_snr, snr, snr_izjednaceni_nivo
from kvalitet.poravnanje import poravnaj
from napadi.registar import REGISTAR, po_id
from ugradnja.poruke import generisi_poruku
from zajednicko.mere import ber, ber_sistem, tacan_oporavak


# --- zajednicko/mere.py ---

def test_ber_tacno_poklapanje():
    assert ber([1, 0, 1, 1], [1, 0, 1, 1]) == 0.0


def test_ber_delimicno_poklapanje():
    assert ber([1, 0, 1, 1], [1, 1, 1, 0]) == 0.5


def test_ber_vraca_none_kad_nema_dekodirane_poruke():
    # Eksplicitan zahtev: nedostajuca poruka se NE pretvara u 0 ili 1.
    assert ber([1, 0, 1, 1], None) is None


def test_ber_vraca_none_kad_se_duzine_ne_poklapaju():
    assert ber([1, 0, 1], [1, 0]) is None


def test_ber_sistem_nikad_ne_vraca_none():
    assert ber_sistem([1, 0, 1, 1], None) == 1.0
    assert ber_sistem([1, 0, 1, 1], [1, 0]) == 1.0
    assert ber_sistem([1, 0, 1, 1], [1, 0, 1, 1]) == 0.0


def test_tacan_oporavak():
    assert tacan_oporavak([1, 0, 1], [1, 0, 1]) is True
    assert tacan_oporavak([1, 0, 1], [1, 1, 1]) is False
    assert tacan_oporavak([1, 0, 1], None) is False


# --- ugradnja/poruke.py ---

def test_generisi_poruku_duzina_po_metodi():
    assert len(generisi_poruku("speech", "klip1", "aware", 0)) == 20
    assert len(generisi_poruku("speech", "klip1", "audioseal", 0)) == 16
    assert len(generisi_poruku("speech", "klip1", "timbre", 0)) == 10


def test_generisi_poruku_deterministicka_za_isti_kljuc():
    a = generisi_poruku("speech", "klipX", "wavmark", 0)
    b = generisi_poruku("speech", "klipX", "wavmark", 0)
    assert a == b


def test_generisi_poruku_ista_za_razlicite_rms_varijante():
    # Namerno NE prima variant_id - ista poruka za base/rms_m30/rms_m20
    # istog klipa i metode (zahtev uputstva).
    a = generisi_poruku("music", "klipY", "audioseal", 0)
    b = generisi_poruku("music", "klipY", "audioseal", 0)
    assert a == b


def test_generisi_poruku_razlicita_za_razlicit_clip():
    a = generisi_poruku("speech", "klipA", "wavmark", 0)
    b = generisi_poruku("speech", "klipB", "wavmark", 0)
    assert a != b


def test_generisi_poruku_sadrzi_samo_bitove():
    poruka = generisi_poruku("speech", "klip1", "wmcodec", 0)
    assert all(b in (0, 1) for b in poruka)


# --- kvalitet/poravnanje.py ---

def test_poravnaj_prepoznaje_poznati_pomeraj():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(5000).astype(np.float32)
    pomeraj_istina = 17
    y = np.zeros_like(x)
    y[pomeraj_istina:] = x[:-pomeraj_istina]
    rezultat = poravnaj(x, y, sr=16000, max_pomeraj=50)
    assert rezultat.pomeraj_uzoraka == pomeraj_istina


def test_poravnaj_duzina_poredjenja_u_sekundama():
    rng = np.random.default_rng(4)
    x = rng.standard_normal(16000).astype(np.float32)
    rezultat = poravnaj(x, x.copy(), sr=16000)
    assert rezultat.pomeraj_uzoraka == 0
    assert abs(rezultat.duzina_poredjenja_sec - 1.0) < 1e-6


# --- kvalitet/metrike.py ---

def test_snr_identicni_signali_vraca_none():
    x = np.ones(1000, dtype=np.float32)
    assert snr(x, x) is None  # beskonacan SNR - ne izmisljamo broj


def test_snr_opada_sa_vecim_sumom():
    rng = np.random.default_rng(1)
    x = (0.5 * np.sin(np.linspace(0, 50, 8000))).astype(np.float32)
    y_malo_suma = x + 0.001 * rng.standard_normal(8000).astype(np.float32)
    y_puno_suma = x + 0.1 * rng.standard_normal(8000).astype(np.float32)
    assert snr(x, y_malo_suma) > snr(x, y_puno_suma)


def test_si_snr_invarijantno_na_skaliranje():
    rng = np.random.default_rng(2)
    x = (0.3 * np.sin(np.linspace(0, 30, 8000)) + 0.01 * rng.standard_normal(8000)).astype(np.float32)
    # Skaliranje + NEZAVISAN sitan sum (cisto skaliranje bi dalo tacno
    # nulti ostatak -> beskonacan SNR -> nas snr() namerno vraca None za
    # taj slucaj, pa testiramo "skoro" skaliranje sa sitnim nezavisnim
    # izoblicenjem da dobijemo konacnu, ali vrlo visoku vrednost).
    y = 2.0 * x + 1e-5 * rng.standard_normal(8000).astype(np.float32)
    vrednost = si_snr(x, y)
    assert vrednost is not None and vrednost > 60  # skoro savrseno posle kompenzacije skaliranja


def test_snr_izjednaceni_nivo_ignorise_cisto_pojacanje():
    rng = np.random.default_rng(5)
    x = (0.2 * np.sin(np.linspace(0, 30, 8000))).astype(np.float32)
    # Pojacanje + sitan nezavisan sum (cisto pojacanje bi dalo tacno nulti
    # ostatak posle izjednacenja nivoa -> None, videti napomenu iznad).
    y = 3.0 * x + 1e-5 * rng.standard_normal(8000).astype(np.float32)
    vrednost = snr_izjednaceni_nivo(x, y)
    assert vrednost is not None and vrednost > 60


def test_lsd_nula_za_identicne_signale():
    rng = np.random.default_rng(3)
    x = rng.standard_normal(4000).astype(np.float32)
    assert lsd(x, x, sr=16000) == 0.0


# --- napadi/registar.py ---

def test_registar_ima_39_jedinstvenih_napada():
    assert len(REGISTAR) == 39
    assert len({n.id for n in REGISTAR}) == 39


def test_registar_po_id_pronalazi_poznat_napad():
    n = po_id("no_attack")
    assert n.kategorija == "kontrola"


def test_registar_svaki_deepmark_napad_ima_modul_i_klasu():
    for n in REGISTAR:
        if n.api_tip in ("deepmark_attack", "deepmark_engine"):
            assert n.deepmark_modul and n.deepmark_klasa, f"{n.id} nema deepmark_modul/deepmark_klasa"


def test_registar_custom_napadi_nemaju_deepmark_modul():
    for n in REGISTAR:
        if n.api_tip == "custom":
            assert n.deepmark_modul is None
