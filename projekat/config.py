"""Centralna konfiguracija diplomskog eksperimenta.

Sve putanje se izvode iz __file__, preko pathlib, tako da projekat radi
nezavisno od toga gde je direktorijum ``diplomski`` fizicki smesten na disku.
Korenski direktorijum ``diplomski`` je roditelj foldera ``projekat`` (ovog
foldera). Ako je stvarna struktura drugacija, putanja se moze preklopiti
promenljivom okruzenja DIPLOMSKI_ROOT, bez izmene ovog fajla.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# Koren projekta i radnog direktorijuma
# ---------------------------------------------------------------------------

PROJEKAT_ROOT = Path(__file__).resolve().parent

_env_override = os.environ.get("DIPLOMSKI_ROOT")
DIPLOMSKI_ROOT = Path(_env_override).resolve() if _env_override else PROJEKAT_ROOT.parent

AUDIO_DATA_ROOT = DIPLOMSKI_ROOT / "audio_data"

# Repozitorijumi vodenih zigova (klonirani kao zasebni git repozitorijumi;
# njihov sadrzaj se ne menja).
REPO_AWARE = DIPLOMSKI_ROOT / "aware"
REPO_AUDIOSEAL = DIPLOMSKI_ROOT / "audioseal"
REPO_WAVMARK = DIPLOMSKI_ROOT / "wavmark"
REPO_TIMBRE = DIPLOMSKI_ROOT / "TimbreWatermarking"
REPO_WMCODEC = DIPLOMSKI_ROOT / "WMCodec"

# DeepMark benchmark napada (opciono kloniran; moze se koristiti i preko
# "pip install deepmarkpy @ git+..." bez lokalnog klona - videti napadi/registar.py)
REPO_DEEPMARK = DIPLOMSKI_ROOT / "deepmarkpy-benchmark"

# Virtuelna okruzenja po metodi/komponenti (pravi se tek kada faza 4/6 to
# zahteva; ne pretpostavljamo da vec postoje).
ENVS_ROOT = DIPLOMSKI_ROOT / "envs"

# ---------------------------------------------------------------------------
# Kolekcije audio sadrzaja
# ---------------------------------------------------------------------------

# Stvaran uvid (decembar 2026) pokazuje da svaka kategorija ima jedan nivo
# udvostrucenog imena foldera, npr. audio_data/speech/speech/ears/...
# Zato skeniranje mora biti rekurzivno, a ne pretpostavljati fiksnu dubinu.
SADRZAJ_TIPOVI = ("speech", "singing", "music", "environment")

KOLEKCIJE = {naziv: AUDIO_DATA_ROOT / naziv for naziv in SADRZAJ_TIPOVI}

PODRZANI_FORMATI = (".wav", ".flac")

# Opcioni katalog metapodataka po kolekciji (collection_id/catalog.csv).
# Ako fajl ne postoji, metapodaci koji se iz njega citaju ostaju nepoznati -
# ne izmisljamo ih.
def catalog_path(collection_id: str) -> Path:
    return KOLEKCIJE[collection_id] / "catalog.csv"


# ---------------------------------------------------------------------------
# Priprema signala
# ---------------------------------------------------------------------------

# Stvarna provera audio_data (993 fajla, decembar 2026) pokazala je da su SVI
# klipovi tacno 5.0 sekundi. Predlozenih 10 sekundi iz uputstva nije izvodljivo
# ni za jedan fajl u trenutnoj kolekciji, pa se glavni eksperiment vodi na
# fiksnom trajanju od 5 sekundi. Ako se kolekcija kasnije promeni i pojave se
# duzi snimci, ova vrednost se moze podici na 10.0 bez izmene ostatka koda.
FIKSNO_TRAJANJE_SEC = 5.0

# Zajednicka frekvencija uzorkovanja za poredjenje svih pet metoda.
ZAJEDNICKA_FREKVENCIJA = 16000

# Izvorne frekvencije pojedinacnih metoda (za odvojeni eksperiment sa izvornim
# opsegom, videti METODOLOGIJA / KORAK 0 u uputstvu). Popunjeno na osnovu
# stvarnih konfiguracionih fajlova repozitorijuma (WMCodec/config.json:
# "sampling_rate": 24000; AWARE/AudioSeal/WavMark dokumentacija: 16 kHz).
# Timbre koristi frekvenciju iz watermarking_model/config/process.yaml - ne
# pretpostavljati vrednost dok se taj fajl ne ucita u adapteru (faza 4).
IZVORNE_FREKVENCIJE = {
    "aware": 16000,
    "audioseal": 16000,
    "wavmark": 16000,
    "timbre": None,  # citati iz config/process.yaml pri inicijalizaciji adaptera
    "wmcodec": 24000,
}

# ---------------------------------------------------------------------------
# RMS eksperiment
# ---------------------------------------------------------------------------

RMS_VARIJANTE = {
    "base": None,       # originalni nivo pripremljenog signala, bez izmene
    "rms_m30": -30.0,   # dBFS
    "rms_m20": -20.0,
    "rms_m10": -10.0,
}

# Dozvoljena vrsna amplituda pre nego sto se varijanta oznaci kao "clipping"
# (apsolutna vrednost uzorka float32, posle normalizacije signala u [-1, 1]).
PEAK_CLIP_PRAG = 1.0

# ---------------------------------------------------------------------------
# Merenje osobina (korak 1)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SpektralniParametri:
    sample_rate: int = 16000
    frame_length: int = 512
    hop_length: int = 256
    n_fft: int = 512
    window: str = "hann"


OSOBINE_PARAMETRI = SpektralniParametri()

ENERGETSKI_OPSEZI = {
    "low": (0.0, 500.0),
    "mid": (500.0, 4000.0),
    "high": (4000.0, 8000.0),
}

# threshold_dbfs = max(max_frame_rms_dbfs - 40, -70)
TISINA_RELATIVNI_OFSET_DB = 40.0
TISINA_APSOLUTNI_POD_DB = -70.0

DEVET_OSNOVNIH_OSOBINA = (
    "rms_dbfs",
    "silence_pct",
    "energy_low",
    "energy_mid",
    "energy_high",
    "centroid_hz",
    "spectral_flux",
    "spectral_flatness",
    "crest_db",
)

# ---------------------------------------------------------------------------
# Radnici / paralelizam
# ---------------------------------------------------------------------------

BROJ_RADNIKA = max(1, (os.cpu_count() or 2) - 1)
RADNIK_TIMEOUT_SEC = 120

# Ogranicenje broja CPU niti po radnik-procesu (torch.set_num_threads).
# PODRAZUMEVANO None = ne diraj torch podrazumevano ponasanje (koristi sve
# jezgra). Namerno se NE postavlja automatski na BROJ_RADNIKA ili slicno -
# uputstvo trazi da korisnik PRVO proveri potrosnju CPU/memorije pre
# povecanja paralelizacije; menjanje ove vrednosti je njegova odluka.
OGRANICENJE_NITI_PO_RADNIKU: int | None = None

# WavMark detekcija je u pilotu izmerena kao najskuplji korak (~43s po
# slucaju - videti README, odeljak o WavMark usporenju). Staticka provera
# izvornog koda (wavmark/src/wavmark/utils/wm_decode_util.py,
# extract_watermark_v3_batch) pokazuje da `batch_size` NE menja koje se
# pozicije (sliding-window pomeraji) proveravaju niti kako se rezultat
# agregira - total_detect_points se racuna NEZAVISNO od batch_size, samo se
# batch_size koristi za grupisanje istih pozicija u vece/manje forward-pass
# pozive modela. Povecanje batch_size je zato CISTO-performansna
# optimizacija bez promene znacenja rezultata (ista pokrivenost prozora,
# ista agregacija). Podrazumevana vrednost u wavmark biblioteci je 10;
# ovde se podize na 40 (4x vece grupe -> manje, vece pozive modela).
# NIJE izmereno izvrsavanjem u ovoj sesiji (zabranjeno) - ocekivani efekat
# je izveden iskljucivo iz staticke analize algoritma.
WAVMARK_DECODE_BATCH_SIZE = 40

# Prethodno STVARNO izmereno (prethodna sesija, pilot sa 8 klipova, pre
# WAVMARK_DECODE_BATCH_SIZE optimizacije) prosecno vreme po "slucaju"
# (napad+detekcija ili samo detekcija) iz README.md - koristi se SAMO za
# grubu procenu obima (analiza/obim.py), NIKAD se ne izracunava iznova iz
# razlike vremenskih oznaka CSV redova niti se meri sada. Posle
# WAVMARK_DECODE_BATCH_SIZE promene, stvarno vreme za WavMark ce verovatno
# biti NIZE od ovde navedenog (konzervativna/gornja procena).
PROSECNO_VREME_SEC_PO_METODI: dict[str, float] = {
    "aware": 0.04,
    "audioseal": 0.24,
    "timbre": 3.0,
    "wmcodec": 3.0,
    "wavmark": 43.0,
}

# ---------------------------------------------------------------------------
# ViSQOL (korak 3 - kvalitet)
# ---------------------------------------------------------------------------
#
# ISPRAVKA (ova sesija, staticka revizija): raniji izvestaj je tvrdio da je
# ViSQOL "nemoguce" bez Bazel/C++ build-a. Zvanicna dokumentacija
# (github.com/google/visqol, master/README.md, master/jax/README.md)
# pokazuje DRUGI, mnogo jednostavniji put: "visqol-jax" je cist
# Python+JAX port (bez TensorFlow/TFLite/libsvm/Bazel/C++), instalira se
# preko pip-a iz git repozitorijuma:
#
#   pip install "git+https://github.com/google/visqol.git#subdirectory=jax"
#
# NIJE instaliran u ovoj sesiji (eksplicitna zabrana instalacije paketa).
# kvalitet/metrike.py pokusava da ga uveze; ako nije instaliran, vraca
# jasan status "nije instaliran" (ne nulu, ne izmisljenu vrednost).
#
# Alternativno (ako korisnik kasnije izgradi zvanicni C++ visqol binarni
# fajl, npr. preko Bazel-a na Linux/WSL i prebaci izvrsni fajl ovde, ili
# na Windows-u prema "Windows Build Instructions (Experimental)" iz
# istog README-a), VISQOL_CLI_PUTANJA moze pokazati na taj binarni fajl -
# kvalitet/metrike.py ga koristi preko subprocess-a sa zvanicnim flagovima
# (--reference_file/--degraded_file/--use_speech_mode/--results_csv).
#
# Nijedna od ove dve putanje nije pokrenuta/proverena izvrsavanjem u ovoj
# sesiji - samo kod koji ce ih koristiti AKO/KADA budu dostupne.

VISQOL_CLI_PUTANJA = os.environ.get("VISQOL_CLI_PUTANJA")  # npr. put do visqol.exe ili visqol-jax CLI-ja

VISQOL_SPEECH_SR = 16000
VISQOL_AUDIO_SR = 48000

VISQOL_JAX_PIP_KOMANDA = 'pip install "git+https://github.com/google/visqol.git#subdirectory=jax"'

# ---------------------------------------------------------------------------
# Rezultati
# ---------------------------------------------------------------------------

REZULTATI_ROOT = PROJEKAT_ROOT / "rezultati"
DIR_PRIPREMA = REZULTATI_ROOT / "priprema"
DIR_REFERENCE = REZULTATI_ROOT / "reference"
DIR_OZNACENI = REZULTATI_ROOT / "oznaceni"
DIR_NAPADNUTI = REZULTATI_ROOT / "napadnuti"
DIR_CISTE_KONTROLE = REZULTATI_ROOT / "ciste_kontrole"
DIR_TABELE = REZULTATI_ROOT / "tabele"
DIR_GRAFIKONI = REZULTATI_ROOT / "grafikoni"
DIR_IZVESTAJI = REZULTATI_ROOT / "izvestaji"
DIR_MODELI = REZULTATI_ROOT / "modeli"
DIR_LOGOVI = REZULTATI_ROOT / "logovi"

TABELA_PRIPREMA = DIR_TABELE / "priprema.csv"
TABELA_OSOBINE = DIR_TABELE / "osobine.csv"
TABELA_MANIFEST_UGRADNJE = DIR_TABELE / "manifest_ugradnje.csv"
TABELA_KVALITET = DIR_TABELE / "kvalitet.csv"
TABELA_DETEKCIJA_BEZ_NAPADA = DIR_TABELE / "detekcija_bez_napada.csv"
TABELA_ROBUSNOST = DIR_TABELE / "robusnost.csv"
TABELA_KVALITET_NAPADA = DIR_TABELE / "kvalitet_napada.csv"
TABELA_KORELACIJE = DIR_TABELE / "korelacije.csv"
TABELA_SAZETAK = DIR_TABELE / "sazetak.csv"


def obezbedi_rezultate_foldere() -> None:
    """Kreira sve podfoldere rezultata ako ne postoje (idempotentno)."""
    for d in (
        DIR_PRIPREMA, DIR_REFERENCE, DIR_OZNACENI, DIR_NAPADNUTI,
        DIR_CISTE_KONTROLE, DIR_TABELE, DIR_GRAFIKONI, DIR_IZVESTAJI,
        DIR_MODELI, DIR_LOGOVI,
    ):
        d.mkdir(parents=True, exist_ok=True)


def proveri_putanje(verbose: bool = True) -> dict:
    """Proverava da li ocekivane putanje stvarno postoje na disku.

    Vraca recnik sa statusom svake provere; ne baca izuzetak, jer
    pojedini delovi projekta (npr. pojedinacne metode) mogu biti
    nedostupni bez da to blokira ostatak alata.
    """
    status = {}
    status["diplomski_root"] = DIPLOMSKI_ROOT.exists()
    status["audio_data_root"] = AUDIO_DATA_ROOT.exists()
    for naziv, putanja in KOLEKCIJE.items():
        status[f"kolekcija:{naziv}"] = putanja.exists()
    for naziv, putanja in (
        ("aware", REPO_AWARE), ("audioseal", REPO_AUDIOSEAL),
        ("wavmark", REPO_WAVMARK), ("timbre", REPO_TIMBRE),
        ("wmcodec", REPO_WMCODEC), ("deepmark", REPO_DEEPMARK),
    ):
        status[f"repo:{naziv}"] = putanja.exists()
    if verbose:
        for kljuc, ok in status.items():
            oznaka = "OK" if ok else "NEDOSTAJE"
            print(f"[config] {kljuc}: {oznaka} ({ok})")
    return status


if __name__ == "__main__":
    proveri_putanje()
