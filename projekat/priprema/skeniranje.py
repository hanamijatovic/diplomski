"""Korak 0 (deo 1): skeniranje kolekcija i izvodjenje metapodataka po klipu.

Izvodi collection_id, clip_id, dataset, source_id, trajanje, frekvenciju
uzorkovanja, broj kanala i sha256 otisak za svaki pronadjeni audio fajl,
bez izmene originala.
"""

from __future__ import annotations

import csv
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator, Optional

import soundfile as sf

from zajednicko.hashiranje import clip_id_iz_relativne_putanje, sha256_fajla


@dataclass
class MetapodaciKlipa:
    collection_id: str
    dataset: str
    clip_id: str
    source_id: str
    source_id_poznat: bool
    relativna_putanja: str
    originalna_putanja: str
    trajanje_sec: float
    sample_rate: int
    kanali: int
    sha256: str
    napomena: str = ""


# ---------------------------------------------------------------------------
# Pravila za source_id po poznatom javnom korpusu.
#
# Ova pravila NE izmisljaju identitet govornika/pesme/izvora - parsiraju
# vrednosti koje su vec deo standardnog, dokumentovanog imenovanja fajlova
# u javnim korpusima (isto kao citanje kolone iz catalog.csv, samo sto je
# ovde metapodatak ugradjen u ime fajla od strane autora korpusa):
#
#   ears         : EARS korpus - oznaka govornika je "p<broj>" posle prefiksa.
#   librispeech  : LibriSpeech - ime fajla je "reader-chapter-utterance";
#                  prvi broj (pre prve crtice) je identifikator citaoca.
#   fma          : Free Music Archive - numericki id numere.
#   fsd50k       : Freesound 50K - numericki id izvornog klipa sa Freesound-a.
#   musdb        : MUSDB18 - ime pesme (izvodjac - naslov); razliciti stemovi
#                  (bass/vocals/drums/...) iste pesme NISU nezavisni izvori
#                  jer poticu iz iste mesavine, pa se stem namerno izostavlja
#                  iz source_id.
#   choral       : LOCUS choral - dionica + broj pevaca (npr. alto1).
#   csd          : Children's Song Dataset - oznaka pesme (npr. en003a).
#   vocalset     : VocalSet - oznaka pevaca (npr. f1, m3).
#   demand       : DEMAND - lokacija snimanja; razliciti kanali (ch01, ch02,
#                  ...) iste lokacije su isti visemikrofonski snimak, pa se
#                  kanal namerno izostavlja iz source_id.
#   esc50        : ESC-50 - ime fajla je "<prefiks>_<fold>-<clipid>-<take>-
#                  <klasa>"; clipid je originalni Freesound izvor.
#
# Ako dataset nije prepoznat ili obrazac ne odgovara, source_id ostaje
# nepoznat i podrazumevano se izjednacava sa clip_id (svaki klip se tretira
# kao sopstveni, nezavisni izvor dok se ne dokaze suprotno) - ovo mora biti
# jasno zabelezeno preko source_id_poznat=False.
# ---------------------------------------------------------------------------

_PRAVILA = {
    "ears": re.compile(r"ears_(?P<izvor>p\d+)_"),
    "librispeech": re.compile(r"librispeech_(?P<izvor>\d+)-\d+-\d+_"),
    "fma": re.compile(r"fma_(?P<izvor>\d+)_o\d+$"),
    "fsd50k": re.compile(r"fsd50k_(?P<izvor>\d+)_o\d+$"),
    "musdb": re.compile(r"musdb_(?P<izvor>.+)_(?:bass|drums|vocals|other|mixture)_o\d+$"),
    "choral": re.compile(r"choral_locus_(?P<izvor>[a-zA-Z]+\d+)_o\d+$"),
    "csd": re.compile(r"csd_(?P<izvor>[a-zA-Z]+\d+[a-zA-Z]?)_o\d+$"),
    "vocalset": re.compile(r"vocalset_(?P<izvor>[a-zA-Z]\d+)_"),
    "demand": re.compile(r"demand_(?P<izvor>[A-Za-z0-9]+)_ch\d+_o\d+$"),
    "esc50": re.compile(r"esc50_[a-zA-Z_]+_(?P<izvor>\d+-\d+)-[A-Za-z]-\d+_o\d+$"),
}


def izvedi_source_id(dataset: str, ime_bez_ekstenzije: str) -> tuple[str, bool]:
    pravilo = _PRAVILA.get(dataset)
    if pravilo is not None:
        poklapanje = pravilo.search(ime_bez_ekstenzije)
        if poklapanje:
            return f"{dataset}:{poklapanje.group('izvor')}", True
    return ime_bez_ekstenzije, False


def pretpostavi_dataset(relativni_delovi: tuple[str, ...]) -> str:
    """Prvi nivo foldera unutar kolekcije (npr. speech/speech/ears/... -> 'ears').

    Kolekcije imaju poznato udvostrucenje imena foldera (audio_data/speech/speech/...),
    pa se taj prvi deo preskace ako se poklapa sa imenom kolekcije.
    """
    if not relativni_delovi:
        return "nepoznato"
    return relativni_delovi[0]


def ucitaj_catalog(kolekcija_root: Path) -> dict:
    """Ucitava catalog.csv ako postoji (kolona 'relativna_putanja' kao kljuc).

    Trenutno nijedna kolekcija nema catalog.csv - funkcija vraca prazan
    recnik u tom slucaju, bez greske, kako bi skeniranje moglo da nastavi
    sa izvodjenjem metapodataka iz imena foldera/fajlova.
    """
    putanja = kolekcija_root / "catalog.csv"
    if not putanja.exists():
        return {}
    with open(putanja, "r", newline="", encoding="utf-8") as f:
        citac = csv.DictReader(f)
        return {red["relativna_putanja"]: red for red in citac}


def skeniraj_kolekciju(collection_id: str, koren: Path, formati=(".wav", ".flac")) -> Iterator[MetapodaciKlipa]:
    if not koren.exists():
        raise FileNotFoundError(f"Kolekcija '{collection_id}' ne postoji na putanji {koren}")

    katalog = ucitaj_catalog(koren)

    vidjene_relativne_putanje = set()
    for put in sorted(koren.rglob("*")):
        if not put.is_file() or put.suffix.lower() not in formati:
            continue
        if put.name.lower() == "catalog.csv":
            continue

        relativna = put.relative_to(koren)
        relativna_str = str(relativna).replace("\\", "/")
        if relativna_str in vidjene_relativne_putanje:
            # Ne spajaj istoimene fajlove iz razlicitih foldera - ovo se ne
            # bi trebalo desiti jer rglob vraca jedinstvene putanje, ali
            # provera ostaje kao eksplicitna zastita.
            continue
        vidjene_relativne_putanje.add(relativna_str)

        delovi = relativna.parts[:-1]
        dataset = pretpostavi_dataset(delovi)
        ime_bez_ekstenzije = relativna.stem
        clip_id = clip_id_iz_relativne_putanje(relativna_str)
        source_id, source_poznat = izvedi_source_id(dataset, ime_bez_ekstenzije)

        try:
            info = sf.info(str(put))
            trajanje = info.frames / info.samplerate if info.samplerate else 0.0
            sample_rate = info.samplerate
            kanali = info.channels
            napomena = ""
        except Exception as e:  # pragma: no cover - neocekivano osteceni fajl
            trajanje, sample_rate, kanali = 0.0, 0, 0
            napomena = f"greska_citanja_zaglavlja: {e}"

        otisak = sha256_fajla(put)

        meta = MetapodaciKlipa(
            collection_id=collection_id,
            dataset=dataset,
            clip_id=clip_id,
            source_id=source_id,
            source_id_poznat=source_poznat,
            relativna_putanja=relativna_str,
            originalna_putanja=str(put),
            trajanje_sec=round(trajanje, 6),
            sample_rate=sample_rate,
            kanali=kanali,
            sha256=otisak,
            napomena=napomena,
        )

        if relativna_str in katalog:
            # Spoljni katalog ima prednost nad izvedenim vrednostima tamo gde
            # postoji - korisnik je eksplicitno dokumentovao izvor.
            red_kataloga = katalog[relativna_str]
            if red_kataloga.get("source_id"):
                meta.source_id = red_kataloga["source_id"]
                meta.source_id_poznat = True

        yield meta


ZAGLAVLJE_PRIPREMA = list(MetapodaciKlipa.__dataclass_fields__.keys())


def metapodaci_u_red(m: MetapodaciKlipa) -> dict:
    return asdict(m)
