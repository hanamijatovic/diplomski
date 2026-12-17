"""Zajednicki interfejs za adaptere pet watermarking metoda (faza 4).

Svaki adapter (AWARE, AudioSeal, WavMark, Timbre, WMCodec) implementira ovaj
interfejs. Stvarni radni kod zivi u posebnim okruzenjima (videti
adapteri/radnici/) jer svaka metoda zahteva svoju verziju torch-a/zavisnosti;
ovaj modul samo definise ugovor (contract) i zajednicke tipove podataka.

STATUS: interfejs je definisan, konkretne implementacije (aware.py,
audioseal.py, wavmark.py, timbre.py, wmcodec.py) JOS NISU napisane - cekaju
izradu posebnih okruzenja (envs/<metoda>/.venv), sto zahteva instalaciju
tesnih ML zavisnosti (torch i sl.) i preuzimanje tezina modela sa interneta.
To je namerno ostavljeno za eksplicitnu potvrdu korisnika pre izvrsavanja
(veliko preuzimanje/instalacija u deljenom okruzenju).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class InfoMetode:
    naziv: str
    verzija_ili_commit: str
    ocekivana_frekvencija: int
    ocekivani_kanali: int
    duzina_poruke_bita: int
    podrzani_detekcioni_izlazi: tuple[str, ...]
    ogranicenja_trajanja: str


@dataclass
class ZahtevUgradnje:
    ulazna_putanja: Path
    poruka_bita: list[int]
    izlazna_putanja: Path
    dodatni_parametri: dict


@dataclass
class RezultatUgradnje:
    izlazna_putanja: Path
    stvarna_referenca_putanja: Path  # tacna referenca koju je model stvarno dobio na ulazu
    status: str  # ok | odbijeno | greska
    razlog: str = ""


@dataclass
class ZahtevDetekcije:
    putanja: Path
    ocekivana_poruka_bita: Optional[list[int]]
    dodatni_parametri: dict


@dataclass
class RezultatDetekcije:
    dekodirana_poruka_bita: Optional[list[int]]
    izvorni_skor: Optional[float]
    izvorna_odluka: Optional[bool]
    status: str  # ok | odbijeno | greska
    razlog: str = ""


class AdapterMetode(ABC):
    @abstractmethod
    def info(self) -> InfoMetode: ...

    @abstractmethod
    def embed(self, zahtev: ZahtevUgradnje) -> RezultatUgradnje: ...

    @abstractmethod
    def detect(self, zahtev: ZahtevDetekcije) -> RezultatDetekcije: ...
