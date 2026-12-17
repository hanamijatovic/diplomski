"""Konfiguracije obima (korak 20 iz uputstva): pilot / standard / full.

Svaka konfiguracija SAMO definise KOJI klipovi/metode/napadi se koriste -
ne pokrece nikakvu obradu. proceni_obim() racuna broj poslova iz STVARNO
dostupnih klipova (citanjem priprema.csv), ne iz pretpostavljenih brojeva.

Procena vremena koristi SAMO prethodno stvarno izmerene vrednosti
(config.PROSECNO_VREME_SEC_PO_METODI - izmereno u pilotu prethodne sesije,
dokumentovano u README.md) - NIKAD se ne racuna iz razlike vremenskih
oznaka CSV redova (eksplicitna zabrana) niti se izmera sada (zabranjeno
izvrsavanje). Ako nema merenja za neku metodu, procena za nju ostaje
"nepoznato" umesto izmisljenog broja.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from typing import Optional

import config

# --- Standard napadi (8, po uputstvu odeljak 20) - podskup napadi/registar.py id-jeva ---
NAPADI_STANDARD = [
    "mp3_q3",            # MP3
    "lowpass_default",   # low-pass
    "highpass_default",  # high-pass
    "gaussian_noise_20db",  # Gaussian noise
    "pitch_shift_100c",  # pitch shift
    "time_stretch_rate0_8",  # time stretch
    "crop_beginning_10",  # crop
    "resampling_down2",  # resampling
]

# Pilot napadi iz main.py (no_attack + MP3 + lowpass + beli sum + crop) -
# videti main.py PILOT_NAPADI (ovde ponovljeno radi samostalnosti modula,
# main.py uvozi odavde da izbegnemo dupliranje).
NAPADI_PILOT = ["no_attack", "mp3_q3", "lowpass_default", "gaussian_noise_20db", "crop_beginning_10"]


@dataclass
class ProcenaObima:
    naziv_konfiguracije: str
    broj_klipova: int
    broj_varijanti: int
    broj_metoda: int
    broj_napada: int
    broj_poruka: int
    broj_ugradnji: int = 0
    broj_oznacenih_napadnutih: int = 0
    broj_cistih_kontrola: int = 0
    broj_detekcija: int = 0
    procenjeno_vreme_sec: Optional[float] = None
    procena_nepouzdana_za: list = field(default_factory=list)

    def ispisi(self) -> str:
        linije = [
            f"=== Procena obima: {self.naziv_konfiguracije} ===",
            f"  klipova(varijanti)={self.broj_klipova}, metoda={self.broj_metoda}, "
            f"napada={self.broj_napada}, poruka={self.broj_poruka}",
            f"  broj ugradnji (embed): {self.broj_ugradnji}",
            f"  broj oznacenih+napadnutih primera: {self.broj_oznacenih_napadnutih}",
            f"  broj cistih kontrola (sa napadom): {self.broj_cistih_kontrola}",
            f"  broj detekcija ukupno (bez napada + posle napada): {self.broj_detekcija}",
        ]
        if self.procenjeno_vreme_sec is None:
            linije.append("  procenjeno vreme: NIJE MOGUCE POUZDANO PROCENITI (nema merenja za sve metode)")
        else:
            sati = self.procenjeno_vreme_sec / 3600
            linije.append(f"  gruba procena vremena: ~{self.procenjeno_vreme_sec:.0f}s (~{sati:.1f}h)")
        if self.procena_nepouzdana_za:
            linije.append(f"  NAPOMENA: procena vremena ne pokriva metode: {self.procena_nepouzdana_za} "
                           f"(nema prethodnog merenja - videti config.PROSECNO_VREME_SEC_PO_METODI)")
        return "\n".join(linije)


def _broj_dostupnih_varijanti(klipovi_filter: Optional[set[str]]) -> int:
    if not config.TABELA_PRIPREMA.exists():
        return 0
    with open(config.TABELA_PRIPREMA, "r", newline="", encoding="utf-8") as f:
        redovi = [r for r in csv.DictReader(f) if r.get("status") == "ok"]
    if klipovi_filter is not None:
        redovi = [r for r in redovi if r["clip_id"] in klipovi_filter]
    return len(redovi)


def proceni_obim(
    naziv_konfiguracije: str,
    klipovi_filter: Optional[set[str]],
    metode: list[str],
    napadi: list[str],
    poruka_brojevi: Optional[list[int]] = None,
) -> ProcenaObima:
    poruka_brojevi = poruka_brojevi or [0]
    broj_varijanti = _broj_dostupnih_varijanti(klipovi_filter)
    broj_metoda = len(metode)
    broj_napada = len(napadi)
    broj_poruka = len(poruka_brojevi)

    broj_ugradnji = broj_varijanti * broj_metoda * broj_poruka
    # Svaki ugradjeni primer se napadne svakim napadom (i njegova cista
    # kontrola) - 2 slucaja (oznaceni/cist) po (ugradnja x napad).
    broj_oznacenih_napadnutih = broj_ugradnji * broj_napada
    broj_cistih_kontrola = broj_ugradnji * broj_napada
    # Detekcije: bez napada (2 po ugradnji: oznaceni+cist) + posle napada
    # (2 po ugradnji x napad).
    broj_detekcija = (broj_ugradnji * 2) + (broj_oznacenih_napadnutih + broj_cistih_kontrola)

    ukupno_vreme = 0.0
    nepouzdano_za = []
    for metoda in metode:
        prosek = config.PROSECNO_VREME_SEC_PO_METODI.get(metoda)
        broj_slucajeva_za_metodu = (broj_varijanti * broj_poruka) * (1 + 2 * broj_napada)  # embed + (napad+detekcija)x2
        if prosek is None:
            nepouzdano_za.append(metoda)
            continue
        ukupno_vreme += prosek * broj_slucajeva_za_metodu

    return ProcenaObima(
        naziv_konfiguracije=naziv_konfiguracije,
        broj_klipova=broj_varijanti, broj_varijanti=broj_varijanti,
        broj_metoda=broj_metoda, broj_napada=broj_napada, broj_poruka=broj_poruka,
        broj_ugradnji=broj_ugradnji,
        broj_oznacenih_napadnutih=broj_oznacenih_napadnutih,
        broj_cistih_kontrola=broj_cistih_kontrola,
        broj_detekcija=broj_detekcija,
        procenjeno_vreme_sec=None if nepouzdano_za else ukupno_vreme,
        procena_nepouzdana_za=nepouzdano_za,
    )
