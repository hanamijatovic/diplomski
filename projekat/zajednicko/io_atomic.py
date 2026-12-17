"""Atomski upis fajlova i bezbedno dodavanje redova u deljene CSV tabele.

Pravilo: svaki upis ide prvo u privremeni fajl u istom direktorijumu
(da bi os.replace bio atomska operacija u okviru istog fajl-sistema),
a tek onda se preko os.replace postavlja na konacno ime. Ovo stiti od
polovicno zapisanih fajlova ako se proces prekine usred upisa.
"""

from __future__ import annotations

import csv
import os
import tempfile
import time
from pathlib import Path
from typing import Iterable, Sequence


def atomic_write_bytes(putanja: Path, podaci: bytes) -> None:
    putanja.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_ime = tempfile.mkstemp(dir=str(putanja.parent), prefix=".tmp_", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(podaci)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_ime, putanja)
    finally:
        if os.path.exists(tmp_ime):
            os.remove(tmp_ime)


def atomic_write_text(putanja: Path, tekst: str, encoding: str = "utf-8") -> None:
    atomic_write_bytes(putanja, tekst.encode(encoding))


class FajlZakljucavanje:
    """Jednostavno medjuprocesno zakljucavanje preko ekskluzivnog kreiranja
    fajla (O_CREAT | O_EXCL), prenosivo izmedju Windows-a i Linux-a bez
    dodatnih paketa. Koristi se za zasticen upis u deljene CSV tabele kada
    vise radnika pise u isti fajl.
    """

    def __init__(self, ciljna_putanja: Path, timeout_sec: float = 30.0, korak_sec: float = 0.05):
        self.lock_putanja = ciljna_putanja.with_suffix(ciljna_putanja.suffix + ".lock")
        self.timeout_sec = timeout_sec
        self.korak_sec = korak_sec
        self._fd = None

    def __enter__(self):
        pocetak = time.monotonic()
        while True:
            try:
                self._fd = os.open(str(self.lock_putanja), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                return self
            except FileExistsError:
                if time.monotonic() - pocetak > self.timeout_sec:
                    raise TimeoutError(
                        f"Nije moguce dobiti zakljucavanje za {self.lock_putanja} "
                        f"u roku od {self.timeout_sec}s (mozda je ostao zaostao .lock fajl)."
                    )
                time.sleep(self.korak_sec)

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._fd is not None:
            os.close(self._fd)
        try:
            os.remove(self.lock_putanja)
        except FileNotFoundError:
            pass
        return False


def obezbedi_csv_zaglavlje(putanja: Path, zaglavlje: Sequence[str]) -> None:
    """Kreira CSV fajl sa zaglavljem ako ne postoji. Atomski (preko privremenog
    fajla), bezbedno za pozive iz vise procesa uz FajlZakljucavanje.

    Ako fajl VEC postoji, proverava da se njegovo stvarno zaglavlje poklapa
    sa ocekivanim - ako se kod promeni (nova/preimenovana/premestena kolona)
    posle prethodnog pokretanja, TIHO dodavanje redova sa novim rasporedom
    kolona bi neprimetno pokvarilo tabelu (DictWriter pise po poziciji iz
    'zaglavlje', ne po imenima iz postojece prve linije fajla). Ovo je
    direktna posledica pravila iz uputstva: "ako se promeni konfiguracija,
    stari rezultat ne sme biti automatski prihvacen" - ovde prosireno i na
    strukturu tabele, ne samo na pojedinacne redove.
    """
    if putanja.exists():
        with open(putanja, "r", newline="", encoding="utf-8") as f:
            citac = csv.reader(f)
            try:
                postojece_zaglavlje = next(citac)
            except StopIteration:
                postojece_zaglavlje = []
        if postojece_zaglavlje and postojece_zaglavlje != list(zaglavlje):
            raise ValueError(
                f"CSV zaglavlje u '{putanja}' ne odgovara ocekivanom (kod je verovatno promenjen "
                f"posle prethodnog pokretanja).\n  Postojece: {postojece_zaglavlje}\n  Ocekivano:  "
                f"{list(zaglavlje)}\nStari rezultati NISU obrisani niti tiho prihvaceni - rucno "
                f"odluci da li treba migrirati staru tabelu (dodati/preimenovati kolone) ili je "
                f"premestiti/preimenovati pre nastavka obrade."
            )
        return
    putanja.parent.mkdir(parents=True, exist_ok=True)
    with FajlZakljucavanje(putanja):
        if putanja.exists():
            return
        import io
        buf = io.StringIO()
        pisac = csv.writer(buf)
        pisac.writerow(zaglavlje)
        atomic_write_text(putanja, buf.getvalue())


def dodaj_csv_red(putanja: Path, zaglavlje: Sequence[str], red: dict) -> None:
    """Dodaje jedan red u CSV tabelu uz zakljucavanje. Red je recnik ciji
    kljucevi moraju biti podskup zaglavlja; nedostajuca polja se upisuju
    kao prazan string (ne kao 0), sto odgovara pravilu "ne upisuj nulu kada
    metrika nedostaje"."""
    obezbedi_csv_zaglavlje(putanja, zaglavlje)
    with FajlZakljucavanje(putanja):
        with open(putanja, "a", newline="", encoding="utf-8") as f:
            pisac = csv.DictWriter(f, fieldnames=list(zaglavlje), extrasaction="raise")
            vrednosti = {k: ("" if red.get(k) is None else red.get(k)) for k in zaglavlje}
            pisac.writerow(vrednosti)


def procitaj_postojece_kljuceve(putanja: Path, kljucne_kolone: Sequence[str]) -> set:
    """Cita postojecu CSV tabelu i vraca skup tuple-ova kljucnih kolona, radi
    preskakanja vec obradjenih stavki (nastavak rada nakon prekida)."""
    if not putanja.exists():
        return set()
    kljucevi = set()
    with open(putanja, "r", newline="", encoding="utf-8") as f:
        citac = csv.DictReader(f)
        for red in citac:
            kljucevi.add(tuple(red.get(k, "") for k in kljucne_kolone))
    return kljucevi
