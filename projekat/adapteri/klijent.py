"""Klijent koji pokrece i komunicira sa radnikom odredjene metode u njenom
posebnom virtuelnom okruzenju (envs/<metoda>/.venv/Scripts/python.exe).

Protokol: JSON poruka po liniji na stdin/stdout radnika.
Zahtev:  {"id": 1, "akcija": "info" | "embed" | "detect", ...parametri}
Odgovor: {"id": 1, "ok": true/false, ...rezultat ili "greska": "..."}

Radnik se pokrene jednom i obradjuje vise zahteva (model se ucitava samo
jednom). Ako radnik prestane da radi (crash), klijent gasi taj proces i
njegove potomke, belezi gresku i pokrece novi proces za sledeci posao -
ne ostavlja "zombi" procese posle izlaska iz programa (atexit handler).
"""

from __future__ import annotations

import atexit
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import config

_AKTIVNI_PROCESI: list[subprocess.Popen] = []


def _ugasi_sve_na_izlasku():
    for p in _AKTIVNI_PROCESI:
        if p.poll() is None:
            try:
                p.kill()
            except Exception:
                pass


atexit.register(_ugasi_sve_na_izlasku)


class GreskaRadnika(RuntimeError):
    pass


class KlijentRadnika:
    """Upravlja jednim dugotrajnim radnik-procesom za odredjenu metodu."""

    def __init__(self, metoda: str, timeout_sec: float = config.RADNIK_TIMEOUT_SEC):
        self.metoda = metoda
        self.timeout_sec = timeout_sec
        self._proces: Optional[subprocess.Popen] = None
        self._sledeci_id = 1
        self._lock = threading.Lock()

    def _python_putanja(self) -> Path:
        p = config.ENVS_ROOT / self.metoda / ".venv" / "Scripts" / "python.exe"
        if not p.exists():
            raise FileNotFoundError(
                f"Okruzenje za metodu '{self.metoda}' ne postoji na {p}. "
                f"Pokreni kreiranje okruzenja pre upotrebe adaptera."
            )
        return p

    def _radnik_skripta(self) -> Path:
        skripta = Path(__file__).resolve().parent / "radnici" / f"radnik_{self.metoda}.py"
        if not skripta.exists():
            raise FileNotFoundError(f"Radnik skripta ne postoji: {skripta}")
        return skripta

    def _pokreni(self) -> None:
        python = self._python_putanja()
        skripta = self._radnik_skripta()
        # Radnik se pokrece sa cwd=radnici/ (zbog relativnih uvoza nekih
        # metoda), ali i radnik_timbre.py i radnik_wmcodec.py (a sada i
        # radnik_deepmark.py) rade "import config" - koren projekta (gde
        # config.py zivi) MORA biti na PYTHONPATH, inace proces puca na
        # ModuleNotFoundError pre nego sto uopste stigne do prve poruke
        # (stvarno provereno - cwd=radnici/ ne stavlja koren projekta na
        # sys.path automatski).
        okruzenje = dict(os.environ)
        projekat_root = str(Path(__file__).resolve().parent.parent)
        postojeci_pythonpath = okruzenje.get("PYTHONPATH", "")
        okruzenje["PYTHONPATH"] = (
            projekat_root + os.pathsep + postojeci_pythonpath
            if postojeci_pythonpath else projekat_root
        )
        self._proces = subprocess.Popen(
            [str(python), str(skripta)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            cwd=str(skripta.parent),
            env=okruzenje,
        )
        _AKTIVNI_PROCESI.append(self._proces)

    def _obezbedi_proces(self) -> None:
        if self._proces is None or self._proces.poll() is not None:
            self._pokreni()

    def posalji(self, akcija: str, **parametri) -> dict:
        with self._lock:
            self._obezbedi_proces()
            zahtev_id = self._sledeci_id
            self._sledeci_id += 1
            zahtev = {"id": zahtev_id, "akcija": akcija, **parametri}

            assert self._proces is not None and self._proces.stdin is not None
            try:
                self._proces.stdin.write(json.dumps(zahtev) + "\n")
                self._proces.stdin.flush()
            except (BrokenPipeError, OSError) as e:
                self._ugasi_i_zabelezi(f"pokvaren cevovod pri slanju: {e}")
                raise GreskaRadnika(f"Radnik '{self.metoda}' je prestao da radi pre slanja zahteva.") from e

            rezultat = self._citaj_odgovor(zahtev_id)
            return rezultat

    def _citaj_odgovor(self, ocekivani_id: int) -> dict:
        assert self._proces is not None and self._proces.stdout is not None
        pocetak = time.monotonic()
        while True:
            preostalo = self.timeout_sec - (time.monotonic() - pocetak)
            if preostalo <= 0:
                self._ugasi_i_zabelezi("timeout")
                raise GreskaRadnika(f"Radnik '{self.metoda}' nije odgovorio u roku od {self.timeout_sec}s.")
            linija = self._proces.stdout.readline()
            if not linija:
                stderr_izlaz = ""
                if self._proces.stderr is not None:
                    stderr_izlaz = self._proces.stderr.read()
                self._ugasi_i_zabelezi(f"radnik zavrsio neocekivano. stderr: {stderr_izlaz[-2000:]}")
                raise GreskaRadnika(f"Radnik '{self.metoda}' je prestao da radi. stderr: {stderr_izlaz[-500:]}")
            try:
                odgovor = json.loads(linija)
            except json.JSONDecodeError:
                continue  # preskoci neocekivan stdout izlaz biblioteke (treba da ide u log, ne u protokol)
            if odgovor.get("id") == ocekivani_id:
                return odgovor

    def _ugasi_i_zabelezi(self, razlog: str) -> None:
        if self._proces is not None:
            if self._proces.poll() is None:
                try:
                    self._proces.kill()
                except Exception:
                    pass
            self._proces = None
        print(f"[klijent:{self.metoda}] radnik ugasen - {razlog}", file=sys.stderr)

    def zatvori(self) -> None:
        if self._proces is not None and self._proces.poll() is None:
            try:
                self._proces.stdin.close()  # type: ignore[union-attr]
                self._proces.wait(timeout=5)
            except Exception:
                self._proces.kill()
        self._proces = None
