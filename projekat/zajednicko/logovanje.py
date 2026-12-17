"""Podesavanje logovanja po pokretanju koraka.

Svaki poziv jednog koraka iz glavnog menija dobija svoj log fajl u
rezultati/logovi, uz zapis u konzolu. Ovo omogucava pregled grešaka posle
prekida dugog izvrsavanja (automatizovane_provere / README zahtev).
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path


def podesi_logovanje(naziv_koraka: str, log_folder: Path) -> logging.Logger:
    log_folder.mkdir(parents=True, exist_ok=True)
    vremenska_oznaka = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_putanja = log_folder / f"{naziv_koraka}_{vremenska_oznaka}.log"

    logger = logging.getLogger(naziv_koraka)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    fh = logging.FileHandler(log_putanja, encoding="utf-8")
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(formatter)
    logger.addHandler(sh)

    logger.info("Log fajl: %s", log_putanja)
    return logger
