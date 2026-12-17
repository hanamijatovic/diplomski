"""Zajednicka JSON-po-liniji petlja za sve radnik procese (jedan po metodi).

Svaki radnik cita JSON zahtev po liniji sa stdin, obradjuje ga pozivom
funkcije rukovalac(zahtev) -> dict (bez "id" polja - dodaje se automatski),
i pise JSON odgovor po liniji na stdout. Neuhvacene greske se pretvaraju u
{"ok": false, "greska": ..., "trag": ...} umesto da obore radnika, tako da
glavni klijent moze razlikovati "neuspesnu detekciju" od "greske programa".
"""

from __future__ import annotations

import json
import sys
import traceback
from typing import Callable


def pokreni_petlju(rukovalac: Callable[[dict], dict]) -> None:
    for linija in sys.stdin:
        linija = linija.strip()
        if not linija:
            continue
        try:
            zahtev = json.loads(linija)
        except json.JSONDecodeError:
            continue

        zahtev_id = zahtev.get("id")
        try:
            rezultat = rukovalac(zahtev)
            odgovor = {"id": zahtev_id, "ok": True, **rezultat}
        except Exception as e:  # namerno siroko - radnik ne sme da padne na jednom zahtevu
            odgovor = {
                "id": zahtev_id, "ok": False,
                "greska": f"{type(e).__name__}: {e}",
                "trag": traceback.format_exc(),
            }
        sys.stdout.write(json.dumps(odgovor) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    pass
