"""Korak 7: generisanje samostalnog HTML izvestaja (bez interneta - nema
CDN skriptova/fontova, grafikoni su ugradjeni kao base64 PNG).

Cita CSV tabele koje je korak 6 (analiza/pokreni.py) vec napravio i sve
originalne tabele (osobine/kvalitet/detekcija/robusnost), i slaze ih u
jedan HTML fajl sa osnovnim CSS stilom (bez spoljnih zavisnosti).
"""

from __future__ import annotations

import base64
import datetime as dt
from pathlib import Path
from typing import Optional

import pandas as pd

import config

CSS = """
body { font-family: Arial, Helvetica, sans-serif; margin: 2rem; color: #1a1a1a; }
h1 { color: #2c3e50; }
h2 { color: #34495e; border-bottom: 2px solid #ddd; padding-bottom: 4px; margin-top: 2.5rem; }
table { border-collapse: collapse; margin: 1rem 0; font-size: 0.85rem; }
th, td { border: 1px solid #ccc; padding: 4px 8px; text-align: right; }
th { background: #2c3e50; color: white; position: sticky; top: 0; }
td:first-child, th:first-child { text-align: left; }
.napomena { background: #fff8e1; border-left: 4px solid #f9a825; padding: 0.7rem 1rem; margin: 1rem 0; }
.ogranicenje { background: #ffebee; border-left: 4px solid #c62828; padding: 0.7rem 1rem; margin: 1rem 0; }
.tabela-wrap { max-height: 500px; overflow: auto; border: 1px solid #ddd; }
img { max-width: 100%; border: 1px solid #ddd; margin: 1rem 0; }
"""


def _ucitaj_csv(putanja: Path) -> Optional[pd.DataFrame]:
    if not putanja.exists():
        return None
    df = pd.read_csv(putanja)
    return None if df.empty else df


def _tabela_html(df: Optional[pd.DataFrame], naslov: str, maks_redova: int = 200) -> str:
    if df is None:
        return f"<h2>{naslov}</h2><p class='ogranicenje'>Tabela nije dostupna (korak koji je pravi jos nije pokrenut).</p>"
    napomena = ""
    if len(df) > maks_redova:
        napomena = f"<p><em>Prikazano prvih {maks_redova} od {len(df)} redova.</em></p>"
        df = df.head(maks_redova)
    return (
        f"<h2>{naslov}</h2>{napomena}"
        f"<div class='tabela-wrap'>{df.to_html(index=False, float_format=lambda x: f'{x:.4f}')}</div>"
    )


def _slika_base64(putanja: Path) -> str:
    if not putanja.exists():
        return "<p class='ogranicenje'>Grafikon nije dostupan.</p>"
    podaci = base64.b64encode(putanja.read_bytes()).decode("ascii")
    return f"<img src='data:image/png;base64,{podaci}' alt='{putanja.name}'/>"


def generisi_izvestaj(logger=None) -> Path:
    config.obezbedi_rezultate_foldere()

    def zapisi(poruka: str) -> None:
        if logger:
            logger.info(poruka)
        else:
            print(poruka)

    priprema = _ucitaj_csv(config.TABELA_PRIPREMA)
    osobine = _ucitaj_csv(config.TABELA_OSOBINE)
    kvalitet = _ucitaj_csv(config.TABELA_KVALITET)
    detekcija = _ucitaj_csv(config.TABELA_DETEKCIJA_BEZ_NAPADA)
    robusnost = _ucitaj_csv(config.TABELA_ROBUSNOST)

    t_kvalitet_metoda = _ucitaj_csv(config.DIR_TABELE / "analiza_kvalitet_po_metodi.csv")
    t_pesq_stoi = _ucitaj_csv(config.DIR_TABELE / "analiza_pesq_stoi_govor_vs_ostalo.csv")
    t_rms = _ucitaj_csv(config.DIR_TABELE / "analiza_rms_uticaj_na_kvalitet.csv")
    t_robusnost_metoda_napad = _ucitaj_csv(config.DIR_TABELE / "analiza_robusnost_po_metodi_napadu.csv")
    t_spektralno = _ucitaj_csv(config.DIR_TABELE / "analiza_spektralne_osobine_po_kolekciji.csv")
    t_korelacije = _ucitaj_csv(config.TABELA_KORELACIJE)

    broj_klipova = priprema["clip_id"].nunique() if priprema is not None else 0
    broj_varijanti_ok = int((priprema["status"] == "ok").sum()) if priprema is not None else 0

    delovi = [
        f"<!DOCTYPE html><html lang='sr'><head><meta charset='utf-8'>"
        f"<title>Diplomski eksperiment - izvestaj</title><style>{CSS}</style></head><body>",
        "<h1>Diplomski eksperiment: vodeni zigovi i energetske/spektralne osobine zvuka</h1>",
        f"<p>Generisano: {dt.datetime.now().isoformat(timespec='seconds')}</p>",
        "<div class='napomena'>Ovo je LOKALNI, samostalan HTML izvestaj (bez interneta, bez spoljnih "
        "skriptova). Grafikoni su ugradjeni kao base64 PNG slike.</div>",
        "<div class='ogranicenje'><strong>Obim podataka:</strong> rezultati u ovom izvestaju poticu "
        f"iz {broj_klipova} pripremljenih klipova ({broj_varijanti_ok} varijanti sa status=ok) - "
        "PILOT obim, NE puna kolekcija od 993 klipa. Vrednosti N su upisane uz svaku tabelu; "
        "korelacije NISU dokaz uzrocnosti, i RMS varijante/iseci istog izvora NISU nezavisni uzorci.</div>",

        "<h2>1. Kvalitet po metodi (korak 3)</h2>",
        _tabela_html(t_kvalitet_metoda, "Prosecne metrike kvaliteta po metodi"),
        _slika_base64(config.DIR_GRAFIKONI / "kvalitet_snr_po_metodi.png"),
        _tabela_html(t_pesq_stoi, "PESQ/STOI: govor naspram ostalih tipova sadrzaja "
                                  "(PESQ/STOI NISU pouzdani za ne-govor)"),
        _tabela_html(t_rms, "Uticaj RMS nivoa na kvalitet"),

        "<h2>2. Robusnost po metodi i napadu (korak 4-5)</h2>",
        _tabela_html(t_robusnost_metoda_napad, "BER_sistem / EMR / TPR / FPR po (metoda, napad)"),
        _slika_base64(config.DIR_GRAFIKONI / "robusnost_emr_po_napadu.png"),

        "<h2>3. Spektralne/energetske osobine po kolekciji (korak 1)</h2>",
        _tabela_html(t_spektralno, "Deskriptivna statistika osobina po kolekciji"),

        "<h2>4. Korelacije (Spearman, opisno - NE uzrocnost)</h2>",
        _tabela_html(t_korelacije, "Spearman korelacije osobina i ishoda kvaliteta/robusnosti"),

        "<h2>5. Sirove tabele (prvih redova)</h2>",
        _tabela_html(priprema, "priprema.csv", maks_redova=50),
        _tabela_html(osobine, "osobine.csv", maks_redova=50),
        _tabela_html(kvalitet, "kvalitet.csv", maks_redova=50),
        _tabela_html(detekcija, "detekcija_bez_napada.csv", maks_redova=50),
        _tabela_html(robusnost, "robusnost.csv", maks_redova=50),

        "</body></html>",
    ]

    putanja = config.DIR_IZVESTAJI / "izvestaj.html"
    putanja.parent.mkdir(parents=True, exist_ok=True)
    putanja.write_text("\n".join(delovi), encoding="utf-8")
    zapisi(f"[izvestaj] Sacuvano: {putanja}")
    return putanja
