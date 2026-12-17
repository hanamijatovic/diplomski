"""Korak 6: statisticka analiza i korelacije.

Cita sve dostupne CSV tabele (osobine.csv, kvalitet.csv,
detekcija_bez_napada.csv, robusnost.csv) i pravi:
  - sazetak kvaliteta po metodi (SNR/SI-SNR/LSD/PESQ/STOI..., sa N);
  - sazetak robusnosti po metodi i napadu (BER_sistem, tacan oporavak/EMR,
    TPR iz "oznaceni" slucaja, FPR iz "cist" slucaja, sa N);
  - uticaj RMS nivoa na kvalitet;
  - deskriptivnu statistiku spektralnih osobina (centroid/fluks/flatness/
    crest) i raspodele energije po opsezima, po kolekciji;
  - Spearman korelacije izmedju odabranih osobina i ishoda kvaliteta/
    robusnosti, SA NAPOMENOM o grupisanju (RMS varijante i isecci istog
    source_id NISU nezavisni uzorci - videti kolonu "napomena_nezavisnost").

Svaka tabela ukljucuje broj validnih redova (N) koriscenih za svako
poredjenje - eksplicitan zahtev uputstva. Korelacija se NIGDE ne tumaci kao
dokaz uzrocnosti (samo opisna mera povezanosti).

Namerno NE pokrece nikakav prediktivni model (faza 10, van obima ove sesije).
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # bez GUI - samo cuvanje PNG fajlova, bez interneta/displeja
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import config

NAPOMENA_NEZAVISNOST = (
    "RMS varijante istog clip_id i isecci istog source_id NISU nezavisni "
    "uzorci - N u ovoj tabeli je broj REDOVA, ne broj nezavisnih izvora. "
    "Korelacija NIJE dokaz uzrocnosti."
)


def _ucitaj_csv(putanja: Path) -> Optional[pd.DataFrame]:
    if not putanja.exists():
        return None
    df = pd.read_csv(putanja)
    if df.empty:
        return None
    return df


def _sacuvaj_tabelu(df: pd.DataFrame, putanja: Path) -> None:
    putanja.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(putanja, index=False)


def _broj_izvora_nezavisnih(df: pd.DataFrame) -> int:
    if "source_id" in df.columns:
        return df["source_id"].nunique()
    return df["clip_id"].nunique() if "clip_id" in df.columns else len(df)


def analiza_kvaliteta_po_metodi(kvalitet: pd.DataFrame) -> pd.DataFrame:
    ok = kvalitet[kvalitet["status"] == "ok"].copy()
    kolone = ["snr_db", "si_snr_db", "snr_izjednaceni_nivo_db", "promena_amplitude_db",
              "lsd_db", "pesq", "stoi", "estoi"]
    agregati = {k: ["mean", "std", "count"] for k in kolone}
    sazetak = ok.groupby("metoda").agg(agregati)
    sazetak.columns = ["_".join(c) for c in sazetak.columns]
    sazetak["n_redova"] = ok.groupby("metoda").size()
    sazetak["n_izvora"] = ok.groupby("metoda").apply(_broj_izvora_nezavisnih, include_groups=False)
    return sazetak.reset_index()


def analiza_kvaliteta_pesq_stoi_govor_vs_ostalo(kvalitet: pd.DataFrame) -> pd.DataFrame:
    ok = kvalitet[kvalitet["status"] == "ok"].copy()
    sazetak = ok.groupby(["metoda", "pouzdano_pesq_stoi"]).agg(
        pesq_mean=("pesq", "mean"), stoi_mean=("stoi", "mean"), n=("pesq", "count"),
    ).reset_index()
    sazetak["napomena"] = sazetak["pouzdano_pesq_stoi"].map({
        True: "govor - PESQ/STOI validirani/pouzdani",
        False: "NIJE govor (muzika/pevanje/okolina) - PESQ/STOI NISU pouzdana ocena kvaliteta, samo informativno",
    })
    return sazetak


def analiza_rms_uticaj(kvalitet: pd.DataFrame) -> pd.DataFrame:
    ok = kvalitet[kvalitet["status"] == "ok"].copy()
    sazetak = ok.groupby(["metoda", "variant_id"]).agg(
        snr_mean=("snr_db", "mean"), snr_std=("snr_db", "std"),
        lsd_mean=("lsd_db", "mean"), n=("snr_db", "count"),
    ).reset_index()
    return sazetak


def analiza_robusnost_po_metodi_napadu(robusnost: pd.DataFrame) -> pd.DataFrame:
    ok = robusnost[robusnost["status"] == "ok"].copy()
    redovi = []
    for (metoda, napad_id), grupa in ok.groupby(["metoda", "napad_id"]):
        oznaceni = grupa[grupa["slucaj"] == "oznaceni"]
        cist = grupa[grupa["slucaj"] == "cist"]

        def _stopa(podskup: pd.DataFrame, kolona: str) -> Optional[float]:
            vrednosti = podskup[kolona].dropna()
            if len(vrednosti) == 0:
                return None
            # kolone su string "True"/"False" posle citanja iz CSV-a
            return float((vrednosti.astype(str) == "True").mean())

        redovi.append({
            "metoda": metoda, "napad_id": napad_id,
            "napad_naziv": grupa["napad_naziv"].iloc[0], "napad_kategorija": grupa["napad_kategorija"].iloc[0],
            "ber_sistem_mean_oznaceni": oznaceni["ber_sistem"].mean() if len(oznaceni) else None,
            "emr_oznaceni": _stopa(oznaceni, "tacan_oporavak"),
            "n_oznaceni": len(oznaceni),
            "ber_sistem_mean_cist": cist["ber_sistem"].mean() if len(cist) else None,
            "n_cist": len(cist),
            "tpr_izvorna_odluka": _stopa(oznaceni[oznaceni["ima_izvornu_odluku"].astype(str) == "True"],
                                          "izvorna_odluka") if len(oznaceni) else None,
            "fpr_izvorna_odluka": _stopa(cist[cist["ima_izvornu_odluku"].astype(str) == "True"],
                                         "izvorna_odluka") if len(cist) else None,
            "tpr_kodn": _stopa(oznaceni, "odluka_kodn"),
            "fpr_kodn": _stopa(cist, "odluka_kodn"),
        })
    return pd.DataFrame(redovi)


def analiza_spektralnih_osobina(osobine: pd.DataFrame) -> pd.DataFrame:
    kolone = ["centroid_hz", "spectral_flux", "spectral_flatness", "crest_db",
              "energy_low", "energy_mid", "energy_high", "silence_pct"]
    agregati = {k: ["mean", "std", "median"] for k in kolone}
    sazetak = osobine.groupby("collection_id").agg(agregati)
    sazetak.columns = ["_".join(c) for c in sazetak.columns]
    sazetak["n"] = osobine.groupby("collection_id").size()
    return sazetak.reset_index()


def analiza_korelacije(osobine: pd.DataFrame, kvalitet: pd.DataFrame, robusnost: pd.DataFrame) -> pd.DataFrame:
    """Spearman korelacija izmedju spektralnih osobina (osobine.csv) i
    ishoda (SNR iz kvalitet.csv; BER_sistem iz robusnost.csv - samo
    'oznaceni' slucaj, da bi poredjenje bilo per-clip kvalitet watermarka)."""
    kljuc = ["collection_id", "clip_id", "variant_id"]
    redovi = []

    if kvalitet is not None:
        spojeno = kvalitet[kvalitet["status"] == "ok"].merge(osobine, on=kljuc, suffixes=("", "_osob"))
        for osob_kol in ["silence_pct", "crest_db", "centroid_hz", "spectral_flux", "spectral_flatness"]:
            for ishod_kol in ["snr_db", "lsd_db"]:
                a = spojeno[osob_kol].astype(float)
                b = spojeno[ishod_kol].astype(float)
                validno = a.notna() & b.notna()
                if validno.sum() < 5:
                    continue
                rho, p = spearmanr(a[validno], b[validno])
                redovi.append({
                    "osobina": osob_kol, "ishod": ishod_kol, "spearman_rho": rho, "p_vrednost": p,
                    "n": int(validno.sum()), "n_izvora": spojeno.loc[validno, "source_id"].nunique()
                    if "source_id" in spojeno.columns else None,
                    "napomena_nezavisnost": NAPOMENA_NEZAVISNOST,
                })

    if robusnost is not None:
        rob_oznaceni = robusnost[(robusnost["status"] == "ok") & (robusnost["slucaj"] == "oznaceni")]
        spojeno = rob_oznaceni.merge(osobine, on=kljuc, suffixes=("", "_osob"))
        for osob_kol in ["silence_pct", "crest_db", "centroid_hz", "spectral_flux", "spectral_flatness"]:
            a = spojeno[osob_kol].astype(float)
            b = spojeno["ber_sistem"].astype(float)
            validno = a.notna() & b.notna()
            if validno.sum() < 5:
                continue
            rho, p = spearmanr(a[validno], b[validno])
            redovi.append({
                "osobina": osob_kol, "ishod": "ber_sistem (posle napada)", "spearman_rho": rho, "p_vrednost": p,
                "n": int(validno.sum()), "n_izvora": spojeno.loc[validno, "source_id"].nunique()
                if "source_id" in spojeno.columns else None,
                "napomena_nezavisnost": NAPOMENA_NEZAVISNOST,
            })

    return pd.DataFrame(redovi)


def _grafikon_kvalitet_po_metodi(sazetak: pd.DataFrame, putanja: Path) -> None:
    if sazetak.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(sazetak["metoda"], sazetak["snr_db_mean"], yerr=sazetak["snr_db_std"].fillna(0), capsize=4)
    ax.set_ylabel("SNR (dB)")
    ax.set_title("Prosecan SNR po metodi (sa std. devijacijom)")
    fig.tight_layout()
    fig.savefig(putanja, dpi=120)
    plt.close(fig)


def _grafikon_robusnost_po_napadu(sazetak: pd.DataFrame, putanja: Path) -> None:
    if sazetak.empty:
        return
    piv = sazetak.pivot_table(index="napad_id", columns="metoda", values="emr_oznaceni")
    fig, ax = plt.subplots(figsize=(9, 5))
    piv.plot(kind="bar", ax=ax)
    ax.set_ylabel("EMR (udeo tacno vracene poruke)")
    ax.set_title("Tacan oporavak poruke (EMR) po napadu i metodi")
    fig.tight_layout()
    fig.savefig(putanja, dpi=120)
    plt.close(fig)


def pokreni_analizu(logger=None) -> dict:
    config.obezbedi_rezultate_foldere()

    def zapisi(poruka: str) -> None:
        if logger:
            logger.info(poruka)
        else:
            print(poruka)

    osobine = _ucitaj_csv(config.TABELA_OSOBINE)
    kvalitet = _ucitaj_csv(config.TABELA_KVALITET)
    detekcija = _ucitaj_csv(config.TABELA_DETEKCIJA_BEZ_NAPADA)
    robusnost = _ucitaj_csv(config.TABELA_ROBUSNOST)

    rezultati = {}

    if kvalitet is not None:
        t1 = analiza_kvaliteta_po_metodi(kvalitet)
        _sacuvaj_tabelu(t1, config.DIR_TABELE / "analiza_kvalitet_po_metodi.csv")
        rezultati["kvalitet_po_metodi_n_redova"] = int(t1["n_redova"].sum()) if len(t1) else 0
        _grafikon_kvalitet_po_metodi(t1, config.DIR_GRAFIKONI / "kvalitet_snr_po_metodi.png")

        t2 = analiza_kvaliteta_pesq_stoi_govor_vs_ostalo(kvalitet)
        _sacuvaj_tabelu(t2, config.DIR_TABELE / "analiza_pesq_stoi_govor_vs_ostalo.csv")

        t3 = analiza_rms_uticaj(kvalitet)
        _sacuvaj_tabelu(t3, config.DIR_TABELE / "analiza_rms_uticaj_na_kvalitet.csv")
        zapisi(f"[analiza] kvalitet: {len(t1)} metoda, {rezultati['kvalitet_po_metodi_n_redova']} redova")
    else:
        zapisi("[analiza] kvalitet.csv nedostaje ili je prazan - preskoceno (pokreni korak 3 prvo).")

    if robusnost is not None:
        t4 = analiza_robusnost_po_metodi_napadu(robusnost)
        _sacuvaj_tabelu(t4, config.DIR_TABELE / "analiza_robusnost_po_metodi_napadu.csv")
        rezultati["robusnost_kombinacija"] = len(t4)
        _grafikon_robusnost_po_napadu(t4, config.DIR_GRAFIKONI / "robusnost_emr_po_napadu.png")
        zapisi(f"[analiza] robusnost: {len(t4)} (metoda,napad) kombinacija")
    else:
        zapisi("[analiza] robusnost.csv nedostaje ili je prazan - preskoceno (pokreni korak 5 prvo).")

    if osobine is not None:
        t5 = analiza_spektralnih_osobina(osobine)
        _sacuvaj_tabelu(t5, config.DIR_TABELE / "analiza_spektralne_osobine_po_kolekciji.csv")
        zapisi(f"[analiza] spektralne osobine: {len(t5)} kolekcija, N ukupno={osobine.shape[0]}")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t6 = analiza_korelacije(osobine, kvalitet, robusnost)
        _sacuvaj_tabelu(t6, config.TABELA_KORELACIJE)
        rezultati["broj_korelacija"] = len(t6)
        zapisi(f"[analiza] korelacije: {len(t6)} parova osobina/ishod izracunato (Spearman)")
    else:
        zapisi("[analiza] osobine.csv nedostaje - preskoceno (pokreni korak 1 prvo).")

    zapisi(f"[analiza] Zavrseno: {rezultati}")
    return rezultati
