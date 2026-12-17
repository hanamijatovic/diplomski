"""Trening prediktivnog modela (dodatna faza - korak 9). NIJE pokrenuto u
ovoj sesiji (eksplicitna zabrana izvrsavanja treninga). Kod je napisan da
bude pozvan kasnije preko main.py (korak 9) ili direktno.

Koraci:
  1. izvoz/pripremi_skup.izvezi_skup(metoda) - ucita 9 osobina + BER_sistem
     po napadu iz vec postojecih CSV tabela.
  2. podeli_po_source_id - 70/15/15 train/val/test, cela grupa istog izvora
     u istom delu.
  3. Standardizacija SAMO na trening skupu (mean/std), primenjena na sva tri
     dela.
  4. MLP (ucenje/model.py) treniran sa Adam + MSE gubitkom (izlazi su vec
     sigmoid-ovani u [0,1], pa je direktna MSE/MAE na cilju ispravna -
     videti napomenu u model.py), rano zaustavljanje na validacionom MAE.
  5. Kontrolni modeli: prosecna vrednost iz treninga (konstanta po koloni)
     i Ridge regresija (zatvorena forma, bez sklearn zavisnosti - videti
     _ridge_fit).
  6. MAE i R2 po napadu na TEST skupu za sva tri modela; ako je cilj
     konstantan na test skupu, R2 = NaN ("nedefinisano"), ne 1.0 ili 0.0.
  7. Sacuva se: MLP state_dict, mean/std, redosled osobina, redosled
     izlaza (napadi), parametri pripreme (metoda, train/val/test velicine,
     seme podele), i "verzija skupa" (sha256 serijalizovanog spiska
     (collection_id,clip_id,variant_id,poruka_br) kljuceva koriscenih za
     trening - ako se skup kasnije promeni, ovaj otisak NECE odgovarati,
     sto ucenje/predikcija.py moze iskoristiti da upozori na neuskladjenost).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

import config
from izvoz.pripremi_skup import DEVET_OSOBINA, izvezi_skup, podeli_po_source_id


def _matrice(redovi: list[dict], napadi: list[str]) -> tuple[np.ndarray, np.ndarray]:
    X = np.array([[float(r[o]) for o in DEVET_OSOBINA] for r in redovi], dtype=np.float64)
    Y = np.array([[float(r[f"ber_sistem__{n}"]) for n in napadi] for r in redovi], dtype=np.float64)
    return X, Y


def _standardizuj(X_trening: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = X_trening.mean(axis=0)
    std = X_trening.std(axis=0)
    std = np.where(std < 1e-12, 1.0, std)  # izbegava deljenje nulom za konstantnu osobinu
    return mean, std


def _primeni_standardizaciju(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (X - mean) / std


def _ridge_fit(X: np.ndarray, Y: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """Zatvorena forma Ridge regresije (bez sklearn zavisnosti): dodaje
    kolonu jedinica za bias, regularizuje SVE koeficijente OSIM bias-a."""
    n, d = X.shape
    X1 = np.hstack([X, np.ones((n, 1))])
    A = X1.T @ X1 + alpha * np.eye(d + 1)
    A[d, d] -= alpha  # bias se ne regularizuje
    w = np.linalg.solve(A, X1.T @ Y)
    return w  # oblik (d+1, broj_izlaza)


def _ridge_predict(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    n = X.shape[0]
    X1 = np.hstack([X, np.ones((n, 1))])
    return X1 @ w


def _mae(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    return np.mean(np.abs(y_true - y_pred), axis=0)


def _r2(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """R2 po koloni; NaN (ne 0 ni 1) kad je cilj konstantan (ss_tot=0) -
    eksplicitan zahtev uputstva ("ako je cilj konstantan, R2 oznaci kao
    nedefinisan")."""
    ss_res = np.sum((y_true - y_pred) ** 2, axis=0)
    srednja = y_true.mean(axis=0)
    ss_tot = np.sum((y_true - srednja) ** 2, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = 1 - ss_res / ss_tot
    return np.where(ss_tot < 1e-12, np.nan, r2)


def _otisak_skupa(redovi: list[dict]) -> str:
    kljucevi = sorted(
        f"{r['collection_id']}|{r['clip_id']}|{r['variant_id']}|{r['poruka_br']}" for r in redovi
    )
    return hashlib.sha256("\n".join(kljucevi).encode("utf-8")).hexdigest()


@dataclass
class RezultatTreninga:
    metoda: str
    napadi: list[str]
    broj_trening: int
    broj_validacija: int
    broj_test: int
    mae_mlp: dict = field(default_factory=dict)
    r2_mlp: dict = field(default_factory=dict)
    mae_prosek: dict = field(default_factory=dict)
    r2_prosek: dict = field(default_factory=dict)
    mae_ridge: dict = field(default_factory=dict)
    r2_ridge: dict = field(default_factory=dict)
    putanja_modela: Optional[str] = None


def treniraj(
    metoda: str,
    napadi: Optional[list[str]] = None,
    max_epoha: int = 300,
    strpljenje_ranog_zaustavljanja: int = 20,
    lr: float = 1e-3,
    seme_podele: int = 42,
) -> RezultatTreninga:
    """NIJE pokrenuto u ovoj sesiji - napisano za kasnije izvrsavanje preko
    main.py koraka 9. Baca RuntimeError ako nema dovoljno podataka (umesto
    da trenira na premalom/praznom skupu i prikaze izmisljene rezultate."""
    import torch
    import torch.nn as nn

    from ucenje.model import PrediktorBerSistem

    skup = izvezi_skup(metoda, napadi=napadi)
    if len(skup.redovi) < 10:
        raise RuntimeError(
            f"Premalo redova ({len(skup.redovi)}) za trening modela za metodu '{metoda}' - "
            f"potrebno je prvo pokrenuti vise koraka 2/3/5 (ugradnja/kvalitet/robusnost) na vecem "
            f"skupu klipova. Ne treniramo na nedovoljnom uzorku (uputstvo: ne izmisljaj rezultat)."
        )

    trening_r, validacija_r, test_r = podeli_po_source_id(skup, seme=seme_podele)
    if not trening_r or not validacija_r or not test_r:
        raise RuntimeError(
            f"Podela po source_id za metodu '{metoda}' je dala prazan trening/validacija/test "
            f"skup ({len(trening_r)}/{len(validacija_r)}/{len(test_r)} redova) - potrebno je vise "
            f"nezavisnih izvora (source_id) pre nego sto podela ima smisla."
        )

    X_tr, Y_tr = _matrice(trening_r, skup.napadi)
    X_val, Y_val = _matrice(validacija_r, skup.napadi)
    X_te, Y_te = _matrice(test_r, skup.napadi)

    mean, std = _standardizuj(X_tr)
    X_tr_s = _primeni_standardizaciju(X_tr, mean, std)
    X_val_s = _primeni_standardizaciju(X_val, mean, std)
    X_te_s = _primeni_standardizaciju(X_te, mean, std)

    # --- MLP (torch, Adam + MSE, rano zaustavljanje na validacionom MAE) ---
    torch.manual_seed(seme_podele)
    model = PrediktorBerSistem(broj_ulaza=9, broj_izlaza=len(skup.napadi))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    gubitak_fn = nn.MSELoss()

    X_tr_t = torch.tensor(X_tr_s, dtype=torch.float32)
    Y_tr_t = torch.tensor(Y_tr, dtype=torch.float32)
    X_val_t = torch.tensor(X_val_s, dtype=torch.float32)
    Y_val_t = torch.tensor(Y_val, dtype=torch.float32)

    najbolji_val_mae = float("inf")
    najbolje_stanje = None
    bez_poboljsanja = 0

    for epoha in range(max_epoha):
        model.train()
        optimizer.zero_grad()
        predikcija = model(X_tr_t)
        gubitak = gubitak_fn(predikcija, Y_tr_t)
        gubitak.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_mae = torch.mean(torch.abs(model(X_val_t) - Y_val_t)).item()
        if val_mae < najbolji_val_mae - 1e-6:
            najbolji_val_mae = val_mae
            najbolje_stanje = {k: v.clone() for k, v in model.state_dict().items()}
            bez_poboljsanja = 0
        else:
            bez_poboljsanja += 1
            if bez_poboljsanja >= strpljenje_ranog_zaustavljanja:
                break

    if najbolje_stanje is not None:
        model.load_state_dict(najbolje_stanje)

    model.eval()
    with torch.no_grad():
        Y_pred_mlp = model(torch.tensor(X_te_s, dtype=torch.float32)).numpy()

    # --- Kontrola 1: prosecna ciljna vrednost iz treninga (konstanta) ---
    prosek_treninga = Y_tr.mean(axis=0, keepdims=True)
    Y_pred_prosek = np.repeat(prosek_treninga, len(test_r), axis=0)

    # --- Kontrola 2: Ridge regresija ---
    w_ridge = _ridge_fit(X_tr_s, Y_tr, alpha=1.0)
    Y_pred_ridge = _ridge_predict(X_te_s, w_ridge)

    rez = RezultatTreninga(
        metoda=metoda, napadi=skup.napadi,
        broj_trening=len(trening_r), broj_validacija=len(validacija_r), broj_test=len(test_r),
        mae_mlp=dict(zip(skup.napadi, _mae(Y_te, Y_pred_mlp).tolist())),
        r2_mlp=dict(zip(skup.napadi, _r2(Y_te, Y_pred_mlp).tolist())),
        mae_prosek=dict(zip(skup.napadi, _mae(Y_te, Y_pred_prosek).tolist())),
        r2_prosek=dict(zip(skup.napadi, _r2(Y_te, Y_pred_prosek).tolist())),
        mae_ridge=dict(zip(skup.napadi, _mae(Y_te, Y_pred_ridge).tolist())),
        r2_ridge=dict(zip(skup.napadi, _r2(Y_te, Y_pred_ridge).tolist())),
    )

    config.DIR_MODELI.mkdir(parents=True, exist_ok=True)
    putanja = config.DIR_MODELI / f"model_{metoda}.pt"
    torch.save({
        "metoda": metoda,
        "redosled_osobina": DEVET_OSOBINA,
        "redosled_izlaza": skup.napadi,
        "mean": mean.tolist(), "std": std.tolist(),
        "mlp_state_dict": model.state_dict(),
        "ridge_w": w_ridge.tolist(),
        "prosek_treninga": prosek_treninga.tolist(),
        "otisak_skupa": _otisak_skupa(skup.redovi),
        "seme_podele": seme_podele,
        "broj_trening": len(trening_r), "broj_validacija": len(validacija_r), "broj_test": len(test_r),
    }, putanja)
    rez.putanja_modela = str(putanja)

    return rez
