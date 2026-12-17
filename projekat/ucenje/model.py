"""MLP arhitektura za predikciju BER_sistem iz 9 osobina zvuka (dodatna
faza - korak 9). 9 -> 64 -> 64 -> broj_izlaza, ReLU aktivacije, Dropout(0.1)
posle svakog skrivenog sloja (standardna regularizacija za ovako mali ulaz).

Koristi torch (vec dostupan u baznom okruzenju - videti
requirements-obrada.txt / globalni interpreter koji main.py koristi; NE
zahteva envs/<metoda>/.venv, jer ovo NIJE radnik vodenog ziga).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class PrediktorBerSistem(nn.Module):
    def __init__(self, broj_ulaza: int = 9, broj_izlaza: int = 1, skriveni: int = 64, dropout: float = 0.1):
        super().__init__()
        self.mreza = nn.Sequential(
            nn.Linear(broj_ulaza, skriveni),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(skriveni, skriveni),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(skriveni, broj_izlaza),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # BER_sistem je u [0, 1] - izlazni sloj daje logite; sigmoid se
        # primenjuje OVDE (ne u gubitku), pa funkcija gubitka pri treningu
        # mora koristiti ove vec-sigmoidovane izlaze (MSE/MAE direktno na
        # [0,1] cilju), NE BCEWithLogitsLoss na logitima - ako se kasnije
        # pokaze da je BCEWithLogitsLoss(logiti, cilj) + sigmoid() SAMO pri
        # predikciji numericki stabilniji izbor, lako se zameni ovde, ali
        # tada train.py MORA da prestane da zove sigmoid na izlazu modela
        # pre racunanja gubitka (da ne bi doslo do duple primene).
        return torch.sigmoid(self.mreza(x))
