"""Predikcija BER_sistem za NOVI audio fajl, BEZ ugradnje ziga i BEZ napada
(dodatna faza - korak 10). Racuna 9 osobina na isti nacin kao osobine/
merenje.py (common pipeline: mono, 16 kHz), standardizuje istim mean/std
sacuvanim pri treningu, i primenjuje sacuvani MLP.

"Omoguci dodatnu stvarnu proveru... kada korisnik to posebno izabere" -
videti stvarna_provera_ugradnjom() - NIKAD se ne poziva automatski iz
predvidi_iz_fajla().
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

import config


def _ucitaj_model(metoda: str) -> dict:
    import torch

    putanja = config.DIR_MODELI / f"model_{metoda}.pt"
    if not putanja.exists():
        raise FileNotFoundError(
            f"Model za metodu '{metoda}' ne postoji na {putanja} - prvo pokreni korak 9 (trening)."
        )
    return torch.load(putanja, weights_only=False)


def _izracunaj_osobine_fajla(putanja_audio: str) -> dict:
    import soundfile as sf

    from osobine.merenje import izracunaj_osobine
    from zajednicko.audio_io import resample, u_mono

    signal, sr = sf.read(putanja_audio, dtype="float32")
    mono = u_mono(signal)
    if sr != config.ZAJEDNICKA_FREKVENCIJA:
        mono = resample(mono, sr, config.ZAJEDNICKA_FREKVENCIJA)
    osobine = izracunaj_osobine(mono, sample_rate=config.ZAJEDNICKA_FREKVENCIJA)
    return {
        "rms_dbfs": osobine.rms_dbfs, "silence_pct": osobine.silence_pct,
        "energy_low": osobine.energy_low, "energy_mid": osobine.energy_mid, "energy_high": osobine.energy_high,
        "centroid_hz": osobine.centroid_hz, "spectral_flux": osobine.spectral_flux,
        "spectral_flatness": osobine.spectral_flatness, "crest_db": osobine.crest_db,
    }


def predvidi_iz_fajla(metoda: str, putanja_audio: str) -> dict:
    """Vraca {"osobine": {...}, "predikcije": {napad_id: ber_sistem_predikcija, ...},
    "upozorenja": [...]}. Ako neka osobina nije definisana (npr. potpuno tih
    fajl), predikcija ostaje None uz upozorenje - ne izmisljamo ulaz za model."""
    import torch

    model_podaci = _ucitaj_model(metoda)
    osobine_dict = _izracunaj_osobine_fajla(putanja_audio)

    upozorenja = []
    redosled_osobina = model_podaci["redosled_osobina"]
    vrednosti = []
    for naziv in redosled_osobina:
        v = osobine_dict.get(naziv)
        if v is None:
            upozorenja.append(f"osobina '{naziv}' nije definisana za ovaj fajl (npr. tisina/prekratak signal)")
        vrednosti.append(v)

    if any(v is None for v in vrednosti):
        return {"osobine": osobine_dict, "predikcije": None, "upozorenja": upozorenja}

    mean = np.array(model_podaci["mean"], dtype=np.float64)
    std = np.array(model_podaci["std"], dtype=np.float64)
    x = (np.array(vrednosti, dtype=np.float64) - mean) / std

    from ucenje.model import PrediktorBerSistem

    model = PrediktorBerSistem(broj_ulaza=len(redosled_osobina), broj_izlaza=len(model_podaci["redosled_izlaza"]))
    model.load_state_dict(model_podaci["mlp_state_dict"])
    model.eval()
    with torch.no_grad():
        y = model(torch.tensor(x, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy()

    predikcije = dict(zip(model_podaci["redosled_izlaza"], y.tolist()))
    return {"osobine": osobine_dict, "predikcije": predikcije, "upozorenja": upozorenja}


def stvarna_provera_ugradnjom(
    metoda: str, putanja_audio: str, napad_id: str, poruka_br: int = 0,
) -> dict:
    """OPCIONA dodatna provera preko STVARNE ugradnje+napada+detekcije (ne
    samo predikcije iz osobina) - poziva se SAMO kad korisnik to eksplicitno
    zatrazi (main.py korak 10 pita posebno), NIKAD automatski unutar
    predvidi_iz_fajla(). Koristi iste gradjevne blokove kao koraci 2/5
    (KlijentRadnika, napadi/primeni.py) na JEDNOM fajlu van standardne
    kolekcije.
    """
    import tempfile

    from adapteri.klijent import KlijentRadnika
    from napadi.primeni import primeni_napad
    from ugradnja.poruke import generisi_poruku
    from zajednicko.mere import ber_sistem

    poruka_bita = generisi_poruku("eksterno", Path(putanja_audio).stem, metoda, poruka_br)
    klijent = KlijentRadnika(metoda)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            oznaceni_put = str(Path(tmp) / "oznaceni.wav")
            napadnuti_put = str(Path(tmp) / "napadnuti.wav")

            embed_rez = klijent.posalji("embed", ulazna_putanja=putanja_audio,
                                         poruka_bita=poruka_bita, izlazna_putanja=oznaceni_put)
            if embed_rez.get("status") != "ok":
                return {"status": embed_rez.get("status", "greska"), "razlog": embed_rez.get("razlog", "")}

            napad_rez = primeni_napad(napad_id, oznaceni_put, napadnuti_put)
            if napad_rez.get("status") != "ok":
                return {"status": "greska", "razlog": f"napad nije uspeo: {napad_rez.get('razlog', '')}"}

            detekcija = klijent.posalji("detect", putanja=napadnuti_put)
            dekodirano = detekcija.get("dekodirana_poruka_bita")
            return {
                "status": "ok",
                "poruka_bita": poruka_bita,
                "dekodirana_poruka_bita": dekodirano,
                "ber_sistem": ber_sistem(poruka_bita, dekodirano),
            }
    finally:
        klijent.zatvori()
