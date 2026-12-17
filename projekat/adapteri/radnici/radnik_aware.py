"""Radnik proces za AWARE - pokrece se u envs/aware/.venv.

Stvarno testirano na pravom pripremljenom govornom klipu: embed_watermark +
detect_watermark daju prob=0.9999 i tacno dekodiranu 20-bitnu poruku
(BER=0.0).

Poznato ogranicenje (iz uputstva i iz koda u service/embed.py i
service/detect.py): AWARE koristi SilenceChecker pre ugradnje/detekcije i
ODBIJA signal bez govora ("doesn't contain any speech") - relevantno za
pevanje/muziku/zvuke okoline. Ovo se vraca kao status="odbijeno", ne kao
greska, i ne zaobilazi se automatski (spec: zaobilazenje VAD-a zahteva
eksplicitnu opciju zaobidji_vad, koja ovde JOS NIJE implementirana - ako
istrazivanje to zahteva, treba posebno dodati i jasno obeleziti rezultate).

Napomena o embed-u: spec trazi da se embed NE radi pod torch.no_grad() ako
koristi optimizaciju sa gradijentima. AWAREEmbedder.embed poziva se ovde bez
eksplicitnog no_grad wrappera da bi se izbegao rizik ometanja interne
optimizacije - ako AWARE internamente koristi gradient-based embedding po
uzorku, ovo mora ostati omoguceno.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from protokol import pokreni_petlju  # noqa: E402

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from aware.service import detect_watermark, embed_watermark  # noqa: E402
from aware.utils.models import load  # noqa: E402

OCEKIVANA_FREKVENCIJA = 16000
DUZINA_PORUKE_BITA = 20

_embedder = None
_detektor = None


def _ucitaj_modele():
    global _embedder, _detektor
    if _embedder is None or _detektor is None:
        _embedder, _detektor = load(name="AWARE")
    return _embedder, _detektor


def rukovalac(zahtev: dict) -> dict:
    akcija = zahtev["akcija"]

    if akcija == "info":
        return {
            "naziv": "AWARE",
            "verzija_ili_commit": "2.0.1",
            "ocekivana_frekvencija": OCEKIVANA_FREKVENCIJA,
            "ocekivani_kanali": 1,
            "duzina_poruke_bita": DUZINA_PORUKE_BITA,
            "podrzani_detekcioni_izlazi": ["dekodirana_poruka", "verovatnoca_prisustva"],
            "ogranicenja_trajanja": "SilenceChecker odbija signal bez prepoznatog govora",
        }

    if akcija == "embed":
        embedder, _ = _ucitaj_modele()
        signal, sr = sf.read(zahtev["ulazna_putanja"], dtype="float32")
        if sr != OCEKIVANA_FREKVENCIJA:
            return {"status": "odbijeno", "razlog": f"AWARE ocekuje {OCEKIVANA_FREKVENCIJA} Hz, dobijeno {sr} Hz"}
        if signal.ndim > 1:
            return {"status": "odbijeno", "razlog": "AWARE ocekuje mono signal"}

        poruka = np.array(zahtev["poruka_bita"], dtype=np.int32)
        if len(poruka) != DUZINA_PORUKE_BITA:
            return {"status": "odbijeno", "razlog": f"poruka mora imati {DUZINA_PORUKE_BITA} bitova"}

        try:
            oznaceno = embed_watermark(signal, sr, poruka, embedder)
        except ValueError as e:
            # Poznat, ocekivan slucaj: SilenceChecker odbija negovorni signal.
            return {"status": "odbijeno", "razlog": str(e)}

        sf.write(zahtev["izlazna_putanja"], oznaceno, sr)
        return {"status": "ok", "stvarna_referenca_putanja": zahtev["ulazna_putanja"]}

    if akcija == "detect":
        _, detektor = _ucitaj_modele()
        signal, sr = sf.read(zahtev["putanja"], dtype="float32")
        if sr != OCEKIVANA_FREKVENCIJA:
            return {"status": "odbijeno", "razlog": f"AWARE ocekuje {OCEKIVANA_FREKVENCIJA} Hz, dobijeno {sr} Hz"}
        if signal.ndim > 1:
            return {"status": "odbijeno", "razlog": "AWARE ocekuje mono signal"}

        try:
            dekodirano, prob = detect_watermark(signal, sr, detektor)
        except ValueError as e:
            return {"status": "odbijeno", "razlog": str(e)}

        return {
            "status": "ok",
            "dekodirana_poruka_bita": [int(b) for b in np.array(dekodirano).tolist()],
            "izvorni_skor": float(prob),
            "izvorna_odluka": bool(prob > 0.5),
        }

    raise ValueError(f"nepoznata akcija: {akcija}")


if __name__ == "__main__":
    pokreni_petlju(rukovalac)
