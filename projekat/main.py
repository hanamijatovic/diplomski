"""Glavni meni diplomskog eksperimenta.

Pokretanje:
    cd projekat
    python main.py

Standardni redosled rada: 0 -> 1 -> 2 -> 3 -> 4 -> 5 -> 6 -> 7
Koraci 8, 9 i 10 su DODATNA faza (izvoz skupa za ucenje / prediktivni
model) - kod je napisan i POVEZAN sa menijem (izvoz/, ucenje/), ali
NAMERNO NIJE pokrenut/treniran u ovoj sesiji (staticka revizija - izvrsavanje
je eksplicitno iskljuceno iz obima). Koraci 9-10 ce ispisati jasnu gresku
ako pozovu trening na premalom skupu (videti ucenje/trening.py) - ne
izmisljaju rezultat.

STATUS (videti README.md za detalje):
  0  Priprema audio snimaka             - RADI
  1  Merenje osobina zvuka               - RADI
  2  Ugradnja vodenih zigova             - RADI (5 adaptera, pilot proveren)
  3  Merenje kvaliteta posle ugradnje    - RADI
  4  Detekcija bez napada                - RADI
  5  Primena napada i merenje robusnosti - RADI (39 registrovanih napada, DeepMark + custom)
  6  Statisticka analiza i korelacije    - RADI (na onome sto je stvarno izmereno)
  7  Generisanje HTML izvestaja          - RADI
  8  Izvoz skupa za ucenje               - POVEZANO (dodatna faza, nije pokrenuto izvrsavanjem)
  9  Treniranje prediktivnog modela      - POVEZANO (dodatna faza, nije pokrenuto izvrsavanjem)
  10 Predikcija na novom audio fajlu     - POVEZANO (dodatna faza, nije pokrenuto izvrsavanjem)
  11 Izlaz
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
from zajednicko.logovanje import podesi_logovanje

MENI_STAVKE = [
    (0, "Priprema audio snimaka"),
    (1, "Merenje osobina zvuka"),
    (2, "Ugradnja vodenih zigova"),
    (3, "Merenje kvaliteta posle ugradnje"),
    (4, "Detekcija bez napada"),
    (5, "Primena napada i merenje robusnosti"),
    (6, "Statisticka analiza i korelacije"),
    (7, "Generisanje HTML izvestaja"),
    (8, "Izvoz skupa za ucenje (dodatna faza)"),
    (9, "Treniranje prediktivnog modela (dodatna faza)"),
    (10, "Predikcija na novom audio fajlu (dodatna faza)"),
    (11, "Izlaz"),
]

NIJE_IMPLEMENTIRANO = {}

METODE_SVE = ("aware", "audioseal", "wavmark", "timbre", "wmcodec")

# Pilot skup iz ove sesije (2 govorna + 2 muzicka + 2 pevacka + 2
# ambijentalna klipa, bez clippinga na base/rms_m30/rms_m20).
PILOT_KLIPOVI = {
    "environment__demand__ambient__demand_PSTATION_ch01_o165000",
    "environment__demand__ambient__demand_PSTATION_ch02_o35000",
    "music__fma__electronic__fma_013668_o25002",
    "music__fma__electronic__fma_017588_o12865",
    "singing__choral__alto__choral_locus_alto1_o82266",
    "singing__choral__alto__choral_locus_alto1_o97266",
    "speech__ears__emotion__ears_p001_emo_amusement_freeform_o10376",
    "speech__ears__emotion__ears_p001_emo_amusement_freeform_o376",
}

# Napadi koriscenih u pilotu i standard/full presetima - videti
# analiza/obim.py (NAPADI_PILOT, NAPADI_STANDARD) za jedinstven izvor
# istine; napadi/registar.py ima svih 39 registrovanih.


def ispisi_meni() -> None:
    print("\n=== Diplomski eksperiment: watermarking i osobine zvuka ===")
    for broj, naziv in MENI_STAVKE:
        oznaka = " (nije implementirano)" if broj in NIJE_IMPLEMENTIRANO else ""
        print(f"  {broj:2d}. {naziv}{oznaka}")


def _izaberi_kolekcije() -> list[str]:
    print(f"Dostupne kolekcije: {', '.join(config.SADRZAJ_TIPOVI)} (ili 'sve')")
    izbor = input("Izaberi kolekciju/e (zarezom odvojeno, Enter = sve): ").strip()
    if not izbor or izbor.lower() == "sve":
        return list(config.SADRZAJ_TIPOVI)
    izabrane = [i.strip() for i in izbor.split(",") if i.strip() in config.SADRZAJ_TIPOVI]
    return izabrane or list(config.SADRZAJ_TIPOVI)


def _unesi_ogranicenje() -> int | None:
    odgovor = input("Ogranici broj klipova po kolekciji (Enter = bez ogranicenja, npr. pilot=2): ").strip()
    if not odgovor:
        return None
    try:
        return int(odgovor)
    except ValueError:
        print("Nije ceo broj - ignorisano, bez ogranicenja.")
        return None


def pokreni_korak_0() -> None:
    from priprema.pokreni import pripremi_kolekciju

    logger = podesi_logovanje("korak0_priprema", config.DIR_LOGOVI)
    kolekcije = _izaberi_kolekcije()
    ogranicenje = _unesi_ogranicenje()
    ukupno = {"obradjeno": 0, "preskoceno": 0, "odbijeno": 0, "greska": 0}
    for kolekcija in kolekcije:
        brojaci = pripremi_kolekciju(kolekcija, logger=logger, ogranicenje_broja_klipova=ogranicenje)
        for k, v in brojaci.items():
            ukupno[k] += v
    logger.info("Ukupno (sve izabrane kolekcije): %s", ukupno)


def pokreni_korak_1() -> None:
    from osobine.pokreni import izmeri_osobine

    logger = podesi_logovanje("korak1_osobine", config.DIR_LOGOVI)
    ogranicenje = _unesi_ogranicenje()
    izmeri_osobine(logger=logger, ogranicenje=ogranicenje)


def _izaberi_klipove_za_ugradnju() -> set[str] | None:
    """Koraci 2-5 rade na STVARNIM audio fajlovima preko 5 sporih
    watermarking radnika (i DeepMark radnika za napade) - NIKAD ne pokrece
    celu kolekciju (993 klipa) bez eksplicitne potvrde korisnika (uputstvo).
    """
    print("Izbor klipova za ugradnju/kvalitet/detekciju/napade:")
    print("  1. Pilot skup (8 klipova: 2 govor + 2 muzika + 2 pevanje + 2 okolina)")
    print("  2. Rucni spisak clip_id vrednosti")
    print("  3. SVI pripremljeni klipovi (moze biti sporo - trazi potvrdu)")
    izbor = input("Izbor [1]: ").strip() or "1"
    if izbor == "1":
        return set(PILOT_KLIPOVI)
    if izbor == "2":
        sirovo = input("clip_id vrednosti odvojene zarezom: ").strip()
        klipovi = {c.strip() for c in sirovo.split(",") if c.strip()}
        return klipovi or set(PILOT_KLIPOVI)
    if izbor == "3":
        potvrda = input(
            "Ovo moze pokrenuti obradu SVIH pripremljenih klipova (sporo, vise sati). "
            "Upisi tacno 'DA' za potvrdu, bilo sta drugo otkazuje: "
        ).strip()
        if potvrda != "DA":
            print("Otkazano - koristi se pilot skup.")
            return set(PILOT_KLIPOVI)
        return None  # None = bez filtera (sve)
    print("Nepoznat izbor - koristi se pilot skup.")
    return set(PILOT_KLIPOVI)


def _izaberi_metode() -> list[str]:
    print(f"Dostupne metode: {', '.join(METODE_SVE)} (ili 'sve')")
    izbor = input("Izaberi metode (zarezom odvojeno, Enter = sve): ").strip()
    if not izbor or izbor.lower() == "sve":
        return list(METODE_SVE)
    izabrane = [m.strip() for m in izbor.split(",") if m.strip() in METODE_SVE]
    return izabrane or list(METODE_SVE)


def pokreni_korak_2() -> None:
    from analiza.obim import proceni_obim
    from analiza.potpunost import potpunost_ugradnje
    from ugradnja.pokreni import pokreni_ugradnju

    logger = podesi_logovanje("korak2_ugradnja", config.DIR_LOGOVI)
    klipovi = _izaberi_klipove_za_ugradnju()
    metode = _izaberi_metode()

    izvestaj = potpunost_ugradnje(klipovi_filter=klipovi, metode=metode)
    print(izvestaj.ispisi())
    procena = proceni_obim("izabrano (korak 2)", klipovi, metode, napadi=[])
    print(f"Procenjeno ugradnji za pokretanje: {procena.broj_ugradnji}")

    rezultat = pokreni_ugradnju(klipovi_filter=klipovi, metode=metode, logger=logger)
    print(f"Zavrseno: {rezultat}")


def pokreni_korak_3() -> None:
    from kvalitet.pokreni import izmeri_kvalitet

    logger = podesi_logovanje("korak3_kvalitet", config.DIR_LOGOVI)
    klipovi = _izaberi_klipove_za_ugradnju()
    rezultat = izmeri_kvalitet(klipovi_filter=klipovi, logger=logger)
    print(f"Zavrseno: {rezultat}")


def pokreni_korak_4() -> None:
    from robusnost.bez_napada import pokreni_detekciju_bez_napada

    logger = podesi_logovanje("korak4_detekcija_bez_napada", config.DIR_LOGOVI)
    klipovi = _izaberi_klipove_za_ugradnju()
    metode = _izaberi_metode()
    rezultat = pokreni_detekciju_bez_napada(klipovi_filter=klipovi, metode=metode, logger=logger)
    print(f"Zavrseno: {rezultat}")


def pokreni_korak_5() -> None:
    from analiza.obim import NAPADI_PILOT, NAPADI_STANDARD, proceni_obim
    from analiza.potpunost import potpunost_robusnost
    from napadi.registar import svi as svi_napadi
    from robusnost.sa_napadima import pokreni_robusnost

    logger = podesi_logovanje("korak5_robusnost", config.DIR_LOGOVI)
    klipovi = _izaberi_klipove_za_ugradnju()
    metode = _izaberi_metode()

    print(f"Registrovano {len(svi_napadi())} napada (napadi/registar.py).")
    print("Konfiguracije obima: 'pilot' (5 napada), 'standard' (8 napada), 'full' (svih 39),")
    izbor = input("ili spisak id vrednosti odvojen zarezom [pilot]: ").strip() or "pilot"
    if izbor.lower() == "pilot":
        napad_id_filter = NAPADI_PILOT
    elif izbor.lower() == "standard":
        napad_id_filter = NAPADI_STANDARD
    elif izbor.lower() == "full":
        napad_id_filter = None
    else:
        napad_id_filter = [i.strip() for i in izbor.split(",") if i.strip()]

    napadi_za_procenu = napad_id_filter if napad_id_filter is not None else [n.id for n in svi_napadi()]
    izvestaj = potpunost_robusnost(klipovi_filter=klipovi, metode=metode, napad_id_filter=napad_id_filter)
    print(izvestaj.ispisi())
    procena = proceni_obim(izbor, klipovi, metode, napadi=napadi_za_procenu)
    print(procena.ispisi())

    if izbor.lower() == "full":
        potvrda = input(
            "'full' konfiguracija moze trajati veoma dugo (videti procenu iznad). "
            "Upisi tacno 'DA' za potvrdu, bilo sta drugo otkazuje: "
        ).strip()
        if potvrda != "DA":
            print("Otkazano.")
            return

    rezultat = pokreni_robusnost(
        klipovi_filter=klipovi, metode=metode, napad_id_filter=napad_id_filter, logger=logger,
    )
    print(f"Zavrseno: {rezultat}")


def pokreni_korak_6() -> None:
    from analiza.pokreni import pokreni_analizu

    logger = podesi_logovanje("korak6_analiza", config.DIR_LOGOVI)
    pokreni_analizu(logger=logger)


def pokreni_korak_7() -> None:
    from izvestaj.pokreni import generisi_izvestaj

    logger = podesi_logovanje("korak7_izvestaj", config.DIR_LOGOVI)
    putanja = generisi_izvestaj(logger=logger)
    print(f"Izvestaj sacuvan: {putanja}")


def pokreni_korak_8() -> None:
    """Izvoz skupa za ucenje (dodatna faza) - samo spaja vec postojece
    osobine.csv/robusnost.csv, ne pokrece nikakav novi eksperiment."""
    from izvoz.pripremi_skup import izvezi_skup

    metoda = (input(f"Metoda [{'/'.join(METODE_SVE)}]: ").strip() or "aware")
    if metoda not in METODE_SVE:
        print(f"Nepoznata metoda '{metoda}'.")
        return
    try:
        skup = izvezi_skup(metoda)
    except (FileNotFoundError, ValueError) as e:
        print(f"Izvoz nije uspeo: {e}")
        return
    if not skup.redovi:
        print(f"Nema nijednog kompletnog reda za izvoz (metoda={metoda}) - "
              f"potrebno je prvo imati rezultate kvaliteta/robusnosti za tu metodu.")
        return
    config.DIR_MODELI.mkdir(parents=True, exist_ok=True)
    putanja = config.DIR_MODELI / f"skup_za_ucenje_{metoda}.csv"
    skup.sacuvaj_csv(putanja)
    print(f"Izvezeno {len(skup.redovi)} redova ({len(skup.napadi)} napada) u {putanja}")


def pokreni_korak_9() -> None:
    """Treniranje prediktivnog modela (dodatna faza). Baca jasnu gresku
    (ne izmisljava rezultat) ako nema dovoljno podataka - videti
    ucenje/trening.py."""
    from ucenje.trening import treniraj

    metoda = (input(f"Metoda [{'/'.join(METODE_SVE)}]: ").strip() or "aware")
    if metoda not in METODE_SVE:
        print(f"Nepoznata metoda '{metoda}'.")
        return
    try:
        rezultat = treniraj(metoda)
    except RuntimeError as e:
        print(f"Trening nije mogao da se izvrsi: {e}")
        return
    print(f"Model sacuvan: {rezultat.putanja_modela}")
    print(f"MAE (MLP) po napadu: {rezultat.mae_mlp}")
    print(f"R2 (MLP) po napadu: {rezultat.r2_mlp}")
    print(f"MAE (prosek-kontrola): {rezultat.mae_prosek}")
    print(f"MAE (ridge-kontrola): {rezultat.mae_ridge}")


def pokreni_korak_10() -> None:
    """Predikcija za NOVI audio fajl (dodatna faza) - BEZ automatske
    ugradnje/napada; stvarna provera je posebna, eksplicitna opcija."""
    from ucenje.predikcija import predvidi_iz_fajla, stvarna_provera_ugradnjom

    metoda = (input(f"Metoda [{'/'.join(METODE_SVE)}]: ").strip() or "aware")
    putanja_audio = input("Puna putanja do novog audio fajla (WAV/FLAC): ").strip()
    if metoda not in METODE_SVE or not putanja_audio:
        print("Neispravan unos.")
        return
    try:
        rezultat = predvidi_iz_fajla(metoda, putanja_audio)
    except FileNotFoundError as e:
        print(f"Predikcija nije mogla da se izvrsi: {e}")
        return
    print(f"Osobine: {rezultat['osobine']}")
    if rezultat["upozorenja"]:
        print(f"Upozorenja: {rezultat['upozorenja']}")
    print(f"Predikcije (BER_sistem po napadu): {rezultat['predikcije']}")

    izbor = input(
        "Dodatno pokreni STVARNU proveru (ugradnja + jedan napad + detekcija) na ovom fajlu? [ne]: "
    ).strip().lower()
    if izbor in ("da", "d", "yes", "y"):
        napad_id = input("Koji napad_id (videti napadi/registar.py) [no_attack]: ").strip() or "no_attack"
        stvarno = stvarna_provera_ugradnjom(metoda, putanja_audio, napad_id)
        print(f"Stvarna provera: {stvarno}")


def pokreni_neimplementirano(broj: int) -> None:
    print(f"\nKorak {broj} jos nije implementiran.")
    print(f"Razlog/zavisnost: {NIJE_IMPLEMENTIRANO[broj]}")
    print("Videti README.md za detalje o redosledu implementacije.")


def main() -> None:
    config.proveri_putanje(verbose=False)
    config.obezbedi_rezultate_foldere()

    while True:
        ispisi_meni()
        izbor = input("\nIzaberi stavku menija: ").strip()
        if not izbor.isdigit():
            print("Unesi broj od 0 do 11.")
            continue
        broj = int(izbor)

        if broj == 11:
            print("Izlaz.")
            return
        elif broj == 0:
            pokreni_korak_0()
        elif broj == 1:
            pokreni_korak_1()
        elif broj == 2:
            pokreni_korak_2()
        elif broj == 3:
            pokreni_korak_3()
        elif broj == 4:
            pokreni_korak_4()
        elif broj == 5:
            pokreni_korak_5()
        elif broj == 6:
            pokreni_korak_6()
        elif broj == 7:
            pokreni_korak_7()
        elif broj == 8:
            pokreni_korak_8()
        elif broj == 9:
            pokreni_korak_9()
        elif broj == 10:
            pokreni_korak_10()
        elif broj in NIJE_IMPLEMENTIRANO:
            pokreni_neimplementirano(broj)
        else:
            print("Nepoznata stavka menija.")



if __name__ == "__main__":
    main()
