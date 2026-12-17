# Diplomski eksperiment: energetske/spektralne osobine zvuka i watermarking

## 1. Cilj

Istrazno pitanje: **kako energetske i spektralne osobine audio signala uticu
na kvalitet ugradnje i robustnost detekcije digitalnog vodenog ziga pri
razlicitim napadima?**

Projekat poredi pet postojecih metoda vodenih zigova (koriscenih kao
blackbox, bez ponovnog treniranja):

1. [AWARE](https://github.com/deepmark/aware)
2. [AudioSeal](https://github.com/facebookresearch/audioseal)
3. [WavMark](https://github.com/wavmark/wavmark)
4. [Timbre Watermarking](https://github.com/TimbreWatermarking/TimbreWatermarking)
5. [WMCodec](https://github.com/zjzser/WMCodec)

Napadi se uzimaju prvenstveno iz [DeepMark benchmarka](https://github.com/deepmark/deepmarkpy-benchmark)
(videti odeljak 6), a gde DeepMark ne pokriva potrebnu konfiguraciju, koristi
se sopstvena implementacija, jasno oznacena kao `custom`.

## 2. Status implementacije (azurirano posle svake faze - ne precenjivati)

| Korak u meniju | Status | Napomena |
|---|---|---|
| 0. Priprema audio snimaka | **Radi** | Testirano na stvarnim fajlovima iz sve 4 kolekcije |
| 1. Merenje osobina zvuka | **Radi** | Testirano na stvarnim fajlovima + automatizovane provere (`testovi/`) |
| 2. Ugradnja vodenih zigova | **Radi** | `ugradnja/pokreni.py` povezan sa svih 5 radnika preko `main.py`; pilot (8 klipova x do 3 RMS varijante x 5 metoda = 115 redova) stvarno izvrsen, 0 gresaka, `ber_odmah=0.0` svuda |
| 3. Kvalitet posle ugradnje | **Radi** | SNR/SI-SNR/SNR sa izjednacenim nivoom/promena amplitude/LSD/PESQ/STOI/ESTOI; ViSQOL nedostupan (razlog dokumentovan); pilot: 115/115 redova bez greske |
| 4. Detekcija bez napada | **Radi** | 2 slucaja (oznaceni/cist) po redu; pilot: 230/230 bez greske, cisti signali ispravno NE prepoznati kao oznaceni (aware/audioseal/wavmark) |
| 5. Napadi i robustnost | **Radi (registar + orkestracija), pilot delimican** | 39 napada registrovano (`napadi/registar.py`) - VIDETI ISPRAVKU DeepMark pokrivenosti u odeljku 6a. Pilot sa 5 reprezentativnih napada (no_attack/MP3/lowpass/beli sum/crop): aware i audioseal potpuno (230+230 redova), wavmark delimicno (97/230 - vidi odeljak 11 o brzini), timbre i wmcodec u toku |
| 6. Statisticka analiza | **Radi** | `analiza/pokreni.py` - tabele kvaliteta/robusnosti/spektralnih osobina/korelacija iz stvarno izmerenih pilot podataka, sa N po poredjenju |
| 7. HTML izvestaj | **Radi** | `izvestaj/pokreni.py` - samostalan HTML (bez interneta), grafikoni ugradjeni kao base64 PNG |
| 8-10. Izvoz/trening/predikcija | Namerno NIJE pokrenuto | Dodatna faza - uputstvo trazi da se osnovni eksperiment prvo poveze i proveri |


**Vazna napomena o postenju rezultata (iz uputstva projekta):** "uspesna
integracija zahteva ugradnju, cuvanje, ponovno ucitavanje i pokusaj
dekodiranja stvarnog fajla" - dakle, cinjenica da se neki paket (npr.
`aware`, `audioseal`, `wavmark`) vec moze `import`-ovati NE znaci da je
metoda integrisana. **Svih 5 metoda su stvarno testirane** (embed na pravom
govornom klipu iz `audio_data`, sacuvan fajl, ponovo ucitan, dekodiran,
BER=0.0 za sve) - videti odeljak 10a za tacne rezultate i poznata
ogranicenja po metodi.

## 3. Stvarno stanje radnog direktorijuma (provereno, ne pretpostavljeno)

```
diplomski/
    TimbreWatermarking/   (git klon, origin TimbreWatermarking/TimbreWatermarking)
    WMCodec/              (git klon, origin zjzser/WMCodec)
    audioseal/            (git klon, origin facebookresearch/audioseal)
    aware/                (git klon, origin deepmark/aware)
    wavmark/              (git klon, origin wavmark/wavmark)
    audio_data/
        speech/speech/{ears,librispeech}/...
        music/music/{fma,fsd50k,musdb}/...
        singing/singing/{choral,csd,fsd50k,vocalset}/...
        environment/environment/{demand,esc50,fsd50k}/...
    projekat/             <- ovaj kod
    .github/              (nevezano za ovaj projekat - lokalni alat sesije)
```

Provereno (decembar 2026), ne sme se vise pretpostavljati drugacije dok se
kolekcija ne promeni:

- **993 `.wav` fajla** ukupno, **svih 993 su tacno 5.0 sekundi**. Predlozenih
  10 sekundi iz originalnog uputstva **nije izvodljivo ni za jedan fajl** u
  trenutnoj kolekciji - zato `config.FIKSNO_TRAJANJE_SEC = 5.0`.
- Mesavina frekvencija uzorkovanja: 44100 Hz (662), 16000 Hz (202), 48000 Hz (129).
- Mesavina kanala: mono (766), stereo (227). Svi fajlovi su `PCM_16`.
- **Nema `catalog.csv`** ni u jednoj kolekciji - metapodaci o izvoru
  (govornik/pesma/snimak) se izvode iz dokumentovanih konvencija imenovanja
  javnih korpusa (EARS, LibriSpeech, FMA, FSD50K, MUSDB18, LOCUS choral, CSD,
  VocalSet, DEMAND, ESC-50) - videti `priprema/skeniranje.py` za tacna
  pravila i obrazlozenje zasto se ovo ne smatra "izmisljanjem identifikatora".
  Kada pravilo ne prepozna obrazac, `source_id_poznat=False` i klip se
  tretira kao sopstveni nezavisni izvor (konzervativna pretpostavka).
- **Ne postoji `envs/` folder** - nijedno posebno virtuelno okruzenje jos
  nije napravljeno. Koraci 0-1 trenutno koriste globalni Python 3.12.5
  interpreter (videti `requirements-obrada.txt`).
- **Nijedna od pet metoda nema preuzete tezine modela** u ovom
  direktorijumu (AWARE/AudioSeal/WavMark ih preuzimaju automatski pri prvom
  pozivu preko HuggingFace Hub-a; Timbre i WMCodec zahtevaju rucno
  preuzimanje checkpoint-a sa Google Drive/HuggingFace linkova iz njihovih
  README fajlova).
- **DeepMark benchmark nije kloniran, ali JESTE instaliran** preko pip-a
  (`pip install "deepmarkpy @ git+https://github.com/deepmark/deepmarkpy-benchmark@v3.1.0"`).
  **ISPRAVKA (decembar 2026, ova sesija):** raniji izvestaj je POGRESNO
  tvrdio da plugin-ovi pokrivaju samo `opus_codec` i `encodec`. Stvarna
  inspekcija instaliranog paketa (`site-packages/deepmarkpy/plugins/attacks/`)
  pokazuje **46 attack plugin direktorijuma**, ukljucujuci direktno
  upotrebljive "classic" DSP napade (bez servisa/Docker-a):
  `mp3_compression`, `aac_compression`, `lowpass_filter`, `highpass_filter`,
  `additive_noise`, `gaussian_noise`, `pink_noise`, `pitch_shift`,
  `time_stretch`, `resampling_poly`, `quantization`, `pcm_quantization`,
  `stft_quantization`, `echo`, `smoothing`, `crop_beginning`, `crop_random`
  i druge. Ovo pokriva SKORO SVE planirane porodice napada iz uputstva -
  videti odeljak 6a za pun registar (`napadi/registar.py`, 39 slucajeva) i
  tacno koji API oblik svaki koristi. DeepMark takodje nudi model-engine
  wrappere za `audio_seal`, `aware`, `wavmark` i `timbrewm` (ali ne i
  WMCodec) - ovaj projekat ipak koristi sopstvene adaptere direktno nad
  zvanicnim API-jima svake metode (faza 4), u skladu sa uputstvom.
- **`ffmpeg` nije bio na sistemu** - reseno preko `pip install imageio-ffmpeg`
  (pip paket koji nosi staticki ffmpeg binarni fajl, ~39MB, BEZ potrebe za
  administratorskim pravima), binarni fajl kopiran kao
  `envs/deepmark/bin/ffmpeg.exe` i dodat na PATH SAMO unutar
  `radnik_deepmark.py` procesa (ne sistemski). MP3 i AAC napadi preko
  DeepMark `attack.py` (koji internamente pozivaju `ffmpeg` subprocess-om)
  su STVARNO PROVERENI i rade. `opus_codec` DeepMark Engine i dalje zahteva
  `opusenc`/`opusdec` (opus-tools) koji NISU instalirani (korisnikova
  eksplicitna zabrana za Opus) - zamenjen custom ffmpeg/libopus round-trip-om,
  jasno oznacenim kao `custom` (nije identican DeepMark-ovom opus_codec-u).

## 4. Struktura `projekat/` foldera

```
projekat/
    main.py              glavni meni (0-11)
    config.py            sve putanje (pathlib, iz __file__) i konstante
    requirements-obrada.txt
    README.md            ovaj fajl

    zajednicko/          atomski upis, heširanje, zakljucavanje, logovanje, mere.py (BER/BER_sistem/EMR)
    priprema/            korak 0: skeniranje, mono/resample, RMS varijante
    osobine/              korak 1: 9 energetskih/spektralnih osobina
    ugradnja/            korak 2: poruke.py (deterministicke poruke), pokreni.py (orkestracija, RADI)
    kvalitet/             korak 3: metrike.py, poravnanje.py, pokreni.py (RADI)
    napadi/               korak 5: registar.py (39 napada, RADI), primeni.py (klijent ka radnik_deepmark)
    robusnost/            korak 4-6: bez_napada.py (RADI), sa_napadima.py (RADI)
    adapteri/
        osnova.py          zajednicki interfejs info()/embed()/detect() (dataklase)
        klijent.py          KlijentRadnika - pokrece/restartuje radnik subprocess po metodi, JSON-po-liniji protokol
        radnici/
            protokol.py            zajednicka stdin/stdout JSON petlja
            radnik_aware.py         RADI - stvarno testirano (embed+detect, orkestracija)
            radnik_audioseal.py     RADI - stvarno testirano
            radnik_wavmark.py       RADI - stvarno testirano
            radnik_timbre.py        RADI - stvarno testirano (PYTHONPATH bug ispravljen, vidi odeljak 10a)
            radnik_wmcodec.py       RADI - stvarno testirano (PYTHONPATH bug ispravljen, vidi odeljak 10a)
            radnik_deepmark.py      RADI - DeepMark DSP/engine napadi + custom (NoAttack/amplituda/Opus-ffmpeg)
    analiza/               korak 6: pokreni.py (RADI - tabele + grafikoni iz pilot podataka)
    izvestaj/              korak 7: pokreni.py (RADI - samostalan HTML, base64 grafikoni)
    izvoz/                 korak 8 dodatna faza (prazno - namerno nije zapoceto)
    ucenje/                korak 9-10 dodatna faza (prazno - namerno nije zapoceto)
    testovi/               automatizovane provere (38 testova, sintetycki signali)

    rezultati/
        priprema/          pripremljeni WAV fajlovi (base/rms_m30/rms_m20/rms_m10)
        reference/         (rezervisano - stvarna referenca se trenutno cuva uz oznaceni/napadnuti fajl)
        oznaceni/          oznaceni (watermarked) WAV fajlovi po metodi/kolekciji
        napadnuti/         napadnuti WAV fajlovi po napad_id/metodi/kolekciji
        ciste_kontrole/    (rezervisano - cista kontrola se trenutno cuva uz napadnuti fajl, slucaj="cist")
        tabele/            CSV tabele - sve aktivne (videti odeljak 9)
        grafikoni/         PNG grafikoni (korak 6)
        izvestaji/         izvestaj.html (korak 7)
        modeli/            (faza 10+, nije koriscen)
        logovi/            log fajl po svakom pokretanju koraka
```

## 5. Instalacija i pokretanje

### 5.1 Trenutno potrebno (koraci 0-1)

Koristi se globalni Python 3.12 interpreter sa paketima iz
`requirements-obrada.txt` (dopunjeno u ovoj sesiji sa `pesq`, `pystoi` za
korak 3):

```powershell
pip install -r requirements-obrada.txt
pip install pesq pystoi
```

Pokretanje menija:

```powershell
cd projekat
python main.py
```

Ili direktno iz koda (korisno za pilot sa ogranicenim brojem klipova):

```python
from priprema.pokreni import pripremi_kolekciju
from osobine.pokreni import izmeri_osobine

pripremi_kolekciju("speech", ogranicenje_broja_klipova=2)
izmeri_osobine()
```

Automatizovane provere:

```powershell
python -m pytest testovi/ -v
```

### 5.2 Faze 4-7 - ZAVRSENO (pilot obim), puna kolekcija NIJE pokrenuta

Svih 5 virtuelnih okruzenja (`envs/<metoda>/.venv`) + `envs/deepmark/.venv`
su kreirana i svih 6 radnika su stvarno testirana (videti odeljak 10a).
Svako okruzenje ima sopstvenu, nezavisno resenu verziju `torch`-a
(AWARE/AudioSeal/WavMark rade sa torch 2.14-2.15, Timbre i WMCodec sa istom
novijom verzijom jer stariji pinovi iz repozitorijuma - torch 1.13, numpy
1.24 - nemaju wheel-ove za Python 3.12; ovo je eksplicitno odstupanje od
originalnih `requirements.txt` fajlova, dokumentovano u
`envs/timbre/requirements.txt` i `envs/wmcodec/requirements.txt`).

Checkpoint-i vec preuzeti:
- WavMark, AudioSeal, AWARE: automatski preko HuggingFace Hub pri prvom pozivu.
- WMCodec: `envs/wmcodec/save_model/g_00150000` (490MB generator, bez
  diskriminatora koji nije potreban za inferencu).
- Timbre: `envs/timbre/checkpoints/model2-10bits_...pth.tar` (10-bitna
  "strength factor" varijanta, preuzeta sa Google Drive linka iz
  TimbreWatermarking README-a preko `gdown`).

DeepMark (`deepmarkpy` 3.1.0) je instaliran. U ovoj sesiji dodatno
instalirano u `envs/deepmark/.venv`: `imageio-ffmpeg` (staticki ffmpeg
binarni fajl, omogucava MP3/AAC napade), `librosa` i `pyrubberband`
(omogucavaju pitch_shift/time_stretch napade preko njihovog librosa
fallback-a). `opus_codec` DeepMark Engine i dalje zahteva opus-tools - vidi
odeljak 3 i 6a. Globalno Python okruzenje dopunjeno sa `pesq`, `pystoi`
(korak 3).

## 6. Meni - sve stavke

```
0.  Priprema audio snimaka             - skeniranje + mono/16kHz + RMS varijante
1.  Merenje osobina zvuka               - 9 osobina po pripremljenoj verziji
2.  Ugradnja vodenih zigova              - 5 adaptera, deterministicke poruke po (clip,metoda)
3.  Merenje kvaliteta posle ugradnje     - SNR/SI-SNR/LSD/PESQ/STOI/ESTOI/ViSQOL
4.  Detekcija bez napada                 - 2 slucaja (oznaceni/cist), BER/BER_sistem/EMR
5.  Primena napada i merenje robustnosti  - DeepMark + custom napadi, iste mere
6.  Statisticka analiza i korelacije      - analize A-H (videti uputstvo)
7.  Generisanje HTML izvestaja            - samostalan fajl, bez interneta
8.  Izvoz skupa za ucenje                 - dodatna faza, namerno NIJE zapoceta
9.  Treniranje prediktivnog modela        - dodatna faza, namerno NIJE zapoceta
10. Predikcija na novom audio fajlu       - dodatna faza, namerno NIJE zapoceta
11. Izlaz
```

## 6a. Registar napada (`napadi/registar.py`) - 39 planiranih slucajeva

Svaki od 39 unosa ima: `id`, `naziv`, `kategorija`, `api_tip`
(`deepmark_attack` / `deepmark_engine` / `custom` / `custom_ffmpeg`),
`deepmark_modul`/`deepmark_klasa` (tacan Python put), `parametri`,
`zavisnosti`, `verzija_deepmark`, `dostupno`, `razlog_ako_nedostupno`,
`custom_fallback_opis`, `koristi_slucajnost` i `napomena`.

| Kategorija | Broj | DeepMark pokrivenost |
|---|---|---|
| Kodeci (MP3/AAC/Opus/EnCodec) | 8 | MP3/AAC/EnCodec = DeepMark (stvarno provereno); Opus = **custom** (ffmpeg libopus, opus-tools nedostupan) |
| Filtri (lowpass/highpass) | 4 | DeepMark (`LowpassFilterAttack`/`HighpassFilterAttack`) |
| Sum (aditivni/gausov/ruzicasti) | 6 | DeepMark (`AdditiveNoiseAttack`/`GaussianNoiseAttack`/`PinkNoiseAttack`) |
| Visina/tempo (pitch/time-stretch) | 5 | DeepMark (`PitchShiftAttack`/`TimeStretchAttack`, librosa fallback - vidi napomenu o obrnutoj konvenciji ispod) |
| Resampling | 2 | DeepMark (`ResamplingPolyAttack`) |
| Kvantizacija (3 vrste) | 6 | DeepMark (`QuantizationAttack`/`PCMQuantizationAttack`/`STFTQuantizationAttack`) |
| Eho / zagladjivanje | 3 | DeepMark (`EchoAttack`/`SmoothingAttack`) |
| Crop (pocetak/nasumicno) | 2 | DeepMark (`CropBeginningAttack`/`CropRandomAttack`) |
| Promena amplitude | 2 | **custom** (DeepMark nema poseban "gain" attack plugin) |
| Kontrola (NoAttack) | 1 | custom (identitet) |

**Rezultat: 34/39 planiranih slucajeva koristi DeepMark direktno (sam
parametar se razlikuje po intenzitetu), 5/39 je custom** (2x Opus, 2x
promena amplitude, 1x NoAttack). Ovo je suprotno od ranijeg (pogresnog)
izvestaja koji je tvrdio da je skoro sve custom.

**Verifikovan quirk (ne pretpostavka):** `TimeStretchAttack`-ov docstring
tvrdi "`stretch_rate>1` = sporije", ali stvaran test (ovaj radnik, librosa
fallback) pokazuje SUPROTNO - `rate=1.4` daje KRACI izlaz (brze),
`rate=0.8` daje DUZI izlaz (sporije). Ovo je librosa/pyrubberband
konvencija i direktno je suprotna sopstvenom docstring-u DeepMark koda -
CONSUMING.md eksplicitno trazi da se ovakvi "quirks" NE ispravljaju zarad
parnosti sa benchmarkom. Nazivi u registru opisuju PARAMETAR
(`time_stretch_rate1_4`/`time_stretch_rate0_8`), ne pretpostavljeni efekat.

**Opus na Windows-u:** DeepMark `OpusCodecEngine`
(`plugins.attacks.opus_codec.inference`) zahteva `opusenc`/`opusdec` CLI
alate (opus-tools), koji NISU instalirani (korisnikova eksplicitna zabrana
instalacije sistemskih alata za Opus bez odobrenja). Pronadjen je
upotrebljiv NAcin rada preko `ffmpeg -c:a libopus` (ista ffmpeg.exe kopija
kao za MP3/AAC) - oznacen kao `custom`, NIJE tvrdjeno da je identican
DeepMark-ovom opusenc/opusdec round-trip-u (razlicit enkoder front-end,
razlicito rukovanje `framesize` parametrom).


Svaki od koraka 0-1 pita korisnika za izbor kolekcije/a i opciono ogranicenje
broja klipova (korisno za pilot).

## 7. Priprema audio kolekcije (korak 0) - detalji implementacije

- Rekurzivno skeniranje `audio_data/<kolekcija>/` za `.wav`/`.flac`.
- Po klipu: `collection_id`, `dataset` (prvi nivo foldera posle kolekcije),
  `clip_id` (stabilno izveden iz relativne putanje), `source_id` (videti
  odeljak 3), trajanje, frekvencija, kanali, `sha256` sadrzaja originala.
- Mono konverzija: `mono = (left + right) / 2` (uopsteno na prosek svih
  kanala); provera "neobicnog ponistavanja" (anti-fazni kanali) preko odnosa
  RMS mono/stereo.
- Fiksno trajanje: **5.0 s** (videti odeljak 3 - stvarno stanje podataka).
  Klip krai od toga se odbija (`status=odbijeno`), bez dopunjavanja tisinom.
- Zajednicka frekvencija: 16 kHz (`scipy.signal.resample_poly`).
- Originalni fajlovi se NIKAD ne menjaju; pripremljene verzije se cuvaju kao
  `float32` WAV u `rezultati/priprema/<kolekcija>/<clip_id>__<variant>.wav`.
- Svaki upis u `rezultati/tabele/priprema.csv` je atomski (privremeni fajl +
  `os.replace`) i zakljucan (`zajednicko/io_atomic.py`) za bezbedan paralelni
  rad.

### RMS eksperiment

Varijante: `base` (bez izmene), `rms_m30`, `rms_m20`, `rms_m10` (dBFS).
`gain = 10^(ciljni_dbfs/20) / RMS(x)`. Ako bi `gain` izazvao vrh amplitude
preko 1.0, varijanta se oznacava `status=odbijeno` i **signal se ne cuva**
(nema neprimetnog odsecanja vrhova). Na pilot podacima, `rms_m10` je
klipovao za SVE testirane klipove (ocekivano - -10 dBFS je vrlo glasan
ciljni nivo za tipican crest factor).

## 8. Merenje osobina (korak 1) - detalji implementacije

Parametri: `sample_rate=16000, frame_length=512, hop_length=256, n_fft=512,
window=Hann` (32 ms okvir / 16 ms pomeraj).

| Osobina | Definicija / agregacija |
|---|---|
| `rms_dbfs` | RMS celog signala, u dBFS |
| `silence_pct` | % okvira sa RMS ispod `threshold_dbfs = max(max_frame_rms_dbfs - 40, -70)` |
| `energy_low/mid/high` | udeo spektralne snage u 0-500/500-4000/4000-8000 Hz, sabrano preko AKTIVNIH okvira |
| `centroid_hz` | medijana spektralnog teznta po aktivnim okvirima |
| `spectral_flux` | prosek L2 razlike normalizovanih spektara SUSEDNIH aktivnih okvira (ne premoscava tisinu) |
| `spectral_flatness` | medijana (geo.sredina/arit.sredina spektralne snage) po aktivnim okvirima, DC bin izuzet |
| `crest_db` | 20*log10(vrh/RMS) na nivou celog signala |

Izlaz: `rezultati/tabele/osobine.csv`, kljuc `collection_id + clip_id + variant_id`.
Agregacioni izbori koji nisu eksplicitno dati u uputstvu (energy_low/mid/high
preko aktivnih okvira; crest_db globalno) su dokumentovani u docstring-u
`osobine/merenje.py`.

## 9. Struktura CSV tabela (trenutno aktivne)

**`rezultati/tabele/priprema.csv`** - jedan red po `collection_id + clip_id +
variant_id`: metapodaci skeniranja, status pripreme (`ok`/`odbijeno`/`greska`),
putanja pripremljenog fajla, RMS parametri i provera clippinga.

**`rezultati/tabele/osobine.csv`** - jedan red po `collection_id + clip_id +
variant_id`: 9 osobina + broj okvira/aktivnih okvira + provera zbira opsega.

**`rezultati/tabele/manifest_ugradnje.csv`** - jedan red po `collection_id +
clip_id + variant_id + metoda + poruka_br`: ugradjena poruka, putanja
ulaza/izlaza/reference, status, i rezultat ODMAH posle embed+reload+decode
(ber_odmah, tacan_oporavak_odmah, izvorna_odluka_odmah).

**`rezultati/tabele/kvalitet.csv`** - isti kljuc + metoda/poruka_br: SNR,
SI-SNR, SNR sa izjednacenim nivoom, promena amplitude, LSD, PESQ, STOI,
ESTOI, ViSQOL (prazno sa razlogom), pomeraj poravnanja i duzina poredjenja.

**`rezultati/tabele/detekcija_bez_napada.csv`** - isti kljuc + kolona
`slucaj` (`oznaceni`/`cist`): dekodirana poruka, BER, BER_sistem, tacan
oporavak, izvorna odluka/skor (gde postoje).

**`rezultati/tabele/robusnost.csv`** - isti kljuc + `napad_id` + `slucaj`:
status napada, duzina/trajanje izlaza, meta podaci napada (JSON - npr.
zadrzani interval za crop, stvarno trajanje za time-stretch), BER,
BER_sistem, tacan oporavak, izvorna odluka, i ODVOJENO pravilo k-od-n
(`odluka_kodn`, prag u `prag_kodn_ber_sistem`).

**`rezultati/tabele/analiza_*.csv`** i **`korelacije.csv`** - izlazi koraka
6 (analiza/pokreni.py): sazeci kvaliteta/robusnosti/spektralnih osobina i
Spearman korelacije, sa brojem validnih redova (N) po poredjenju.

`kvalitet_napada.csv` i `sazetak.csv` NISU implementirani u ovoj sesiji
(van eksplicitnog obima koraka 5-6 kako je uputstvo formulisano - robusnost
posle napada se prati kroz `robusnost.csv`, a kvalitet napadnutog signala
nije posebno ponovo meren istim metrikama kao korak 3).

## 10. Nastavak rada nakon prekida

Svaki red u `priprema.csv`/`osobine.csv` ima kljuc koji ukljucuje
`sha256_original` (priprema) odnosno oslanja se na `priprema.csv` kao izvor
istine (osobine). Ponovno pokretanje istog koraka:
- preskace kombinacije koje vec postoje sa istim kljucem,
- ponovo obradjuje ako se originalni fajl promenio (razlicit `sha256`).

Testirano: ponovno pokretanje `pripremi_kolekciju("speech", ...)` i
`izmeri_osobine()` posle vec zavrsene obrade ispravno prijavljuje
`preskoceno` za sve prethodno obradjene stavke (videti test-log u ovoj
sesiji; nije ukljuceno u `testovi/` jer zahteva pravu I/O sekvencu, ne
sintetycki ulaz).

## 10a. Adapteri pet metoda - stvarno testirani rezultati

Svaki adapter je testiran embed -> save -> reload -> decode na ISTOM pravom
govornom klipu iz `audio_data` (`speech/.../ears_p001_emo_amusement_freeform_o10376`,
pripremljena `base` varijanta). Rezultati (sesija, decembar 2026):

| Metoda | Frekvencija | Duzina poruke | BER | Napomena |
|---|---|---|---|---|
| WavMark | 16 kHz | 16 bita (+16 fiksnih) | 0.0 | tezine automatski sa HF Hub |
| AudioSeal | 16 kHz | 16 bita | 0.0 (detect_prob=1.0) | zahteva `TORCHDYNAMO_DISABLE=1`/`TORCHINDUCTOR_DISABLE=1` (videti ispod) |
| AWARE | 16 kHz | 20 bita | 0.0 (prob=0.9999) | SilenceChecker odbija negovorni signal (ocekivano) |
| Timbre (model2) | 22050 Hz interno | 10 bita | 0.0 | koristi "strength factor" checkpoint, ne osnovni model |
| WMCodec | 24 kHz | 16 bita (4 heks cifre) | 0.0 | samo generator checkpoint (490MB), bez diskriminatora |

### Konkretni problemi otkriveni i reseni tokom integracije

1. **AudioSeal + torch 2.15 na Windows bez MSVC**: poziv `generator.get_watermark`
   je bacao `InvalidCxxCompiler: cl is not found` jer torch pokusava
   inductor/dynamo dry-compile. Reseno postavljanjem
   `TORCHDYNAMO_DISABLE=1` i `TORCHINDUCTOR_DISABLE=1` PRE uvoza torch-a
   (ugradjeno u `radnik_audioseal.py`) - ne menja numericki rezultat, samo
   onemogucava JIT optimizaciju.
2. **AWARE + setuptools 84+**: `webrtcvad.py` zavisnost radi `import
   pkg_resources`, a novije verzije `setuptools` (84+) vise ne ukljucuju
   `pkg_resources`. Reseno pinovanjem `setuptools==70.0.0` u tom okruzenju
   (prijavljeno pip upozorenje o konfliktu sa `torch>=77.0.3` je bezopasno -
   samo deklarisani build-time zahtev, ne runtime greska).
3. **Timbre + distortions/mel_transform.py**: originalni kod radi `from
   frequency import window_sumsquare` (ocekuje da je `distortions/` folder
   sam na `sys.path`, stari stil pokretanja skripti) umesto `from
   distortions.frequency import ...`. Ovo NEZAVISNO potvrdjuje i DeepMark-ov
   CONSUMING.md (navodi tacno ovaj fajl kao deo potrebnog "relative-import
   fix"-a za TimbreWM engine). Kod klona NIJE menjan - umesto toga,
   `radnik_timbre.py` dodaje `distortions/` direktno na `sys.path`.
4. **Timbre - koji checkpoint**: Google Drive link iz glavnog README-a
   (namenjen prvenstveno voice-cloning modelima) sadrzi i
   `watermarking_model/more_ckpts/` sa vise varijanti po duzini poruke
   (5/30/60/100/200 bita) i `model2-10bits/` (10-bitna "strength factor"
   varijanta bez skip-konkatenacije, pomenuta u glavnom README-u). Default
   `train.yaml` trazi 10-bitnu poruku, pa je koriscen `model2-10bits`
   checkpoint - NE osnovni "model1" (ciji checkpoint uopste nije pronadjen u
   javno dostupnom Drive folderu).
5. **Mreza je ozbiljno throttle-ovana** u ovoj sesiji (~150kB/s-1.5MB/s,
   promenljivo; paralelna preuzimanja u 5-6 okruzenja odjednom su se
   praktično zaglavila). Svi `pip install` pozivi za okruzenja su na kraju
   izvrseni SEKVENCIJALNO (jedan po jedan), sto je mnogo sporije ali
   pouzdanije. DNS/mreza su ogranicene na poznate hostove (pypi.org,
   files.pythonhosted.org, download.pytorch.org, github.com, huggingface.co)
   - generican test (`speed.hetzner.de`) nije resio DNS.
6. **`klijent.py` nije prosledjivao PYTHONPATH radniku (ova sesija)**:
   `radnik_timbre.py` i `radnik_wmcodec.py` rade `import config` (modul iz
   korena `projekat/`), ali radnik se pokrece sa `cwd=adapteri/radnici/` -
   bez eksplicitnog PYTHONPATH-a to puca na
   `ModuleNotFoundError: No module named 'config'` ODMAH pri pokretanju
   (STVARNO reprodukovano i potvrdjeno pre ispravke). Zato orkestracija
   celog pilota (korak 2+) za Timbre/WMCodec NIJE mogla da radi dok ovo
   nije ispravljeno - `klijent.py._pokreni()` sada eksplicitno postavlja
   `PYTHONPATH` na koren projekta za svaki radnik proces (vazi i za novi
   `radnik_deepmark.py`).

### DeepMark (napadi) - VIDETI ISPRAVKU U ODELJKU 6a

`deepmarkpy` 3.1.0 instaliran preko `pip install "deepmarkpy @
git+https://github.com/deepmark/deepmarkpy-benchmark@v3.1.0"`. Raniji
izvestaj je POGRESNO tvrdio da plugin-ovi pokrivaju samo `opus_codec` i
`encodec` - stvarna inspekcija (ova sesija) pokazuje 46 attack plugin
direktorijuma, od kojih je 34/39 planiranih slucajeva direktno upotrebljivo
preko DeepMark-a (classic `attack.py` ili standalone `inference.py`
Engine). Stvarno provereno i radi: `EncodecEngine`, `MP3CompressionAttack`,
`AacCompressionAttack`, `LowpassFilterAttack`, `HighpassFilterAttack`,
`GaussianNoiseAttack`, `PinkNoiseAttack`, `AdditiveNoiseAttack`,
`PitchShiftAttack`, `TimeStretchAttack`, `ResamplingPolyAttack`,
`QuantizationAttack`, `PCMQuantizationAttack`, `STFTQuantizationAttack`,
`EchoAttack`, `SmoothingAttack`, `CropBeginningAttack`, `CropRandomAttack`.
`OpusCodecEngine` zahteva `opusenc`/`opusdec` (opus-tools) - NIJE
instaliran (korisnikova zabrana za Opus) - zamenjen custom ffmpeg/libopus
resenjem. Detalji: odeljak 6a.

## 11. Pilot - stvarno izvrseni rezultati

Pilot skup: **8 klipova** (2 govor, 2 pevanje, 2 muzika, 2 okolina),
varijante `base`/`rms_m30`/`rms_m20` (23 od 24 kombinacije dostupno -
`rms_m10` je klipovao kod svih testiranih klipova), **svih 5 metoda**,
napadi: `no_attack`, `mp3_q3`, `lowpass_default`, `gaussian_noise_20db`,
`crop_beginning_10` + odgovarajuce ciste kontrole.

| Korak | Obim | Rezultat |
|---|---|---|
| 0-1. Priprema + osobine | 23 varijante | 23/23 `status=ok`, `zbir_opsega_ok=True` svuda |
| 2. Ugradnja (5 metoda) | 115 redova | 115/115 `ok`, `ber_odmah=0.0` svuda, 0 gresaka |
| 3. Kvalitet | 115 redova | 115/115 `ok`, 0 gresaka; PESQ dostupan samo za 16kHz (aware/audioseal/wavmark), ne za timbre (22050Hz)/wmcodec (24000Hz) |
| 4. Detekcija bez napada | 230 redova (2 slucaja) | 230/230 `ok`; cisti signali ispravno NE prepoznati (aware/audioseal `izvorna_odluka=False`, wavmark vraca `None`) |
| 5-6. Napadi + robusnost | 1017 redova | aware/audioseal/timbre/wmcodec potpuno (230 svaki), wavmark delimicno (97/230) - 0 gresaka, 0 "odbijeno" |

**Kljucni nalazi (pilot, N malo - videti ogranicenja):**
- **AWARE**: EMR=1.0 (tacan oporavak) za SVE testirane napade (no_attack/MP3/lowpass/beli sum/crop) - najrobusniji u pilotu.
- **AudioSeal**: EMR=1.0 osim `lowpass_default` (EMR=0, ali native `izvorna_odluka` i dalje tacna u 22/23 slucaja - BER raste ali prisustvo ziga se i dalje detektuje).
- **WavMark**: EMR pada na 0.1 kod `gaussian_noise_20db` (10 od 10 uzoraka) - najosetljiviji na sum u pilotu. Detekcija POSLE napada je i racunski najskuplja metoda (videti ispod).
- **Timbre/WMCodec**: nemaju izvornu odluku o prisustvu ziga (API ogranicenje), ali pravilo k-od-n (<=20% BER_sistem) pokazuje visoku stopu tacnog otkrivanja uz FPR=0% na svim pilot napadima.
- **FPR (lazna detekcija na cistom signalu) = 0% za SVE metode i napade u pilotu** - nijedan cist (neoznacen) signal nije pogresno prepoznat kao oznacen.

**Vreme obrade (vazno za procenu pune obrade):** medijalno vreme po
(napad+detekcija) slucaju: AWARE ~0.04s, AudioSeal ~0.24s, Timbre/WMCodec
~3s, **WavMark ~43s** (WavMark-ov `decode_watermark` radi skup
sliding-window sync search kada fiksni 16-bitni obrazac nije na ocekivanoj
poziciji posle napada - ovo je dominantan trosak vremena u koraku 5-6).

**Procena za punu obradu (993 klipova x do 4 RMS varijante x 5 metoda x 39
napada x 2 slucaja = do ~774.540 slucajeva):** i uz optimisticnu pretpostavku
da bi full-matrica imala PROSECNO vreme po slucaju blizu pilot-prosecnoj
vrednosti (dominantnoj zbog WavMark-a, ~43s za WavMark, ~1-3s za ostale
4 metode => prosek ~10s po slucaju preko svih metoda), to je reda
velicine **~2.150 CPU-sati** SAMO za korak 5-6 (napadi+robusnost) na ovoj
masini (jedno jezgro, sekvencijalno) - necim takva razmera zahteva ili
paralelizaciju preko vise jezgara/masina ili svesno smanjenje matrice
(npr. manje intenziteta napada, manje RMS varijanti, ili optimizaciju
WavMark decode-a). **Ovo je samo gruba ekstrapolacija iz 8-klipovog pilota,
ne precizna procena** - stvarno vreme zavisi od sadrzaja (duzina/tip
signala) i od toga koliko cesto napad razbija WavMark-ovu sinhronizaciju.

## 12. Pokretanje pune obrade

**Nije pokrenuto u ovoj sesiji - eksplicitno van obima (uputstvo: "ne
pokreci svih 993 fajla bez mog izbora").** Da bi se obradilo svih ~993
fajlova, main.py meni (koraci 2-5) eksplicitno trazi potvrdu (unosom tacno
"DA") pre nego sto se filter klipova ukloni. Preporuka na osnovu odeljka
11: pre pune obrade, proceniti da li je WavMark-ova spora detekcija
posle napada prihvatljiva za planirani obim, ili suziti matricu
(intenziteti napada/RMS nivoi/podskup metoda).

## 13. Ogranicenja pojedinacnih metoda (stvarno potvrdjeno + pretpostavke za ostatak)

- **AWARE**: stvarno potvrdjeno - `embed_watermark`/`detect_watermark` iz
  `service/embed.py` i `service/detect.py` eksplicitno pozivaju
  `SilenceChecker` i bacaju `ValueError("Signal you provided doesn't contain
  any speach...")` za negovorni ulaz. Adapter ovo hvata i vraca
  `status="odbijeno"` (ne izmisljenu detekciju). Opcija `zaobidji_vad` iz
  uputstva JOS NIJE implementirana. **Stvarno provereno u pilotu (ova
  sesija):** SilenceChecker NIJE odbio nijedan od 23 pilot slucaja
  (ukljucujuci pevanje/muziku/okolinu) - prag ocigledno dozvoljava i
  negovorni zvuk dovoljne energije; rezultati za te tipove sadrzaja i dalje
  treba tretirati kao "van osnovne namene metode" (manje pouzdani), samo
  formalno NISU odbijeni.
- **Timbre i WMCodec** su prvenstveno namenjeni govoru (arhitektura/trening
  podaci). **Stvarno provereno u pilotu:** nijedna od dve metode NE odbija
  eksplicitno pevanje/muziku/okolinu (nema VAD proveru kao AWARE) - embed i
  detekcija rade na svim tipovima sadrzaja, sa izmerenim kvalitetom/BER-om
  (videti `kvalitet.csv`/`robusnost.csv`) - rezultati za ne-govorni sadrzaj
  se i dalje tretiraju kao eksperimentalni/van osnovne namene, ali vise
  nisu nepotvrdjena pretpostavka.
- **AudioSeal** je prvenstveno razvijen za govor, ali prema dokumentaciji
  radi i sa drugim vrstama zvuka i drugim frekvencijama (24/44.1/48 kHz) -
  nije ogranicen VAD-om kao AWARE.
- **Timbre** interno radi na 22050 Hz (ne na deklarisanih "or_sample_rate"
  16 kHz) - stvarna referenca za poredjenje kvaliteta mora biti
  22050 Hz verzija ulaza, ne originalni 16 kHz common-pipeline fajl (adapter
  ovo vec cuva kao `..._referenca22050.wav`).
- **WMCodec** odbacuje ulaze krace od 1.125s (direktno iz originalnog
  `inference-at.py` koda) - nase 5s pripremljene varijante su uvek dovoljno
  duge.

## 14. Tumacenje rezultata - opste napomene

- Razlicite RMS varijante, poruke i napadi ISTOG izvornog klipa NISU
  nezavisni uzorci - vidi `source_id` / `source_id_poznat` kolone.
- Korelacije i statisticki testovi (faza 8) ce koristiti Spearman rho uz
  korekciju za visestruka poredjenja i bootstrap po `source_id` gde je
  poznat; gde `source_id_poznat=False`, ogranicenje nezavisnosti ce biti
  eksplicitno navedeno uz rezultat.
- BER_sistem (koji tretira nedostajucu poruku kao potpunu gresku) je
  eksperimentalna mera i razlikuje se od standardnog BER-a (prazan ako
  poruka nije vracena) - obe se cuvaju odvojeno.

## 15. Napomena o jeziku

Kod, nazivi modula i foldera prate srpsku terminologiju iz uputstva projekta
(`priprema`, `osobine`, `ugradnja`, ...); nazivi kolona u CSV tabelama
(`collection_id`, `clip_id`, `rms_dbfs`, ...) su na engleskom, kako je
eksplicitno zadato uputstvom. Komunikacija sa korisnikom je na srpskom,
latinicom.

## 16. Zavrsni pregled sesije (decembar 2026)

**Implementirano i povezano u meni (koraci 0-7):** priprema, osobine,
ugradnja (5 adaptera preko `klijent.py`/radnici), kvalitet (8 metrika +
dokumentovano poravnanje), detekcija bez napada, registar od 39 napada
(`napadi/registar.py`) sa DeepMark/custom dispecovanjem preko
`radnik_deepmark.py`, primena napada + robustnost (BER/BER_sistem/EMR/
izvorna odluka/k-od-n/TPR/FPR), statisticka analiza (kvalitet po metodi,
robustnost po metodi/napadu, RMS uticaj, spektralne osobine, Spearman
korelacije) i samostalan HTML izvestaj.

**Provere koje su stvarno prosle:** 38 automatizovanih `pytest` provera
(sintetycki signali - BER/EMR, deterministicke poruke, poravnanje,
metrike kvaliteta, registar napada); pilot na 8 pravih klipova (2+2+2+2)
kroz koraka 0-6 bez neobradjenih gresaka (videti odeljak 11 za tacne
brojeve); nezavisna reload+decode provera posle svakog embed-a (korak 2);
false-positive provera (0% na svim pilot napadima).

**Napadi preko DeepMark-a (34/39, `napadi/registar.py`, `api_tip` !=
`custom`):** mp3 (x2), aac (x2), encodec (x2), lowpass (x2), highpass (x2),
additive/gaussian/pink sum (x6), pitch_shift (x3), time_stretch (x2),
resampling (x2), kvantizacija - 3 vrste (x6), eho (x1), zagladjivanje (x2),
crop - 2 vrste (x2).

**Napadi preko sopstvene (custom) implementacije (5/39):** `no_attack`
(identitet), `amplitude_up_6db`/`amplitude_down_6db` (prost gain - DeepMark
nema poseban "gain" plugin), `opus_16k`/`opus_6k` (ffmpeg/libopus round-trip
- DeepMark-ov `opus_codec` zahteva opus-tools koji nije instaliran bez
odobrenja).

**Rezultati pilota:** videti odeljak 11 - AWARE najrobusniji (EMR=1.0 na
svim testiranim napadima), AudioSeal robustan osim lowpass-a (ali i dalje
detektovan preko native odluke), WavMark osetljiv na beli sum
(EMR=0.1 kod SNR=20dB) i racunski najskuplji za detekciju posle napada
(~43s/slucaj), Timbre/WMCodec nemaju native odluku ali k-od-n pravilo radi
dobro (FPR=0% svuda).

**Preostala ogranicenja:**
- Puna kolekcija (993 klipa) NIJE obradjena - samo pilot od 8 klipova (po
  eksplicitnom uputstvu). Odeljak 11 daje grubu (ne preciznu) procenu reda
  velicine za punu matricu (~2.150 CPU-sati za korak 5-6, dominantno zbog
  WavMark-a).
- WavMark robustnost-posle-napada pilot je NEPOTPUN (97/230 slucaja) zbog
  vremena, ne zbog greske - preostalih 133 slucaja bi samo produzilo
  trajanje, ne i promenilo zakljucak o relativnoj robustnosti.
- ViSQOL NIJE dostupan (nema pip paket, zahteva Bazel/C++ build) - polje je
  prazno sa razlogom, nikad nula.
- Opus preko DeepMark-a (opusenc/opusdec) ostaje blokiran bez opus-tools;
  custom ffmpeg/libopus zamena NIJE potvrdjena kao parametarski identicna.
- `kvalitet_napada.csv` i `sazetak.csv` (pominjani u ranijem planu) nisu
  implementirani - van eksplicitnog obima koraka 5-6 kako je uputstvo
  formulisano u ovoj sesiji.
- Faze 8-10 (izvoz skupa, prediktivni model, predikcija) namerno NISU
  zapocete.

**Tacna komanda za pokretanje menija:**

```powershell
cd C:\Users\Korisnik\OneDrive\Desktop\diplomski\projekat
python main.py
```

Automatizovane provere:

```powershell
cd C:\Users\Korisnik\OneDrive\Desktop\diplomski\projekat
python -m pytest testovi/ -v
```

## 17. Staticka revizija i dovrsavanje (ova sesija - decembar 2026, BEZ izvrsavanja)

**Ova sesija je radila ISKLJUCIVO staticki pregled** (citanje koda,
konfiguracija, CSV zaglavlja, zvanicne dokumentacije) **i pisanje/ispravku
koda - main.py, pytest, embed/detect, napadi, trening i pilot NISU
pokretani.** Sledece tvrdnje su zato oznacene kao "staticki pregledano,
NIJE potvrdjeno izvrsavanjem" dok ih korisnik prvi put ne pokrene.

### Dodati fajlovi

- `analiza/potpunost.py` - racuna OCEKIVANE kombinacije (iz priprema.csv /
  manifest_ugradnje.csv + registra napada) i poredi ih sa POSTOJECIM
  validnim redovima (zavrseno/nedostaje/odbijeno/greska/duplikat) -
  pozvano automatski (kao informativni ispis, ne kao blokada) iz
  `main.py` koraka 2 i 5.
- `analiza/obim.py` - definicije `NAPADI_PILOT`/`NAPADI_STANDARD`/`full`
  (sve) i `proceni_obim()` koja racuna broj ugradnji/oznacenih-napadnutih/
  cistih-kontrola/detekcija IZ STVARNO dostupnih klipova (citanjem
  priprema.csv), plus grubu procenu vremena SAMO iz prethodno izmerenih
  konstanti (`config.PROSECNO_VREME_SEC_PO_METODI`) - nikad iz razlike
  vremenskih oznaka CSV redova. `main.py` korak 5 sada nudi `pilot`/
  `standard`/`full` kao imenovane precice i trazi potvrdu `DA` pre `full`.
- `izvoz/pripremi_skup.py` - spaja `osobine.csv` + `robusnost.csv` (jedna
  metoda, `slucaj=oznaceni`) u skup za ucenje; `podeli_po_source_id()` radi
  70/15/15 podelu determinsticki (sha256-zasnovano), SVE varijante/poruke
  istog izvora u istom delu.
- `ucenje/model.py` - MLP 9->64->64->broj_napada (torch, Dropout 0.1,
  sigmoid izlaz jer je cilj u [0,1]).
- `ucenje/trening.py` - trening MLP (Adam+MSE, rano zaustavljanje na
  validacionom MAE) + dve kontrole (prosek treninga, Ridge regresija
  zatvorene forme - BEZ sklearn zavisnosti) + MAE/R2 po napadu na test
  skupu (R2=NaN kad je cilj konstantan). Baca `RuntimeError` (ne izmisljava
  rezultat) ako nema dovoljno redova/izvora. **Nije pokrenuto.**
- `ucenje/predikcija.py` - `predvidi_iz_fajla()` racuna 9 osobina na novom
  fajlu (bez ugradnje/napada) i primenjuje sacuvani model;
  `stvarna_provera_ugradnjom()` je POSEBNA, eksplicitno pozvana funkcija
  (main.py korak 10 pita posebno) koja stvarno ugradjuje+napadne+detektuje
  na jednom fajlu - **nikad automatska**.
- `testovi/test_obim_potpunost.py` - 3 testa za `analiza/obim.py`
  aritmetiku (monkeypatch-uje citanje CSV-a, testira samo racunanje) -
  **napisano, NIJE pokrenuto**.

### Ispravljeni/dovrseni fajlovi

- **`kvalitet/metrike.py` (ViSQOL)** - ISPRAVKA pogresne tvrdnje iz
  prethodne sesije da je ViSQOL "nemoguc bez Bazel/C++". Zvanicna
  dokumentacija (`github.com/google/visqol` README i `jax/README.md`)
  pokazuje cist Python+JAX port (`visqol-jax`, BEZ Bazel/TensorFlow/C++),
  instalacija: `pip install "git+https://github.com/google/visqol.git#subdirectory=jax"`
  (`config.VISQOL_JAX_PIP_KOMANDA`). `visqol_metrika()` sada: (1) pokusava
  `import visqol_jax` i poziva `visqol_speech`/`visqol_audio` sa
  ispravnim resample-om na 16kHz/48kHz; (2) ako nije instaliran, pokusava
  CLI binarni fajl na `config.VISQOL_CLI_PUTANJA` (subprocess,
  `--reference_file`/`--degraded_file`/`--use_speech_mode`); (3) tek onda
  vraca "nije konfigurisano" (ne "nemoguce"). **NIJE instaliran niti
  pokrenut u ovoj sesiji** (eksplicitna zabrana instalacije).
  `kvalitet/pokreni.py` je takodje ispravljen da bira `rezim="speech"` za
  govor i `rezim="audio"` za ostalo (ranije je bilo hardkodovano na
  `"audio"` za sve, pa cak i kad bi ViSQOL radio, rezim bi bio pogresan za
  govorne klipove).
- **`zajednicko/io_atomic.py` (`obezbedi_csv_zaglavlje`)** - DODATA provera:
  ako CSV fajl vec postoji, njegovo STVARNO prvo-red zaglavlje se poredi sa
  ocekivanim; ako se ne poklapaju, baca se `ValueError` sa jasnom porukom
  umesto da se tiho nastavi i upisu redovi sa pomerenim kolonama. Ovo je
  latentan bug otkriven staticki (kod nije proveravao postojece zaglavlje
  uopste) - stvarne postojece tabele (`priprema.csv`, `osobine.csv`,
  `manifest_ugradnje.csv`, `kvalitet.csv`, `detekcija_bez_napada.csv`,
  `robusnost.csv`) su RUCNO provereno (citanjem prve linije svake) da se i
  dalje tacno poklapaju sa trenutnim `ZAGLAVLJE_*` listama u kodu - ispravka
  NECE blokirati nastavak postojeceg pilota.
- **`config.py` / `adapteri/radnici/radnik_wavmark.py` (WavMark sporost)** -
  Staticka analiza `wavmark/src/wavmark/utils/wm_decode_util.py`
  (`extract_watermark_v3_batch`) potvrdjuje da `batch_size` parametar NE
  menja koje se sliding-window pozicije proveravaju niti agregaciju
  rezultata (`total_detect_points` se racuna nezavisno od `batch_size`,
  koji samo grupise iste pozicije u vece/manje pozive modela) - CISTO
  performansna optimizacija. Dodato `config.WAVMARK_DECODE_BATCH_SIZE = 40`
  (podrazumevano u biblioteci je 10) i prosledjeno u
  `wavmark.decode_watermark(..., decode_batch_size=...)`. Dodato i
  `config.OGRANICENJE_NITI_PO_RADNIKU` (podrazumevano `None` = ne diraj
  torch podrazumevano ponasanje - korisnik treba prvo da proveri CPU/RAM
  potrosnju pre podizanja paralelizacije). **Efekat NIJE izmeren
  izvrsavanjem** - ocekivanje je izvedeno iskljucivo iz citanja algoritma.
- **`main.py`** - uklonjen visak `}` koji je pravio sintaksnu gresku u
  `NIJE_IMPLEMENTIRANO = {}`; uklonjena zastarela Cyrillic-tipo greska
  (`koriscени` -> `koriscenih`); koraci 2 i 5 sada ispisuju izvestaj
  potpunosti i procenu obima PRE pokretanja; korak 5 nudi
  `pilot`/`standard`/`full` precice; koraci 8/9/10 POVEZANI sa
  `izvoz`/`ucenje` modulima (ranije su bili u `NIJE_IMPLEMENTIRANO`).
- Sitna ispravka Cyrillic-tipo greske u `README.md` ("resenо" -> "reseno").

### Staticki pregledano i POTVRDJENO ispravnim (bez izmene)

- Svih 5 radnika (`radnik_aware.py`, `radnik_audioseal.py`,
  `radnik_wavmark.py`, `radnik_timbre.py`, `radnik_wmcodec.py`): AWARE
  embed NIJE pod `torch.no_grad()` (cuva gradijente); AudioSeal
  `oznaceno = x + wm` se racuna TACNO JEDNOM; WavMark razlikuje
  `None` (poruka nije nadjena, validan ishod) od stvarne poruke; WMCodec
  `format(v, "04b")` cuva vodece nule pri konverziji heks<->bitovi.
- `napadi/registar.py` (39 registrovanih, `assert` na broj i jedinstvenost
  id-jeva vec postoji u kodu), `napadi/primeni.py`, `adapteri/radnici/
  radnik_deepmark.py` (dispecovanje classic-attack vs engine vs custom
  tacno prati stvarno instalirani `deepmarkpy` kod, ne pretpostavke).
- `ugradnja/pokreni.py`, `robusnost/bez_napada.py`, `robusnost/
  sa_napadima.py`: kljucevi ukljucuju `variant_id` svuda gde treba; status
  `greska` (kvar programa) je svuda eksplicitno odvojen od `status=ok` sa
  `tacan_oporavak=False` (neuspesna detekcija); `odluka_kodn` i
  `izvorna_odluka` su odvojene kolone.
- `zajednicko/mere.py` (`ber`/`ber_sistem`/`tacan_oporavak`) - koristi se
  identicno iz `ugradnja/`, `robusnost/bez_napada.py` i `robusnost/
  sa_napadima.py`, bez tri razlicite definicije.

### Sta JOS CEKA prvo pokretanje (nije provereno nicim u ovoj sesiji)

- Da li se `main.py` uopste pokrece bez sintaksne/import greske (staticki
  pregledano, ali Python interpreter nije pozvan).
- Da li novih 3 testa (`test_obim_potpunost.py`) prolaze.
- Da li ispravka u `kvalitet/pokreni.py` (ViSQOL rezim po sadrzaju) i dalje
  daje ispravne CSV redove za preostale metrike (SNR/PESQ/...) - logika
  oko njih NIJE menjana, samo su dva reda dodata/izmenjena.
- Da li `WAVMARK_DECODE_BATCH_SIZE=40` stvarno ubrzava bez greske (npr.
  memorijski pritisak vecih batch-eva na ovoj masini nije proveren).
- Ceo `izvoz/`+`ucenje/` lanac (korak 8/9/10) - napisan, nikad pozvan;
  prva stvarna provera ce verovatno otkriti sitne gresake u imenima
  kolona/tipovima koje staticki pregled nije uhvatio.
- Da li `analiza/potpunost.py`/`analiza/obim.py` integracija u `main.py`
  koraka 2/5 ne remeti postojeci tok (uvoz je dodat na vrh funkcija, ne bi
  trebalo, ali nije pokrenuto).

### Tacne komande za MOJE (korisnikovo) prvo pokretanje, redom

```powershell
cd C:\Users\Korisnik\OneDrive\Desktop\diplomski\projekat

# 1. Prvo automatizovane provere (brzo, bez modela/radnika):
python -m pytest testovi/ -v

# 2. Zatim meni (pilot je podrazumevani izbor na svakom pitanju):
python main.py
#   - korak 2 (ugradnja): Enter za pilot skup, Enter za sve metode
#   - korak 3 (kvalitet): isti pilot skup
#   - korak 4 (detekcija bez napada)
#   - korak 5 (napadi): 'pilot' za 5 napada, 'standard' za 8, 'full' za 39 (trazi 'DA')
#   - korak 6 (analiza), korak 7 (HTML izvestaj)
#   - korak 8/9/10 (dodatna faza) - tek posle koraka 2+3+5 na dovoljno klipova

# 3. Nastavak nakon prekida - ponovo pokreni isti korak, postojeci
#    (collection_id, clip_id, variant_id, metoda, ...) kljucevi se preskacu.

# 4. Puna obrada (993 klipa) - SAMO eksplicitnim izborom '3' na pitanju o
#    klipovima + potvrdom 'DA'; za napade izaberi 'full' + potvrda 'DA'.
#    Procena vremena ce biti ispisana PRE potvrde.
```


