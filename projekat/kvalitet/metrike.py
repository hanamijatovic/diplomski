"""Metrike kvaliteta (korak 3): poredjenje tacne reference pre ugradnje
(stvarna_referenca_putanja iz manifest_ugradnje.csv) sa oznacenim signalom.

Sve funkcije rade NAKON poravnanja (kvalitet/poravnanje.py) - ref i test
su vec iste duzine. Kad metrika nije izracunljiva (nedostaje zavisnost,
signal je tisina pa je imenilac 0, PESQ/STOI zahtevaju odredjenu
frekvenciju...), vraca se None - NIKAD 0.0 (eksplicitan zahtev uputstva:
ne popunjavati nedostajuce rezultate nulom).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

EPS = 1e-12


def _snr_db(signal_snaga: float, greska_snaga: float) -> Optional[float]:
    if greska_snaga <= 0:
        return None  # identicni signali (beskonacan SNR) - ne izmisljamo broj
    if signal_snaga <= 0:
        return None
    return float(10 * np.log10(signal_snaga / greska_snaga))


def snr(ref: np.ndarray, test: np.ndarray) -> Optional[float]:
    """Obican SNR: 10*log10(sum(ref^2) / sum((ref-test)^2))."""
    greska = ref - test
    return _snr_db(float(np.sum(ref.astype(np.float64) ** 2)), float(np.sum(greska.astype(np.float64) ** 2)))


def si_snr(ref: np.ndarray, test: np.ndarray) -> Optional[float]:
    """Scale-Invariant SNR (Le Roux i dr. 2019): projektuje test na pravac
    reference (posle oduzimanja srednje vrednosti), pa meri odnos snage
    projekcije i ostatka. Invarijantno na globalno skaliranje AMPLITUDE
    test signala (razlicito od obicnog SNR)."""
    r = ref.astype(np.float64) - np.mean(ref)
    t = test.astype(np.float64) - np.mean(test)
    energija_ref = float(np.dot(r, r))
    if energija_ref <= EPS:
        return None
    alpha = float(np.dot(t, r) / energija_ref)
    s_target = alpha * r
    e_sum = t - s_target
    return _snr_db(float(np.dot(s_target, s_target)), float(np.dot(e_sum, e_sum)))


def snr_izjednaceni_nivo(ref: np.ndarray, test: np.ndarray) -> Optional[float]:
    """SNR sa izjednacenjem NIVOA (RMS) - razlicito od SI-SNR: ovde se test
    samo skalira jednim faktorom da RMS test = RMS ref (prosto izjednacavanje
    glasnoce), BEZ projekcije najmanjih kvadrata koju radi SI-SNR. Meri
    koliko se oblik talasa razlikuje posle sto se iskljuci cista razlika u
    glasnoci (npr. napadi koji menjaju gain)."""
    rms_ref = float(np.sqrt(np.mean(ref.astype(np.float64) ** 2)))
    rms_test = float(np.sqrt(np.mean(test.astype(np.float64) ** 2)))
    if rms_test <= EPS or rms_ref <= EPS:
        return None
    g = rms_ref / rms_test
    test_izjednaceno = test.astype(np.float64) * g
    greska = ref.astype(np.float64) - test_izjednaceno
    return _snr_db(float(np.sum(ref.astype(np.float64) ** 2)), float(np.sum(greska ** 2)))


def promena_amplitude_db(ref: np.ndarray, test: np.ndarray) -> Optional[float]:
    """20*log10(RMS(test)/RMS(ref)) - pozitivno = pojacano, negativno =
    utisano. Ovo je mera PROMENE NIVOA (ne greske/izoblicenja)."""
    rms_ref = float(np.sqrt(np.mean(ref.astype(np.float64) ** 2)))
    rms_test = float(np.sqrt(np.mean(test.astype(np.float64) ** 2)))
    if rms_ref <= EPS:
        return None
    if rms_test <= EPS:
        return None
    return float(20 * np.log10(rms_test / rms_ref))


def lsd(ref: np.ndarray, test: np.ndarray, sr: int, n_fft: int = 512, hop: int = 256,
        pod_dbfs_u_odnosu_na_vrh: float = 90.0) -> Optional[float]:
    """Log-Spectral Distance (dB): STFT magnitude -> 20*log10(|.|+eps) ->
    RMS razlike po frekvencijskim binovima po okviru -> prosek po okvirima.

    Magnitude se PRE racunanja razlike odseca odozdo na
    (vrh_signala_dB - pod_dbfs_u_odnosu_na_vrh) - bez ovoga, binovi koji su
    kod oba signala prakticno tisina (ali razlicit numericki sum/kvantizacija)
    daju ogromne dB razlike koje nisu percepltivno relevantne i dominiraju
    prosekom (standardna praksa pri racunanju LSD-a, npr. Gray & Markel
    1976 koriste slican "floor"; bez njega bi i identican signal + sitan
    beli sum davao LSD od desetina dB zbog binova blizu nule)."""
    import scipy.signal as sps

    if len(ref) < n_fft:
        return None
    _, _, Zr = sps.stft(ref.astype(np.float64), fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    _, _, Zt = sps.stft(test.astype(np.float64), fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    n = min(Zr.shape[1], Zt.shape[1])
    if n == 0:
        return None
    mag_r, mag_t = np.abs(Zr[:, :n]), np.abs(Zt[:, :n])
    vrh = max(float(mag_r.max()), float(mag_t.max()))
    if vrh <= EPS:
        return None
    pod = vrh * (10 ** (-pod_dbfs_u_odnosu_na_vrh / 20))
    Lr = 20 * np.log10(np.maximum(mag_r, pod))
    Lt = 20 * np.log10(np.maximum(mag_t, pod))
    po_okviru = np.sqrt(np.mean((Lr - Lt) ** 2, axis=0))
    return float(np.mean(po_okviru))


def pesq_metrika(ref: np.ndarray, test: np.ndarray, sr: int) -> tuple[Optional[float], str]:
    """PESQ (ITU-T P.862). Zahteva 8kHz (mode='nb') ili 16kHz (mode='wb').
    Vraca (vrednost_ili_None, napomena)."""
    try:
        from pesq import NoUtterancesError, PesqError, pesq as _pesq
    except ImportError:
        return None, "paket 'pesq' nije instaliran"

    if sr == 16000:
        mode = "wb"
    elif sr == 8000:
        mode = "nb"
    else:
        return None, f"PESQ zahteva 8000 ili 16000 Hz, signal je {sr} Hz - nije izracunato"

    try:
        vrednost = _pesq(sr, ref.astype(np.float64), test.astype(np.float64), mode)
        return float(vrednost), f"mode={mode}"
    except Exception as e:  # noqa: BLE001 - biblioteka baca vise razlicitih tipova gresaka
        return None, f"PESQ greska: {type(e).__name__}: {e}"


def stoi_metrika(ref: np.ndarray, test: np.ndarray, sr: int, extended: bool) -> tuple[Optional[float], str]:
    try:
        from pystoi import stoi as _stoi
    except ImportError:
        return None, "paket 'pystoi' nije instaliran"
    if len(ref) < sr // 4:  # pystoi zahteva minimalnu duzinu (~ne definisano strogo, ali vrlo kratki okviri su nepouzdani)
        return None, "signal prekratak za pouzdan STOI"
    try:
        vrednost = _stoi(ref.astype(np.float64), test.astype(np.float64), sr, extended=extended)
        return float(vrednost), ""
    except Exception as e:  # noqa: BLE001
        return None, f"STOI greska: {type(e).__name__}: {e}"


def visqol_metrika(ref: np.ndarray, test: np.ndarray, sr: int, rezim: str) -> tuple[Optional[float], str]:
    """ViSQOL (Google) preko DVA moguca puta, oba OPCIONA (nijedan paket
    nije instaliran u ovoj sesiji - eksplicitna zabrana instalacije):

      1. "visqol_jax" - cist Python+JAX port (bez Bazel/C++/TensorFlow),
         zvanicno: pip install "git+https://github.com/google/visqol.git#subdirectory=jax"
         (videti config.VISQOL_JAX_PIP_KOMANDA). API: visqol_jax.visqol_speech
         / visqol_jax.visqol_audio(ref, test, sample_rate=...).moslqo.
      2. CLI binarni fajl (zvanicni C++ visqol ili visqol-jax CLI) na putanji
         config.VISQOL_CLI_PUTANJA - pozvan preko subprocess sa zvanicnim
         flagovima (--reference_file/--degraded_file/--use_speech_mode).

    rezim: "speech" (16 kHz, --use_speech_mode) ili "audio" (48 kHz, bez tog
    flaga). Ulazni ref/test se RESAMPLE-UJU na ciljnu frekvenciju tog rezima
    pre poziva - ViSQOL zahteva tacno 16 kHz (speech) ili 48 kHz (audio),
    ne "bilo koju" frekvenciju (ranija verzija ovog koda je ovo preskakala).

    ISPRAVKA (ova sesija): raniji izvestaj je tvrdio da ViSQOL "nije moguc"
    na ovoj masini bez Bazel-a. Zvanicna dokumentacija (google/visqol
    README, jax/README) pokazuje da postoji cist-Python put (visqol-jax)
    koji to zaobilazi. Ovaj kod je napisan da ga koristi KAD/AKO bude
    instaliran - NIJE pokrenut niti proveren izvrsavanjem u ovoj sesiji.
    """
    import config as _config

    if rezim not in ("speech", "audio"):
        return None, f"nepoznat ViSQOL rezim: {rezim}"
    ciljna_sr = _config.VISQOL_SPEECH_SR if rezim == "speech" else _config.VISQOL_AUDIO_SR

    try:
        from zajednicko.audio_io import resample as _resample
    except ImportError:
        _resample = None

    def _pripremi(signal: np.ndarray) -> Optional[np.ndarray]:
        if sr == ciljna_sr:
            return np.asarray(signal, dtype=np.float32)
        if _resample is None:
            return None
        return _resample(np.asarray(signal, dtype=np.float32), sr, ciljna_sr)

    ref_p, test_p = _pripremi(ref), _pripremi(test)
    if ref_p is None or test_p is None:
        return None, f"nije moguce resample-ovati sa {sr}Hz na zahtevanih {ciljna_sr}Hz za ViSQOL {rezim} rezim"

    # --- Put 1: visqol_jax (Python API) ---
    try:
        import visqol_jax  # type: ignore
    except ImportError:
        visqol_jax = None

    if visqol_jax is not None:
        try:
            if rezim == "speech":
                rezultat = visqol_jax.visqol_speech(ref_p, test_p, sample_rate=ciljna_sr)
            else:
                rezultat = visqol_jax.visqol_audio(ref_p, test_p, sample_rate=ciljna_sr)
            return float(rezultat.moslqo), f"visqol_jax, mode={rezim}, resample {sr}->{ciljna_sr}Hz"
        except Exception as e:  # noqa: BLE001 - biblioteka moze baciti razlicite tipove gresaka
            return None, f"visqol_jax greska: {type(e).__name__}: {e}"

    # --- Put 2: CLI binarni fajl (config.VISQOL_CLI_PUTANJA) ---
    cli_putanja = _config.VISQOL_CLI_PUTANJA
    if cli_putanja:
        from pathlib import Path as _Path
        if not _Path(cli_putanja).exists():
            return None, f"VISQOL_CLI_PUTANJA podesena na '{cli_putanja}', ali fajl ne postoji"
        try:
            import subprocess
            import tempfile

            import soundfile as _sf

            with tempfile.TemporaryDirectory() as tmp:
                ref_wav = str(_Path(tmp) / "ref.wav")
                deg_wav = str(_Path(tmp) / "deg.wav")
                _sf.write(ref_wav, ref_p, ciljna_sr)
                _sf.write(deg_wav, test_p, ciljna_sr)
                komanda = [cli_putanja, "--reference_file", ref_wav, "--degraded_file", deg_wav, "--verbose"]
                if rezim == "speech":
                    komanda.append("--use_speech_mode")
                izlaz = subprocess.run(komanda, capture_output=True, text=True, timeout=120, check=True)
                for linija in izlaz.stdout.splitlines():
                    if "MOS-LQO" in linija or "moslqo" in linija.lower():
                        import re
                        poklapanje = re.search(r"[-+]?\d*\.\d+|\d+", linija)
                        if poklapanje:
                            return float(poklapanje.group()), f"visqol CLI, mode={rezim}"
                return None, f"visqol CLI izvrsen, ali MOS-LQO nije pronadjen u izlazu: {izlaz.stdout[-300:]}"
        except Exception as e:  # noqa: BLE001
            return None, f"visqol CLI greska: {type(e).__name__}: {e}"

    return None, (
        "ViSQOL nije instaliran/konfigurisan u ovoj sesiji (namerno - instalacija paketa nije "
        f"dozvoljena). Aktivacija: '{_config.VISQOL_JAX_PIP_KOMANDA}' (cist Python, bez Bazel-a) "
        "ILI podesi config.VISQOL_CLI_PUTANJA / promenljivu okruzenja VISQOL_CLI_PUTANJA na "
        "zvanicni visqol/visqol-jax izvrsni fajl. Videti README.md odeljak o ViSQOL podesavanju."
    )
