import numpy as np
import pandas as pd
import io
from scipy.signal import butter, lfilter
from pydub import AudioSegment


def mp3_compress(signal, sr, bitrate):
    int16 = np.clip(signal * 32767, -32768, 32767).astype(np.int16)
    audio = AudioSegment(
        int16.tobytes(), frame_rate=sr, sample_width=2, channels=1
    )
    buffer = io.BytesIO()
    audio.export(buffer, format="mp3", bitrate=bitrate)
    buffer.seek(0)
    perturbed = AudioSegment.from_mp3(buffer)
    samples = np.array(perturbed.get_array_of_samples()).astype(np.float32)
    samples /= np.max(np.abs(samples)) + 1e-12
    signal = samples
    sr = perturbed.frame_rate
    return signal, sr

def add_white_noise(signal, sr, snr_db):
    signal_power = np.mean(signal ** 2)
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise = np.random.normal(0, np.sqrt(noise_power), signal.shape)
    signal = signal + noise
    return signal, sr

def add_colored_noise(signal, sr, snr_db, color="pink"):
    n_samples = len(signal)
    white = np.random.randn(n_samples)

    freqs = np.fft.rfftfreq(n_samples)
    freqs[0] = 1e-10

    if color == "pink":
        power = freqs ** (-0.5)
    elif color == "brown":
        power = freqs ** (-1.0)
    else:
        raise ValueError("color must be pink/brown")

    spectrum = np.fft.rfft(white) * power
    noise = np.fft.irfft(spectrum, n=n_samples)

    signal_power = np.mean(signal ** 2)
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise *= np.sqrt(noise_power / np.mean(noise ** 2))
    noise = noise / np.std(noise)
    signal = signal + noise

    return signal, sr


def telephone_bandpass(signal, sr, lowcut=300, highcut=3400, order=5):
    nyq = 0.5 * sr
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return lfilter(b, a, signal), sr


def apply_perturbation(signal, sr, method="none", params=None):
    params = params if params is not None else {}

    if method == "mp3":
        signal, sr = mp3_compress(signal, sr, params["bitrate"])

    elif method == "white_noise":
        signal, sr = add_white_noise(signal, sr, params["snr_db"])

    elif method == "colored_noise":
        signal, sr = add_colored_noise(signal, sr, params["snr_db"], params["color"])

    elif method == "telephone":
        signal, sr = telephone_bandpass(
            signal, sr, params["lowcut"],params["highcut"], params["order"]
        )
    
    elif method == "none":
        pass
    else:
        raise ValueError(f"Unknown perturbation method: {method}")

    signal = signal / (np.sqrt(np.mean(signal ** 2)) + 1e-12)
    return signal, sr