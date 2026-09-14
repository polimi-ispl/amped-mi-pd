import numpy as np
import pandas as pd
import io, ast
from scipy.signal import butter, lfilter
from pydub import AudioSegment

def params_to_dict(params):
    return {
        key: value
        for item in params
        for key, value in [item.split("=")]
    }

def params_to_str(params_dict):
    return "&".join(f"{key}={value}" for key, value in params_dict.items())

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


def aac_compress(signal, sr, bitrate):
    int16 = np.clip(signal * 32767, -32768, 32767).astype(np.int16)
    audio = AudioSegment(int16.tobytes(), frame_rate=sr, sample_width=2, channels=1)
    buffer = io.BytesIO()
    audio.export(buffer, format="mp4", bitrate=bitrate, codec="aac")    
    buffer.seek(0)
    perturbed = AudioSegment.from_file(buffer, format="mp4")
    samples = np.array(perturbed.get_array_of_samples()).astype(np.float32)
    samples /= 32768.0
    signal = samples
    sr = perturbed.frame_rate
    return signal, sr


def opus_compress(signal, sr, bitrate):
    int16 = np.clip(signal * 32767, -32768, 32767).astype(np.int16)
    audio = AudioSegment(int16.tobytes(), frame_rate=sr, sample_width=2, channels=1)
    buffer = io.BytesIO()
    audio.export(buffer, format="ogg", codec="libopus", bitrate=bitrate)    
    buffer.seek(0)
    perturbed = AudioSegment.from_file(buffer, format="ogg")
    samples = np.array(perturbed.get_array_of_samples()).astype(np.float32)
    samples /= 32768.0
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

    if color == "pink":
        exponent = -0.5
    elif color == "brown":
        exponent = -1.0
    else:
        raise ValueError("color must be pink/brown")

    power = np.zeros_like(freqs)
    power[1:] = freqs[1:] ** exponent   

    spectrum = np.fft.rfft(white) * power
    noise = np.fft.irfft(spectrum, n=n_samples)
    noise -= noise.mean() 

    signal_power = np.mean(signal ** 2)
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise *= np.sqrt(noise_power / np.mean(noise ** 2))

    return signal + noise, sr


def bandpass_filter(signal, sr, lowcut=300, highcut=3400, order=5):
    nyq = 0.5 * sr

    low = lowcut / nyq
    high = highcut / nyq

    if not (0 < low < high < 1):
        raise ValueError(
            f"Invalid bandpass parameters: "
            f"sr={sr}, lowcut={lowcut}, highcut={highcut}, "
            f"normalized=({low:.3f}, {high:.3f})"
        )

    b, a = butter(order, [low, high], btype='band')
    return lfilter(b, a, signal), sr


def lowpass_filter(signal, sr, cutoff=3000, order=5):
    nyq = 0.5 * sr
    b, a = butter(order, cutoff / nyq, btype='low')
    return lfilter(b, a, signal), sr


def highpass_filter(signal, sr, cutoff=300, order=5):
    nyq = 0.5 * sr
    b, a = butter(order, cutoff / nyq, btype='high')
    return lfilter(b, a, signal), sr


def apply_perturbation(signal, sr, method="none", params=None):
    if method != "none":
        params = params_to_dict(params)

    if method == "mp3":
        signal, sr = mp3_compress(signal, sr, params["bitrate"])

    elif method == "aac":
        signal, sr = aac_compress(signal, sr, params["bitrate"])

    elif method == "opus":
        signal, sr = opus_compress(signal, sr, params["bitrate"])

    elif method == "white-noise":
        signal, sr = add_white_noise(signal, sr, float(params["snr-db"]))

    elif method == "colored-noise":
        signal, sr = add_colored_noise(signal, sr, float(params["snr-db"]), params["color"])

    elif method == "bandpass":
        signal, sr = bandpass_filter(
            signal, sr, float(params["lowcut"]), float(params["highcut"]), int(params["order"])
        )

    elif method == "lowpass":
        signal, sr = lowpass_filter(
            signal, sr, float(params["cutoff"]), int(params["order"])
        )

    elif method == "highpass":
        signal, sr = highpass_filter(
            signal, sr, float(params["cutoff"]), int(params["order"])
        )


    elif method == "none":
        pass
    else:
        raise ValueError(f"Unknown perturbation method: {method}")

    signal = signal / (np.sqrt(np.mean(signal ** 2)) + 1e-12)
    return signal, sr