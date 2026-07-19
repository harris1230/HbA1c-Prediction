import numpy as np
import pandas as pd

from scipy.signal import find_peaks
from scipy.stats import skew, kurtosis

from preprocessing import (
    normalize_signal,
    load_signal,
    remove_initial_transient,
    detrend_signal,
    bandpass_filter,
)

from segmentation import create_windows
from config import INDEX_FILE

from scipy.fft import rfft, rfftfreq
from scipy.stats import entropy


# ==========================================================
# Peak Detection
# ==========================================================

def detect_peaks(window, fs=30):

    peaks, _ = find_peaks(
        window,
        distance=int(0.5 * fs),
        prominence=0.1
    )

    return peaks

# ==========================================================
# VPG & APG
# ==========================================================

def compute_vpg(window):
    """
    First derivative of PPG.
    """
    return np.gradient(window)


def compute_apg(window):
    """
    Second derivative of PPG.
    """
    vpg = compute_vpg(window)
    return np.gradient(vpg)


# ==========================================================
# Morphological Feature Helper Functions
# ==========================================================

def extract_heart_rate(window, fs=30):

    peaks = detect_peaks(window, fs)

    if len(peaks) < 2:
        return np.nan

    intervals = np.diff(peaks) / fs

    return 60 / np.mean(intervals)


def number_of_peaks(window):

    return len(detect_peaks(window))


def mean_peak_amplitude(window):

    peaks = detect_peaks(window)

    if len(peaks) == 0:
        return np.nan

    return np.mean(window[peaks])


def peak_to_peak_interval(window, fs=30):

    peaks = detect_peaks(window, fs)

    if len(peaks) < 2:
        return np.nan

    return np.mean(np.diff(peaks) / fs)


def peak_interval_variability(window, fs=30):

    peaks = detect_peaks(window, fs)

    if len(peaks) < 2:
        return np.nan

    return np.std(np.diff(peaks) / fs)


def pulse_width(window, fs=30):

    peaks = detect_peaks(window, fs)

    if len(peaks) < 2:
        return np.nan

    return np.mean(np.diff(peaks) / fs)


def pulse_area(window):

    peaks = detect_peaks(window)

    if len(peaks) < 2:
        return np.nan

    areas = []

    for i in range(len(peaks)-1):

        pulse = window[peaks[i]:peaks[i+1]]

        areas.append(
            np.trapezoid(np.abs(pulse))
        )

    return np.mean(areas)


# ==========================================================
# Statistical Features
# ==========================================================

def extract_statistical_features(window):

    return {

        "mean": np.mean(window),

        "std": np.std(window),

        "variance": np.var(window),

        "median": np.median(window),

        "minimum": np.min(window),

        "maximum": np.max(window),

        "range": np.ptp(window),

        "rms": np.sqrt(np.mean(window**2)),

        "skewness": skew(window),

        "kurtosis": kurtosis(window),

    }


# ==========================================================
# Morphological Features
# ==========================================================

def extract_morphological_features(window):

    return {

        "heart_rate": extract_heart_rate(window),

        "num_peaks": number_of_peaks(window),

        "mean_peak_amplitude": mean_peak_amplitude(window),

        "peak_interval": peak_to_peak_interval(window),

        "interval_variability": peak_interval_variability(window),

        "pulse_width": pulse_width(window),

        "pulse_area": pulse_area(window),

    }


# ==========================================================
# Amplitude Features
# ==========================================================

def ac_component(window):

    return np.max(window) - np.min(window)


def dc_component(window):

    return np.mean(window)


def ac_dc_ratio(window):

    ac = ac_component(window)

    dc = dc_component(window)

    if abs(dc) < 1e-8:
        return np.nan

    return ac / dc


def extract_amplitude_features(window):

    return {

        "ac_component": ac_component(window),

        "dc_component": dc_component(window),

        "ac_dc_ratio": ac_dc_ratio(window),

    }

def extract_frequency_features(window, fs=30):

    # FFT
    fft = np.abs(rfft(window))

    freq = rfftfreq(len(window), d=1/fs)

    # Ignore DC component
    fft = fft[1:]
    freq = freq[1:]

    # -------------------------
    # Dominant Frequency
    # -------------------------
    dominant_frequency = freq[np.argmax(fft)]

    # -------------------------
    # Spectral Energy
    # -------------------------
    spectral_energy = np.sum(fft ** 2)

    # -------------------------
    # Spectral Entropy
    # -------------------------
    power = fft ** 2

    power = power / np.sum(power)

    spectral_entropy = entropy(power)

    # -------------------------
    # Spectral Centroid
    # -------------------------
    spectral_centroid = np.sum(freq * fft) / np.sum(fft)

    # -------------------------
    # Band Power (0.7–4 Hz)
    # -------------------------
    band = (freq >= 0.7) & (freq <= 4)

    band_power = np.sum(power[band])

    return {

        "dominant_frequency": dominant_frequency,

        "spectral_energy": spectral_energy,

        "spectral_entropy": spectral_entropy,

        "spectral_centroid": spectral_centroid,

        "band_power": band_power,

    }

# ==========================================================
# VPG Features
# ==========================================================

def extract_vpg_features(window):

    vpg = compute_vpg(window)

    return {

        "vpg_max": np.max(vpg),

        "vpg_min": np.min(vpg),

        "vpg_mean": np.mean(vpg),

        "vpg_std": np.std(vpg),

    }

# ==========================================================
# APG Features
# ==========================================================

def extract_apg_features(window):

    apg = compute_apg(window)

    positive, _ = find_peaks(apg)

    negative, _ = find_peaks(-apg)

    positive_values = apg[positive]
    negative_values = apg[negative]

    a = positive_values[0] if len(positive_values) > 0 else np.nan
    c = positive_values[1] if len(positive_values) > 1 else np.nan
    e = positive_values[2] if len(positive_values) > 2 else np.nan

    b = negative_values[0] if len(negative_values) > 0 else np.nan
    d = negative_values[1] if len(negative_values) > 1 else np.nan

    def safe_ratio(x, y):
        if np.isnan(x) or np.isnan(y) or abs(y) < 1e-8:
            return np.nan
        return x / y

    return {

        "a_wave": a,
        "b_wave": b,
        "c_wave": c,
        "d_wave": d,
        "e_wave": e,

        "b_a_ratio": safe_ratio(b, a),
        "c_a_ratio": safe_ratio(c, a),
        "d_a_ratio": safe_ratio(d, a),
        "e_a_ratio": safe_ratio(e, a),

    }


# ==========================================================
# Master Feature Extraction
# ==========================================================

def extract_all_features(windows):

    feature_list = []

    for window in windows:

        raw_window = window.copy()

        normalized_window = normalize_signal(raw_window)

        features = {}

        # Statistical Features
        features.update(
            extract_statistical_features(normalized_window)
        )

        # Morphological Features
        features.update(
            extract_morphological_features(normalized_window)
        )

        # Amplitude Features
        features.update(
            extract_amplitude_features(raw_window)
        )

        features.update(
             extract_frequency_features(normalized_window)
        )

        features.update(
        extract_vpg_features(normalized_window)
        )

        features.update(
        extract_apg_features(normalized_window)
        )

        feature_list.append(features)

    return pd.DataFrame(feature_list)


# ==========================================================
# Testing
# ==========================================================

if __name__ == "__main__":

    df = pd.read_csv(INDEX_FILE)

    sample = df.iloc[0]

    signal = load_signal(sample["red_path"])

    signal = remove_initial_transient(signal)

    signal = detrend_signal(signal)

    signal = bandpass_filter(signal)

    windows = create_windows(signal)

    feature_df = extract_all_features(windows)

    print(feature_df.head())

    print(feature_df.shape)

    # Peak Detection Visualization
    import matplotlib.pyplot as plt

    window = windows[0]

    peaks = detect_peaks(window)

    plt.figure(figsize=(12,4))
    plt.plot(window, label="PPG")
    plt.plot(peaks, window[peaks], "ro", label="Peaks")
    plt.title("Detected Peaks")
    plt.legend()
    plt.show()