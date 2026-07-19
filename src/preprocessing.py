import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from scipy.signal import butter
from scipy.signal import filtfilt
from scipy.signal import detrend

from config import INDEX_FILE

def compare_processing_steps(raw_signal):

    signal1 = remove_initial_transient(raw_signal)
    signal2 = detrend_signal(signal1)
    signal3 = bandpass_filter(signal2)
    signal4 = normalize_signal(signal3)

    signals = [
        ("Raw", raw_signal[:1000]),
        ("Transient Removed", signal1[:1000]),
        ("Detrended", signal2[:1000]),
        ("Filtered", signal3[:1000]),
        ("Normalized", signal4[:1000]),
    ]

    plt.figure(figsize=(15, 12))

    plt.subplot(2,1,1)
    plt.plot(raw_signal[:1000])
    plt.title("Beginning of Recording (0–1000 samples)")
    plt.grid(True)

# Middle of recording
    plt.subplot(2,1,2)
    plt.plot(raw_signal[25000:26000])
    plt.title("Middle of Recording (25000–26000 samples)")
    plt.grid(True)

    plt.tight_layout()

    plt.savefig("results/preprocessing_pipeline.png")
    plt.show()

def remove_initial_transient(signal, seconds=5, fs=30):

    samples = seconds * fs

    return signal[samples:]

def load_signal(path):

    signal = pd.read_csv(path, header=None)

    signal = signal.iloc[0, 1:].astype(float)

    return signal.to_numpy()

def detrend_signal(signal):

    return detrend(signal)

def butter_bandpass(lowcut,
                    highcut,
                    fs,
                    order=4):

    nyquist = fs / 2

    low = lowcut / nyquist

    high = highcut / nyquist

    b, a = butter(order,
                  [low, high],
                  btype="band")

    return b, a

def bandpass_filter(signal,
                    lowcut=0.7,
                    highcut=4,
                    fs=30):

    b, a = butter_bandpass(
        lowcut,
        highcut,
        fs
    )

    return filtfilt(b, a, signal)

def normalize_signal(signal):

    return (signal - np.mean(signal)) / np.std(signal)

def preprocess_signal(signal):
    """
    Complete preprocessing without normalization.
    Returns the filtered signal.
    """

    signal = remove_initial_transient(signal)
    signal = detrend_signal(signal)
    signal = bandpass_filter(signal)

    return signal

if __name__ == "__main__":

    df = pd.read_csv(INDEX_FILE)

    sample = df.iloc[0]

    raw_signal = load_signal(sample["red_path"])

    signal = remove_initial_transient(raw_signal)

    signal = detrend_signal(signal)

    signal = bandpass_filter(signal)

    signal = normalize_signal(signal)

    print(signal.shape)
    print(signal.mean())
    print(signal.std())

    compare_processing_steps(raw_signal)