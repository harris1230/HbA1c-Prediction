import numpy as np


def create_windows(signal, window_size=300, overlap=150):
    """
    Split a 1D PPG signal into overlapping windows.

    Parameters
    ----------
    signal : np.ndarray
        Preprocessed PPG signal.

    window_size : int
        Number of samples in each window.

    overlap : int
        Number of overlapping samples.

    Returns
    -------
    windows : np.ndarray
        Shape -> (num_windows, window_size)
    """

    step = window_size - overlap

    windows = []

    for start in range(0, len(signal) - window_size + 1, step):
        end = start + window_size
        windows.append(signal[start:end])

    return np.array(windows)
from preprocessing import (
    load_signal,
    remove_initial_transient,
    detrend_signal,
    bandpass_filter,
    normalize_signal,
)

from config import INDEX_FILE
import pandas as pd

if __name__ == "__main__":

    df = pd.read_csv(INDEX_FILE)

    sample = df.iloc[0]

    signal = load_signal(sample["red_path"])

    signal = remove_initial_transient(signal)
    signal = detrend_signal(signal)
    signal = bandpass_filter(signal)
    signal = normalize_signal(signal)

    windows = create_windows(signal)

    print("Signal shape :", signal.shape)
    print("Windows shape:", windows.shape)
    print("One window   :", windows[0].shape)

import pandas as pd

index_df = pd.read_csv("data/dataset_index.csv")
print("dataset_index.csv")
print(index_df.columns)
print(index_df.head())

print("\n" + "="*60 + "\n")

gt_df = pd.read_csv("data/GH_GT_.csv")
print("GH_GT_.csv")
print(gt_df.columns)
print(gt_df.head())