import pandas as pd

from config import INDEX_FILE

from preprocessing import (
    load_signal,
    preprocess_signal,
)

from segmentation import create_windows

from feature_extraction import extract_all_features


def process_dataset():

    # Load dataset index
    df = pd.read_csv(INDEX_FILE)

    

    all_features = []

    for idx, row in df.iterrows():

        print(
            f"Processing {idx + 1}/{len(df)} : "
            f"Patient {row['patient_id']} ({row['recording']})"
        )

        # -----------------------------
        # Load Signal
        # -----------------------------
        signal = load_signal(row["red_path"])

        # -----------------------------
        # Preprocess Signal
        # (Transient Removal + Detrend + Bandpass)
        # -----------------------------
        filtered_signal = preprocess_signal(signal)

        # -----------------------------
        # Segmentation
        # -----------------------------
        windows = create_windows(filtered_signal)

        # -----------------------------
        # Feature Extraction
        # -----------------------------
        feature_df = extract_all_features(windows)

        # -----------------------------
        # Add Metadata
        # -----------------------------
        feature_df["patient_id"] = row["patient_id"]
        feature_df["recording"] = row["recording"]
        feature_df["HbA1c"] = row["HbA1c"]

        all_features.append(feature_df)

    # Merge all recordings
    dataset = pd.concat(all_features, ignore_index=True)

    return dataset


if __name__ == "__main__":

    dataset = process_dataset()

    print("\nDataset Shape:", dataset.shape)
    print(dataset.head())

    dataset.to_csv("data/features.csv", index=False)

    print("\nFeature dataset saved successfully!")