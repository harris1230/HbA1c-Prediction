import pandas as pd
from pathlib import Path

from config import DATASET_DIR, LABEL_FILE, INDEX_FILE


def load_labels():
    """
    Load HbA1c labels and remove duplicate patient IDs.
    """

    labels = pd.read_csv(LABEL_FILE)

    labels = labels.drop_duplicates(
        subset="patient_id",
        keep="first"
    )

    return dict(
        zip(
            labels["patient_id"],
            labels["glycated_hemoglobin"]
        )
    )


def build_dataset_index():

    label_dict = load_labels()

    records = []

    folders = sorted(DATASET_DIR.iterdir())

    for folder in folders:

        if not folder.is_dir():
            continue

        name = folder.name

        patient_id = int(name.split("_")[0])

        recording = "before"

        if "after" in name.lower():
            recording = "after"

        record = {

            "patient_id": patient_id,

            "recording": recording,

            "blue_path": folder / "rPPG_signals_Blue.csv",

            "green_path": folder / "rPPG_signals_Green.csv",

            "red_path": folder / "rPPG_signals_Red.csv",

            "chrom_path": folder / "rPPG_signals_Chrom.csv",

            "HbA1c": label_dict.get(patient_id)

        }

        records.append(record)

    df = pd.DataFrame(records)

    df.to_csv(INDEX_FILE, index=False)

    print(df.head())

    print()

    print("Dataset Index Created")

    print("Samples :", len(df))

    print("Patients :", df.patient_id.nunique())


if __name__ == "__main__":
    build_dataset_index()