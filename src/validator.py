import pandas as pd

from config import INDEX_FILE


def validate():

    df = pd.read_csv(INDEX_FILE)

    print("=" * 40)

    print("Dataset Validation")

    print("=" * 40)

    print()

    print("Total Samples :", len(df))

    print("Unique Patients :", df.patient_id.nunique())

    print()

    print("Missing HbA1c :", df.HbA1c.isna().sum())

    print()

    files = [
        "blue_path",
        "green_path",
        "red_path",
        "chrom_path"
    ]

    for file in files:

        missing = (~df[file].apply(lambda x: __import__("os").path.exists(x))).sum()

        print(file, "Missing :", missing)

    print()

    print("Validation Complete")


if __name__ == "__main__":

    validate()