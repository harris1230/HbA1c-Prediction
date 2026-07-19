import pandas as pd
import pandas as pd
import matplotlib.pyplot as plt

from config import INDEX_FILE

from config import INDEX_FILE

def compare_channels():

    df = pd.read_csv(INDEX_FILE)

    sample = df.iloc[0]

    channels = {
        "Red": sample["red_path"],
        "Green": sample["green_path"],
        "Blue": sample["blue_path"],
        "CHROM": sample["chrom_path"]
    }

    plt.figure(figsize=(15,10))

    for i, (name, path) in enumerate(channels.items(), start=1):

        signal = pd.read_csv(path, header=None)

        signal = signal.iloc[0,1:].astype(float)

        plt.subplot(4,1,i)

        plt.plot(signal.iloc[:1000])

        plt.title(name)

        plt.grid(True)

    plt.tight_layout()

    plt.savefig("results/channel_comparison.png")

    plt.show()

def check_signal_lengths():

    df = pd.read_csv(INDEX_FILE)

    lengths = []

    for _, row in df.head(20).iterrows():

        signal = pd.read_csv(
            row["red_path"],
            header=None
        )

        length = signal.shape[1] - 1

        lengths.append(length)

    lengths = pd.Series(lengths)

    print("=" * 50)
    print("Signal Length Summary")
    print("=" * 50)

    print(lengths.describe())

    print("\nUnique Lengths")

    print(lengths.value_counts().sort_index())



def inspect_signal():

    df = pd.read_csv(INDEX_FILE)

    # Take the first recording
    sample = df.iloc[0]

    print("=" * 50)
    print("Sample Information")
    print("=" * 50)

    print(f"Patient ID : {sample['patient_id']}")
    print(f"Recording  : {sample['recording']}")
    print(f"HbA1c      : {sample['HbA1c']}")

    # Read Red channel
    signal = pd.read_csv(sample["red_path"], header=None)

    print("\nShape:")
    print(signal.shape)

    print("\nFirst 5 rows:")
    print(signal.head())

    print("\nLast 5 rows:")
    print(signal.tail())

    print("\nSignal Shape :", signal.shape)

    signal = signal.iloc[0, 1:].astype(float)

    print("Signal Length :", len(signal))

    print("Mean :", signal.mean())
    print("Std  :", signal.std())
    print("Min  :", signal.min())
    print("Max  :", signal.max())

    plt.figure(figsize=(15,5))

    plt.figure(figsize=(15,5))

# First 1000 samples
    plt.plot(signal.iloc[:1000])

    plt.title("First 1000 Samples - Red Channel")

    plt.xlabel("Samples")
    plt.ylabel("Amplitude")

    plt.grid(True)

    plt.tight_layout()

    plt.savefig("results/red_first1000.png")

    plt.show()

    plt.title("Raw Red Channel rPPG Signal")

    plt.xlabel("Samples")

    plt.ylabel("Amplitude")

    plt.grid(True)

    plt.tight_layout()

    plt.savefig("results/red_signal.png")

    plt.show()

def plot_hba1c_distribution():
    df = pd.read_csv(INDEX_FILE)

    plt.figure(figsize=(10, 5))

    plt.hist(
        df["HbA1c"],
        bins=20,
        edgecolor="black"
    )

    plt.title("HbA1c Distribution")
    plt.xlabel("HbA1c")
    plt.ylabel("Number of Recordings")

    plt.grid(True)

    plt.tight_layout()

    plt.savefig("results/hba1c_distribution.png")

    plt.show()


def dataset_summary():

    df = pd.read_csv(INDEX_FILE)

    print("=" * 50)
    print("DATASET SUMMARY")
    print("=" * 50)

    print(f"Total Recordings : {len(df)}")
    print(f"Unique Patients  : {df['patient_id'].nunique()}")

    print("\nRecording Types")

    print(df["recording"].value_counts())

    print("\nHbA1c Statistics")

    print(df["HbA1c"].describe())

    


if __name__ == "__main__":
    dataset_summary()
    plot_hba1c_distribution()
    inspect_signal()
    check_signal_lengths()
    compare_channels()