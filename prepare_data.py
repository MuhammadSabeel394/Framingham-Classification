
import pandas as pd
from pathlib import Path
from urllib.request import urlretrieve

# Dataset download URL
DATA_URL = (
    "https://raw.githubusercontent.com/"
    "phatgme/framingham/master/framingham.csv"
)

DATA_FILE = Path("framingham.csv")


def prepare_data():
    print("Downloading Framingham dataset...")

    if not DATA_FILE.exists():
        urlretrieve(DATA_URL, DATA_FILE)

    df = pd.read_csv(DATA_FILE)

    print("\nDataset downloaded successfully!")
    print("Dataset shape:", df.shape)

    print("\nFirst five records:")
    print(df.head())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nTarget distribution:")
    print(df["TenYearCHD"].value_counts())

    print("\nDataset information:")
    print(df.info())

    print("\nData preparation completed!")


if __name__ == "__main__":
    prepare_data()
