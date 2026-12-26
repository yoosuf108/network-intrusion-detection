"""Module 1: data preprocessing and sliding-window sequence construction.

Raw CIC-IDS2017 CSV files -> clean numeric features -> Min-Max scaling to [0, 1]
-> sequences of WINDOW consecutive network flows for the CNN-LSTM model.
"""
import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

WINDOW = 10        # flows per sequence
BLOCK = 200        # consecutive flows that always stay in the same split
SEED = 42

DATASET_FILES = [
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
]

# "Destination Port" is dropped so the model learns traffic behaviour instead of
# memorising which port each attack used. The other column is an exact duplicate.
DROP_COLUMNS = ["Destination Port", "Fwd Header Length.1"]


def clean_label(label):
    """The web attack labels contain a broken dash character in the original files."""
    label = str(label).strip()
    if label.startswith("Web Attack"):
        return "Web Attack - " + label.split(" ", 3)[-1].strip()
    return label


def load_file(path):
    """Read one CSV; return (features as float32 DataFrame, labels)."""
    df = pd.read_csv(path, encoding="latin1", low_memory=False)
    df.columns = df.columns.str.strip()
    labels = df.pop("Label").map(clean_label)
    df = df.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    keep = df.notna().all(axis=1)
    return df[keep].astype("float32").reset_index(drop=True), labels[keep].reset_index(drop=True)


def load_dataset(folder="dataset"):
    """Load every file in capture order and remove exact duplicate records.

    Returns features, labels and the index of the file each row came from.
    """
    frames, labels, file_ids = [], [], []
    for i, name in enumerate(DATASET_FILES):
        path = os.path.join(folder, name)
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} is missing. Run: python download_dataset.py")
        x, y = load_file(path)
        print(f"  {name}: {len(x):,} records", flush=True)
        frames.append(x)
        labels.append(y)
        file_ids.append(np.full(len(x), i))
    x = pd.concat(frames, ignore_index=True)
    y = pd.concat(labels, ignore_index=True)
    file_ids = np.concatenate(file_ids)

    # Compared with the port still included: scan probes to different ports are
    # separate events, not duplicates.
    row_hash = pd.util.hash_pandas_object(x, index=False) ^ pd.util.hash_pandas_object(y, index=False)
    keep = ~row_hash.duplicated().to_numpy()
    print(f"  removed {(~keep).sum():,} duplicate records, {keep.sum():,} left", flush=True)
    x = x.drop(columns=DROP_COLUMNS)
    return x[keep].reset_index(drop=True), y[keep].to_numpy(), file_ids[keep]


def split_blocks(labels, file_ids, seed=SEED):
    """Split into train/validation/test (70/10/20) by blocks of consecutive flows.

    Neighbouring windows share flows, so splitting single windows at random would
    put nearly identical samples in both train and test and inflate the accuracy.
    Returns (block id per row, {split name: block ids}).
    """
    position = np.concatenate([np.arange(n) for n in np.bincount(file_ids) if n])
    keys = pd.Series(file_ids * 1_000_000 + position // BLOCK)
    blocks = keys.factorize()[0]

    # Group blocks by the rarest class inside, so every class reaches every split.
    counts = pd.Series(labels).value_counts()
    rarity = pd.Series(labels).map(counts.rank(method="first"))
    rarest = rarity.groupby(blocks).min()

    rng = np.random.default_rng(seed)
    split = {"train": [], "val": [], "test": []}
    for _, group in rarest.groupby(rarest):
        ids = rng.permutation(group.index.to_numpy())
        n_test = max(1, round(0.2 * len(ids))) if len(ids) > 1 else 0
        n_val = max(1, round(0.1 * len(ids))) if len(ids) > 2 else 0
        split["test"].append(ids[:n_test])
        split["val"].append(ids[n_test:n_test + n_val])
        split["train"].append(ids[n_test + n_val:])
    return blocks, {k: np.concatenate(v) for k, v in split.items()}


def window_ends(blocks, wanted):
    """Row numbers where a full window ends without leaving its block."""
    ends = np.arange(WINDOW - 1, len(blocks))
    ends = ends[blocks[ends] == blocks[ends - WINDOW + 1]]
    return ends[np.isin(blocks[ends], wanted)]


def make_windows(x, ends):
    """Stack the sliding windows that end at the given rows: (n, WINDOW, features)."""
    return x[ends[:, None] + np.arange(-WINDOW + 1, 1)]


class Preprocessor:
    """Noise-reducing log transform, Min-Max scaling and label encoding."""

    def __init__(self):
        self.scaler = MinMaxScaler(clip=True)
        self.encoder = LabelEncoder()
        self.columns = []

    @staticmethod
    def _log(x):
        # Packet counts and durations span 9 orders of magnitude; without this
        # step Min-Max scaling squeezes almost every value to 0.
        return np.sign(x) * np.log1p(np.abs(x))

    def fit(self, frame, labels, train_rows):
        train = frame.iloc[train_rows]
        self.columns = [c for c in frame.columns if train[c].nunique() > 1]
        self.scaler.fit(self._log(train[self.columns].to_numpy()))
        self.encoder.fit(labels)
        return self

    def transform(self, frame):
        x = frame[self.columns].to_numpy(dtype="float32")
        return self.scaler.transform(self._log(x)).astype("float32")
