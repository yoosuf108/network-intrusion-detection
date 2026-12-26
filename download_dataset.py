"""Download the 8 CIC-IDS2017 CSV files (about 860 MB). Only needed for training."""
import os
import shutil
import urllib.request

from preprocessing import DATASET_FILES

URL = "https://huggingface.co/datasets/c01dsnap/CIC-IDS2017/resolve/main/"

os.makedirs("dataset", exist_ok=True)
for name in DATASET_FILES:
    path = os.path.join("dataset", name)
    if os.path.exists(path):
        print("already here:", name)
        continue
    print("downloading: ", name, flush=True)
    with urllib.request.urlopen(URL + name) as response, open(path + ".part", "wb") as f:
        shutil.copyfileobj(response, f)
    os.replace(path + ".part", path)
