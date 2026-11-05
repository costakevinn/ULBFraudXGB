"""Download the ULB credit card fraud dataset to data/raw/."""
import os
import sys
import urllib.request
from pathlib import Path

URL = os.environ.get(
    "ULB_URL",
    "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv",
)
DEST = Path(__file__).resolve().parent.parent / "data" / "raw" / "creditcard.csv"

if DEST.exists():
    print(f"already exists: {DEST}")
    sys.exit(0)

DEST.parent.mkdir(parents=True, exist_ok=True)
tmp = DEST.with_suffix(".part")  # renamed only when the download completes
try:
    urllib.request.urlretrieve(URL, tmp)
except Exception as e:
    sys.exit(f"download failed ({e}). Get it from Kaggle (mlg-ulb/creditcardfraud) and save to {DEST}")
tmp.replace(DEST)
print(f"saved {DEST} ({DEST.stat().st_size / 1e6:.0f} MB)")