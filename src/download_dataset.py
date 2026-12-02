"""Download the English MARC split files pinned to a source revision."""

from __future__ import annotations

from pathlib import Path
from urllib.request import urlretrieve

DATASET_REPOSITORY = "goosmanlei/amazon_reviews_multi"
DATASET_REVISION = "a7b1fa9703f1f930d5c8e1a65c5d2774aaab0c85"
SPLITS = ("train", "validation", "test")
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "en"


def download() -> None:
    """Fetch only English files; raw data stays under the ignored data/raw/."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        destination = DATA_DIR / f"{split}.jsonl.gz"
        if destination.exists() and destination.stat().st_size > 0:
            print(f"Already present: {destination}")
            continue
        url = (
            f"https://huggingface.co/datasets/{DATASET_REPOSITORY}/resolve/"
            f"{DATASET_REVISION}/en/{split}.jsonl.gz"
        )
        print(f"Downloading {split} from {DATASET_REVISION} …")
        urlretrieve(url, destination)
        if destination.stat().st_size == 0:
            destination.unlink(missing_ok=True)
            raise RuntimeError(f"Downloaded an empty file for split {split}")
        print(f"Saved {destination} ({destination.stat().st_size:,} bytes)")


if __name__ == "__main__":
    download()

