"""Download BEIR datasets into data/beir/<name>/."""

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{}.zip"
DATASETS = ["scifact", "nfcorpus", "fiqa", "trec-covid"]


def download(name: str, out_root: Path) -> None:
    dest = out_root / name
    if dest.exists():
        print(f"{name}: already present, skipping")
        return
    url = BASE.format(name)
    print(f"{name}: downloading {url}")
    with urllib.request.urlopen(url) as r:
        buf = io.BytesIO(r.read())
    with zipfile.ZipFile(buf) as z:
        z.extractall(out_root)
    print(f"{name}: done -> {dest}")


if __name__ == "__main__":
    root = Path("data/beir")
    root.mkdir(parents=True, exist_ok=True)
    names = sys.argv[1:] or DATASETS
    for n in names:
        download(n, root)
