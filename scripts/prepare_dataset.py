"""Download only MVTec bottle from a pinned, license-compatible public mirror."""

import argparse
import hashlib
import json
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

REVISION = "c75b39616f84db43677bcc8228caaafaf5096d7f"
REPO = "https://huggingface.co/datasets/foersben/mvtec-ad"
DOWNLOAD_ATTEMPTS = 4


def fetch(url: str) -> bytes:
    """Fetch with retries for transient public-server failures."""
    if not url.startswith("https://huggingface.co/"):
        msg = "Only the public Hugging Face HTTPS endpoint is permitted"
        raise ValueError(msg)
    for attempt in range(DOWNLOAD_ATTEMPTS):
        try:
            with urllib.request.urlopen(url, timeout=90) as response:  # noqa: S310 - endpoint restricted above
                return response.read()
        except OSError:
            if attempt == DOWNLOAD_ATTEMPTS - 1:
                raise
            time.sleep(2**attempt)
    msg = "Download failed"
    raise RuntimeError(msg)


def main() -> None:  # noqa: C901 - download, checksum and split-integrity stages
    """Download and validate every bottle file against mirror hashes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("datasets/mvtec-ad"))
    args = parser.parse_args()
    manifest_url = f"https://huggingface.co/api/datasets/foersben/mvtec-ad/tree/{REVISION}/bottle?recursive=true&limit=1000"
    entries = json.loads(fetch(manifest_url))
    entries = [entry for entry in entries if entry["type"] == "file"]

    def download(entry: dict) -> dict:
        path = args.root / entry["path"]
        expected = entry.get("lfs", {}).get("oid")
        data = path.read_bytes() if path.exists() else b""
        if len(data) != entry["size"] or (expected and hashlib.sha256(data).hexdigest() != expected):
            data = fetch(f"{REPO}/resolve/{REVISION}/{entry['path']}")
            if len(data) != entry["size"]:
                msg = f"Size mismatch: {path}"
                raise ValueError(msg)
            if expected and hashlib.sha256(data).hexdigest() != expected:
                msg = f"SHA256 mismatch: {path}"
                raise ValueError(msg)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        if path.suffix == ".png":
            with Image.open(path) as image:
                image.verify()
        return {"path": entry["path"], "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}

    with ThreadPoolExecutor(max_workers=8) as pool:
        records = list(pool.map(download, entries))
    counts = dict(Counter("/".join(record["path"].split("/")[:3]) for record in records))
    expected_counts = {
        "bottle/train/good": 209,
        "bottle/test/good": 20,
        "bottle/test/broken_large": 20,
        "bottle/test/broken_small": 22,
        "bottle/test/contamination": 21,
    }
    for split, expected in expected_counts.items():
        if counts.get(split) != expected:
            msg = f"Incomplete split: {split}: {counts.get(split)} != {expected}"
            raise ValueError(msg)
    for path in (args.root / "bottle/test").glob("*/*.png"):
        if path.parent.name != "good":
            mask = args.root / "bottle/ground_truth" / path.parent.name / f"{path.stem}_mask.png"
            if not mask.exists():
                raise FileNotFoundError(mask)
    manifest = {
        "source": REPO,
        "revision": REVISION,
        "license": "CC-BY-NC-SA-4.0",
        "counts": counts,
        "integrity": "SHA256 against mirror LFS hashes plus PNG decode; not independently byte-verified against MVTec archive",
        "files": records,
    }
    args.root.mkdir(parents=True, exist_ok=True)
    (args.root / "bottle_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(counts, indent=2), flush=True)  # noqa: T201 - CLI result


if __name__ == "__main__":
    main()
