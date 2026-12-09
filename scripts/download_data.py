"""Download the IBM Telco churn dataset.

The project's pinned checksum identifies the snapshot used for training.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx

DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
DEST = Path("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")
EXPECTED_SHA256 = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"


def main() -> int:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.exists() and hashlib.sha256(DEST.read_bytes()).hexdigest() == EXPECTED_SHA256:
        print(f"Already present: {DEST}")
        return 0

    print(f"Downloading {DATA_URL} -> {DEST}")
    response = httpx.get(DATA_URL, timeout=60, follow_redirects=True)
    response.raise_for_status()
    digest = hashlib.sha256(response.content).hexdigest()
    print(f"sha256: {digest}")

    if digest != EXPECTED_SHA256:
        print(
            f"Checksum mismatch (expected {EXPECTED_SHA256}); download discarded.",
            file=sys.stderr,
        )
        return 1

    with TemporaryDirectory(dir=DEST.parent) as staging:
        staged_path = Path(staging) / DEST.name
        staged_path.write_bytes(response.content)
        staged_path.replace(DEST)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
