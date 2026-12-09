import hashlib
from pathlib import Path

import httpx
import pytest
from scripts import download_data


def test_download_repairs_partial_cache_and_reuses_verified_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dest = tmp_path / "customers.csv"
    dest.write_bytes(b"partial")
    snapshot = b"customerID,tenure\na,12\n"
    monkeypatch.setattr(download_data, "DEST", dest)
    monkeypatch.setattr(download_data, "EXPECTED_SHA256", hashlib.sha256(snapshot).hexdigest())
    calls = []

    def get(url: str, **kwargs: object) -> httpx.Response:
        calls.append(url)
        return httpx.Response(200, content=snapshot, request=httpx.Request("GET", url))

    monkeypatch.setattr(download_data.httpx, "get", get)
    assert download_data.main() == 0
    assert dest.read_bytes() == snapshot
    assert download_data.main() == 0
    assert calls == [download_data.DATA_URL]


def test_checksum_mismatch_preserves_existing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dest = tmp_path / "customers.csv"
    dest.write_bytes(b"previous")
    monkeypatch.setattr(download_data, "DEST", dest)
    response = httpx.Response(
        200, content=b"unexpected", request=httpx.Request("GET", "https://example.org")
    )
    monkeypatch.setattr(download_data.httpx, "get", lambda *args, **kwargs: response)
    assert download_data.main() == 1
    assert dest.read_bytes() == b"previous"
