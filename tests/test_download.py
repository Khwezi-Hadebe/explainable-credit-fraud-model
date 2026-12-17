import io
import zipfile
from pathlib import Path

import pytest

from credit_risk.config import RAW_FILE_NAME
from credit_risk.download import DownloadError, download_dataset


def zip_bytes(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zipped:
        for name, content in files.items():
            zipped.writestr(name, content)
    return buffer.getvalue()


def test_extracts_only_the_expected_file(tmp_path: Path) -> None:
    archive = zip_bytes({RAW_FILE_NAME: b"spreadsheet", "../evil.txt": b"nope"})
    target = tmp_path / "raw" / RAW_FILE_NAME
    path = download_dataset(target, fetch=lambda _: archive, min_bytes=0)
    assert path.read_bytes() == b"spreadsheet"
    assert not (tmp_path / "evil.txt").exists()


def test_skips_download_when_file_exists(tmp_path: Path) -> None:
    target = tmp_path / RAW_FILE_NAME
    target.write_bytes(b"already here")

    def fail(_: str) -> bytes:
        raise AssertionError("should not fetch")

    assert download_dataset(target, fetch=fail).read_bytes() == b"already here"


def test_rejects_tiny_responses(tmp_path: Path) -> None:
    with pytest.raises(DownloadError, match="only"):
        download_dataset(tmp_path / RAW_FILE_NAME, fetch=lambda _: b"<html>error</html>")


def test_rejects_non_zip_and_missing_member(tmp_path: Path) -> None:
    with pytest.raises(DownloadError, match="not a valid zip"):
        download_dataset(tmp_path / RAW_FILE_NAME, fetch=lambda _: b"x" * 10, min_bytes=0)
    archive = zip_bytes({"other.csv": b"a,b"})
    with pytest.raises(DownloadError, match="not found"):
        download_dataset(tmp_path / RAW_FILE_NAME, fetch=lambda _: archive, min_bytes=0)
