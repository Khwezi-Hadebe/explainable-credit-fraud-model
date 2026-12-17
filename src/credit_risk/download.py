"""Download the UCI "Default of Credit Card Clients" dataset into data/raw."""

from __future__ import annotations

import io
import zipfile
from collections.abc import Callable
from pathlib import Path

import requests

from credit_risk.config import DATASET_URL, RAW_FILE_NAME

Fetcher = Callable[[str], bytes]

# The real archive is about 5.5 MB. Anything far smaller is an error page, not the data.
MIN_ARCHIVE_BYTES = 100_000


class DownloadError(RuntimeError):
    """The dataset could not be fetched or did not look like the expected archive."""


def fetch_bytes(url: str) -> bytes:
    """Fetch a URL and return its body, raising DownloadError on any HTTP failure."""
    try:
        response = requests.get(url, timeout=60)
        response.raise_for_status()
    except requests.RequestException as error:
        raise DownloadError(f"Could not download {url}: {error}") from error
    return response.content


def extract_member(archive: bytes, member: str, destination: Path) -> Path:
    """Write one named file from a zip archive to `destination` and return its path.

    Only the expected member is extracted, by name, so a crafted archive cannot write
    anywhere else on disk.
    """
    try:
        with zipfile.ZipFile(io.BytesIO(archive)) as zipped:
            if member not in zipped.namelist():
                raise DownloadError(f"{member!r} not found in archive: {zipped.namelist()}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(zipped.read(member))
    except zipfile.BadZipFile as error:
        raise DownloadError("Downloaded file is not a valid zip archive") from error
    return destination


def download_dataset(
    destination: Path,
    *,
    force: bool = False,
    fetch: Fetcher = fetch_bytes,
    min_bytes: int = MIN_ARCHIVE_BYTES,
) -> Path:
    """Download and unpack the dataset to `destination`, skipping work if it already exists."""
    if destination.exists() and not force:
        return destination
    archive = fetch(DATASET_URL)
    if len(archive) < min_bytes:
        raise DownloadError(
            f"Archive is only {len(archive)} bytes; expected the ~5.5 MB UCI dataset"
        )
    return extract_member(archive, RAW_FILE_NAME, destination)
