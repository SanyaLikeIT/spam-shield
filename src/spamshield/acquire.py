"""Bounded acquisition of pinned public files and verified offline imports."""

import hashlib
import os
import tempfile
import time
from http.client import HTTPException
from pathlib import Path
from typing import BinaryIO
from urllib.error import HTTPError
from urllib.request import urlopen


def _copy(stream: BinaryIO, destination: Path, expected: str, limit: int) -> None:
    digest = hashlib.sha256()
    remaining = limit
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as out:
        temporary = Path(out.name)
        try:
            while chunk := stream.read(min(remaining + 1, 1024 * 1024)):
                remaining -= len(chunk)
                if remaining < 0:
                    raise ValueError("Source exceeds the download limit")
                digest.update(chunk)
                out.write(chunk)
            if digest.hexdigest() != expected:
                raise ValueError("Source SHA-256 mismatch")
            out.flush()
            os.fsync(out.fileno())
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)


def acquire(
    url: str, destination: Path, expected: str, limit: int, local: Path | None = None
) -> None:
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if local is not None:
        if local.is_symlink() or not local.is_file():
            raise ValueError("Expected a regular source file")
        with local.open("rb") as stream:
            _copy(stream, destination, expected, limit)
        return
    if not url.startswith("https://"):
        raise ValueError("Expected an HTTPS source")
    for attempt in range(3):
        try:
            with urlopen(url, timeout=45) as response:
                if not response.url.startswith("https://"):
                    raise ValueError("Insecure download redirect")
                _copy(response, destination, expected, limit)
                return
        except HTTPError as error:
            error.close()
            if error.code not in {408, 429, 500, 502, 503, 504}:
                raise RuntimeError(f"Source unavailable (HTTP {error.code})") from None
        except (OSError, HTTPException):
            pass
        if attempt < 2:
            time.sleep(2**attempt)
    raise RuntimeError("Download failed after three attempts. Try a verified local import.")
