"""Resume a public model-file download and verify its SHA-256 checksum.

The server must support HTTP Range requests. A 64-character ETag is treated
as the expected SHA-256 digest, as used for Hugging Face large files.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import re
import sys
import time
from pathlib import Path

import requests


def resolve(url: str) -> tuple[str, int, str]:
    response = requests.head(url, allow_redirects=True, timeout=40)
    response.raise_for_status()
    size = int(response.headers["Content-Length"])
    digest = response.headers.get("ETag", "").strip('"')
    if not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
        raise ValueError("The model source did not provide a SHA-256 ETag")
    if response.headers.get("Accept-Ranges", "").lower() != "bytes":
        raise ValueError("The model source does not support byte ranges")
    return response.url, size, digest.lower()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    part = args.out.with_name(args.out.name + ".part")
    target_url, size, expected_sha256 = resolve(args.url)
    if args.out.exists():
        if args.out.stat().st_size != size:
            raise ValueError("Existing model file has a different size")
        source = args.out
    else:
        if part.exists() and part.stat().st_size > size:
            raise ValueError("Partial model file exceeds the expected size")
        chunk_size = 8 * 1024 * 1024
        with part.open("ab") as output:
            while output.tell() < size:
                start = output.tell()
                end = min(size, start + chunk_size) - 1
                for attempt in range(6):
                    try:
                        response = requests.get(
                            target_url, headers={"Range": f"bytes={start}-{end}"},
                            timeout=(20, 120),
                        )
                        if response.status_code in (401, 403, 404):
                            target_url, current_size, current_sha256 = resolve(args.url)
                            if (current_size, current_sha256) != (size, expected_sha256):
                                raise ValueError("Remote model changed during download")
                            raise requests.RequestException("Signed URL was refreshed")
                        response.raise_for_status()
                        expected_range = f"bytes {start}-{end}/{size}"
                        if (response.status_code != 206
                                or response.headers.get("Content-Range") != expected_range
                                or len(response.content) != end - start + 1):
                            raise ValueError("Model server returned an unexpected byte range")
                        output.write(response.content)
                        output.flush()
                        if output.tell() % (64 * 1024 * 1024) < chunk_size or output.tell() == size:
                            print(f"{args.out.name}: {output.tell()}/{size}", flush=True)
                        break
                    except requests.RequestException:
                        if attempt == 5:
                            raise
                        time.sleep(min(30, 2 ** attempt))
        source = part
    hasher = hashlib.sha256()
    with source.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(16 * 1024 * 1024), b""):
            hasher.update(chunk)
    actual_sha256 = hasher.hexdigest()
    if actual_sha256 != expected_sha256:
        raise ValueError(f"SHA-256 mismatch: {actual_sha256} != {expected_sha256}")
    if source == part:
        part.replace(args.out)
    print(f"Verified {args.out}: {size} bytes, sha256 {actual_sha256}", flush=True)


if __name__ == "__main__":
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        main()
    finally:
        if sys.platform == "win32":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
