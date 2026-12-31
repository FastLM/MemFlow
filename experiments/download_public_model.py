"""Resume a public model-file download and verify its SHA-256 checksum.

The server must support HTTP Range requests. Supply the content SHA-256 from
the publisher's file metadata; Xet ETags are not the file checksum.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import hashlib
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

import requests


def resolve(url: str) -> tuple[str, int, str]:
    response = requests.head(url, allow_redirects=True, timeout=40)
    response.raise_for_status()
    size = int(response.headers["Content-Length"])
    version_tag = response.headers.get("ETag", "").strip('"')
    if not version_tag:
        raise ValueError("The model source did not provide an ETag")
    if response.headers.get("Accept-Ranges", "").lower() != "bytes":
        raise ValueError("The model source does not support byte ranges")
    return response.url, size, version_tag


def parallel_download(source_url: str, target_url: str, part: Path,
                      size: int, digest: str, version_tag: str,
                      workers: int) -> Path:
    chunk_size = 8 * 1024 * 1024
    state_path = part.with_name(part.name + ".ranges.json")
    if state_path.exists():
        if not part.exists():
            raise ValueError("Range state exists but the partial model file is missing")
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if (state["size"], state["sha256"], state["chunk_size"]) != (size, digest, chunk_size):
            raise ValueError("Partial model state belongs to another file")
        done = set(state["done"])
    else:
        prefix = part.stat().st_size if part.exists() else 0
        if prefix > size or (prefix < size and prefix % chunk_size):
            raise ValueError("Existing sequential prefix is not chunk-aligned")
        done = set(range(prefix // chunk_size))
        state = {"size": size, "sha256": digest, "chunk_size": chunk_size,
                 "done": sorted(done)}
        state_path.write_text(json.dumps(state), encoding="utf-8")
    with part.open("r+b" if part.exists() else "w+b") as output:
        output.truncate(size)
    total = (size + chunk_size - 1) // chunk_size
    url_holder = [target_url]
    refresh_lock = threading.Lock()
    state_lock = threading.Lock()

    def fetch(index: int) -> None:
        start = index * chunk_size
        end = min(size, start + chunk_size) - 1
        for attempt in range(8):
            try:
                response = requests.get(
                    url_holder[0], headers={"Range": f"bytes={start}-{end}"},
                    timeout=(20, 120),
                )
                if response.status_code in (401, 403, 404):
                    with refresh_lock:
                        fresh_url, fresh_size, fresh_tag = resolve(source_url)
                        if (fresh_size, fresh_tag) != (size, version_tag):
                            raise ValueError("Remote model changed during download")
                        url_holder[0] = fresh_url
                    raise requests.RequestException("Signed URL was refreshed")
                response.raise_for_status()
                if (response.status_code != 206
                        or response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}"
                        or len(response.content) != end - start + 1):
                    raise ValueError(f"Unexpected byte range for chunk {index}")
                with part.open("r+b") as output:
                    output.seek(start)
                    output.write(response.content)
                    output.flush()
                with state_lock:
                    done.add(index)
                    state["done"] = sorted(done)
                    temporary = state_path.with_name(state_path.name + ".tmp")
                    temporary.write_text(json.dumps(state), encoding="utf-8")
                    os.replace(temporary, state_path)
                    if len(done) % 8 == 0 or len(done) == total:
                        print(f"{part.name}: {len(done)}/{total} chunks", flush=True)
                return
            except requests.RequestException:
                if attempt == 7:
                    raise
                time.sleep(min(30, 2 ** attempt))

    pending = [index for index in range(total) if index not in done]
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(fetch, pending))
    if len(done) != total:
        raise ValueError("Model download ended with missing byte ranges")
    return state_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1 or args.workers > 16:
        parser.error("workers must be between 1 and 16")
    if not re.fullmatch(r"[0-9a-fA-F]{64}", args.sha256):
        parser.error("sha256 must be a 64-character hexadecimal digest")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    part = args.out.with_name(args.out.name + ".part")
    if args.workers == 1 and part.with_name(part.name + ".ranges.json").exists():
        raise ValueError("Resume this parallel download with --workers greater than 1")
    target_url, size, version_tag = resolve(args.url)
    expected_sha256 = args.sha256.lower()
    if args.out.exists():
        if args.out.stat().st_size != size:
            raise ValueError("Existing model file has a different size")
        source = args.out
    else:
        if part.exists() and part.stat().st_size > size:
            raise ValueError("Partial model file exceeds the expected size")
        if args.workers > 1:
            state_path = parallel_download(args.url, target_url, part, size,
                                           expected_sha256, version_tag, args.workers)
        else:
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
                                target_url, current_size, current_tag = resolve(args.url)
                                if (current_size, current_tag) != (size, version_tag):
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
        if args.workers > 1:
            state_path.unlink()
    print(f"Verified {args.out}: {size} bytes, sha256 {actual_sha256}", flush=True)


if __name__ == "__main__":
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        main()
    finally:
        if sys.platform == "win32":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
