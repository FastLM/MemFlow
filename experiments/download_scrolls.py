"""Download the three official SCROLLS summarization archives.

The default endpoint is the official dataset repository. A compatible mirror
may be selected with --endpoint when the primary endpoint is unavailable.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import shutil
import time
import zipfile
from pathlib import Path

import requests


ARCHIVES = ("qmsum.zip", "summ_screen_fd.zip", "gov_report.zip")


def download(endpoint: str, root: Path, name: str) -> Path:
    target = root / name
    part = root / (name + ".part")
    url = endpoint.rstrip("/") + "/" + name
    head = requests.head(url, allow_redirects=True, timeout=30)
    head.raise_for_status()
    size = int(head.headers["Content-Length"])
    url = head.url
    chunk_size = 4 * 1024 * 1024
    with part.open("ab") as output:
        while output.tell() < size:
            start = output.tell()
            end = min(size, start + chunk_size) - 1
            for attempt in range(3):
                try:
                    response = requests.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=45)
                    response.raise_for_status()
                    expected = end - start + 1
                    if response.status_code != 206 or len(response.content) != expected:
                        raise ValueError(f"Unexpected range response for {name}: {response.status_code}, {len(response.content)} bytes")
                    output.write(response.content)
                    output.flush()
                    print(f"{name}: {output.tell()}/{size}", flush=True)
                    break
                except (requests.RequestException, ValueError):
                    print(f"Retrying {name} at byte {start} (attempt {attempt + 1})", flush=True)
                    if attempt == 2:
                        raise
                    time.sleep(2 * (attempt + 1))
    with zipfile.ZipFile(part) as archive:
        bad = archive.testzip()
        if bad is not None:
            raise ValueError(f"Corrupt member in {name}: {bad}")
    part.replace(target)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="https://huggingface.co/datasets/tau/scrolls/resolve/main")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        archives = list(pool.map(lambda name: download(args.endpoint, args.out, name), ARCHIVES))
    for path in archives:
        with zipfile.ZipFile(path) as archive:
            dest = args.out / path.stem
            dest.mkdir(exist_ok=True)
            for member in archive.infolist():
                if member.is_dir():
                    continue
                if Path(member.filename).suffix not in {".json", ".jsonl"}:
                    continue
                target = dest / Path(member.filename).name
                with archive.open(member) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)
            if not list(dest.glob("*.json*")):
                raise ValueError(f"No JSON data found in {path}")
    print("Downloaded and validated:", ", ".join(str(p) for p in archives))


if __name__ == "__main__":
    import ctypes
    import sys

    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        main()
    finally:
        if sys.platform == "win32":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
