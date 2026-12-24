#!/usr/bin/env python3
"""Download the two Arabic evaluation datasets into data/raw/.

Both are public and need no credentials:

* MLQA v1.0, https://dl.fbaipublicfiles.com/MLQA/MLQA_V1.zip (CC BY-SA 3.0)
* ARCD / Arabic-SQuAD v2.0 on Hugging Face, dataset id ``arcd`` (Apache 2.0)

The script is idempotent: files already on disk with the expected size are skipped.
"""
from __future__ import annotations

import json
import sys
import urllib.request
import zipfile
from pathlib import Path

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"

MLQA_ZIP = "https://dl.fbaipublicfiles.com/MLQA/MLQA_V1.zip"
MLQA_MEMBERS = {
    "MLQA_V1/test/test-context-ar-question-ar.json": "mlqa_test_ar.json",
    "MLQA_V1/dev/dev-context-ar-question-ar.json": "mlqa_dev_ar.json",
}
ARCD_BASE = "https://huggingface.co/datasets/arcd/resolve/main/plain_text"
ARCD_FILES = {
    "train-00000-of-00001.parquet": "arcd_train.parquet",
    "validation-00000-of-00001.parquet": "arcd_validation.parquet",
}


def fetch(url: str, dest: Path, *, min_bytes: int = 1024) -> Path:
    if dest.exists() and dest.stat().st_size >= min_bytes:
        print(f"skip {dest.name} ({dest.stat().st_size:,} bytes)")
        return dest
    print(f"get  {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "arabic-rag-qa/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, dest.open("wb") as fh:
        while chunk := resp.read(1 << 20):
            fh.write(chunk)
    size = dest.stat().st_size
    if size < min_bytes:
        raise RuntimeError(f"{dest} came back at {size} bytes")
    print(f"     {dest.name} ({size:,} bytes)")
    return dest


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)

    zip_path = RAW / "MLQA_V1.zip"
    fetch(MLQA_ZIP, zip_path, min_bytes=1_000_000)
    with zipfile.ZipFile(zip_path) as zf:
        for member, name in MLQA_MEMBERS.items():
            target = RAW / name
            if target.exists() and target.stat().st_size > 0:
                print(f"skip {name}")
                continue
            with zf.open(member) as src, target.open("wb") as out:
                out.write(src.read())
            print(f"     {name} ({target.stat().st_size:,} bytes)")

    for remote, name in ARCD_FILES.items():
        fetch(f"{ARCD_BASE}/{remote}", RAW / name, min_bytes=100_000)

    manifest = {
        "files": {p.name: p.stat().st_size for p in sorted(RAW.glob("*")) if p.is_file()},
        "sources": {
            "mlqa": MLQA_ZIP,
            "arcd": "https://huggingface.co/datasets/arcd",
        },
    }
    (RAW / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest["files"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
