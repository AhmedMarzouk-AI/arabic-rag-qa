#!/usr/bin/env python3
"""Turn the raw files into corpus.jsonl and queries.jsonl."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ragqa.data import build_corpus  # noqa: E402

if __name__ == "__main__":
    counts = build_corpus(ROOT / "data" / "raw", ROOT / "data" / "processed")
    print(json.dumps(counts, indent=2))
