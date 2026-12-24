#!/usr/bin/env python3
"""Draw the figures the README uses, from results/metrics.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "results" / "figures"

LABELS = {
    "tfidf-naive": "TF-IDF\nraw",
    "bm25-naive": "BM25\nraw",
    "bm25-normalised": "BM25\n+norm",
    "bm25-normalised-stemmed": "BM25\n+norm+stem",
    "tfidf-normalised-stemmed": "TF-IDF\n+norm+stem",
    "dense-static": "dense\nstatic",
    "hybrid-bm25-dense": "hybrid\nRRF",
}
ORDER = list(LABELS)


def recall_chart(data: dict) -> Path:
    runs = data["runs"]
    names = [n for n in ORDER if n in runs]
    labels = [LABELS[n] for n in names]
    x = range(len(names))
    width = 0.26
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=160)
    for i, k in enumerate(("1", "5", "10")):
        values = [100 * runs[n]["recall_at"][k] for n in names]
        bars = ax.bar([v + (i - 1) * width for v in x], values, width, label=f"recall@{k}")
        for b, v in zip(bars, values, strict=False):
            ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.0f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("recall (%)")
    ax.set_ylim(0, 85)
    ax.set_title("Passage retrieval on 6,037 held-out Arabic questions", fontsize=10)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out = FIG / "recall_by_config.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> int:
    FIG.mkdir(parents=True, exist_ok=True)
    data = json.loads((ROOT / "results" / "metrics.json").read_text(encoding="utf-8"))
    for path in (recall_chart(data),):
        print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
