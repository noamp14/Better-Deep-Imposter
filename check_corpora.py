"""Quick status report for the corpora/ directory.

Shows which corpora are on disk, which are missing, and their sizes — useful
for troubleshooting without loading the model or tokenizer.

Usage:
    python check_corpora.py
    python check_corpora.py --dir data/raw
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from config import ALL_CORPORA


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="corpora")
    args = ap.parse_args()
    corpus_dir = Path(args.dir)

    # Force UTF-8 on Windows stdout (Hebrew chars in sample preview)
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except AttributeError:
            pass

    if not corpus_dir.exists():
        print(f"Directory not found: {corpus_dir}")
        sys.exit(1)

    print(f"\nScanning {corpus_dir}/\n")
    print(f"{'corpus':<20} {'role':<8} {'status':<10} {'size':>10}  preview")
    print("-" * 95)

    n_missing = 0
    for spec in ALL_CORPORA:
        path = corpus_dir / f"{spec.filename}.txt"
        if not path.exists():
            print(f"{spec.filename:<20} {spec.role:<8} {'MISSING':<10} {'-':>10}  "
                  f"(run `python fetch_corpora.py`)")
            n_missing += 1
            continue

        size = path.stat().st_size
        try:
            preview = path.read_text(encoding="utf-8")[:40].replace("\n", " ")
        except Exception as exc:
            preview = f"<read error: {exc}>"
        print(f"{spec.filename:<20} {spec.role:<8} {'OK':<10} "
              f"{size:>10,}  {preview}")

    print()
    if n_missing:
        print(f"{n_missing} corpus/corpora missing. Run: python fetch_corpora.py")
        sys.exit(1)
    print("All corpora present.")


if __name__ == "__main__":
    main()