"""Download the papers listed in papers.txt from arXiv into papers/.

Usage:  python scripts/download_papers.py
Skips files that already exist, so it is safe to re-run.
"""

import os
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(ROOT, "papers.txt")
OUT_DIR = os.path.join(ROOT, "papers")


def read_manifest(path: str):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if line:
                arxiv_id, filename = line.split()[:2]
                yield arxiv_id, filename


def main() -> int:
    os.makedirs(OUT_DIR, exist_ok=True)
    for arxiv_id, filename in read_manifest(MANIFEST):
        dest = os.path.join(OUT_DIR, filename)
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            print(f"  have  {filename}")
            continue
        url = f"https://arxiv.org/pdf/{arxiv_id}"
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "agentmind-build/1.0"})
                with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
                    f.write(r.read())
                print(f"  got   {filename}  ({os.path.getsize(dest) // 1024} KB)")
                break
            except Exception as exc:  # network hiccup — retry with a pause
                print(f"  retry {filename}: {exc}")
                time.sleep(5 * (attempt + 1))
        else:
            print(f"  FAILED {filename}", file=sys.stderr)
            return 1
        time.sleep(3)  # be polite to arXiv
    return 0


if __name__ == "__main__":
    sys.exit(main())
