"""Record the demo page answering a question as an animated GIF (docs/demo.gif).

    pip install playwright        # dev only; uses your installed Chrome
    python scripts/record_demo.py --url http://localhost:10000 --out docs/demo.gif

Takes a screenshot every ~0.4 s while the answer streams, then stitches the
frames with ImageMagick (`magick` must be on PATH) and checks the GIF stays
under 5 MB.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

QUESTION = "What problem does Corrective RAG solve?"
MAX_BYTES = 5 * 1024 * 1024


def record(url: str, frames_dir: Path, question: str, timeout_s: float) -> int:
    from playwright.sync_api import sync_playwright

    n = 0
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        # Tall enough for the full trace (one line per grade and routing step) and the badges.
        page = browser.new_page(viewport={"width": 1000, "height": 1180}, color_scheme="light")
        page.goto(url, wait_until="networkidle")

        def shot() -> None:
            nonlocal n
            page.screenshot(path=str(frames_dir / f"f{n:04d}.png"))
            n += 1

        for _ in range(3):
            shot()
        page.fill("#q", "")
        for i, ch in enumerate(question, 1):  # visible typing, a frame every 6 characters
            page.type("#q", ch)
            if i % 6 == 0:
                shot()
        shot()
        page.click("#go")
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            time.sleep(0.4)
            shot()
            if page.is_enabled("#go") and page.locator(".pill").count() > 0:
                break
        for _ in range(8):  # hold the final frame
            time.sleep(0.25)
            shot()
        browser.close()
    return n


def stitch(frames_dir: Path, out: Path, width: int) -> None:
    magick = shutil.which("magick")
    if not magick:
        raise SystemExit("ImageMagick `magick` not found on PATH")
    out.parent.mkdir(parents=True, exist_ok=True)
    frames = sorted(str(p) for p in frames_dir.glob("f*.png"))
    cmd = [magick, "-delay", "40", "-loop", "0", *frames]
    cmd += ["-resize", f"{width}x", "-colors", "64", "-layers", "Optimize", str(out)]
    subprocess.run(cmd, check=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:10000")
    ap.add_argument("--out", default="docs/demo.gif")
    ap.add_argument("--question", default=QUESTION)
    ap.add_argument("--timeout", type=float, default=90)
    args = ap.parse_args()

    out = Path(args.out)
    with tempfile.TemporaryDirectory() as tmp:
        n = record(args.url, Path(tmp), args.question, args.timeout)
        for width in (800, 680, 560):
            stitch(Path(tmp), out, width)
            if out.stat().st_size <= MAX_BYTES:
                break
    size = out.stat().st_size
    print(f"{n} frames -> {out} ({size / 1e6:.2f} MB)")
    return 0 if size <= MAX_BYTES else 1


if __name__ == "__main__":
    sys.exit(main())
