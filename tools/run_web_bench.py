#!/usr/bin/env python3
"""Run web/bench/ in headless Chromium and save the results.

Usage: python tools/run_web_bench.py [--threads 1,8] [--runs 20] --out reports/web_bench.json
Needs playwright with Chromium (pip install playwright; playwright install chromium), in any
environment. Starts tools/serve_web.py itself. WebGPU in headless Chromium on Linux uses Vulkan.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
GPU_FLAGS = ["--enable-unsafe-webgpu", "--enable-features=Vulkan", "--use-angle=vulkan",
             "--ignore-gpu-blocklist", "--disable-vulkan-surface"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", default="1,8")
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--eps", default="wasm,webgpu")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--timeout-min", type=float, default=30)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    server = subprocess.Popen([sys.executable, str(ROOT / "tools/serve_web.py"), "--port", str(args.port)])
    time.sleep(1.5)
    runs = []
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, args=GPU_FLAGS)
            for th in args.threads.split(","):
                page = browser.new_page()
                page.on("console", lambda m: print("  [page]", m.text, flush=True))
                page.goto(f"http://127.0.0.1:{args.port}/?threads={th}&runs={args.runs}&eps={args.eps}")
                page.wait_for_function("window.__done === true", timeout=args.timeout_min * 60_000)
                runs.append(page.evaluate("window.__results"))
                page.close()
            browser.close()
    finally:
        server.terminate()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(runs, indent=2), encoding="utf8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
