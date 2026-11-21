#!/usr/bin/env python3
"""Measure onnxruntime-web WASM memory for zipfa models in headless Chromium.

Usage: python tools/run_web_mem.py --out reports/web_mem.json
Needs playwright with Chromium, and the assets from tools/make_web_bench.py. Linux only (reads /proc).
Each configuration runs in a fresh browser, so process numbers don't carry over. Reports:
  wasm_mb_*   size of the WebAssembly heap(s) (grow-only, so wasm_mb_peak is the peak)
  rss_mb_*    the page's renderer process: resident memory before anything loads (before), after the
              model file is fetched (fetched), after the session is created (loaded), after the runs
              (ran), and its lifetime peak (peak); rss_mb_<stage>_hwm is the peak so far at that stage,
              so it shows which phase set the peak
Chromium's performance.measureUserAgentSpecificMemory() is not available in headless mode, so the
page reports it as page_ua_error.
"""
import argparse
import itertools
import json
import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
FLAGS = ["--enable-blink-features=ForceEagerMeasureMemory"]
STAGES = ["fetched", "loaded", "ran"]


def proc_mb(pid, key):
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith(key + ":"):
            return int(line.split()[1]) / 1024
    return None


def renderer_pids(browser):
    cdp = browser.new_browser_cdp_session()
    info = cdp.send("SystemInfo.getProcessInfo")
    return [p["id"] for p in info["processInfo"] if p["type"] == "renderer"]


def configs(args):
    out = []
    for prec, th, sec in itertools.product(["int8", "fp32"], args.threads, args.seconds):
        out.append(dict(model="latin", precision=prec, threads=th, seconds=sec, arena=1))
    for prec, sec in itertools.product(["int8", "fp32"], args.seconds):
        out.append(dict(model="latin", precision=prec, threads=max(args.threads), seconds=sec, arena=0))
    for prec in ["int8", "fp32"]:
        out.append(dict(model="cyrillic", precision=prec, threads=max(args.threads), seconds=args.seconds[0], arena=1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", default="1,8")
    ap.add_argument("--seconds", default="4.6,30,72,120")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--extra", default="", help='appended to every page query, e.g. "window=30&context=4"')
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    args.threads = [int(x) for x in args.threads.split(",")]
    args.seconds = [float(x) for x in args.seconds.split(",")]

    server = subprocess.Popen([sys.executable, str(ROOT / "tools/serve_web.py"), "--port", str(args.port)])
    time.sleep(1.5)
    results = []
    try:
        with sync_playwright() as p:
            for cfg in configs(args):
                browser = p.chromium.launch(headless=True, args=FLAGS)
                page = browser.new_page()
                page.on("console", lambda m: print("  [page]", m.text, flush=True) if "FATAL" in m.text else None)
                qs = "&".join(f"{k}={v}" for k, v in cfg.items()) + (f"&{args.extra}" if args.extra else "")
                page.goto(f"http://127.0.0.1:{args.port}/mem.html?{qs}")
                page.wait_for_function("typeof ort !== 'undefined'")
                time.sleep(1.0)
                pids = renderer_pids(browser)
                base = {pid: proc_mb(pid, "VmRSS") for pid in pids}
                page.evaluate("window.__go = true")
                stages = {}
                for name in STAGES:
                    page.wait_for_function(f"window.__stage === '{name}' || window.__done === true", timeout=600_000)
                    if page.evaluate("window.__done === true"):
                        break
                    stages[name] = {pid: proc_mb(pid, "VmRSS") for pid in pids}
                    stages[name + "_hwm"] = {pid: proc_mb(pid, "VmHWM") for pid in pids}
                    page.evaluate(f"window.__ack = '{name}'")
                page.wait_for_function("window.__done === true", timeout=600_000)
                r = page.evaluate("window.__results")
                peak = {pid: proc_mb(pid, "VmHWM") for pid in pids}
                pid = max(pids, key=lambda x: peak[x] - base[x])  # the renderer that did the work
                r.update(rss_mb_before=base[pid], rss_mb_peak=peak[pid], rss_mb_delta=peak[pid] - base[pid],
                         **{f"rss_mb_{n}": v[pid] for n, v in stages.items()})
                browser.close()
                results.append(r)
                if "fatal" in r:
                    print(qs, "FATAL", r["fatal"], flush=True)
                else:
                    print(f"{qs}: wasm load {r['wasm_mb_after_load']:.0f} peak {r['wasm_mb_peak']:.0f} MB, "
                          f"rss before {r['rss_mb_before']:.0f} fetched {r.get('rss_mb_fetched', 0):.0f} "
                          f"loaded {r.get('rss_mb_loaded', 0):.0f} ran {r.get('rss_mb_ran', 0):.0f} peak {r['rss_mb_peak']:.0f} "
                          f"(at load {r.get('rss_mb_loaded_hwm', 0):.0f}) MB, "
                          f"{r['model_ms']:.0f} ms", flush=True)
    finally:
        server.terminate()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
