#!/usr/bin/env python3
"""Measure native onnxruntime memory for a zipfa model, for comparison with tools/run_web_mem.py.

Usage: python tools/native_mem.py --out reports/native_mem.json
Each configuration runs in a fresh Python process. Linux only (reads /proc/self/status).
rss_mb_* are resident memory before the session, after loading it, after the runs, and the peak.
"""
import argparse
import itertools
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CHILD = r"""
import json, sys
import numpy as np
import onnxruntime as ort
def mb(key):
    for line in open("/proc/self/status"):
        if line.startswith(key + ":"):
            return int(line.split()[1]) / 1024
cfg = json.loads(sys.argv[1])
frames = round(cfg["seconds"] * 100)
x = np.random.RandomState(0).randn(1, frames, 80).astype(np.float32)
r = dict(cfg, rss_mb_before=mb("VmRSS"))
so = ort.SessionOptions()
so.intra_op_num_threads = cfg["threads"]
so.inter_op_num_threads = 1
so.enable_cpu_mem_arena = bool(cfg["arena"])
name = "model.int8.onnx" if cfg["precision"] == "int8" else "model.onnx"
sess = ort.InferenceSession(str(cfg["model_dir"] + "/" + name), so, providers=["CPUExecutionProvider"])
r["rss_mb_loaded"] = mb("VmRSS")
for _ in range(3):
    sess.run(None, {"x": x, "x_lens": np.array([frames], dtype=np.int64)})
r["rss_mb_ran"] = mb("VmRSS")
r["rss_mb_peak"] = mb("VmHWM")
r["rss_mb_delta"] = r["rss_mb_peak"] - r["rss_mb_before"]
print(json.dumps(r))
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="models/latin")
    ap.add_argument("--threads", default="1,8")
    ap.add_argument("--seconds", default="4.6,30,72,120")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    results = []
    for prec, th, sec, arena in itertools.product(["int8", "fp32"], [int(t) for t in args.threads.split(",")],
                                                  [float(s) for s in args.seconds.split(",")], [1, 0]):
        cfg = dict(model_dir=args.model_dir, precision=prec, threads=th, seconds=sec, arena=arena)
        out = subprocess.run([sys.executable, "-c", CHILD, json.dumps(cfg)], capture_output=True, text=True, check=True)
        r = json.loads(out.stdout.strip().splitlines()[-1])
        results.append(r)
        print(f"{prec} {th}t {sec:g}s arena={arena}: before {r['rss_mb_before']:.0f} loaded {r['rss_mb_loaded']:.0f} "
              f"ran {r['rss_mb_ran']:.0f} peak {r['rss_mb_peak']:.0f} MB", flush=True)
    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
