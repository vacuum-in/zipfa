#!/usr/bin/env python3
"""Peak memory of ZipfaModel.align() end to end (features, model, alignment), per configuration.

Usage: python tools/align_mem.py --model-dir models/latin_fixed --list data/eval_en.jsonl --out reports/align_mem.json
Audio is real speech: clips from --list joined with 0.3 s of silence up to each length, with their
texts. Each configuration runs in a fresh process; Linux only (reads /proc/self/status).
"""
import argparse
import itertools
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CHILD = r"""
import json, sys, time
import numpy as np
sys.path.insert(0, sys.argv[2])
from zipfa.audio import load_audio
def mb(key):
    for line in open("/proc/self/status"):
        if line.startswith(key + ":"):
            return int(line.split()[1]) / 1024
cfg = json.loads(sys.argv[1])
xs, texts, total = [], [], 0.0
for line in open(cfg["list"], encoding="utf8"):
    r = json.loads(line); x = load_audio(r["audio"])
    if total + len(x) / 16000 > cfg["seconds"]:
        break
    xs += [x, np.zeros(4800, np.float32)]; texts.append(r["text"]); total += len(x) / 16000 + 0.3
samples, text = np.concatenate(xs), " ".join(texts)
import zipfa.model as zm
before = mb("VmRSS")
m = zm.ZipfaModel(cfg["model_dir"], int8=cfg["precision"] == "int8", num_threads=cfg["threads"],
                  window_seconds=cfg["window"], context_seconds=cfg["context"], memory_arena=bool(cfg["arena"]))
loaded = mb("VmRSS")
t0 = time.perf_counter(); m.align(samples, text); ms = (time.perf_counter() - t0) * 1000
print(json.dumps(dict(cfg, audio_seconds=round(len(samples) / 16000, 2), rss_mb_before=before, rss_mb_loaded=loaded,
                      rss_mb_after=mb("VmRSS"), rss_mb_peak=mb("VmHWM"), align_ms=ms)))
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--list", required=True)
    ap.add_argument("--seconds", default="4.6,30,72,118")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    windows = [(None, 4.0, 1), (None, 4.0, 0), (30.0, 4.0, 1), (30.0, 4.0, 0), (20.0, 4.0, 1), (10.0, 2.0, 1)]
    results = []
    for prec, sec, (win, ctx, arena) in itertools.product(["int8", "fp32"], [float(s) for s in args.seconds.split(",")], windows):
        cfg = dict(model_dir=args.model_dir, list=args.list, precision=prec, threads=args.threads, seconds=sec,
                   window=win, context=ctx, arena=arena)
        out = subprocess.run([sys.executable, "-c", CHILD, json.dumps(cfg), str(ROOT)], capture_output=True, text=True)
        if out.returncode != 0:
            print("FAILED", cfg, out.stderr[-500:], flush=True)
            continue
        r = json.loads(out.stdout.strip().splitlines()[-1])
        results.append(r)
        print(f"{prec} {r['audio_seconds']:6.1f}s window={win} context={ctx} arena={arena}: loaded {r['rss_mb_loaded']:.0f} "
              f"peak {r['rss_mb_peak']:.0f} after {r['rss_mb_after']:.0f} MB, {r['align_ms']:.0f} ms", flush=True)
    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf8")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
