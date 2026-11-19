#!/usr/bin/env python3
"""Model size and alignment speed, full precision and quantised.

Usage: python tools/benchmark.py --model-dir M --list LIST.jsonl --runs 20 --out REPORT.json
Uses the first line of the list as audio and text. Times ZipfaModel.align (one thread)
--runs times per model and reports the median.
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from zipfa.audio import SAMPLE_RATE, load_audio  # noqa: E402
from zipfa.model import ZipfaModel  # noqa: E402


def median_ms(model: ZipfaModel, samples, text: str, runs: int) -> float:
    model.align(samples, text)  # warm-up, not timed
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        model.align(samples, text)
        times.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--list", required=True)
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(args.list, encoding="utf8") as f:
        first = json.loads(f.readline())
    samples = load_audio(first["audio"])
    audio_seconds = len(samples) / SAMPLE_RATE
    d = Path(args.model_dir)

    report = {"audio_seconds": round(audio_seconds, 3)}
    for key, int8, name in (("fp32", False, "model.onnx"), ("int8", True, "model.int8.onnx")):
        ms = median_ms(ZipfaModel(args.model_dir, int8=int8, num_threads=1), samples, first["text"], args.runs)
        report[f"{key}_mb"] = round((d / name).stat().st_size / 1e6, 2)
        report[f"{key}_ms"] = round(ms, 2)
        report[f"{key}_rtf"] = round(ms / 1000.0 / audio_seconds, 5)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
