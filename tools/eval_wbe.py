#!/usr/bin/env python3
"""Word boundary error against Montreal Forced Aligner timings (LibriSpeech).

Usage: python tools/eval_wbe.py --model-dir M --split dev_clean|test_clean --limit 1000 \
           [--int8] [--calibrate] --out REPORT.json
Reference: gilkeyio/librispeech-alignments (CC BY 4.0).
"""
import argparse
import io
import json
import os
import sys
from pathlib import Path
from typing import Callable, Iterator, List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from zipfa.metrics import signed_errors, utterance_wbe  # noqa: E402

DATASET = "gilkeyio/librispeech-alignments"
Interval = Tuple[float, float]


def iter_rows(split: str) -> Iterator[Tuple[np.ndarray, List[dict]]]:
    """Yield (16 kHz mono float32 samples, reference words) per row."""
    import datasets
    import soundfile as sf

    ds = datasets.load_dataset(DATASET, split=split, streaming=True).cast_column(
        "audio", datasets.Audio(decode=False))
    for row in ds:
        samples, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32", always_2d=True)
        samples = samples.mean(axis=1)
        if rate != 16000:
            import soxr
            samples = soxr.resample(samples, rate, 16000)
        yield np.ascontiguousarray(samples, dtype=np.float32), row["words"]


def reference_ok(words: List[dict]) -> bool:
    return len(words) > 0 and all(w["word"] and w["word"] != "<unk>" for w in words)


def evaluate(split: str, limit: int,
             align_fn: Callable[[np.ndarray, str], Optional[List[Interval]]],
             max_seconds: Optional[float] = None) -> dict:
    """align_fn(samples, text) returns one (start, end) per word, or None to skip the row."""
    wbes, errors, n_skipped = [], [], 0
    for samples, words in iter_rows(split):
        if len(wbes) >= limit:
            break
        if not reference_ok(words) or (max_seconds and len(samples) / 16000 > max_seconds):
            n_skipped += 1
            continue
        hyp = align_fn(samples, " ".join(w["word"] for w in words))
        if hyp is None:
            n_skipped += 1
            continue
        ref = [(w["start"], w["end"]) for w in words]
        wbes.append(utterance_wbe(ref, hyp))
        errors.extend(signed_errors(ref, hyp))
    e = np.asarray(errors)
    return {
        "split": split,
        "n_utts": len(wbes),
        "n_skipped": n_skipped,
        "wbe_ms": float(np.mean(wbes) * 1000),
        "median_abs_ms": float(np.median(np.abs(e)) * 1000),
        "pct_within_50ms": float(np.mean(np.abs(e) <= 0.050) * 100),
        "median_signed_ms": float(np.median(e) * 1000),
    }


def write_report(report: dict, out: str) -> None:
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report))


def finish() -> None:
    # The streaming dataset leaves background threads that crash the interpreter
    # at shutdown (PyGILState_Release); everything is written, so exit directly.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def main():
    from zipfa.model import ZipfaModel

    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--split", required=True, choices=["dev_clean", "test_clean"])
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    model = ZipfaModel(args.model_dir, int8=args.int8)

    def align_fn(samples, text):
        try:
            timings = model.align(samples, text)
        except ValueError:
            return None
        if any(t.start is None for t in timings):
            return None
        return [(t.start, t.end) for t in timings]

    report = evaluate(args.split, args.limit, align_fn)
    write_report(report, args.out)
    if args.calibrate:
        cfg_path = Path(args.model_dir) / "zipfa.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf8"))
        cfg["time_offset"] = round(cfg["time_offset"] - report["median_signed_ms"] / 1000, 4)
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf8")
        print(f"time_offset set to {cfg['time_offset']}")
    finish()


if __name__ == "__main__":
    main()
