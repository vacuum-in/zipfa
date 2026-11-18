#!/usr/bin/env python3
"""Junction test and character error rate, any language.

Usage: python tools/eval_junction.py --model-dir M --list LIST.jsonl --pairs 200 [--int8] --out REPORT.json
Pair k joins utterances 2k (A) and 2k+1 (B) with 0.3 s of silence; A's words must end
before the junction and B's words must start after the silence (0.10 s tolerance).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from zipfa.audio import load_audio  # noqa: E402
from zipfa.metrics import edit_distance, greedy_text  # noqa: E402
from zipfa.model import ZipfaModel  # noqa: E402
from zipfa.text import normalize_text  # noqa: E402

GAP = 4800  # 0.3 s at 16 kHz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--list", required=True)
    ap.add_argument("--pairs", type=int, default=200)
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    model = ZipfaModel(args.model_dir, int8=args.int8)
    lines = [json.loads(l) for l in open(args.list, encoding="utf8")][: 2 * args.pairs]
    assert len(lines) == 2 * args.pairs, f"list has only {len(lines)} lines"
    audio = [load_audio(l["audio"]) for l in lines]

    errors = []
    for k in range(args.pairs):
        a, b = lines[2 * k], lines[2 * k + 1]
        xa, xb = audio[2 * k], audio[2 * k + 1]
        samples = np.concatenate([xa, np.zeros(GAP, dtype=np.float32), xb])
        timings = model.align(samples, a["text"] + " " + b["text"])
        n_a = len(a["text"].split())
        junction = len(xa) / 16000
        end_a = max(t.end for t in timings[:n_a] if t.end is not None)
        start_b = min(t.start for t in timings[n_a:] if t.start is not None)
        errors.append(max(0.0, end_a - junction, junction + 0.3 - start_b))

    dist = chars = 0
    for line, samples in zip(lines, audio):
        ref = normalize_text(line["text"], model.script)
        hyp = greedy_text(model.log_probs(samples), model.sp)
        dist += edit_distance(ref, hyp)
        chars += len(ref)

    e = np.asarray(errors)
    report = {
        "pairs": args.pairs,
        "pass_rate": float(np.mean(e <= 0.10)),
        "mean_error_ms": float(np.mean(e) * 1000),
        "cer": dist / chars,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
