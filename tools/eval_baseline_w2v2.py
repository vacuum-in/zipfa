#!/usr/bin/env python3
"""Word boundary error of facebook/wav2vec2-base-960h (Apache-2.0) through the zipfa aligner.

Usage: python tools/eval_baseline_w2v2.py --split dev_clean|test_clean --limit 1000 \
           [--time-offset 0.0] [--calibrate] --out REPORT.json
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_wbe import evaluate, finish, write_report  # noqa: E402
from zipfa.align import forced_align  # noqa: E402

MODEL = "facebook/wav2vec2-base-960h"
FRAME_SHIFT = 0.02


def main():
    import torch
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["dev_clean", "test_clean"])
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--time-offset", type=float, default=0.0)
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    processor = Wav2Vec2Processor.from_pretrained(MODEL)
    model = Wav2Vec2ForCTC.from_pretrained(MODEL).cuda().eval()
    vocab = processor.tokenizer.get_vocab()
    blank, sep = vocab["<pad>"], vocab["|"]

    def align_fn(samples, text):
        tokens = []
        for k, word in enumerate(text.split()):
            if k:
                tokens.append(sep)
            for ch in word.upper():
                if ch not in vocab:
                    return None
                tokens.append(vocab[ch])
        inputs = processor(samples, sampling_rate=16000, return_tensors="pt").input_values.cuda()
        with torch.no_grad():
            scores = torch.log_softmax(model(inputs).logits[0].float(), dim=-1).cpu().numpy()
        try:
            spans = forced_align(scores.astype(np.float64), tokens, blank=blank)
        except ValueError:
            return None
        out, i = [], 0
        for k, word in enumerate(text.split()):
            if k:
                i += 1  # the separator span
            first, last = spans[i], spans[i + len(word) - 1]
            out.append((first.start * FRAME_SHIFT + args.time_offset,
                        last.end * FRAME_SHIFT + args.time_offset))
            i += len(word)
        return out

    report = evaluate(args.split, args.limit, align_fn)
    write_report(report, args.out)
    if args.calibrate:
        print(f"time_offset {round(args.time_offset - report['median_signed_ms'] / 1000, 4)}")
    finish()


if __name__ == "__main__":
    main()
