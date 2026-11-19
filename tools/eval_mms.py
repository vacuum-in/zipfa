#!/usr/bin/env python3
"""Comparison baseline: torchaudio MMS_FA (Pratap et al. 2023) on the zipfa evaluations.

EVALUATION ONLY. The MMS_FA weights are CC-BY-NC 4.0; they are downloaded by torchaudio at run
time and are never part of zipfa. Needs torchaudio (not in the zipfa venv: torch 2.15 has no
matching torchaudio) and uroman, so run it from a separate environment that also has the zipfa
runtime (onnxruntime, sentencepiece, kaldi-native-fbank, soxr, datasets).

Text: each word is romanised with uroman (MMS_FA's own front end), lower-cased, and reduced to
the MMS_FA alphabet; a word with nothing left gets no time. Alignment: MMS_FA log-probs through
zipfa's own forced_align, so only the acoustic model differs from zipfa. Words follow each other
with no separator token, as in the torchaudio MMS_FA pipeline.

Usage:
  eval_mms.py wbe      --split dev_clean|test_clean --limit 1000 [--time-offset S] [--calibrate] --out R.json
  eval_mms.py junction --list LIST.jsonl --pairs 200 [--time-offset S] --out R.json
  eval_mms.py mixed    --uk-list LIST.jsonl --n 200 [--time-offset S] --out R.json
  eval_mms.py bench    --list LIST.jsonl --runs 20 --out R.json   (CPU, one thread)
"""
import argparse
import json
import statistics
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_mixed import GAP_SECONDS, english_rows  # noqa: E402
from eval_wbe import evaluate, finish, write_report  # noqa: E402
from zipfa.align import forced_align  # noqa: E402
from zipfa.audio import SAMPLE_RATE, load_audio  # noqa: E402
from zipfa.metrics import utterance_wbe  # noqa: E402

FRAME_SHIFT = 0.02
JUNCTION_GAP = 4800  # 0.3 s, as in eval_junction.py
APOSTROPHES = "’ʼ‘`´"


class Mms:
    def __init__(self, device: str, time_offset: float = 0.0):
        import torch
        import torchaudio
        import uroman

        self.torch, self.device, self.offset = torch, device, time_offset
        bundle = torchaudio.pipelines.MMS_FA
        self.model = bundle.get_model(with_star=False).to(device).eval()
        self.dict = bundle.get_dict(star=None)
        self.blank = self.dict["-"]
        self.uroman = uroman.Uroman()

    def word_tokens(self, word: str):
        w = self.uroman.romanize_string(unicodedata.normalize("NFC", word)).lower()
        for a in APOSTROPHES:
            w = w.replace(a, "'")
        return [self.dict[ch] for ch in w if ch in self.dict and ch != "-"]

    def log_probs(self, samples: np.ndarray) -> np.ndarray:
        with self.torch.inference_mode():
            x = self.torch.from_numpy(np.ascontiguousarray(samples, dtype=np.float32))[None].to(self.device)
            em, _ = self.model(x)
        return em[0].float().cpu().numpy().astype(np.float64)

    def align(self, samples: np.ndarray, text: str):
        """One (start, end) per whitespace word, (None, None) for words with no letters.
        Raises ValueError when the audio is too short."""
        words = text.split()
        toks = [self.word_tokens(w) for w in words]
        flat = [t for ts in toks for t in ts]
        if not flat:
            raise ValueError("nothing to align")
        spans = forced_align(self.log_probs(samples), flat, blank=self.blank)
        out, i = [], 0
        for ts in toks:
            if not ts:
                out.append((None, None))
                continue
            first, last = spans[i], spans[i + len(ts) - 1]
            out.append((first.start * FRAME_SHIFT + self.offset, last.end * FRAME_SHIFT + self.offset))
            i += len(ts)
        return out


def cmd_wbe(args, mms):
    def align_fn(samples, text):
        try:
            out = mms.align(samples, text)
        except ValueError:
            return None
        return None if any(s is None for s, _ in out) else out

    report = evaluate(args.split, args.limit, align_fn)
    write_report(report, args.out)
    if args.calibrate:
        print(f"time_offset {round(args.time_offset - report['median_signed_ms'] / 1000, 4)}")


def cmd_junction(args, mms):
    lines = [json.loads(l) for l in open(args.list, encoding="utf8")][: 2 * args.pairs]
    assert len(lines) == 2 * args.pairs, f"list has only {len(lines)} lines"
    errors = []
    for k in range(args.pairs):
        a, b = lines[2 * k], lines[2 * k + 1]
        xa, xb = load_audio(a["audio"]), load_audio(b["audio"])
        samples = np.concatenate([xa, np.zeros(JUNCTION_GAP, dtype=np.float32), xb])
        timings = mms.align(samples, a["text"] + " " + b["text"])
        n_a = len(a["text"].split())
        junction = len(xa) / SAMPLE_RATE
        end_a = max(e for _, e in timings[:n_a] if e is not None)
        start_b = min(s for s, _ in timings[n_a:] if s is not None)
        errors.append(max(0.0, end_a - junction, junction + 0.3 - start_b))
    e = np.asarray(errors)
    write_report({"pairs": args.pairs, "pass_rate": float(np.mean(e <= 0.10)),
                  "mean_error_ms": float(np.mean(e) * 1000)}, args.out)


def cmd_mixed(args, mms):
    uk = [json.loads(l) for l in open(args.uk_list, encoding="utf8")][: 2 * args.n]
    assert len(uk) == 2 * args.n, f"list has only {len(uk)} lines"
    en = english_rows(args.n)
    assert len(en) == args.n, f"only {len(en)} English rows"
    gap = np.zeros(int(GAP_SECONDS * SAMPLE_RATE), dtype=np.float32)
    wbes, run_err, n_skipped = [], [], 0
    for k in range(args.n):
        a, c = uk[2 * k], uk[2 * k + 1]
        a_samples = load_audio(a["audio"])
        b_samples, b_words = en[k]
        samples = np.concatenate([a_samples, gap, b_samples, gap, load_audio(c["audio"])])
        shift = len(a_samples) / SAMPLE_RATE + GAP_SECONDS
        ref = [(w["start"] + shift, w["end"] + shift) for w in b_words]
        text = " ".join([a["text"], " ".join(w["word"] for w in b_words), c["text"]])
        first_b = len(a["text"].split())
        try:
            timings = mms.align(samples, text)
        except ValueError:
            n_skipped += 1
            continue
        hyp = timings[first_b:first_b + len(b_words)]
        if any(s is None for s, _ in hyp):
            n_skipped += 1
            continue
        wbes.append(utterance_wbe(ref, hyp))
        run_err.append((abs(hyp[0][0] - ref[0][0]) + abs(hyp[-1][1] - ref[-1][1])) / 2)
    write_report({"n_items": len(wbes), "n_skipped": n_skipped,
                  "wbe_ms": float(np.mean(wbes) * 1000),
                  "run_boundary_ms": float(np.mean(run_err) * 1000)}, args.out)


def cmd_bench(args, mms):
    mms.torch.set_num_threads(1)
    with open(args.list, encoding="utf8") as f:
        first = json.loads(f.readline())
    samples = load_audio(first["audio"])
    mms.align(samples, first["text"])  # warm-up, not timed
    times = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        mms.align(samples, first["text"])
        times.append((time.perf_counter() - t0) * 1000.0)
    ms = statistics.median(times)
    n_params = sum(p.numel() for p in mms.model.parameters())
    write_report({"audio_seconds": round(len(samples) / SAMPLE_RATE, 3), "parameters": n_params,
                  "fp32_mb": round(n_params * 4 / 1e6, 2), "fp32_ms": round(ms, 2),
                  "fp32_rtf": round(ms / 1000.0 / (len(samples) / SAMPLE_RATE), 5)}, args.out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("wbe")
    p.add_argument("--split", required=True, choices=["dev_clean", "test_clean"])
    p.add_argument("--limit", type=int, default=1000)
    p.add_argument("--calibrate", action="store_true")
    p = sub.add_parser("junction")
    p.add_argument("--list", required=True)
    p.add_argument("--pairs", type=int, default=200)
    p = sub.add_parser("mixed")
    p.add_argument("--uk-list", required=True)
    p.add_argument("--n", type=int, default=200)
    p = sub.add_parser("bench")
    p.add_argument("--list", required=True)
    p.add_argument("--runs", type=int, default=20)
    for p in sub.choices.values():
        p.add_argument("--time-offset", type=float, default=0.0)
        p.add_argument("--device", default="cuda")
        p.add_argument("--out", required=True)
    args = ap.parse_args()

    mms = Mms("cpu" if args.cmd == "bench" else args.device, args.time_offset)
    {"wbe": cmd_wbe, "junction": cmd_junction, "mixed": cmd_mixed, "bench": cmd_bench}[args.cmd](args, mms)
    finish()


if __name__ == "__main__":
    main()
