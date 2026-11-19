#!/usr/bin/env python3
"""Mixed-script evaluation: English words inside Ukrainian speech.

Usage: python tools/eval_mixed.py --model-dir CYR --second-model-dir LAT --uk-list LIST.jsonl \
           --n 200 --out REPORT.json
Item k: Ukrainian line 2k (A), 0.3 s of silence, English row k (B, with MFA reference times from
gilkeyio/librispeech-alignments test_clean), 0.3 s of silence, Ukrainian line 2k + 1 (C).
The Cyrillic model aligns B's words as one wildcard run. The run is timed word by word either
with the Latin model (second pass) or by letter count (fallback), and both are scored on B's words.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_wbe import finish, iter_rows, reference_ok  # noqa: E402
from zipfa.audio import SAMPLE_RATE, load_audio  # noqa: E402
from zipfa.metrics import utterance_wbe  # noqa: E402
from zipfa.mixed import apply_refined, split_by_letters, star_runs  # noqa: E402
from zipfa.model import ZipfaModel  # noqa: E402

GAP_SECONDS = 0.3
MAX_ENGLISH_SECONDS = 12.0


def english_rows(n):
    """First n test_clean rows that pass eval_wbe's skipping rules and are at most 12 s long."""
    out = []
    for samples, words in iter_rows("test_clean"):
        if len(out) >= n:
            break
        if reference_ok(words) and len(samples) / SAMPLE_RATE <= MAX_ENGLISH_SECONDS:
            out.append((samples, words))
    return out


def letter_split(timings):
    """The fallback: share each wildcard run's span among its words by letter count."""
    for run in star_runs(timings):
        first = timings[run[0]]
        apply_refined(timings, run, split_by_letters([timings[i].word for i in run], first.start, first.end))
    return timings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--second-model-dir", required=True)
    ap.add_argument("--uk-list", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cyr, lat = ZipfaModel(args.model_dir), ZipfaModel(args.second_model_dir)
    uk = [json.loads(l) for l in open(args.uk_list, encoding="utf8")][: 2 * args.n]
    assert len(uk) == 2 * args.n, f"list has only {len(uk)} lines"
    en = english_rows(args.n)
    assert len(en) == args.n, f"only {len(en)} English rows"
    gap = np.zeros(int(GAP_SECONDS * SAMPLE_RATE), dtype=np.float32)

    wbe_sp, wbe_ls, run_err, n_skipped = [], [], [], 0
    for k in range(args.n):
        a, c = uk[2 * k], uk[2 * k + 1]
        a_samples = load_audio(a["audio"])
        b_samples, b_words = en[k]
        samples = np.concatenate([a_samples, gap, b_samples, gap, load_audio(c["audio"])])
        shift = len(a_samples) / SAMPLE_RATE + GAP_SECONDS
        ref = [(w["start"] + shift, w["end"] + shift) for w in b_words]
        text = " ".join([a["text"], " ".join(w["word"] for w in b_words), c["text"]])
        first_b = len(a["text"].split())
        b_idx = range(first_b, first_b + len(b_words))
        try:
            second = cyr.align(samples, text, second_pass=lat)
            fallback = letter_split(cyr.align(samples, text))
        except ValueError:
            n_skipped += 1
            continue
        hyp_sp = [(second[i].start, second[i].end) for i in b_idx]
        hyp_ls = [(fallback[i].start, fallback[i].end) for i in b_idx]
        if any(s is None for h in hyp_sp + hyp_ls for s in h):
            n_skipped += 1
            continue
        wbe_sp.append(utterance_wbe(ref, hyp_sp))
        wbe_ls.append(utterance_wbe(ref, hyp_ls))
        run_err.append((abs(hyp_sp[0][0] - ref[0][0]) + abs(hyp_sp[-1][1] - ref[-1][1])) / 2)

    report = {
        "n_items": len(wbe_sp),
        "n_skipped": n_skipped,
        "wbe_ms_second_pass": float(np.mean(wbe_sp) * 1000),
        "wbe_ms_letter_split": float(np.mean(wbe_ls) * 1000),
        "run_boundary_ms": float(np.mean(run_err) * 1000),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report))
    finish()


if __name__ == "__main__":
    main()
