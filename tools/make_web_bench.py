#!/usr/bin/env python3
"""Prepare web/bench/assets/ for the browser benchmark (WASM vs WebGPU).

Usage: python tools/make_web_bench.py [--threads 8] [--runs 20]
Writes, for each case, the filterbank features, the alignment tokens and the reference outputs
(native onnxruntime log-probs and spans, fp32 and int8), copies the packaged models and onnxruntime-web, and
measures native model-only times (CPU, 1 and --threads threads) for comparison.
Cases: latin (first clip of data/eval_en.jsonl), cyrillic (first clip of
data/uk_cv22/eval_list_dev.jsonl), latin_long (consecutive eval_en clips until at least 60 s).
"""
import argparse
import io
import json
import shutil
import statistics
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from zipfa.align import add_star_scores, forced_align  # noqa: E402
from zipfa.aligner import BLANK_ID, STAR_ID, build_units  # noqa: E402
from zipfa.audio import SAMPLE_RATE, load_audio  # noqa: E402
from zipfa.features import compute_fbank  # noqa: E402
from zipfa.model import ZipfaModel  # noqa: E402

ORT_WEB_VERSION = "1.22.0"
ORT_WEB_URL = f"https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-{ORT_WEB_VERSION}.tgz"
ORT_FILES = ["ort.all.min.js", "ort-wasm-simd-threaded.jsep.mjs", "ort-wasm-simd-threaded.jsep.wasm"]
OUT = ROOT / "web/bench/assets"


def first_lines(path, n=1):
    with open(path, encoding="utf8") as f:
        return [json.loads(next(f)) for _ in range(n)]


def cases():
    en = first_lines(ROOT / "data/eval_en.jsonl", 40)
    uk = first_lines(ROOT / "data/uk_cv22/eval_list_dev.jsonl")
    yield "latin", "models/latin", load_audio(en[0]["audio"]), en[0]["text"]
    yield "cyrillic", "models/cyrillic", load_audio(uk[0]["audio"]), uk[0]["text"]
    parts, texts = [], []
    for line in en:
        if sum(len(p) for p in parts) / SAMPLE_RATE >= 60.0:
            break
        parts.append(load_audio(line["audio"]))
        texts.append(line["text"])
    yield "latin_long", "models/latin", np.concatenate(parts), " ".join(texts)


def native_ms(model_path, feats, threads, runs):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads, opts.inter_op_num_threads = threads, 1
    sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
    feed = {"x": feats[None], "x_lens": np.array([feats.shape[0]], dtype=np.int64)}
    sess.run(None, feed)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, feed)
        times.append((time.perf_counter() - t0) * 1000)
    return round(statistics.median(times), 2)


def fetch_ort():
    dst = OUT / "ort"
    if all((dst / f).exists() for f in ORT_FILES):
        return
    dst.mkdir(parents=True, exist_ok=True)
    data = urllib.request.urlopen(ORT_WEB_URL, timeout=120).read()
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        for f in ORT_FILES:
            (dst / f).write_bytes(tar.extractfile(f"package/dist/{f}").read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--runs", type=int, default=20)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    fetch_ort()

    meta = {"ort_web": ORT_WEB_VERSION, "threads": args.threads, "cases": []}
    for name, model_dir, samples, text in cases():
        model_dir = ROOT / model_dir
        mdst = OUT / "models" / model_dir.name
        mdst.mkdir(parents=True, exist_ok=True)
        for f in ("model.onnx", "model.int8.onnx"):
            shutil.copyfile(model_dir / f, mdst / f)
        feats = compute_fbank(samples)
        feats.astype("<f4").tofile(OUT / f"{name}.feats.f32")
        case = {"name": name, "model": model_dir.name, "audio_seconds": round(len(samples) / SAMPLE_RATE, 3),
                "frames": int(feats.shape[0]), "blank": BLANK_ID, "star": STAR_ID, "ref_spans": {}, "native_ms": {}}
        for prec, int8 in (("fp32", False), ("int8", True)):
            zm = ZipfaModel(str(model_dir), int8=int8)
            lp = zm.log_probs(samples)
            _, _, tokens = build_units(text, zm.script, zm.sp)
            scores = add_star_scores(np.asarray(lp, dtype=np.float64), blank=BLANK_ID, star=STAR_ID)
            spans = forced_align(scores, tokens, blank=BLANK_ID)
            lp.astype("<f4").tofile(OUT / f"{name}.{prec}.logprobs.f32")
            case.update(out_frames=int(lp.shape[0]), vocab=int(lp.shape[1]), tokens=[int(t) for t in tokens])
            case["ref_spans"][prec] = [[s.start, s.end] for s in spans]
        for prec, f in (("fp32", "model.onnx"), ("int8", "model.int8.onnx")):
            for th in (1, args.threads):
                case["native_ms"][f"{prec}_{th}t"] = native_ms(model_dir / f, feats, th, args.runs)
        meta["cases"].append(case)
        print(name, case["audio_seconds"], "s", case["native_ms"], flush=True)
    (OUT / "cases.json").write_text(json.dumps(meta), encoding="utf8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
