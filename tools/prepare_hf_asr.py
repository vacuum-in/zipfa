#!/usr/bin/env python3
"""Hugging Face ASR dataset -> 16 kHz FLAC files, fbank features and lhotse cut files.

Usage: python tools/prepare_hf_asr.py --dataset NAME [--config NAME] --split train --script cyrillic \
           --language uk --out-dir ABSOLUTE_DIR [--dev-every 50] [--num-jobs 8] [--limit N] \
           [--num-shards N --shard-index K]
--dev-every 0 puts every row in the train part (use it when the dataset has its own dev split).
--num-shards/--shard-index process one of N interleaved file shards, so several processes can run
in parallel; each shard needs its own --out-dir, and its recording ids carry the shard index.
"""
import argparse
import io
import json
import multiprocessing as mp
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from zipfa.text import normalize_text  # noqa: E402

TEXT_COLUMNS = ("transcription", "sentence", "text", "transcript")


def main():
    import soundfile as sf
    import soxr
    from datasets import Audio, load_dataset
    from lhotse import (CutSet, Fbank, FbankConfig, LilcomChunkyWriter, Recording,
                        RecordingSet, SupervisionSegment, SupervisionSet)

    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="train")
    ap.add_argument("--script", required=True, choices=["latin", "cyrillic"])
    ap.add_argument("--language", required=True)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--dev-every", type=int, default=50)
    ap.add_argument("--num-jobs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-index", type=int, default=0)
    args = ap.parse_args()
    assert args.out_dir.is_absolute(), "--out-dir must be absolute"
    out = args.out_dir
    (out / "audio").mkdir(parents=True, exist_ok=True)

    ds = load_dataset(args.dataset, args.config, split=args.split, streaming=True)
    if args.num_shards > 1:
        ds = ds.shard(num_shards=args.num_shards, index=args.shard_index)
    ds = ds.cast_column("audio", Audio(decode=False))
    id_prefix = args.language if args.num_shards == 1 else f"{args.language}{args.shard_index:02d}_"
    text_col = next(c for c in TEXT_COLUMNS if c in ds.features)

    parts = {"train": ([], []), "dev": ([], [])}
    eval_lines, skipped = [], 0
    for i, row in enumerate(ds):
        if args.limit is not None and i >= args.limit:
            break
        original = row[text_col] or ""
        norm = normalize_text(original, args.script)
        if not norm:
            skipped += 1
            continue
        samples, rate = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32", always_2d=True)
        samples = samples.mean(axis=1)
        if rate != 16000:
            samples = soxr.resample(samples, rate, 16000)
        duration = len(samples) / 16000
        if duration < 1.0 or duration > 20.0:
            skipped += 1
            continue
        path = out / "audio" / f"{i:07d}.flac"
        sf.write(path, samples, 16000, subtype="PCM_16")
        rec = Recording.from_file(path, recording_id=f"{id_prefix}{i:07d}")
        sup = SupervisionSegment(id=rec.id, recording_id=rec.id, start=0.0, duration=rec.duration,
                                 channel=0, text=norm, language=args.language)
        part = "dev" if args.dev_every and i % args.dev_every == 0 else "train"
        parts[part][0].append(rec)
        parts[part][1].append(sup)
        if part == "dev":
            eval_lines.append({"audio": str(path), "text": original})
        if (i + 1) % 5000 == 0:
            print(f"rows {i + 1}, kept {len(parts['train'][0]) + len(parts['dev'][0])}, skipped {skipped}",
                  flush=True)

    hours = {}
    for part, (recs, sups) in parts.items():
        if not recs:
            hours[part] = 0.0
            continue
        cuts = CutSet.from_manifests(recordings=RecordingSet.from_recordings(recs),
                                     supervisions=SupervisionSet.from_segments(sups))
        cuts = cuts.compute_and_store_features(
            extractor=Fbank(FbankConfig(num_mel_bins=80)),
            storage_path=f"{out}/feats_{part}",
            num_jobs=args.num_jobs,
            storage_type=LilcomChunkyWriter,
        )
        cuts.to_file(f"{out}/cuts_{part}.jsonl.gz")
        hours[part] = sum(r.duration for r in recs) / 3600

    with open(out / "eval_list_dev.jsonl", "w", encoding="utf8") as f:
        for line in eval_lines:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
    print(f"train {len(parts['train'][0])} cuts {hours['train']:.1f} hours, "
          f"dev {len(parts['dev'][0])} cuts, skipped {skipped}")


if __name__ == "__main__":
    # Forked lhotse feature workers crash with torch 2.15 (see Task 4); spawn is safe.
    mp.set_start_method("spawn")
    main()
