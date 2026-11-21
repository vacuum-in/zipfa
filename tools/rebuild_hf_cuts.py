#!/usr/bin/env python3
"""Rebuild the cut files of an interrupted prepare_hf_asr.py run from the FLAC files it wrote.

prepare_hf_asr.py names each kept row's audio <out-dir>/audio/<row index>.flac and keeps the
texts only in memory until the end, so an interrupted run leaves the audio but no cut files.
This streams the text column only (no audio), pairs row i with audio/<i>.flac when that file
exists (the rows prepare_hf_asr.py skipped have none), and computes the fbank features.

Usage: python tools/rebuild_hf_cuts.py --dataset NAME [--config NAME] --split train --script latin \
           --language fr --out-dir ABSOLUTE_DIR [--dev-every 0] [--num-shards N --shard-index K] \
           [--num-jobs 12] [--no-features]
Takes the same --dataset/--config/--split/--language/--dev-every/--num-shards/--shard-index as
the run being rebuilt, so recording ids, texts and parts come out the same. Feature workers run
single-threaded: with PyTorch's default threads, 12+ workers oversubscribe the CPU many times over.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from zipfa.text import normalize_text  # noqa: E402

TEXT_COLUMNS = ("transcription", "sentence", "text", "transcript")


def main():
    import torch
    from datasets import load_dataset, load_dataset_builder
    from lhotse import (CutSet, Fbank, FbankConfig, LilcomChunkyWriter, Recording,
                        RecordingSet, SupervisionSegment, SupervisionSet)

    torch.set_num_threads(1)
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--split", default="train")
    ap.add_argument("--script", required=True, choices=["latin", "cyrillic"])
    ap.add_argument("--language", required=True)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--dev-every", type=int, default=50)
    ap.add_argument("--num-jobs", type=int, default=12)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--no-features", action="store_true", help="write cut files without features")
    ap.add_argument("--feats-suffix", default="", help="features go to <out-dir>/feats_<part><suffix>")
    args = ap.parse_args()
    assert args.out_dir.is_absolute(), "--out-dir must be absolute"
    out = args.out_dir

    features = load_dataset_builder(args.dataset, args.config).info.features
    text_col = next(c for c in TEXT_COLUMNS if c in features)
    ds = load_dataset(args.dataset, args.config, split=args.split, streaming=True, columns=[text_col])
    if args.num_shards > 1:
        ds = ds.shard(num_shards=args.num_shards, index=args.shard_index)
    id_prefix = args.language if args.num_shards == 1 else f"{args.language}{args.shard_index:02d}_"

    parts = {"train": ([], []), "dev": ([], [])}
    n_rows = 0
    for i, row in enumerate(ds):
        n_rows += 1
        path = out / "audio" / f"{i:07d}.flac"
        if not path.exists():
            continue
        norm = normalize_text(row[text_col] or "", args.script)
        assert norm, f"{path} exists but its text normalises to nothing"
        rec = Recording.from_file(path, recording_id=f"{id_prefix}{i:07d}")
        sup = SupervisionSegment(id=rec.id, recording_id=rec.id, start=0.0, duration=rec.duration,
                                 channel=0, text=norm, language=args.language)
        part = "dev" if args.dev_every and i % args.dev_every == 0 else "train"
        parts[part][0].append(rec)
        parts[part][1].append(sup)
    n_audio = len(list((out / "audio").glob("*.flac")))
    n_kept = len(parts["train"][0]) + len(parts["dev"][0])
    assert n_kept == n_audio, f"paired {n_kept} rows with audio, but {n_audio} FLAC files exist"

    for part, (recs, sups) in parts.items():
        if not recs:
            continue
        cuts = CutSet.from_manifests(recordings=RecordingSet.from_recordings(recs),
                                     supervisions=SupervisionSet.from_segments(sups))
        if not args.no_features:
            cuts = cuts.compute_and_store_features(
                extractor=Fbank(FbankConfig(num_mel_bins=80)),
                storage_path=f"{out}/feats_{part}{args.feats_suffix}",
                num_jobs=args.num_jobs,
                storage_type=LilcomChunkyWriter,
            )
        cuts.to_file(f"{out}/cuts_{part}.jsonl.gz")
        print(f"{part} {len(recs)} cuts {sum(r.duration for r in recs) / 3600:.1f} hours "
              f"(rows {n_rows}, skipped {n_rows - n_kept})", flush=True)


if __name__ == "__main__":
    mp.set_start_method("spawn")
    main()
    sys.stdout.flush()
    os._exit(0)  # the streaming dataset's threads crash the interpreter at shutdown
