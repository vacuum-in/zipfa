#!/usr/bin/env python3
"""Join short training cuts into longer ones by concatenating their precomputed fbank features.

Training on batches made only of short clips (a few seconds each) diverges for this model
(see PROGRESS.md, Task 11), so short-clip corpora such as Common Voice are regrouped into
examples of up to --max-seconds, close to LibriSpeech lengths. Texts are joined with spaces.

Usage: python tools/concat_cuts.py --cuts IN.jsonl.gz --out-dir ABSOLUTE_DIR [--max-seconds 16] [--seed 0]
"""
import argparse
import random
from pathlib import Path
from typing import List, Sequence


def group_durations(durations: Sequence[float], max_seconds: float) -> List[List[int]]:
    """Greedy, order-preserving groups whose total duration stays within max_seconds."""
    groups, cur, total = [], [], 0.0
    for i, d in enumerate(durations):
        if cur and total + d > max_seconds:
            groups.append(cur)
            cur, total = [], 0.0
        cur.append(i)
        total += d
    if cur:
        groups.append(cur)
    return groups


def speech_span(feats, margin: int = 30, drop: float = 6.0):
    """(start, end) frame range covering frames within `drop` (log-mel mean) of the clip's
    95th-percentile loudness, widened by `margin` frames on each side."""
    import numpy as np

    energy = feats.mean(axis=1)
    loud = np.flatnonzero(energy > np.percentile(energy, 95) - drop)
    return max(0, int(loud[0]) - margin), min(len(feats), int(loud[-1]) + 1 + margin)


def main():
    import numpy as np
    from lhotse import CutSet, Features, LilcomChunkyWriter, MonoCut, SupervisionSegment, load_manifest_lazy

    ap = argparse.ArgumentParser()
    ap.add_argument("--cuts", required=True)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--max-seconds", type=float, default=16.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trim-margin", type=int, default=None,
                    help="trim each clip's leading/trailing silence to this many frames")
    args = ap.parse_args()
    assert args.out_dir.is_absolute(), "--out-dir must be absolute"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cuts = list(load_manifest_lazy(args.cuts))
    random.Random(args.seed).shuffle(cuts)
    spans = None
    if args.trim_margin is not None:
        spans = [speech_span(c.load_features(), args.trim_margin) for c in cuts]
        durations = [(e - s) * c.frame_shift for c, (s, e) in zip(cuts, spans)]
        print(f"trimmed {sum(c.duration for c in cuts) / 3600:.1f} -> {sum(durations) / 3600:.1f} hours",
              flush=True)
    else:
        durations = [c.duration for c in cuts]
    groups = group_durations(durations, args.max_seconds)

    def clip_feats(i):
        f = cuts[i].load_features()
        return f if spans is None else f[spans[i][0]:spans[i][1]]

    out_cuts = []
    with LilcomChunkyWriter(str(args.out_dir / "feats_concat")) as writer:
        for k, group in enumerate(groups):
            parts = [cuts[i] for i in group]
            feats = np.concatenate([clip_feats(i) for i in group])
            cid = f"cat{k:06d}"
            f0 = parts[0].features
            duration = round(feats.shape[0] * f0.frame_shift, 4)
            features = Features(
                type=f0.type, num_frames=feats.shape[0], num_features=feats.shape[1],
                frame_shift=f0.frame_shift, sampling_rate=f0.sampling_rate, start=0.0,
                duration=duration, channels=f0.channels, recording_id=cid, storage_type=writer.name, storage_path=str(writer.storage_path),
                storage_key=writer.write(cid, feats))
            sup = SupervisionSegment(
                id=cid, recording_id=cid, start=0.0, duration=duration, channel=0,
                text=" ".join(c.supervisions[0].text for c in parts),
                language=parts[0].supervisions[0].language)
            out_cuts.append(MonoCut(id=cid, start=0.0, duration=duration, channel=0,
                                    features=features, supervisions=[sup]))
            if (k + 1) % 5000 == 0:
                print(f"groups {k + 1}/{len(groups)}", flush=True)

    out = CutSet.from_cuts(out_cuts)
    out.to_file(args.out_dir / "cuts_train_concat.jsonl.gz")
    durs = np.array([c.duration for c in out_cuts])
    print(f"in {len(cuts)} cuts, out {len(out_cuts)} cuts, {durs.sum() / 3600:.1f} hours, "
          f"mean {durs.mean():.1f} s, min {durs.min():.1f} s, max {durs.max():.1f} s")


if __name__ == "__main__":
    main()
