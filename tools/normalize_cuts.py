#!/usr/bin/env python3
"""Normalise transcript text inside lhotse cut files.

Usage: python tools/normalize_cuts.py --script latin --out OUT.jsonl.gz IN1.jsonl.gz [IN2 ...]
"""
import argparse
import random
import sys
from pathlib import Path
from typing import Iterable, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from zipfa.text import normalize_text  # noqa: E402


def normalize_cuts(cuts: Iterable, script: str) -> Tuple[List, int]:
    kept, dropped = [], 0
    for cut in cuts:
        if len(cut.supervisions) != 1:
            dropped += 1
            continue
        text = normalize_text(cut.supervisions[0].text or "", script)
        if not text:
            dropped += 1
            continue
        cut.supervisions[0].text = text
        kept.append(cut)
    return kept, dropped


def main():
    import lhotse

    ap = argparse.ArgumentParser()
    ap.add_argument("--script", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("inputs", nargs="+")
    args = ap.parse_args()

    def all_cuts():
        for p in args.inputs:
            yield from lhotse.load_manifest_lazy(p)

    kept, dropped = normalize_cuts(all_cuts(), args.script)
    random.Random(0).shuffle(kept)
    lhotse.CutSet.from_cuts(kept).to_file(args.out)
    print(f"kept {len(kept)}, dropped {dropped}")


if __name__ == "__main__":
    main()
