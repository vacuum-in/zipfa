#!/usr/bin/env python3
"""Turn a cut file into a list of audio paths and texts.

Usage: python tools/make_eval_list.py --cuts CUTS.jsonl.gz --n 400 --out LIST.jsonl
"""
import argparse
import json

from lhotse import load_manifest_lazy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cuts", required=True)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    k = 0
    with open(args.out, "w", encoding="utf8") as f:
        for cut in load_manifest_lazy(args.cuts):
            if k >= args.n:
                break
            f.write(json.dumps({"audio": cut.recording.sources[0].source,
                                "text": cut.supervisions[0].text}, ensure_ascii=False) + "\n")
            k += 1
    print(f"wrote {k} lines to {args.out}")


if __name__ == "__main__":
    main()
