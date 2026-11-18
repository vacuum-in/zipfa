#!/usr/bin/env python3
"""Collect ONNX files, tokenizer and zipfa.json into one model folder.

Usage: python tools/package_model.py --exp-dir EXP --lang-dir LANG --script latin|cyrillic \
           --out OUT [--time-offset 0.0]
"""
import argparse
import json
import shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-dir", required=True, type=Path)
    ap.add_argument("--lang-dir", required=True, type=Path)
    ap.add_argument("--script", required=True, choices=["latin", "cyrillic"])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--time-offset", type=float, default=0.0)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    for src in (args.exp_dir / "model.onnx", args.exp_dir / "model.int8.onnx",
                args.lang_dir / "bpe.model", args.lang_dir / "tokens.txt"):
        shutil.copyfile(src, args.out / src.name)

    priors = json.loads((args.exp_dir / "ctc_priors.json").read_text(encoding="utf8"))
    config = {
        "script": args.script,
        "frame_shift": 0.02,
        "time_offset": args.time_offset,
        "prior_scale": float(priors["scale"]),
        "log_priors": [float(v) for v in priors["log_priors"]],
    }
    (args.out / "zipfa.json").write_text(json.dumps(config, indent=2), encoding="utf8")
    print(f"packaged {args.out}")


if __name__ == "__main__":
    main()
