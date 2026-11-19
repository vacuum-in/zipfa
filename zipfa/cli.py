"""Command line: python -m zipfa.cli --model-dir M --audio A --text T [--int8]"""
import argparse
import json
import sys

from .audio import load_audio
from .model import ZipfaModel


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Align a transcript to audio; prints word timings as JSON.")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--int8", action="store_true", help="use the quantised model")
    ap.add_argument("--second-model-dir", default=None,
                    help="model for the other script; re-aligns each run of wildcard words with it")
    args = ap.parse_args(argv)
    try:
        model = ZipfaModel(args.model_dir, int8=args.int8)
        second = ZipfaModel(args.second_model_dir, int8=args.int8) if args.second_model_dir else None
        words = model.align(load_audio(args.audio), args.text, second_pass=second)
    except ValueError as e:
        print(json.dumps({"error": str(e)}, ensure_ascii=False), file=sys.stderr)
        return 2
    out = [{"word": w.word, "start": w.start, "end": w.end, "score": w.score, "star": w.star} for w in words]
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
