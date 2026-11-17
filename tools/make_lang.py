#!/usr/bin/env python3
"""Build the fixed character tokenizer of one script.

Usage: python tools/make_lang.py --script latin --lang-dir data/lang_latin
Writes <lang-dir>/bpe.model (SentencePiece, model_type=char) and tokens.txt.
The vocabulary never depends on training data: it is the script's alphabet.
Ids: 0 <blk>, 1 <sos/eos>, 2 <unk> (wildcard), 3 the word-boundary mark, then letters.
"""
import argparse
import sys
from pathlib import Path

import sentencepiece as spm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from zipfa.text import ALPHABETS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", required=True, choices=sorted(ALPHABETS))
    ap.add_argument("--lang-dir", required=True, type=Path)
    args = ap.parse_args()
    alphabet = ALPHABETS[args.script]
    args.lang_dir.mkdir(parents=True, exist_ok=True)
    corpus = args.lang_dir / "alphabet_corpus.txt"
    # earlier letters are written more often, which makes the id order the alphabet order
    with open(corpus, "w", encoding="utf8") as f:
        for i, ch in enumerate(alphabet):
            for _ in range(len(alphabet) - i + 1):
                f.write(f"{ch} {ch}{ch}\n")
    spm.SentencePieceTrainer.train(
        input=str(corpus),
        vocab_size=4 + len(alphabet),
        model_type="char",
        model_prefix=str(args.lang_dir / "bpe"),
        character_coverage=1.0,
        user_defined_symbols=["<blk>", "<sos/eos>"],
        unk_id=2,
        bos_id=-1,
        eos_id=-1,
        normalization_rule_name="identity",
    )
    sp = spm.SentencePieceProcessor()
    sp.load(str(args.lang_dir / "bpe.model"))
    pieces = [sp.id_to_piece(i) for i in range(sp.get_piece_size())]
    assert pieces[:4] == ["<blk>", "<sos/eos>", "<unk>", "▁"], pieces[:4]
    assert pieces[4:] == alphabet, pieces[4:]
    with open(args.lang_dir / "tokens.txt", "w", encoding="utf8") as f:
        for i, p in enumerate(pieces):
            f.write(f"{p} {i}\n")
    print(f"{args.script}: {len(pieces)} tokens written to {args.lang_dir}")


if __name__ == "__main__":
    main()
