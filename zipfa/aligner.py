"""Text + frame scores -> word timings. Glue between text.py and align.py."""
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .align import Unit, WordTiming, add_star_scores, forced_align, words_from_units
from .text import normalize_word

BLANK_ID, STAR_ID, WORD_BOUNDARY_ID = 0, 2, 3


def build_units(text: str, script: str, sp) -> Tuple[List[str], List[Unit], List[int]]:
    """Split text on whitespace. Returns (words, units, tokens).
    A spellable word is one unit [boundary, letters...]. A run of consecutive
    words with characters outside the alphabet is ONE unit [boundary, wildcard];
    punctuation-only words neither break a run nor get a unit."""
    words, units, tokens = text.split(), [], []
    for i, word in enumerate(words):
        norm = normalize_word(word, script)
        if norm == "":
            continue
        if norm is None:
            if units and units[-1].star:
                units[-1].words.append(i)
                continue
            ids = [WORD_BOUNDARY_ID, STAR_ID]
        else:
            ids = sp.encode(norm, out_type=int)
            assert ids[0] == WORD_BOUNDARY_ID and STAR_ID not in ids, (word, ids)
        units.append(Unit([i], len(ids), norm is None))
        tokens.extend(ids)
    return words, units, tokens


def align_text(log_probs: np.ndarray, text: str, script: str, sp, frame_shift: float = 0.02,
               offset: float = 0.0, prior_scale: float = 0.0,
               log_priors: Optional[Sequence[float]] = None) -> List[WordTiming]:
    """log_probs: (T, C) model output for one utterance. Raises ValueError when
    the text has nothing to align or the audio is too short for it."""
    scores = np.asarray(log_probs, dtype=np.float64)
    if prior_scale != 0.0:
        scores = scores - prior_scale * np.asarray(log_priors, dtype=np.float64)
    scores = add_star_scores(scores, blank=BLANK_ID, star=STAR_ID)
    words, units, tokens = build_units(text, script, sp)
    spans = forced_align(scores, tokens, blank=BLANK_ID)
    return words_from_units(words, units, spans, frame_shift, offset)
