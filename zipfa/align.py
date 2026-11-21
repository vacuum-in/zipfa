"""CTC forced alignment in numpy: Viterbi path, wildcard words, word timings."""
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

NEG = -1e30


@dataclass
class Span:
    token: int   # token id
    start: int   # first frame (inclusive)
    end: int     # last frame + 1
    score: float # mean frame score of the token


def add_star_scores(scores: np.ndarray, blank: int, star: int) -> np.ndarray:
    """Return a copy of scores (T, C) whose `star` column holds, per frame, the
    best score among all tokens other than blank and star: "some speech here"."""
    out = scores.copy()
    masked = scores.copy()
    masked[:, [blank, star]] = NEG
    out[:, star] = masked.max(axis=1)
    return out


def forced_align(scores: np.ndarray, tokens: List[int], blank: int = 0) -> List[Span]:
    """Best CTC path of `tokens` through scores (T, C). One Span per token, in order.
    Raises ValueError when the audio has too few frames for the tokens."""
    T, L = scores.shape[0], len(tokens)
    if L == 0:
        raise ValueError("no tokens to align")
    repeats = sum(tokens[i] == tokens[i - 1] for i in range(1, L))
    if T < L + repeats:
        raise ValueError(f"{T} frames cannot hold {L} tokens")
    ext = np.full(2 * L + 1, blank, dtype=np.int64)
    ext[1::2] = tokens
    S = len(ext)
    # a skip over the blank is allowed into a token that differs from the previous token
    can_skip = np.zeros(S, dtype=bool)
    can_skip[3::2] = ext[3::2] != ext[1:-2:2]
    # per-frame emission scores are gathered inside the loop: a (T, S) table would be the
    # aligner's largest allocation (about 100 MB at 120 s)
    back = np.zeros((T, S), dtype=np.int8)
    prev = np.full(S, NEG)
    prev[0], prev[1] = scores[0, ext[0]], scores[0, ext[1]]
    for t in range(1, T):
        cand = np.full((3, S), NEG)
        cand[0] = prev
        cand[1, 1:] = prev[:-1]
        cand[2, 2:] = np.where(can_skip[2:], prev[:-2], NEG)
        back[t] = cand.argmax(axis=0)
        prev = cand.max(axis=0) + scores[t, ext]
    s = S - 1 if prev[S - 1] >= prev[S - 2] else S - 2
    path = np.zeros(T, dtype=np.int64)
    for t in range(T - 1, -1, -1):
        path[t] = s
        s -= int(back[t, s])
    spans: List[Span] = []
    for i in range(L):
        frames = np.nonzero(path == 2 * i + 1)[0]
        spans.append(Span(tokens[i], int(frames[0]), int(frames[-1]) + 1, float(scores[frames, ext[2 * i + 1]].mean())))
    return spans


@dataclass
class WordTiming:
    word: str             # the word exactly as given
    start: Optional[float]
    end: Optional[float]
    score: Optional[float]
    star: bool            # True when aligned as a wildcard
    run: Optional[int] = None  # words with the same run number share one wildcard span


@dataclass
class Unit:
    words: List[int]      # indices of the words this unit covers
    n_tokens: int         # consecutive spans it owns; the first is the word-boundary token
    star: bool            # True for a run of unspellable words aligned as one wildcard


def words_from_units(words: List[str], units: List[Unit], spans: List[Span],
                     frame_shift: float, offset: float) -> List[WordTiming]:
    """Turn spans into one WordTiming per word. A word in no unit (pure
    punctuation) gets start/end None. Every word of a star unit gets the whole
    unit's time range and the unit's run number."""
    out = [WordTiming(w, None, None, None, False) for w in words]
    k, run = 0, 0
    for unit in units:
        own = spans[k + 1 : k + unit.n_tokens]
        k += unit.n_tokens
        start = own[0].start * frame_shift + offset
        end = own[-1].end * frame_shift + offset
        score = float(np.mean([s.score for s in own]))
        for i in unit.words:
            out[i] = WordTiming(words[i], start, end, score, unit.star, run if unit.star else None)
        if unit.star:
            run += 1
    return out
