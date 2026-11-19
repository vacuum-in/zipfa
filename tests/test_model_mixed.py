import os

import numpy as np
import pytest

from zipfa.model import ZipfaModel

CYR = os.environ.get("ZIPFA_MODEL_DIR")
LAT = os.environ.get("ZIPFA_SECOND_MODEL_DIR")
pytestmark = pytest.mark.skipif(not (CYR and LAT), reason="set ZIPFA_MODEL_DIR (cyrillic) and ZIPFA_SECOND_MODEL_DIR (latin)")


def test_second_pass_splits_an_english_run():
    samples = np.zeros(4 * 16000, dtype=np.float32)
    words = ZipfaModel(CYR).align(samples, "так MacBook Pro це", second_pass=ZipfaModel(LAT))
    mac, pro = words[1], words[2]
    assert mac.star and pro.star and mac.run == pro.run == 0
    assert words[0].end <= mac.start <= mac.end <= pro.start <= pro.end <= words[3].start


def test_without_second_pass_the_run_shares_one_span():
    samples = np.zeros(4 * 16000, dtype=np.float32)
    words = ZipfaModel(CYR).align(samples, "так MacBook Pro це")
    assert (words[1].start, words[1].end) == (words[2].start, words[2].end)
