import sys
from pathlib import Path

from lhotse import MonoCut, Recording, SupervisionSegment
from lhotse.audio import AudioSource

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from normalize_cuts import normalize_cuts  # noqa: E402


def make_cut(i, text):
    rec = Recording(id=f"r{i}", sources=[AudioSource(type="file", channels=[0], source="x.wav")],
                    sampling_rate=16000, num_samples=16000, duration=1.0)
    sup = SupervisionSegment(id=f"s{i}", recording_id=f"r{i}", start=0.0, duration=1.0, text=text)
    return MonoCut(id=f"c{i}", start=0.0, duration=1.0, channel=0, recording=rec, supervisions=[sup])


def test_normalize_cuts_rewrites_text_and_drops_empty():
    cuts = [make_cut(0, "HELLO, World 42"), make_cut(1, "-- 7"), make_cut(2, "IT'S")]
    kept, dropped = normalize_cuts(cuts, "latin")
    assert dropped == 1
    assert sorted(c.supervisions[0].text for c in kept) == ["hello world", "it's"]
