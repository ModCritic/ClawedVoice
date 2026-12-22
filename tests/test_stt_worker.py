"""stt_worker.pieces: a long dictation is cut in its pauses. The model itself isn't loaded."""
import importlib.util
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "stt_worker", os.path.join(HERE, "..", "src", "clawed_voice", "service", "stt_worker.py"))
w = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)


def speech(seconds, pauses=()):
    x = np.random.default_rng(0).standard_normal(int(seconds * w.SR)).astype(np.float32) * 0.1
    for a, b in pauses:
        x[int(a * w.SR):int(b * w.SR)] *= 0.001
    return x


def test_cuts_land_in_pauses():
    pauses = [(5, 6), (22, 22.5), (43, 43.6)]
    x = speech(60, pauses)
    got = w.pieces(x)
    inside = lambda cut: any(a <= cut / w.SR <= b for a, b in pauses)  # noqa: E731
    assert len(got) == 3 and all(inside(b) for _, b in got[:-1])
    # negative control: cuts every 28 s would miss them
    assert not inside(w.PIECE)


def test_pieces_cover_everything_and_fit_the_model():
    for seconds in (0, 0.05, 10, 28, 28.01, 95.5):
        x = speech(seconds)
        got = w.pieces(x)
        assert got[0][0] == 0 and got[-1][1] == len(x)
        assert all(a[1] == b[0] for a, b in zip(got, got[1:]))
        assert all(b - a <= w.PIECE for a, b in got)
    # negative control: the last recording is too long for one piece
    assert len(got) > 1


def test_a_growing_recording_keeps_its_cuts():
    # voxd transcribes the whole take again every second for the live text
    x = speech(70, [(20, 20.4), (41, 41.5)])
    first = [w.pieces(x[:int(s * w.SR)])[0] for s in (29, 40, 55, 70)]
    assert len(set(first)) == 1
    # negative control: before the first piece is full there's no cut to keep
    assert w.pieces(x[:20 * w.SR]) == [(0, 20 * w.SR)]
