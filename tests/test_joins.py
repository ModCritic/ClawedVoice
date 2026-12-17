"""Joining neural phrases: stray pauses inside a phrase cut, pauses between phrases measured, each
check with a negative control."""
import numpy as np

from clawed_voice import joins

SR = 24000


def tone(ms, f=200.0, amp=0.3):
    t = np.arange(int(SR * ms / 1000)) / SR
    return amp * np.sin(2 * np.pi * f * t)


def gap(ms):
    return np.zeros(int(SR * ms / 1000))


def inner_silences(x):
    mask = joins.silent_mask(x, SR)
    return [(b - a) * joins.HOP_MS for a, b in joins.runs(mask) if a > 0 and b < len(mask)]


def test_a_long_pause_inside_a_phrase_is_cut():
    x = np.concatenate([tone(300), gap(220), tone(300)])
    y, found = joins.shorten_inner_pauses(x, SR)
    assert found and found[0][1] >= 200
    assert all(abs(s - joins.KEEP_INNER_MS) <= 20 for s in inner_silences(y))
    # negative control: before the cut, the same measure reads the full pause
    assert max(inner_silences(x)) >= 200


def test_a_closure_sized_silence_stays():
    x = np.concatenate([tone(300), gap(60), tone(300)])
    y, found = joins.shorten_inner_pauses(x, SR)
    assert not found and len(y) == len(x)
    # negative control: with a lower limit the same silence is cut
    _, found_low = joins.shorten_inner_pauses(x, SR, max_ms=30, keep_ms=20)
    assert found_low


def test_silence_at_the_edges_is_not_inner():
    x = np.concatenate([gap(300), tone(300), gap(300)])
    y, found = joins.shorten_inner_pauses(x, SR)
    assert not found and len(y) == len(x)


def test_join_hits_the_measured_pause():
    a = np.concatenate([tone(400), gap(80)])     # Kokoro-like trailing silence
    b = np.concatenate([gap(30), tone(400)])
    y = joins.join([a, b], [100, 0], SR)
    s = inner_silences(y)
    assert len(s) == 1 and abs(s[0] - (100 + joins.MEASURED_EXTRA_MS)) <= 20
    # negative control: adding the pause on top of the edges, as before, comes out long
    naive = np.concatenate([a, gap(100), b])
    assert inner_silences(naive)[0] - (100 + joins.MEASURED_EXTRA_MS) >= 50


def test_cut_has_no_click():
    x = np.concatenate([tone(300), gap(220) + 1e-5 * np.random.default_rng(0).standard_normal(int(SR * 0.22)), tone(300)])
    y, _ = joins.shorten_inner_pauses(x, SR)
    assert np.abs(np.diff(y)).max() < np.abs(np.diff(x)).max() + 1e-3


def test_join_reports_where_each_phrase_starts():
    a, b = tone(300), tone(200, f=300.0)
    line, starts = joins.join([a, b], [100, 0], SR, offsets=True)
    assert starts[0] == 0 and np.allclose(line[starts[1]:starts[1] + len(b)], b)
    # negative control: one sample off and it no longer lines up
    assert not np.allclose(line[starts[1] - 1:starts[1] - 1 + len(b)], b)
