"""The engine end to end on synthetic recordings: pitch replaced by the target notes and shifted
by the character, joins smoothed, nothing silent or clipped. Each with a negative control."""
import numpy as np
import pyworld as pw
import pytest

from clawed_voice import prosody
from clawed_voice.bank import code_line
from clawed_voice.engine import PEAK_LIMIT, Voice, midi_hz
from clawed_voice.frontend import FrontEnd
from clawed_voice.world_path import FRAME_MS, VOICE
from fakebank import make_bank
from synth import SR, measured_f0, resonator

LEX = {"ah": [["AA1"]]}


def vowel(f1, f2, seconds=0.6, f0=140.0):
    n = int(seconds * SR)
    pulses = np.zeros(n)
    pulses[:: int(round(SR / f0))] = 1.0
    v = resonator(resonator(pulses, f1, 90), f2, 110)
    return v / np.abs(v).max() * 0.5


def coded(x):
    c = code_line(x, SR)
    return {k: c[k] for k in ("f0", "mcep", "bap", "sr")}


def edges(d, start, join, end):
    f = lambda t: d["mcep"][min(int(round(t * 1000 / FRAME_MS)), len(d["mcep"]) - 1)]
    return dict(edge_start=f(start), edge_join=f(join), edge_end=f(end))


def voice(rows, lines, smooth=True):
    bank = make_bank(rows, line_data=dict(enumerate(lines)))
    return Voice(bank=bank, frontend=FrontEnd(lexicon=LEX), smooth=smooth)


def unit(d, line, left, right, start, join, end, **kw):
    return dict(line=line, left=left, right=right, start=start, join=join, end=end,
                **edges(d, start, join, end), **kw)


@pytest.fixture(scope="module")
def ah_lines():
    return [coded(vowel(700, 1200)), coded(vowel(300, 2300))]


def one_word_voice(lines, second_line=0, smooth=True):
    a, b = lines[0], lines[second_line]
    rows = [unit(a, 0, "sil", "AA1", 0.0, 0.05, 0.3),
            unit(b, second_line, "AA1", "sil", 0.3, 0.55, 0.6)]
    return voice(rows, lines, smooth)


def test_pitch_is_the_target_note_shifted(ah_lines):
    r = one_word_voice(ah_lines).say("ah")
    note = r.phrases[0].notes[0]
    assert note == prosody.START + prosody.ACCENT                   # one stressed syllable
    want = midi_hz(note + VOICE.pitch_semitones)
    got = measured_f0(r.audio[int(0.15 * SR): int(0.35 * SR)])
    assert abs(got / want - 1) < 0.01
    # negative control: the source's own pitch, shifted, is what an engine that kept it would give
    assert abs(got / (140.0 * 2 ** (VOICE.pitch_semitones / 12)) - 1) > 0.05


def test_intended_track_matches_the_output(ah_lines):
    rows = [unit(ah_lines[0], 0, "sil", "AA1", 0.0, 0.05, 0.2),
            unit(ah_lines[0], 0, "AA1", "AA1", 0.2, 0.3, 0.4),
            unit(ah_lines[0], 0, "AA1", "sil", 0.4, 0.55, 0.6)]
    r = voice(rows, ah_lines).say("ah ah")
    notes = r.phrases[0].notes
    assert notes[0] > notes[1]                                       # accent, then the final fall
    x = r.audio.astype(np.float64)
    f0, t = pw.dio(x, r.sr, f0_floor=70, f0_ceil=800, frame_period=FRAME_MS)
    f0 = pw.stonemask(x, f0, t, r.sr)
    n = min(len(f0), len(r.intended_f0))

    def within(track):
        both = (f0[:n] > 0) & (track[:n] > 0)
        return np.mean(np.abs(1200 * np.log2(f0[:n][both] / track[:n][both])) < 50)
    assert within(r.intended_f0) > 0.8
    assert within(r.intended_f0 * 2 ** (1 / 12)) < 0.2              # negative control: a semitone off


def test_join_smoothing(ah_lines):
    from clawed_voice.frontend import FrontEnd as FE
    ph = FE(lexicon=LEX).phrases("ah")[0]
    notes = prosody.phrase_notes(ph)

    def worst_step(smooth):
        frames, result, _ = one_word_voice(ah_lines, second_line=1, smooth=smooth).phrase_frames(ph, notes)
        assert result.seams == 1
        mcep = frames[2]
        return np.abs(np.diff(mcep[:, 1:], axis=0)).sum(1).max()
    raw, smoothed = worst_step(False), worst_step(True)
    assert smoothed < 0.5 * raw                                      # control: raw is the unsmoothed jump


def test_not_silent_not_clipped(ah_lines):
    r = one_word_voice(ah_lines).say("ah")
    assert np.abs(r.audio).max() <= PEAK_LIMIT + 1e-9
    assert 20 * np.log10(np.sqrt(np.mean(r.audio ** 2))) > -40
    # negative control: an empty text gives silence, which the same loudness check rejects
    quiet = one_word_voice(ah_lines).say("")
    assert len(quiet.audio) == 0 or np.sqrt(np.mean(quiet.audio ** 2)) < 1e-6


def test_edge_silence_is_trimmed(ah_lines):
    from clawed_voice.engine import EDGE_PAD_S, FADE_IN_S
    r = one_word_voice(ah_lines).say("ah")
    pad = int(EDGE_PAD_S * SR)
    assert np.abs(r.audio[:pad]).max() == 0                          # the pad is silence
    first = int(np.flatnonzero(np.abs(r.audio) > 1e-3)[0])
    # sound starts within the fade-in after the pad: the 30 ms of muted silence the unit carried
    # before its fade is cut off, where v0 left it in
    assert pad <= first <= pad + int((FADE_IN_S + 0.005) * SR)
    assert first < pad + int(0.03 * SR)                               # control: the muted 30 ms is gone
    assert np.abs(r.audio[int(0.12 * SR): int(0.3 * SR)]).max() > 0.1  # and the vowel itself is loud


def test_notes_glide_at_her_speed():
    from clawed_voice.engine import glide_notes
    held = np.array([52.0] * 30 + [54.0] * 30 + [53.0] * 30)
    g = glide_notes(held)
    up = np.flatnonzero((g[:45] > 52) & (g[:45] < 54))
    down = np.flatnonzero((g[45:] > 53) & (g[45:] < 54))
    # her median is about 26 ms per semitone: 2 semitones take ~50 ms (10 frames), 1 takes ~25
    assert 8 <= len(up) + 1 <= 12
    assert 4 <= len(down) + 1 <= 7
    assert np.all(np.diff(g[25:35]) >= 0)                  # a straight climb, no overshoot
    assert np.array_equal(glide_notes(np.full(50, 52.0)), np.full(50, 52.0))   # control: held stays held
