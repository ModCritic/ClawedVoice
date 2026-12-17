"""TextGrid reading, unit indexing and envelope coding, each with a negative control."""
import numpy as np
import pyworld as pw

from clawed_voice.bank import MCEP_DIM, Unit, code_line, decode_envelope, units_for_line
from clawed_voice.textgrid import parse
from synth import SR, synthetic_voice

TG = '''File type = "ooTextFile"
Object class = "TextGrid"
xmin = 0
xmax = 1.0
tiers? <exists>
size = 2
item []:
    item [1]:
        class = "IntervalTier"
        name = "words"
        xmin = 0
        xmax = 1.0
        intervals: size = 3
        intervals [1]:
            xmin = 0
            xmax = 0.2
            text = ""
        intervals [2]:
            xmin = 0.2
            xmax = 0.5
            text = "hi"
        intervals [3]:
            xmin = 0.5
            xmax = 1.0
            text = "you"
    item [2]:
        class = "IntervalTier"
        name = "phones"
        xmin = 0
        xmax = 1.0
        intervals: size = 5
        intervals [1]:
            xmin = 0
            xmax = 0.2
            text = ""
        intervals [2]:
            xmin = 0.2
            xmax = 0.3
            text = "HH"
        intervals [3]:
            xmin = 0.3
            xmax = 0.5
            text = "AY1"
        intervals [4]:
            xmin = 0.5
            xmax = 0.6
            text = "Y"
        intervals [5]:
            xmin = 0.6
            xmax = 1.0
            text = "UW1"
'''


def test_textgrid_tiers():
    tg = parse(TG)
    assert [p[2] for p in tg["phones"]] == ["", "HH", "AY1", "Y", "UW1"]
    assert tg["words"][1] == (0.2, 0.5, "hi")
    assert parse("not a textgrid") == {}  # negative control


def test_units_cover_every_pair():
    tg = parse(TG)
    f0 = np.full(200, 220.0)
    units = units_for_line("x", tg["phones"], tg["words"], f0)
    assert [(u.left, u.right) for u in units] == [
        ("sil", "HH"), ("HH", "AY1"), ("AY1", "Y"), ("Y", "UW1"), ("UW1", "sil")]
    hh_ay = units[1]
    assert (round(hh_ay.start, 3), hh_ay.join, round(hh_ay.end, 3)) == (0.25, 0.3, 0.4)
    assert hh_ay.word_pos == "inside" and units[2].word_pos == "across" and units[0].word_pos == "edge"
    assert abs(hh_ay.note - 57.0) < 0.01  # 220 Hz is A3, MIDI 57


def test_spoken_noise_pairs_are_dropped():
    tg = parse(TG.replace('text = "Y"', 'text = "spn"'))
    units = units_for_line("x", tg["phones"], tg["words"], np.full(200, 220.0))
    assert all("spn" not in (u.left, u.right) for u in units)
    assert len(units) == 3  # negative control against the 5 above


def test_envelope_coding_keeps_the_shape():
    x, _ = synthetic_voice()
    coded = code_line(x, SR)
    assert coded["mcep"].shape[1] == MCEP_DIM
    f0, t = pw.dio(x, SR, frame_period=5.0)
    sp = pw.cheaptrick(x, pw.stonemask(x, f0, t, SR), t, SR)
    fft = (sp.shape[1] - 1) * 2
    voiced = coded["f0"] > 0

    def lsd(dims):
        c = coded["mcep"] if dims == MCEP_DIM else pw.code_spectral_envelope(sp, SR, dims)
        back = decode_envelope(c, SR, fft)
        d = 10 * np.log10(sp[voiced] / back[voiced])
        return float(np.sqrt(np.mean(d ** 2)))
    assert lsd(MCEP_DIM) < 1.5
    assert lsd(8) > lsd(MCEP_DIM) + 1.0  # negative control: a coarse coding is measurably worse
