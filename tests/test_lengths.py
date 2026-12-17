"""Taking Kokoro's silences out of a phrase, each check with a negative control."""
import numpy as np

from clawed_voice import lengths

# "path list that nothing." : 4, 4, 3 and 5 sounds; function word "that"
WORDS = [{"function": False, "syllables": 1}, {"function": False, "syllables": 1},
         {"function": True, "syllables": 1}, {"function": False, "syllables": 2}]
SOUNDS = [4, 4, 3, 5]


def toy(list_t=(8, 7), space=(3, 2), inner=(2, 0), last=(9, 8)):
    """Durations and quiet frames per token (pads included). list_t: the "t" ending "list";
    space: the space after "list"; inner: a word-internal sound of "nothing"; last: its final sound."""
    layout, d, q = [], [1], [0]
    for w, n in enumerate(SOUNDS):
        if w:
            layout.append((w - 1, "space"))
            d.append(space[0] if w - 1 == 1 else 2)
            q.append(space[1] if w - 1 == 1 else 0)
        for j in range(n):
            layout.append((w, "sound"))
            if w == 1 and j == n - 1:
                d.append(list_t[0]); q.append(list_t[1])
            elif w == 3 and j == 1:
                d.append(inner[0]); q.append(inner[1])
            elif w == 3 and j == n - 1:
                d.append(last[0]); q.append(last[1])
            else:
                d.append(2); q.append(0)
    layout.append((-1, "end"))
    d += [6, 1]
    q += [6, 0]
    return np.array(d), layout, np.array(q)


def idx(layout, word, j=None, kind="sound"):
    toks = [i + 1 for i, (w, k) in enumerate(layout) if w == word and k == kind]
    return toks if j is None else toks[j]


def test_a_stop_inside_the_phrase_comes_out():
    d, lay, q = toy()
    new, changes = lengths.edit(d, lay, WORDS, q)
    t, sp = idx(lay, 1, -1), idx(lay, 1, 0, "space")
    assert new[t] == 8 - 6 and new[sp] == 3 - 1
    assert {c[1] for c in changes} == {"end of word", "space after"}
    # negative control: a closure-sized quiet stretch (one frame) is left alone
    d2, lay2, q2 = toy(list_t=(3, 1), space=(2, 0))
    new2, ch2 = lengths.edit(d2, lay2, WORDS, q2)
    assert np.array_equal(new2, d2) and not ch2


def test_only_word_ends_and_spaces_change():
    d, lay, q = toy(list_t=(2, 0), space=(2, 0), inner=(5, 3))
    new, _ = lengths.edit(d, lay, WORDS, q)
    assert new[idx(lay, 3, 1)] == 5          # quiet inside a word (a stop's closure) stays
    # negative control: the same quiet frames at the end of a non-final word would be cut
    d2, lay2, q2 = toy(list_t=(5, 3), space=(2, 0))
    new2, _ = lengths.edit(d2, lay2, WORDS, q2)
    assert new2[idx(lay2, 1, -1)] < 5


def test_the_phrase_end_keeps_its_length():
    d, lay, q = toy()
    new, _ = lengths.edit(d, lay, WORDS, q)
    assert new[idx(lay, 3, -1)] == 9 and new[-2] == d[-2]


def test_quiet_frames_counts_per_token():
    sr_frame = lengths.SAMPLES_PER_FRAME
    tone = 0.3 * np.sin(np.arange(4 * sr_frame) * 2 * np.pi * 200 / 24000)
    audio = np.concatenate([tone, np.zeros(3 * sr_frame), tone])
    assert list(lengths.quiet_frames(audio, [4, 3, 4])) == [0, 3, 0]
    # negative control: shift the token boundaries and the count moves with them
    assert list(lengths.quiet_frames(audio, [5, 2, 4])) != [0, 3, 0]


def test_a_short_full_vowel_under_secondary_stress_is_lengthened():
    s = "fˈæstbˌut"
    layout = [(0, "stress" if c in "ˈˌ" else "sound") for c in s] + [(-1, "end")]
    words = [{"function": False, "syllables": 2}]
    d = np.array([1, 2, 2, 3, 2, 2, 2, 2, 3, 12, 6, 1])   # pads, f ˈ æ s t b ˌ u t, end
    new, changes = lengths.edit(d, layout, words, np.zeros_like(d), symbols=s + ".")
    assert new[1 + s.index("u")] == lengths.MIN_SECONDARY_FULL_VOWEL
    assert [c[2:] for c in changes] == [(3, lengths.MIN_SECONDARY_FULL_VOWEL)]
    # negative controls: the same vowel under primary stress, or a lax vowel, is left alone
    for other in ("fˈæstbˈut", "fˈæstbˌɪt"):
        new2, ch2 = lengths.edit(d, layout, words, np.zeros_like(d), symbols=other + ".")
        assert np.array_equal(new2, d) and not ch2


def test_emphasis_lengthens_lifts_and_louder_only_its_word():
    d, lay, q = toy(list_t=(2, 0), space=(2, 0))
    words = [dict(w) for w in WORDS]
    words[1]["emphasis"] = True                           # "[i]list[/i]"
    new, spans = lengths.emphasize(d, lay, words)
    toks = range(spans[0][0], spans[0][1])
    assert all(new[t] == max(round(d[t] * lengths.EMPHASIS_LENGTH), 1) for t in toks)
    others = [t for t in range(len(d)) if t not in toks]
    assert np.array_equal(new[others], d[others])
    f0 = np.full(2 * int(new.sum()), 200.0)
    lifted = lengths.lift_f0(f0, new, spans)
    (a, b), = spans
    mid = (np.cumsum(np.concatenate([[0], new]))[a] + np.cumsum(np.concatenate([[0], new]))[b])  # 2 x the middle frame
    assert abs(12 * np.log2(lifted[int(mid)] / 200.0) - lengths.EMPHASIS_SEMITONES) < 1e-6
    assert lifted[0] == 200.0 and lifted[-1] == 200.0
    (sa, sb), = lengths.token_samples(new, spans)
    env = lengths.gain_envelope(int(new.sum()) * lengths.SAMPLES_PER_FRAME, [(sa, sb)])
    assert abs(20 * np.log10(env[(sa + sb) // 2]) - lengths.EMPHASIS_DB) < 1e-6 and env[0] == 1.0
    # negative control: without the [i] flag nothing changes
    same, none = lengths.emphasize(d, lay, WORDS)
    assert np.array_equal(same, d) and not none


def test_emphasis_db_matches_the_engine():
    from clawed_voice import engine
    assert lengths.EMPHASIS_DB == engine.EMPHASIS_DB


def test_a_final_stop_after_a_consonant_gets_two_frames():
    s = "ʧˈɛkt ðə."
    lay = [(0, "sound"), (0, "stress"), (0, "sound"), (0, "sound"), (0, "sound"), (0, "space"), (1, "sound"), (1, "sound"), (-1, "end")]
    words = [{"function": False, "syllables": 1}, {"function": True, "syllables": 1}]
    d = np.array([1, 2, 2, 2, 2, 1, 2, 1, 1, 4, 1])
    new, ch = lengths.edit(d, lay, words, np.zeros_like(d), symbols=s)
    assert new[1 + 4] == lengths.MIN_FINAL_STOP and any(c[1] == "final stop" for c in ch)
    # negative control: before a vowel the t is left as it is
    s2 = "ʧˈɛkt ɪt."
    new2, ch2 = lengths.edit(d, lay, words, np.zeros_like(d), symbols=s2)
    assert new2[1 + 4] == 1 and not any(c[1] == "final stop" for c in ch2)


def test_a_spelled_word_ends_on_a_full_consonant():
    # "MACOS dot": the last letter's "s" had 2 frames and sounded whispered (2026-12-08)
    s = "ˈOˈɛs dˈɑt."
    lay = [(0, "stress"), (0, "sound"), (0, "stress"), (0, "sound"), (0, "sound"), (0, "space"),
           (1, "sound"), (1, "stress"), (1, "sound"), (1, "sound"), (-1, "end")]
    d = np.array([1, 2, 2, 2, 2, 2, 2, 2, 3, 2, 2, 4, 1])
    spelled = [{"function": False, "syllables": 2, "spelled": True}, {"function": False, "syllables": 1}]
    new, ch = lengths.edit(d, lay, spelled, np.zeros_like(d), symbols=s)
    assert new[1 + 4] == lengths.MIN_SPELLED_END and any(c[1] == "spelled end" for c in ch)
    assert new[1 + 9] == 2                               # "dot" isn't spelled: its t stays
    # negative control: the same word, not said as letters, keeps its 2 frames
    plain = [{"function": False, "syllables": 2}, {"function": False, "syllables": 1}]
    new2, ch2 = lengths.edit(d, lay, plain, np.zeros_like(d), symbols=s)
    assert new2[1 + 4] == 2 and not any(c[1] == "spelled end" for c in ch2)


def test_a_soft_word_end_keeps_two_quiet_frames():
    d, lay, q = toy(list_t=(8, 7), space=(2, 0))
    sym = ["x"] * len(lay)
    t = idx(lay, 1, -1)
    sym[t - 1] = "ɹ"                                   # "list" ending in r, for the test
    new, _ = lengths.edit(d, lay, WORDS, q, symbols="".join(sym))
    assert new[t] == 8 - 5
    # negative control: ending in a stop it keeps one
    sym[t - 1] = "t"
    new2, _ = lengths.edit(d, lay, WORDS, q, symbols="".join(sym))
    assert new2[t] == 8 - 6


def test_a_word_final_hiss_is_not_taken_for_silence():
    d, lay, q = toy(list_t=(8, 7), space=(2, 0))
    t = idx(lay, 1, -1)
    sym = ["x"] * len(lay)
    sym[t - 1] = "s"                                   # "list" ending in its s, for the test
    silent = np.zeros_like(q)
    silent[t] = 1                                      # only one frame of it is really silent
    new, _ = lengths.edit(d, lay, WORDS, q, symbols="".join(sym), silent=silent)
    assert new[t] == 8                                 # the hiss stays
    # negative controls: with real silence after the s it's cut; ending in a stop the 35 dB test applies
    silent[t] = 7
    new2, _ = lengths.edit(d, lay, WORDS, q, symbols="".join(sym), silent=silent)
    assert new2[t] == 8 - 6
    sym[t - 1] = "t"
    new3, _ = lengths.edit(d, lay, WORDS, q, symbols="".join(sym), silent=np.zeros_like(q))
    assert new3[t] == 8 - 6


def test_quiet_frames_threshold_is_adjustable():
    sr_frame = lengths.SAMPLES_PER_FRAME
    loud = 0.3 * np.sin(np.arange(4 * sr_frame) * 2 * np.pi * 200 / 24000)
    hiss = 0.006 * np.random.default_rng(0).standard_normal(3 * sr_frame)     # about 34 dB under
    audio = np.concatenate([loud, hiss, loud])
    assert list(lengths.quiet_frames(audio, [4, 3, 4], below_db=30)) == [0, 3, 0]
    assert list(lengths.quiet_frames(audio, [4, 3, 4], below_db=50)) == [0, 0, 0]
