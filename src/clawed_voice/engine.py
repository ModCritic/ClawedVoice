"""The engine: text in, audio out.

  text -> frontend (phones, stress, syllables, phrases and breath groups)
       -> prosody (one held note per syllable) and timing (a target length per phone)
       -> picker (one recording per phone pair)
       -> the chosen units' WORLD frames, cut where the two sides match best, each half-phone
          stretched to its target, pitch replaced by the target notes, joins smoothed
       -> world_path.render with the chosen character (VOICE: +5 semitones, 6 dB low cut)

Engine v0 (2026-11-22) kept each unit's own duration and cut every unit at the middle of its
phones; it sounded jumpy and uneven in speed. Voice(rate=None, couple=False,
weights=V0_WEIGHTS) with FrontEnd(pause_ms=V0_PAUSE_MS) still gives v0's sound, and gives its
files byte for byte for sentences whose words were all in the dictionary; words v0 spelled out
are now built from known words or read by the letter-to-sound model.
"""
import os
import wave
from dataclasses import dataclass, field

import numpy as np
import pyworld as pw

from . import prosody
from .frontend import DEFAULT_LTS, DEFAULT_PREFS, FrontEnd, load_prefs
from .lts import LTS
from .picker import LEVELS, MCD_K, MCD_SCALE, W_ENERGY, Bank, Picker, Target
from .timing import SOUND_PROFILE, Timing, phone_medians
from .world_path import FRAME_MS, VOICE, Analysis, render

DEFAULT_BANK = os.path.expanduser("~/.local/share/clawed-voice/bank")

SMOOTH_FRAMES = 4       # mel-cepstrum blended over this many frames each side of a mid-phone seam
BOUNDARY_FRAMES = 2     # the same at a half-phone seam, where a real phone change sits
# Moving from one held note to the next takes her a median of 70 ms (35-100 ms between the
# quartiles), about 26 ms per semitone, measured on the bank's pitch tracks (2026-11-22). The
# engine first jumped in about 15 ms, which made each syllable land like a separate piece: the
# words of a phrase sounded "separately spliced in". Each change of note now glides
# linearly in semitones over GLIDE_MS_PER_SEMITONE x the step, kept between the two limits and
# within half of each note it joins.
GLIDE_MS_PER_SEMITONE = 26.0
GLIDE_MIN_MS, GLIDE_MAX_MS = 20.0, 100.0
FADE_IN_S = 0.02        # the silence a phrase-initial unit carries is muted, fading in over this
FADE_OUT_S = 0.04       # and out over this at the end, so a final release isn't cut off
EDGE_PAD_S = 0.05       # silence before the first phrase and after the last
TARGET_RMS_DB = -20.0
PEAK_LIMIT = 0.89
# words in [i]...[/i] are this much louder, ramped in and out over 15 ms: the author's own stressed
# words are +5.2 dB; at 5.5 the engine measures about +5 (the longer word spreads the level)
EMPHASIS_DB = 5.5
# function words this much softer: -2.3 dB against content words for Hannah Fry, -0.6 for the
# Imogen narration, -0.3 for the engine before
FUNCTION_DB = -1.5
COUPLE_FRAMES = 4       # optimal coupling searches this many frames (20 ms) either way of each cut
# Speaking rate for the duration model: 1.0 is her own tempo, which sounded too fast in v0
# (2026-11-22). 0.9 was picked by ear from a finer set of rates, with a slider from 0.75 to 1.25
# planned for the UI (RATE_RANGE). Shorter function words (after comparing against Hannah Fry)
# made sentences sound faster, so the rate went 5% slower again (2026-11-23): 0.9 x 0.95.
RATE_RANGE = (0.75, 1.25)
DEFAULT_RATE = 0.855


def midi_hz(n):
    return 440.0 * 2 ** ((np.asarray(n, dtype=np.float64) - 69) / 12)


def targets_for(phrase, notes, durations=None):
    """One Target per phone pair of a phrase, silence at both ends. durations (s per phone, from
    the timing model) give each slot the half-phone lengths its unit will be stretched to."""
    seq = ["sil"] + phrase.phones + ["sil"]
    n_slots = len(seq) - 1

    def note_of(j):
        s = phrase.phone_syl[j]
        return notes[s] if s >= 0 and notes else float(prosody.START)

    out = []
    for i in range(n_slots):
        a, b = seq[i], seq[i + 1]
        if a == "sil" or b == "sil":
            wp = 2
        else:
            wp = 0 if phrase.phone_word[i - 1] == phrase.phone_word[i] else 1
        ns = [note_of(j) for j in (i - 1, i) if 0 <= j < len(phrase.phones)]
        hl = durations[i - 1] / 2 if durations is not None and a != "sil" else float("nan")
        hr = durations[i] / 2 if durations is not None and b != "sil" else float("nan")
        out.append(Target(a, b, wp, i / max(n_slots - 1, 1), float(np.mean(ns)) if ns else float("nan"),
                          hl, hr))
    return out


@dataclass
class PhraseResult:
    phones: list
    notes: list
    levels: list                 # fallback level per phone-pair slot, "missing" included
    pairs: list                  # the (left, right) phones of each slot
    units: list                  # chosen unit ids per filled slot (one, or two for a half-phone pair)
    seams: int = 0               # joins between units not recorded back to back
    seam_at: list = field(default_factory=list)   # (frame, "mid" or "boundary") of each seam
    frame_line: np.ndarray = None                 # bank line each frame came from


@dataclass
class Rendering:
    audio: np.ndarray
    sr: int
    phrases: list = field(default_factory=list)
    intended_f0: np.ndarray = None   # Hz per 5 ms frame of the output after the character shift; 0 = none

    def fallback_counts(self):
        c = {k: 0 for k in LEVELS}
        for p in self.phrases:
            for lv in p.levels:
                c[lv] += 1
        return c


def _blend_seam(arr, s, k):
    """Move the frames around the seam before frame s toward each other so they meet halfway."""
    d = arr[s] - arr[s - 1]
    for j in range(k):
        w = (k - j) / k / 2
        arr[s - 1 - j] += d * w
        arr[s + j] -= d * w


def glide_notes(notes):
    """A per-frame note track (semitones, held notes with jumps) with each jump turned into a
    linear glide centered on it: GLIDE_MS_PER_SEMITONE per semitone, between GLIDE_MIN_MS and
    GLIDE_MAX_MS, and never more than half of the note on either side."""
    out = np.asarray(notes, dtype=np.float64).copy()
    change = np.flatnonzero(np.diff(out)) + 1
    if not len(change):
        return out
    bounds = np.concatenate([[0], change, [len(out)]])
    for k, c in enumerate(change):
        a, b = out[c - 1], out[c]
        ms = min(max(GLIDE_MS_PER_SEMITONE * abs(b - a), GLIDE_MIN_MS), GLIDE_MAX_MS)
        half = int(round(ms / FRAME_MS / 2))
        half = min(half, (c - bounds[k]) // 2, (bounds[k + 2] - c) // 2)
        if half < 1:
            continue
        i0, i1 = c - half, c + half
        out[i0:i1] = np.linspace(a, b, i1 - i0 + 2)[1:-1]
    return out


@dataclass
class Piece:
    """One chosen unit, or half of one: frames [i0, i1) of a bank line, with the phone boundary
    at ij. Frames before ij belong to the slot's left phone, the rest to its right phone."""
    unit: int
    line: int
    i0: int
    ij: int
    i1: int
    slot: int
    natural: bool       # recorded right after the previous piece, so no seam
    kind: str           # "mid": the seam before it cuts a phone in the middle; "boundary": at a phone boundary


def _sample(arr, pos):
    """Rows of arr at fractional positions, by linear interpolation."""
    i = np.floor(pos).astype(int)
    j = np.minimum(i + 1, len(arr) - 1)
    f = (pos - i)[:, None]
    return arr[i] * (1 - f) + arr[j] * f


class Voice:
    def __init__(self, bank=None, frontend=None, character=VOICE, smooth=True, couple=True,
                 rate=DEFAULT_RATE, weights=None):
        """rate=None keeps each unit's own duration (engine v0); couple=False keeps v0's cut
        points; weights=V0_WEIGHTS gives v0's unit choice."""
        self.bank = bank if isinstance(bank, Bank) else Bank.load(bank or DEFAULT_BANK)
        if frontend is None:
            prefs = os.path.join(bank, "prefer.json") if isinstance(bank, str) else DEFAULT_PREFS
            own_bank = bank is None or isinstance(bank, str)
            lts = LTS.load(DEFAULT_LTS) if own_bank and os.path.exists(DEFAULT_LTS) else None
            frontend = FrontEnd(prefs=load_prefs(prefs if own_bank else None), lts=lts)
        self.frontend = frontend
        self.picker = Picker(self.bank, weights)
        self.character = character
        self.smooth = smooth
        self.couple = couple
        self.timing = Timing(phone_medians(self.bank), rate, profile=SOUND_PROFILE) if rate else None

    def _pieces(self, slots):
        """Each chosen unit, or half of one, with its line, frame range and phone boundary."""
        b = self.bank
        pieces, prev = [], None
        for ti, c, k in slots:
            for u, fr, to in c.segs[k]:
                n = len(b.line_frames(int(b.line[u]))["f0"])

                def frame(t):
                    return min(max(int(round(t * 1000 / FRAME_MS)), 0), n)
                i0, i1 = frame(getattr(b, fr)[u]), frame(getattr(b, to)[u])
                natural = prev is not None and prev.unit + 1 == u and b.contig[prev.unit] and fr == "start"
                p = Piece(int(u), int(b.line[u]), i0, min(max(frame(b.join[u]), i0), i1), i1, ti,
                          bool(natural), "mid" if fr == "start" else "boundary")
                if i1 > i0:
                    pieces.append(p)
                prev = p
        return pieces

    def _couple(self, pieces):
        """Optimal coupling: move the two cut points of each mid-phone seam up to COUPLE_FRAMES
        either way, to the pair of frames whose spectra are closest. Each side keeps at least two
        frames of the shared phone and stays inside it (its far end is taken to be as far past
        the unit's end as the phone boundary is before it)."""
        b = self.bank
        k = COUPLE_FRAMES
        for p, c in zip(pieces, pieces[1:]):
            if c.natural or c.kind != "mid":
                continue
            mp, mc = b.line_frames(p.line)["mcep"], b.line_frames(c.line)["mcep"]
            half_p, half_c = p.i1 - p.ij, c.ij - c.i0
            ends = np.arange(max(p.ij + 2, p.i1 - k), min(p.i1 + k, p.i1 + half_p - 2, len(mp)) + 1)
            starts = np.arange(max(c.i0 - k, c.i0 - half_c + 2, 0), min(c.i0 + k, c.ij - 2) + 1)
            if not len(ends) or not len(starts):
                continue
            x, y = mp[ends - 1].astype(np.float64), mc[starts].astype(np.float64)
            spec = MCD_K * np.sqrt(((x[:, None, 1:] - y[None, :, 1:]) ** 2).sum(-1)) / MCD_SCALE
            cost = spec + W_ENERGY * np.abs(x[:, None, 0] - y[None, :, 0])
            ia, ib = np.unravel_index(np.argmin(cost), cost.shape)
            p.i1, c.i0 = int(ends[ia]), int(starts[ib])

    def phrase_frames(self, phrase, notes):
        """Pick units for one phrase and lay out their frames. Returns the frame arrays, the
        PhraseResult, and the target pitch per frame in her register (before the character)."""
        b = self.bank
        durations = self.timing.durations(phrase) if self.timing else None
        targets = targets_for(phrase, notes, durations)
        slots = self.picker.pick(targets)
        levels, pairs = list(self.picker.last_levels), [(t.left, t.right) for t in targets]
        units = [[u for u, _, _ in c.segs[k]] for _, c, k in slots]
        n_seq = len(phrase.phones) + 2
        pieces = self._pieces(slots)
        if self.couple:
            self._couple(pieces)
        f0, mcep, bap, owner, seams, src = [], [], [], [], [], []
        sr, at = None, 0
        carry = 0.0   # rounding left over from the last half-phone, so a phrase's length scales evenly
        for pi, p in enumerate(pieces):
            d = b.line_frames(p.line)
            if sr is None:
                sr = int(d["sr"])
            elif int(d["sr"]) != sr:
                raise ValueError("bank lines differ in sample rate")
            first = True
            for lo, hi, own in ((p.i0, p.ij, p.slot), (p.ij, p.i1, p.slot + 1)):
                if hi <= lo:
                    continue
                pos = np.arange(lo, hi, dtype=np.float64)
                if durations is not None and 0 < own < n_seq - 1:
                    # stretch or squeeze this half of the phone to half its target length. Whole
                    # frames only, so the remainder carries over: rounding each half alone made
                    # rates 0.95 and 0.9 come out nearly the same length (2026-11-22)
                    want = durations[own - 1] / 2 * 1000 / FRAME_MS + carry
                    m = max(int(round(want)), 1)
                    carry = want - m
                    pos = np.clip(lo + (np.arange(m) + 0.5) * (hi - lo) / m - 0.5, lo, hi - 1)
                if first and pi > 0 and not p.natural:
                    seams.append((at, p.kind))
                first = False
                f0.append(d["f0"][np.round(pos).astype(int)])
                mcep.append(_sample(d["mcep"], pos))
                bap.append(_sample(d["bap"], pos))
                owner.append(np.full(len(pos), own))
                src.append(np.full(len(pos), p.line))
                at += len(pos)
        result = PhraseResult(phrase.phones, notes, levels, pairs, units, len(seams), list(seams),
                              np.concatenate(src) if src else None)
        if not f0:
            return None, result, None
        f0 = np.concatenate(f0).astype(np.float64)
        mcep = np.concatenate(mcep).astype(np.float64)
        bap = np.concatenate(bap).astype(np.float64)
        owner = np.concatenate(owner)
        if self.smooth:
            bounds = [0] + [s for s, _ in seams] + [len(f0)]
            for (s, kind), lo, hi in zip(seams, bounds[:-2], bounds[2:]):
                k = min(SMOOTH_FRAMES if kind == "mid" else BOUNDARY_FRAMES, s - lo, hi - s)
                if k > 0:
                    _blend_seam(mcep, s, k)
                    _blend_seam(bap, s, k)
        # target pitch: the note of the syllable each frame's phone belongs to, where the source
        # was voiced and the frame isn't part of the edge silence
        speech = (owner > 0) & (owner < n_seq - 1)
        frame_notes = np.full(len(f0), np.nan)
        for j in range(len(phrase.phones)):
            s = phrase.phone_syl[j]
            frame_notes[owner == j + 1] = notes[s] if s >= 0 and notes else prosody.START
        voiced = (f0 > 0) & speech
        # the edge silence takes the nearest syllable's note, so the glide doesn't bend the first
        # and last syllables toward a note nobody says
        known = np.flatnonzero(~np.isnan(frame_notes))
        if len(known):
            frame_notes = np.interp(np.arange(len(frame_notes)), known, frame_notes[known])
        track = glide_notes(np.nan_to_num(frame_notes, nan=prosody.START))
        target = np.where(voiced, midi_hz(track), 0.0)
        emph = np.zeros(len(f0))   # dB per frame: emphasis up, function words down
        for j in range(len(phrase.phones)):
            w = phrase.words[phrase.phone_word[j]]
            if w.emphasis:
                emph[owner == j + 1] = EMPHASIS_DB
            elif w.function:
                emph[owner == j + 1] = FUNCTION_DB
        return (sr, f0, mcep, bap, speech, owner, n_seq, emph), result, target

    def render_phrase(self, frames, target):
        sr, f0, mcep, bap, speech, owner, n_seq, emph = frames
        fft = pw.get_cheaptrick_fft_size(sr)
        sp = pw.decode_spectral_envelope(np.ascontiguousarray(mcep), sr, fft)
        ap = pw.decode_aperiodicity(np.ascontiguousarray(bap), sr, fft)
        hop = sr * FRAME_MS / 1000
        n_samples = int((len(f0) - 1) * hop) + 1
        y = render(Analysis(sr, n_samples, f0, sp, ap), self.character, f0=target)
        # mute the silence the edge units carry, with short fades
        gain = np.ones(len(f0))
        lead = np.flatnonzero(owner == 0)
        trail = np.flatnonzero(owner == n_seq - 1)
        fi, fo = max(int(FADE_IN_S * 1000 / FRAME_MS), 1), max(int(FADE_OUT_S * 1000 / FRAME_MS), 1)
        if len(lead):
            gain[lead] = 0
            gain[lead[-fi:]] = np.linspace(0, 1, min(fi, len(lead)) + 1)[1:]
        if len(trail):
            gain[trail] = 0
            gain[trail[:fo]] = np.linspace(1, 0, min(fo, len(trail)) + 1)[:-1]
        if emph.any():
            lift = np.convolve(np.pad(emph, 1, mode="edge"), np.ones(3) / 3, mode="valid")
            gain *= 10 ** (lift / 20)
        g = np.interp(np.arange(len(y)) / hop, np.arange(len(gain)), gain)
        # cut the muted edges off, keeping the fades, so the pause after the phrase is exactly the
        # silence asked for: with the edges left in, a 250 ms comma measured 280-430 ms (2026-11-22)
        k0 = int(lead[-fi]) if len(lead) >= fi else 0
        k1 = int(trail[fo - 1]) + 1 if len(trail) >= fo else len(f0)
        a, b = int(round(k0 * hop)), min(int(round(k1 * hop)), len(y))
        return (y * g)[a:b], k0, k1

    def say(self, text):
        phrases = self.frontend.phrases(text)
        sr, results, placed = None, [], []
        for ph in phrases:
            notes = prosody.phrase_notes(ph)
            frames, result, target = self.phrase_frames(ph, notes)
            results.append(result)
            if frames is not None:
                sr = frames[0]
                y, k0, k1 = self.render_phrase(frames, target)
                placed.append((y, target[k0:k1], ph.pause_ms))
        if sr is None:
            return Rendering(np.zeros(0), 44100, results, np.zeros(0))
        hop = sr * FRAME_MS / 1000
        pad = int(EDGE_PAD_S * sr)
        pieces, offsets, at = [np.zeros(pad)], [], pad
        for i, (y, _, pause_ms) in enumerate(placed):
            pieces.append(y)
            offsets.append(at)
            at += len(y)
            gap = int(pause_ms / 1000 * sr) if i < len(placed) - 1 else pad
            pieces.append(np.zeros(gap))
            at += gap
        audio = np.concatenate(pieces)
        # what pitch each 5 ms frame of the output should have, after the character's shift
        track = np.zeros(int(len(audio) / hop) + 1)
        shift = 2 ** (self.character.pitch_semitones / 12)
        for off, (_, target, _) in zip(offsets, placed):
            i0 = int(round(off / hop))
            seg = target[: len(track) - i0] * shift
            track[i0: i0 + len(seg)] = seg
        return Rendering(normalize(audio), sr, results, track)


def normalize(y):
    active = np.abs(y) > 1e-4
    if not active.any():
        return y
    rms = np.sqrt(np.mean(y[active] ** 2))
    y = y * (10 ** (TARGET_RMS_DB / 20) / rms)
    peak = np.abs(y).max()
    return y * (PEAK_LIMIT / peak) if peak > PEAK_LIMIT else y


def write_wav(path, y, sr):
    pcm = (np.clip(y, -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
