"""The unit picker: for each phone pair a phrase needs, choose one recording from the bank.

A Viterbi search over candidates. Each candidate gets a target cost (how well it fits the slot:
stress, where the join falls in its word, where it sits in its phrase, how far its held note is
from the note the prosody wants), and each pair of neighbors a join cost (how far apart the
spectra are where they meet, their loudness and their notes). Two units that were recorded
back to back in the same line join for free, so the search prefers long natural runs.

When the bank has no recording of a pair, the fallbacks run in this order, and each slot records
which one it used:
  exact           the pair with the stress the dictionary gives
  relaxed_stress  the pair with any stress on its vowels
  word_halves     at a join between two words only, when no unit of the pair was recorded across
                  a word join: the halves of two that were (a word-final A, a word-initial B), met
                  at the phone boundary. A unit from inside a word carries no cue that a word
                  ended, which made "path list" sound like "pathless" (2026-11-22)
  half_phone      the right half of phone A from any (A, x) unit and the left half of phone B
                  from any (y, B) unit, joined at the phone boundary (the unit's `join` time)
  similar_swap    the nearest similar phone in place of A or B, then both, through the three
                  levels above
  missing         nothing found; the slot is skipped

The weights are v0's starting values, set so each term's typical size is about 1 on the bank's
own numbers (2026-11-22: same-phone joins between unrelated units have a median mel-cepstral
distance of 18.4 and a loudness gap of 1.0 in c0). They get tuned by ear.
"""
import collections
import json
import logging
import os
from dataclasses import dataclass

import numpy as np

from .frontend import base

log = logging.getLogger(__name__)

LEVELS = ("exact", "relaxed_stress", "word_halves", "half_phone", "similar_swap", "missing")
WORD_POS = ("inside", "across", "edge")

W_NOTE = 1.0         # per 3 semitones between the unit's held note and the target note (v0; now 0.5)
W_STRESS = 1.0       # per phone whose stress differs from the dictionary's
W_WORD_POS = 0.3     # join inside a word where the slot is across two words, or the reverse
W_PHRASE_POS = 0.5   # per whole phrase length between where the unit sat and where it goes
W_SPEC = 1.0         # per 18.4 of mel-cepstral distance at the seam
W_ENERGY = 0.5       # per unit of c0 difference at the seam
W_PITCH = 0.3        # per 3 semitones between the neighbors' held notes
MCD_SCALE = 18.4
MCD_K = 10 / np.log(10) * np.sqrt(2)
TOP_K = 40           # candidates kept per slot by target cost, before successors are added (v0; now 150)
HALF_K = 12          # left and right halves kept per side before pairing

# Similar phones, nearest first, for the last fallback. Vowels keep their stress digit.
SIMILAR = {
    "AA": ["AO", "AH"], "AE": ["EH", "AA"], "AH": ["IH", "ER", "AA"], "AO": ["AA", "OW"],
    "AW": ["AA", "AO"], "AY": ["AA", "EY"], "EH": ["AE", "IH"], "ER": ["AH", "R"],
    "EY": ["EH", "IY"], "IH": ["IY", "EH", "AH"], "IY": ["IH", "EY"], "OW": ["AO", "UW"],
    "OY": ["AO", "OW"], "UH": ["UW", "AH"], "UW": ["UH", "OW"],
    "P": ["B", "T"], "B": ["P", "D"], "T": ["D", "K"], "D": ["T", "B"], "K": ["G", "T"],
    "G": ["K", "D"], "F": ["V", "TH"], "V": ["F", "DH"], "TH": ["F", "DH"], "DH": ["TH", "V"],
    "S": ["Z", "SH"], "Z": ["S", "ZH"], "SH": ["ZH", "S"], "ZH": ["SH", "Z", "JH"],
    "CH": ["JH", "SH"], "JH": ["CH", "ZH"], "M": ["N"], "N": ["M", "NG"], "NG": ["N"],
    "L": ["R", "W"], "R": ["L", "ER"], "W": ["UW", "L"], "Y": ["IY"], "HH": ["F"],
}

# Coarse features for scoring half-phone pairs: a left half (A, x) cut before x fits better when
# x is made like B, since A was already moving toward x.
MANNER = {**{v: "vowel" for v in ("AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY",
                                   "OW", "OY", "UH", "UW")},
          **{c: "stop" for c in ("P", "B", "T", "D", "K", "G")},
          **{c: "fric" for c in ("F", "V", "TH", "DH", "S", "Z", "SH", "ZH", "HH")},
          "CH": "affr", "JH": "affr", "M": "nasal", "N": "nasal", "NG": "nasal",
          "L": "liquid", "R": "liquid", "W": "glide", "Y": "glide", "sil": "sil"}


# How audible a seam is in the middle of each kind of phone, as a join cost multiplier. A seam
# inside a vowel changes the vowel's color mid-sound; inside a voiceless consonant or a stop's
# closure the spectrum is noise or silence and the change hides. Used when Weights.by_class is on.
VOICELESS = {"P", "T", "K", "F", "TH", "S", "SH", "CH", "HH"}
SEAM_CLASS = {"vowel": 2.0, "liquid": 1.5, "nasal": 1.5, "glide": 1.5, "voiced": 1.0,
              "voiceless": 0.3, "sil": 0.1}


def seam_class(label):
    b = base(label)
    if b == "sil":
        return "sil"
    if b in VOICELESS:
        return "voiceless"
    m = MANNER.get(b, "vowel")
    return m if m in ("vowel", "liquid", "nasal", "glide") else "voiced"


def _swap(label, other):
    digit = label[-1] if label[-1] in "012" else ""
    return other + digit if other in MANNER and MANNER[other] == "vowel" else other


@dataclass
class Target:
    left: str            # phone with stress digit, or "sil"
    right: str
    word_pos: int        # index into WORD_POS
    phrase_pos: float
    note: float          # target held note (MIDI); nan when the slot has no syllable
    half_left: float = float("nan")    # target length (s) of the left phone's second half
    half_right: float = float("nan")   # and of the right phone's first half


@dataclass
class Cands:
    """Candidates for one slot. segs[i] lists (unit, from, to) pieces, from and to being 'start',
    'join' or 'end'; a normal unit is one piece, a half-phone pair two."""
    level: str
    labels: tuple        # the (left, right) labels the candidates actually have
    segs: list
    first: np.ndarray
    last: np.ndarray
    tcost: np.ndarray
    e_start: np.ndarray
    e_end: np.ndarray
    note: np.ndarray


class Bank:
    """The unit index in memory, plus the line analyses loaded on demand."""

    def __init__(self, arrays, phones, lines=None, line_dir=None, line_data=None):
        for k in ("line", "left", "right", "start", "join", "end", "word_pos", "phrase_pos", "note",
                  "edge_start", "edge_join", "edge_end"):
            setattr(self, k, np.asarray(arrays[k]))
        self.phones = list(phones)
        self.pid = {p: i for i, p in enumerate(self.phones)}
        self.lines = lines
        self.line_dir = line_dir
        self._line_data = dict(line_data or {})
        bases = sorted({base(p) for p in self.phones})
        self.bid = np.array([bases.index(base(p)) for p in self.phones])
        self.base_id = {b: i for i, b in enumerate(bases)}
        n = len(self.line)
        self.contig = np.zeros(n, bool)
        if n > 1:
            self.contig[:-1] = (self.line[1:] == self.line[:-1]) & (np.abs(self.start[1:] - self.end[:-1]) < 1e-3)
        self.voiced_left, self.voiced_right = self._voicing()
        self.by_pair = self._group(self.left, self.right)
        self.by_bpair = self._group(self.bid[self.left], self.bid[self.right])
        self.by_left = self._group(self.left)
        self.by_bleft = self._group(self.bid[self.left])
        self.by_right = self._group(self.right)
        self.by_bright = self._group(self.bid[self.right])

    def _voicing(self):
        """Share of voiced frames in each unit's left half (start to join) and right half (join
        to end), from the lines' pitch tracks; nan (unknown, never penalized) where a line's
        track isn't available."""
        n = len(self.line)
        vl, vr = np.full(n, np.nan), np.full(n, np.nan)
        for li in np.unique(self.line) if n else []:
            f0 = self._f0(int(li))
            if f0 is None:
                continue
            cs = np.concatenate([[0], np.cumsum(f0 > 0)])
            sel = np.flatnonzero(self.line == li)
            i0, ij, i1 = (np.clip(np.round(getattr(self, k)[sel] * 1000 / 5.0).astype(int), 0, len(f0))
                          for k in ("start", "join", "end"))
            vl[sel] = (cs[ij] - cs[i0]) / np.maximum(ij - i0, 1)
            vr[sel] = (cs[i1] - cs[ij]) / np.maximum(i1 - ij, 1)
        return vl, vr

    def _f0(self, li):
        if li in self._line_data:
            return self._line_data[li]["f0"]
        if self.line_dir and self.lines:
            path = os.path.join(self.line_dir, self.lines[li] + ".npz")
            if os.path.exists(path):
                return np.load(path)["f0"]
        return None

    @staticmethod
    def _group(*keys):
        out = collections.defaultdict(list)
        for i, k in enumerate(zip(*keys) if len(keys) > 1 else keys[0]):
            out[tuple(int(x) for x in k) if len(keys) > 1 else int(k)].append(i)
        return {k: np.array(v) for k, v in out.items()}

    @classmethod
    def load(cls, path):
        z = np.load(os.path.join(path, "units.npz"))
        with open(os.path.join(path, "meta.json")) as f:
            meta = json.load(f)
        return cls({k: z[k] for k in z.files}, meta["phones"], meta["lines"], os.path.join(path, "lines"))

    def line_frames(self, li):
        """f0, mcep, bap and sample rate of line li."""
        if li not in self._line_data:
            z = np.load(os.path.join(self.line_dir, self.lines[li] + ".npz"))
            self._line_data[li] = {k: z[k] for k in ("f0", "mcep", "bap", "sr")}
        return self._line_data[li]

    # -- candidate lookup --------------------------------------------------------------------

    def _id(self, label, relaxed):
        return self.base_id.get(base(label)) if relaxed else self.pid.get(label)

    def pair_units(self, left, right, relaxed):
        """Units of the pair (left, right); with relaxed, any stress on either phone."""
        a, b = self._id(left, relaxed), self._id(right, relaxed)
        if a is None or b is None:
            return np.array([], int)
        return (self.by_bpair if relaxed else self.by_pair).get((a, b), np.array([], int))

    def side_units(self, label, side, relaxed):
        """Units whose left (side "l") or right ("r") phone is label."""
        a = self._id(label, relaxed)
        if a is None:
            return np.array([], int)
        table = {("l", False): self.by_left, ("l", True): self.by_bleft,
                 ("r", False): self.by_right, ("r", True): self.by_bright}[(side, relaxed)]
        return table.get(a, np.array([], int))


@dataclass
class Weights:
    """The defaults since 2026-11-22 move seams out of vowels: on the 20 test sentences, seams in
    the middle of a vowel fell from 223 to 102 and seams in any voiced sound from 4.6 to 3.2 a
    second, against a median pitch shift that rose from 0.75 to 1.1 semitones. V0_WEIGHTS is what
    engine v0 used."""
    note: float = 0.5
    stress: float = W_STRESS
    # a join between two words filled from inside a word, or the reverse. At 0.3 (v0) a sixth of
    # word joins took inside-word units, which carry no cue that a word ended: "path list" was
    # built from a TH-L inside a word and heard as "pathless" (2026-11-22). At 2.0, 93% match.
    word_pos: float = 2.0
    phrase_pos: float = W_PHRASE_POS
    spec: float = W_SPEC
    energy: float = W_ENERGY
    pitch: float = W_PITCH
    top_k: int = 150
    seam: float = 1.0             # flat cost of any join between units not recorded back to back
    by_class: bool = True         # scale join costs by SEAM_CLASS of the phone the seam cuts
    # per half of a unit that should be voiced (a vowel or sonorant) by its share of unvoiced
    # frames. Without it, a whispered "that" with no pitch at all cost nothing for pitch and won
    # on its free joins; stretched, it sounded like a cough (2026-11-22)
    voicing: float = 2.0
    # per octave each half of a unit has to be stretched or squeezed to its target length: the
    # whispered "that" was also 15 ms halves stretched 4x
    stretch: float = 0.5


V0_WEIGHTS = Weights(note=W_NOTE, word_pos=W_WORD_POS, top_k=TOP_K, seam=0.0, by_class=False, voicing=0.0,
                     stretch=0.0)


def _voicing_miss(label, voiced):
    """How far a half's voicing is from what its phone should have: the unvoiced share for a
    vowel or sonorant; for a voiceless consonant, voicing past 30% (some bleeds in from a
    neighboring vowel), scaled to 1 when fully voiced. A voiced T is a flap, and "just over" with
    one sounded like "jusnover" (2026-11-22)."""
    b = base(label)
    voiced = np.asarray(voiced, dtype=float)
    if b in VOICED_PHONES:
        miss = 1 - voiced
    elif b in VOICELESS:
        miss = np.maximum(voiced - 0.3, 0) / 0.7
    else:
        miss = np.zeros_like(voiced)
    return np.nan_to_num(miss, nan=0.0)


def _stretch(src, want):
    """|log2| of how far a half has to stretch; 0 where there's no target."""
    ok = np.isfinite(want) & (want > 0)
    return np.where(ok, np.abs(np.log2(np.maximum(src, 0.005) / (want if ok else 1.0))), 0.0)
VOICED_PHONES = {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH",
                 "UW", "M", "N", "NG", "L", "R", "W", "Y"}


class Picker:
    def __init__(self, bank, weights=None):
        self.bank = bank
        self.w = weights or Weights()
        self.counts = collections.Counter()
        self.last_levels = []   # the level each target of the last pick() call used

    def target_cost(self, units, t, labels_wanted):
        b = self.bank
        units = np.asarray(units, int)
        note = b.note[units]
        dn = np.where(np.isnan(note) | np.isnan(t.note), 0.0, np.abs(note - t.note)) / 3
        stress = np.zeros(len(units))
        for side, want in (("left", labels_wanted[0]), ("right", labels_wanted[1])):
            if want in b.pid:
                stress += getattr(b, side)[units] != b.pid[want]
            else:
                stress += 1
        wpos = (b.word_pos[units] != t.word_pos).astype(float)
        ppos = np.abs(b.phrase_pos[units] - t.phrase_pos)
        unvoiced = (_voicing_miss(labels_wanted[0], b.voiced_left[units])
                    + _voicing_miss(labels_wanted[1], b.voiced_right[units]))
        stretch = (_stretch(b.join[units] - b.start[units], t.half_left)
                   + _stretch(b.end[units] - b.join[units], t.half_right))
        w = self.w
        return (w.note * dn + w.stress * stress + w.word_pos * wpos + w.phrase_pos * ppos
                + w.voicing * unvoiced + w.stretch * stretch)

    def _whole(self, level, left, right, t, relaxed, prev, across=False):
        b = self.bank
        units = b.pair_units(left, right, relaxed)
        if across:
            # recorded across a word join, and voiced the way the phones should be: across a word
            # she flaps a T before a vowel ("just over" came out "jusnover"), which careful speech
            # doesn't
            units = units[(b.word_pos[units] == 1) & (_voicing_miss(left, b.voiced_left[units]) <= 0.5)
                          & (_voicing_miss(right, b.voiced_right[units]) <= 0.5)]
        if not len(units):
            return None
        tc = self.target_cost(units, t, (left, right))
        keep = units[np.argsort(tc, kind="stable")[:self.w.top_k]]
        if prev is not None:  # units recorded right after a previous candidate, if they fit
            succ = prev.last[b.contig[prev.last]] + 1
            ok = np.isin(succ, units)
            keep = np.unique(np.concatenate([keep, succ[ok]]))
        tc = self.target_cost(keep, t, (left, right))
        return Cands(level, (left, right), [[(int(u), "start", "end")] for u in keep], keep, keep, tc,
                     b.edge_start[keep], b.edge_end[keep], b.note[keep])

    def _half(self, left, right, t, prev, across=False):
        b = self.bank
        pools = []
        for side, label in (("l", left), ("r", right)):
            voiced = b.voiced_left if side == "l" else b.voiced_right

            def edge(units):
                return units[(b.word_pos[units] == 1) & (_voicing_miss(label, voiced[units]) <= 0.5)]
            units = b.side_units(label, side, relaxed=False)
            if across:
                units = edge(units)
            if not len(units):
                units = b.side_units(label, side, relaxed=True)
                if across:
                    units = edge(units)
            if not len(units):
                return None
            tc = self._side_cost(units, t, label, "left" if side == "l" else "right")
            keep = units[np.argsort(tc, kind="stable")[:HALF_K]]
            if side == "l" and prev is not None:
                succ = prev.last[b.contig[prev.last]] + 1
                keep = np.unique(np.concatenate([keep, succ[np.isin(succ, units)]]))
            pools.append(keep)
        L, R = pools
        # how well the half each unit was cut from matches the other phone
        mb = MANNER.get(base(right), "")
        ma = MANNER.get(base(left), "")
        lfit = np.array([MANNER.get(base(b.phones[b.right[u]]), "?") != mb for u in L], float)
        rfit = np.array([MANNER.get(base(b.phones[b.left[u]]), "?") != ma for u in R], float)
        tl = self._side_cost(L, t, left, "left") + 0.5 * lfit
        tr = self._side_cost(R, t, right, "right") + 0.5 * rfit
        cl0 = b.edge_join[L, 0][:, None]
        cr0 = b.edge_join[R, 0][None, :]
        total = (tl[:, None] + tr[None, :]) / 2 + self.w.energy * np.abs(cl0 - cr0)
        order = np.argsort(total, axis=None, kind="stable")[:self.w.top_k]
        li, ri = np.unravel_index(order, total.shape)
        lu, ru = L[li], R[ri]
        segs = [[(int(a), "start", "join"), (int(c), "join", "end")] for a, c in zip(lu, ru)]
        note = np.nanmean(np.stack([b.note[lu], b.note[ru]]), axis=0) if len(lu) else np.array([])
        return Cands("word_halves" if across else "half_phone", (left, right), segs, lu, ru,
                     total.ravel()[order], b.edge_start[lu], b.edge_end[ru], note)

    def _side_cost(self, units, t, label, side):
        b = self.bank
        note = b.note[units]
        dn = np.where(np.isnan(note) | np.isnan(t.note), 0.0, np.abs(note - t.note)) / 3
        stress = (getattr(b, side)[units] != b.pid.get(label, -1)).astype(float)
        voiced = b.voiced_left[units] if side == "left" else b.voiced_right[units]
        unvoiced = _voicing_miss(label, voiced)
        stretch = (_stretch(b.join[units] - b.start[units], t.half_left) if side == "left"
                   else _stretch(b.end[units] - b.join[units], t.half_right))
        w = self.w
        return (w.note * dn + w.stress * stress + w.phrase_pos * np.abs(b.phrase_pos[units] - t.phrase_pos)
                + w.voicing * unvoiced + w.stretch * stretch)

    def _levels(self, left, right, t, prev):
        stressed = base(left) != left or base(right) != right
        if t.word_pos == 1:  # a join between words: units recorded across a word join first
            c = self._whole("exact", left, right, t, False, prev, across=True)
            if c is None and stressed:
                c = self._whole("relaxed_stress", left, right, t, True, prev, across=True)
            if c is None:
                c = self._half(left, right, t, prev, across=True)
            if c is not None:
                return c
        c = self._whole("exact", left, right, t, False, prev)
        if c is None and stressed:
            c = self._whole("relaxed_stress", left, right, t, True, prev)
        if c is None:
            c = self._half(left, right, t, prev)
        return c

    def candidates(self, t, prev=None):
        c = self._levels(t.left, t.right, t, prev)
        if c is not None:
            return c
        swaps = ([(_swap(t.left, s), t.right) for s in SIMILAR.get(base(t.left), [])]
                 + [(t.left, _swap(t.right, s)) for s in SIMILAR.get(base(t.right), [])]
                 + [(_swap(t.left, a), _swap(t.right, s)) for a in SIMILAR.get(base(t.left), [])
                    for s in SIMILAR.get(base(t.right), [])])
        for left, right in swaps:
            c = self._levels(left, right, t, prev)
            if c is not None:
                c.level = "similar_swap"
                return c
        return None

    def join_cost(self, p, c):
        b = self.bank
        P, C = p.e_end[:, 1:].astype(np.float64), c.e_start[:, 1:].astype(np.float64)
        d2 = (P ** 2).sum(1)[:, None] + (C ** 2).sum(1)[None, :] - 2 * P @ C.T
        mcd = MCD_K * np.sqrt(np.maximum(d2, 0))
        energy = np.abs(p.e_end[:, 0][:, None] - c.e_start[:, 0][None, :])
        pn, cn = p.note[:, None], c.note[None, :]
        pitch = np.where(np.isnan(pn) | np.isnan(cn), 0.0, np.abs(pn - cn)) / 3
        w = self.w
        j = w.spec * mcd / MCD_SCALE + w.energy * energy + w.pitch * pitch + w.seam
        if w.by_class:
            j = j * SEAM_CLASS[seam_class(p.labels[1])]
        natural = (p.last[:, None] + 1 == c.first[None, :]) & b.contig[p.last][:, None]
        return np.where(natural, 0.0, j)

    def pick(self, targets):
        """Best candidate per slot. Returns a list of (target index, Cands, chosen index)."""
        slots, prev = [], None
        self.last_levels = []
        for i, t in enumerate(targets):
            c = self.candidates(t, prev)
            level = c.level if c is not None else "missing"
            self.counts[level] += 1
            self.last_levels.append(level)
            if level != "exact":
                log.info("slot %d %s-%s: %s", i, t.left, t.right, level)
            if c is None:
                continue
            slots.append((i, c))
            prev = c
        if not slots:
            return []
        cost = slots[0][1].tcost.astype(np.float64)
        back = []
        for (_, p), (_, c) in zip(slots, slots[1:]):
            total = cost[:, None] + self.join_cost(p, c)
            back.append(np.argmin(total, axis=0))
            cost = total[back[-1], np.arange(total.shape[1])] + c.tcost
        best = [int(np.argmin(cost))]
        for bp in reversed(back):
            best.append(int(bp[best[-1]]))
        best.reverse()
        return [(i, c, k) for (i, c), k in zip(slots, best)]
