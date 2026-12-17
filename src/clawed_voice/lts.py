"""Letter to sound: a pronunciation for a word the dictionary lacks, learned from CMUdict.

The classic recipe (Black, Lenzo and Pagel, "Issues in building general letter to sound rules",
ESCA Speech Synthesis Workshop 1998), written here from scratch:

1. Line up each dictionary word's letters with its phones. Each letter stands for nothing, one
   phone, or two ("x" is K S, "u" is often Y UW). Hard EM: start from how often a letter and a
   phone share a word at about the same relative position, align every word by dynamic
   programming, recount, repeat.
2. For each letter, grow a decision tree that predicts what it stands for (phones with stress)
   from the three letters on either side and whether each is a vowel.
3. To pronounce a word, ask each letter's tree, then make sure exactly one vowel has the main
   stress.

The model is trained on each user's machine from the CMUdict file (BSD-style; a release has to
keep CMU's notice) and saved as an array file outside the repo. No third-party code or weights.

Usage: python -m clawed_voice.lts <cmudict.dict> <out.npz> [--holdout 0.05]
"""
import argparse
import math
import re
import sys
import time

import numpy as np

LETTERS = "#abcdefghijklmnopqrstuvwxyz'"
VOWEL_LETTERS = set("aeiouy")
EPS = "_"
CONTEXT = 3
MIN_LEAF = 3
MAX_DEPTH = 40
EM_ROUNDS = 5
START_WINDOW = 0.35


def read_cmudict(path):
    """(word, phones) pairs: the first pronunciation of each plain word. Spelled-out acronyms
    (more than one phone beyond the letter count, like "fbi") are left out, since their letters
    stand for letter names."""
    seen, out = set(), []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            head, *phones = line.split()
            w = head.lower()
            if "(" in w or w in seen or not re.fullmatch(r"[a-z']+", w):
                continue
            seen.add(w)
            if len(phones) <= len(w) + 1:
                out.append((w, phones))
    return out


# -- alignment ---------------------------------------------------------------------------------

def _align(word, phones, logp, eps_lp, pair_lp):
    """Best split of phones over letters, each letter taking 0, 1 or 2 phones."""
    n, m = len(word), len(phones)
    neg = -1e18
    best = [[neg] * (m + 1) for _ in range(n + 1)]
    back = [[0] * (m + 1) for _ in range(n + 1)]
    best[0][0] = 0.0
    for i in range(n):
        lp = logp[word[i]]
        row, nxt, nb = best[i], best[i + 1], back[i + 1]
        for j in range(m + 1):
            s = row[j]
            if s <= neg:
                continue
            v = s + lp.get(EPS, eps_lp)
            if v > nxt[j]:
                nxt[j], nb[j] = v, 0
            if j < m:
                v = s + lp.get(phones[j], -20.0)
                if v > nxt[j + 1]:
                    nxt[j + 1], nb[j + 1] = v, 1
            if j + 1 < m:
                # a pair not seen yet scores as both phones fitting this letter: "x" is K S
                pair = phones[j] + " " + phones[j + 1]
                v = s + lp.get(pair, pair_lp + lp.get(phones[j], -20.0) + lp.get(phones[j + 1], -20.0))
                if v > nxt[j + 2]:
                    nxt[j + 2], nb[j + 2] = v, 2
    if best[n][m] <= neg:
        return None
    out, j = [], m
    for i in range(n, 0, -1):
        k = back[i][j]
        out.append(EPS if k == 0 else " ".join(phones[j - k: j]))
        j -= k
    return out[::-1]


def align_all(pairs, rounds=EM_ROUNDS, log=print):
    """Hard EM over letter-phone alignments. Returns the emission each letter makes, per word."""
    counts = {}
    for w, ph in pairs:  # start: letters and phones at about the same relative position,
        for i, ch in enumerate(w):  # weighted down linearly to nothing at START_WINDOW apart
            c = counts.setdefault(ch, {})
            for j, p in enumerate(ph):
                d = abs((i + 0.5) / len(w) - (j + 0.5) / len(ph))
                if d < START_WINDOW:
                    c[p] = c.get(p, 0) + 1.0 - d / START_WINDOW
    eps_lp, pair_lp = math.log(0.05), math.log(0.002)
    aligned = None
    for r in range(rounds):
        logp = {}
        for ch, c in counts.items():
            tot = sum(c.values()) + 1.0
            logp[ch] = {e: math.log(v / tot) for e, v in c.items()}
        for ch in set("".join(w for w, _ in pairs)) - set(logp):
            logp[ch] = {}
        aligned, counts, failed = [], {}, 0
        for w, ph in pairs:
            a = _align(w, ph, logp, eps_lp, pair_lp)
            if a is None:
                failed += 1
                continue
            aligned.append((w, a))
            for ch, e in zip(w, a):
                c = counts.setdefault(ch, {})
                c[e] = c.get(e, 0) + 1.0
        # after the first round, empty and two-phone emissions are learned like any other
        eps_lp, pair_lp = -20.0, -20.0
        log(f"alignment round {r + 1}: {len(aligned)} words, {failed} without an alignment")
    return aligned


# -- features and trees ------------------------------------------------------------------------

def features(word):
    """Per letter: the 3 letters each side (0 = past the edge) and whether each is a vowel."""
    codes = [LETTERS.index(c) if c in LETTERS else 0 for c in word]
    pad = [0] * CONTEXT + codes + [0] * CONTEXT
    rows = []
    for i in range(len(word)):
        ctx = [pad[i + k] for k in range(CONTEXT)] + [pad[i + CONTEXT + 1 + k] for k in range(CONTEXT)]
        rows.append(ctx + [int(LETTERS[c] in VOWEL_LETTERS) if c else 2 for c in ctx])
    return np.array(rows, dtype=np.int16).reshape(-1, 4 * CONTEXT)


def _entropy(counts):
    tot = counts.sum(-1, keepdims=True)
    p = np.where(tot > 0, counts / np.maximum(tot, 1), 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return -(np.where(p > 0, p * np.log2(p), 0)).sum(-1)


def grow(X, y, n_labels, n_values=len(LETTERS)):
    """A binary tree of "feature f == value v" questions. Returns parallel arrays: feature,
    value, left child, right child (-1 at a leaf), leaf label."""
    feat, val, left, right, label = [], [], [], [], []

    def node(idx, depth):
        k = len(feat)
        feat.append(-1)
        val.append(0)
        left.append(-1)
        right.append(-1)
        labs, yy = np.unique(y[idx], return_inverse=True)   # only the labels present here
        n_local = len(labs)
        cnt = np.bincount(yy, minlength=n_local)
        label.append(int(labs[cnt.argmax()]))
        if len(idx) < 2 * MIN_LEAF or depth >= MAX_DEPTH or cnt.max() == len(idx):
            return k
        h0 = _entropy(cnt[None, :].astype(float))[0] * len(idx)
        best = (1e-9, None, None)
        for f in range(X.shape[1]):
            xs = X[idx, f].astype(np.int64)
            joint = np.bincount(xs * n_local + yy, minlength=n_values * n_local).reshape(n_values, n_local)
            n_in = joint.sum(1)
            ok = (n_in >= MIN_LEAF) & (len(idx) - n_in >= MIN_LEAF)
            if not ok.any():
                continue
            h = _entropy(joint.astype(float)) * n_in + _entropy((cnt - joint).astype(float)) * (len(idx) - n_in)
            gain = np.where(ok, h0 - h, -1)
            v = int(gain.argmax())
            if gain[v] > best[0]:
                best = (gain[v], f, v)
        if best[1] is None:
            return k
        f, v = best[1], best[2]
        mask = X[idx, f] == v
        feat[k], val[k] = f, v
        left[k] = node(idx[mask], depth + 1)
        right[k] = node(idx[~mask], depth + 1)
        return k

    sys.setrecursionlimit(10000)
    node(np.arange(len(y)), 0)
    return [np.array(a, dtype=np.int32) for a in (feat, val, left, right, label)]


class LTS:
    def __init__(self, trees, labels):
        self.trees = trees        # letter -> (feat, val, left, right, label) arrays
        self.labels = labels      # label id -> emission string

    @classmethod
    def train(cls, pairs, log=print):
        aligned = align_all(pairs, log=log)
        emissions = sorted({e for _, a in aligned for e in a})
        lid = {e: i for i, e in enumerate(emissions)}
        by_letter = {}
        for w, a in aligned:
            X = features(w)
            for i, ch in enumerate(w):
                by_letter.setdefault(ch, ([], []))
                by_letter[ch][0].append(X[i])
                by_letter[ch][1].append(lid[a[i]])
        trees = {}
        for ch, (xs, ys) in sorted(by_letter.items()):
            trees[ch] = grow(np.array(xs), np.array(ys), len(emissions))
            log(f"tree for {ch!r}: {len(xs)} examples, {len(trees[ch][0])} nodes")
        return cls(trees, emissions)

    def save(self, path):
        arrays = {"labels": np.array(self.labels)}
        for ch, t in self.trees.items():
            for name, a in zip(("feat", "val", "left", "right", "label"), t):
                arrays[f"{LETTERS.index(ch)}_{name}"] = a
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        trees = {}
        for i, ch in enumerate(LETTERS):
            if f"{i}_feat" in z.files:
                trees[ch] = tuple(z[f"{i}_{n}"] for n in ("feat", "val", "left", "right", "label"))
        return cls(trees, [str(x) for x in z["labels"]])

    def emissions(self, word):
        X = features(word)
        out = []
        for i, ch in enumerate(word):
            t = self.trees.get(ch)
            if t is None:
                out.append(EPS)
                continue
            feat, val, left, right, label = t
            k = 0
            while left[k] >= 0:
                k = left[k] if X[i, feat[k]] == val[k] else right[k]
            out.append(self.labels[label[k]])
        return out

    def predict(self, word):
        """ARPAbet phones with stress for a lowercase word; exactly one primary stress."""
        phones = [p for e in self.emissions(word) if e != EPS for p in e.split()]
        vowels = [i for i, p in enumerate(phones) if p[-1] in "012"]
        if vowels:
            primary = [i for i in vowels if phones[i].endswith("1")]
            keep = primary[0] if primary else next((i for i in vowels if phones[i].endswith("2")), vowels[0])
            for i in vowels:
                d = "1" if i == keep else ("2" if phones[i].endswith(("1", "2")) else "0")
                phones[i] = phones[i][:-1] + d
        return phones


def evaluate(model, pairs):
    """Share of words exactly right, with and without stress, and phone error rate."""
    exact = nostress = 0
    edits = total = 0
    for w, ph in pairs:
        got = model.predict(w)
        exact += got == ph
        a, b = [p.rstrip("012") for p in got], [p.rstrip("012") for p in ph]
        nostress += a == b
        edits += _edit(a, b)
        total += len(b)
    n = max(len(pairs), 1)
    return {"words": len(pairs), "exact": exact / n, "exact_ignoring_stress": nostress / n,
            "phone_error_rate": edits / max(total, 1)}


def _edit(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
    return d[len(b)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmudict")
    ap.add_argument("out")
    ap.add_argument("--holdout", type=float, default=0.05, help="share of words kept out to score it")
    a = ap.parse_args(argv)
    t0 = time.time()
    pairs = read_cmudict(a.cmudict)
    rng = np.random.default_rng(0)
    test = rng.random(len(pairs)) < a.holdout
    train = [p for p, t in zip(pairs, test) if not t]
    held = [p for p, t in zip(pairs, test) if t]
    print(f"{len(pairs)} words: {len(train)} to train, {len(held)} held out", flush=True)
    model = LTS.train(train, log=lambda s: print(s, flush=True))
    model.save(a.out)
    print(f"trained in {time.time() - t0:.0f} s; held out: {evaluate(model, held)}", flush=True)


if __name__ == "__main__":
    main()
