"""A tiny unit bank built in memory, for the picker and engine tests."""
import numpy as np

from clawed_voice.picker import WORD_POS, Bank


def make_bank(rows, phones=None, line_data=None, lines=None):
    """rows: dicts with line, left, right, start, join, end and optionally word_pos ("inside",
    "across", "edge"), phrase_pos, note, edge_start, edge_join, edge_end (60-vectors, default 0)."""
    phones = list(phones or [])
    for r in rows:
        for k in ("left", "right"):
            if r[k] not in phones:
                phones.append(r[k])
    cols = {k: [] for k in ("line", "left", "right", "start", "join", "end", "word_pos", "phrase_pos",
                            "note", "edge_start", "edge_join", "edge_end")}
    for r in rows:
        cols["line"].append(r.get("line", 0))
        cols["left"].append(phones.index(r["left"]))
        cols["right"].append(phones.index(r["right"]))
        for k in ("start", "join", "end"):
            cols[k].append(r[k])
        edge = "edge" if "sil" in (r["left"], r["right"]) else "inside"
        cols["word_pos"].append(WORD_POS.index(r.get("word_pos", edge)))
        cols["phrase_pos"].append(r.get("phrase_pos", 0.5))
        cols["note"].append(r.get("note", 51.0))
        for k in ("edge_start", "edge_join", "edge_end"):
            cols[k].append(np.asarray(r.get(k, np.zeros(60)), dtype=np.float32))
    arrays = {k: np.asarray(v) for k, v in cols.items()}
    n_lines = max(cols["line"]) + 1 if rows else 0
    return Bank(arrays, phones, lines or [f"line{i}" for i in range(n_lines)], None, line_data)
