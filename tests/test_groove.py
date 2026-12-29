"""Main-rhythm detection on synthetic notes with known answers.

    python tests/test_groove.py        (or: pytest tests/test_groove.py)
"""
import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from mp3_to_osu import groove as g  # noqa: E402

BPM, OFF = 151.0, 40.0
BEAT = 60000 / BPM
BEATS = OFF + np.arange(240) * BEAT
END = BEATS[-1]
SECTION = [SimpleNamespace(start_ms=0.0, end_ms=float(END))]


def hits(pos, strength=0.9, jitter=4.0, seed=0):
    pos = np.asarray(pos, float)
    t = OFF + pos * BEAT + np.random.default_rng(seed).normal(0, jitter, pos.size)
    return g.Hits(t, np.broadcast_to(np.asarray(strength, float), pos.shape).copy())


def pattern(cells, bars=59):
    return np.array([b * 4 + c for b in range(bars) for c in cells])


def loud(names, **kw):
    return {n: np.full(240, kw.get(n, 0.5)) for n in names}


DRUMS = hits(np.arange(0, 236, 0.5), 0.8)


def test_steady_tempo():
    # tracked beats 1 BPM fast and wobbly, as librosa gave on a real song
    tracked = OFF + np.arange(240) * 60000 / 152 + np.random.default_rng(1).normal(0, 30, 240)
    bpm, off = g.fit_tempo(DRUMS, 152.0, tracked[:60])
    assert abs(bpm - BPM) < 0.02, bpm
    assert abs((off - OFF + BEAT / 4) % (BEAT / 2) - BEAT / 4) < 5, off


def test_changing_tempo_is_refused():
    iv = np.linspace(60000 / 140, 60000 / 160, 300) / 2
    t = np.cumsum(iv)
    assert g.fit_tempo(g.Hits(t, np.ones(t.size)), 150.0, t[::2]) is None


def test_feel():
    z = []
    rng = np.random.default_rng(0)
    for _ in range(500):
        e, v = g.feel_evidence(rng.random(100), rng.uniform(0.2, 1, 100))
        z.append(e / v ** 0.5)
    assert abs(np.mean(z)) < 0.2, np.mean(z)       # random notes favour neither
    for cells, want in (([0, 1 / 3, 1, 1.5, 2, 2 + 5 / 6, 3], "triplet"),
                        ([0, 0.75, 1.5, 2.25, 3], "straight")):
        h = {"keys": hits(pattern(cells))}
        assert g.plan_sections(h, loud(h), BEATS, SECTION)[0].feel == want, want


def test_picks_the_riff_and_leaves_rests():
    cells = [0, 1 / 3, 1.5, 2.5, 2 + 5 / 6]        # nothing on beats 1, 2 and 3
    wander = np.sort(np.random.default_rng(3).uniform(0, 236, 420))
    h = {"drums": DRUMS, "keys": hits(pattern(cells)), "vocals": hits(wander, 0.9)}
    plans = g.plan_sections(h, loud(h), BEATS, SECTION)
    assert plans[0].main == "keys", plans
    picked = g.select_notes(h, plans, BEATS, g.RULES["Hard"], END)
    ticks = np.array([k for k, _, _ in picked])
    want = {round(c * g.TICKS) for c in cells}
    assert set(ticks % (4 * g.TICKS)) == want, sorted(set(ticks % 48))
    assert ticks.size == 59 * len(cells), ticks.size
    forced = g.plan_sections(h, loud(h), BEATS, SECTION, main="vocals")
    assert forced[0].main == "vocals"


def test_ghost_notes_are_dropped():
    cells = pattern([0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5])
    s = np.where(np.arange(cells.size) % 2 == 0, 0.9, 0.1)
    h = {"keys": hits(cells, s)}
    p = g.plan_sections(h, loud(h), BEATS, SECTION)
    picked = g.select_notes(h, p, BEATS, g.RULES["Hard"], END)
    assert all(k % g.TICKS == 0 for k, _, _ in picked)


def test_drums_fill_holes():
    keys = pattern([0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5])
    keys = keys[(keys < 100) | (keys >= 116)]
    h = {"drums": DRUMS, "keys": hits(keys)}
    p = g.plan_sections(h, loud(h), BEATS, SECTION)
    pos = np.array([k for k, _, _ in g.select_notes(h, p, BEATS, g.RULES["Hard"], END)]) / g.TICKS
    assert ((pos >= 100) & (pos < 116)).sum() >= 14


def test_min_gap_holds_in_long_dense_sections():
    pos = np.arange(0, 236, 1 / 6)
    h = {"keys": hits(pos, np.random.default_rng(5).uniform(0.3, 1, pos.size))}
    p = [g.SectionPlan(0.0, float(END), "keys", "triplet", 1.0)]
    for rule in (g.RULES["Insane"], g.RULES["Hard"]):
        k = np.array([x[0] for x in g.select_notes(h, p, BEATS, rule, END)])
        assert np.diff(k).min() >= rule.min_gap * g.TICKS - 1e-6


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("PASS")
