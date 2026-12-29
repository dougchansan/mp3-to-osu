"""Find and follow a song's main rhythm, using its instrument stems.

The band-vote mapper in rhythm.py keeps every beat whether or not anything
plays on it, knows only binary subdivisions, and counts a ghost note like an
accent. With stems available this module does what a mapper does instead:

  1. `note_hits`      note attacks per stem, each with a loudness;
  2. `fit_tempo`      one steady tempo from the drums, when the song has one;
  3. `plan_sections`  per song section, the instrument with the clearest
                      repeating pattern (the main rhythm) and whether its
                      off-beat notes are straight (1/4) or triplet (1/6);
  4. `select_notes`   that instrument's notes, thinned by difficulty; drums
                      only add accents and fill holes;
  5. `score`          how much of the main rhythm a finished map expresses.

Positions are in beats, on a grid of 12 ticks per beat (divides both 4 and 6).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TICKS = 12
BAR = 4
HOP = 64                 # 2.9 ms at 22.05 kHz: 1/6 vs 1/4 beat differ by ~33 ms
# Main-rhythm candidates; drums are the fallback, not a candidate, because
# nearly every song has a regular drum pattern that is not its tune.
CANDIDATES = ("vocals", "piano", "ac_guitar", "e_guitar", "wind", "keys",
              "sitar", "strings", "bass")


@dataclass
class Rule:
    """What a difficulty keeps of the main rhythm."""
    min_strength: float  # loudness (0..1, local) a note needs
    min_gap: float       # beats between objects
    fine: bool           # notes between half beats allowed


RULES = {
    "Easy": Rule(0.45, 1.0, False),
    "Normal": Rule(0.35, 0.5, False),
    "Hard": Rule(0.25, 1 / 3, True),
    "Insane": Rule(0.18, 1 / 4, True),
    "Expert": Rule(0.12, 1 / 6, True),
}


@dataclass
class Hits:
    t: np.ndarray        # attack times, ms
    s: np.ndarray        # loudness 0..1 relative to the surrounding ~12 s


@dataclass
class SectionPlan:
    start_ms: float
    end_ms: float
    main: str            # stem whose rhythm is mapped
    feel: str            # "straight", "triplet" or "mixed"
    repeat: float        # 0..1 bar-to-bar similarity of the main pattern


# ------------------------------------------------------------------- hits

def note_hits(y: np.ndarray, sr: int, audible=None, audible_hop: int = 256) -> Hits:
    """Attacks of one stem with loudness. `audible`: per-frame leakage gate."""
    import librosa
    from scipy.signal import find_peaks

    empty = Hits(np.zeros(0), np.zeros(0))
    if y.size < 2048 or not np.any(y):
        return empty
    S = np.abs(librosa.stft(y, n_fft=512, hop_length=HOP))
    f = np.maximum(0.0, np.diff(np.log1p(50.0 * S), axis=1)).sum(axis=0)
    f = np.convolve(f, np.ones(5) / 5, mode="same")
    t = (np.arange(f.size) + 1) * HOP / sr * 1000.0
    if audible is not None and len(audible):
        fr = np.minimum((t / 1000.0 * sr / audible_hop).astype(int), len(audible) - 1)
        f = f * (np.asarray(audible)[fr] > 0)
    ref = float(np.percentile(f, 99))
    if ref <= 1e-9:
        return empty
    pk, _ = find_peaks(f, height=0.08 * ref, prominence=0.08 * ref,
                       distance=max(1, int(0.055 * sr / HOP)))
    if not pk.size:
        return empty
    tt, raw = t[pk], f[pk]
    # Loudness against the neighbourhood, so a quiet verse keeps its accents,
    # but never blown up from near nothing.
    glob = float(np.percentile(raw, 90))
    s = np.empty(raw.size)
    for i in range(raw.size):
        near = raw[np.abs(tt - tt[i]) <= 6000.0]
        s[i] = raw[i] / max(float(np.percentile(near, 90)), 0.35 * glob)
    return Hits(tt, np.clip(s, 0.0, 1.0))


# ------------------------------------------------------------------- tempo

def fit_tempo(hits: Hits, bpm_hint: float, beats_ms: np.ndarray):
    """(bpm, offset_ms) of a constant half-beat grid through `hits`, or None
    when the song does not hold one tempo (keep the tracked beats then)."""
    t, w = hits.t, hits.s
    if t.size < 24 or t[-1] - t[0] < 15000:
        return None

    def coherence(b):
        return np.array([(w * np.exp(4j * np.pi * t * x / 60000.0)).sum() for x in b]) / w.sum()

    # Step fine enough that the ends of a long song stay in phase.
    step = min(0.02, 60000.0 / (t[-1] - t[0]) * 0.05)
    grid = np.arange(bpm_hint * 0.965, bpm_hint * 1.035, step)
    bpm = float(grid[np.argmax(np.abs(coherence(grid)))])
    fine = np.linspace(bpm - step, bpm + step, 41)
    c = coherence(fine)
    k = int(np.argmax(np.abs(c)))
    bpm, half = float(fine[k]), 30000.0 / float(fine[k])
    off = (np.angle(c[k]) / (2 * np.pi) * half) % half

    # Steady? Each ~10 s window must agree with the whole-song phase.
    ok = tot = 0
    for s in np.arange(t[0], t[-1], 10000.0):
        m = (t >= s) & (t < s + 10000.0)
        if m.sum() < 8:
            continue
        z = (w[m] * np.exp(2j * np.pi * (t[m] - off) / half)).sum() / w[m].sum()
        if abs(z) < 0.3:                       # no clear pulse here: no vote
            continue
        tot += 1
        ok += abs(np.angle(z)) / (2 * np.pi) * half <= 25.0
    if tot < 2 or ok < 0.8 * tot:
        return None
    # Beat or off-beat? Side with the majority of tracked beats.
    beat = 2 * half
    if beats_ms.size:
        d = np.abs(((beats_ms - off) / beat + 0.5) % 1 - 0.5)
        if np.median(d) > 0.25:
            off += half
    return round(bpm, 3), float(off % beat)


# ------------------------------------------------------------------- plan

def to_beats(t_ms, beats_ms: np.ndarray) -> np.ndarray:
    """Time -> fractional beat index on the (possibly uneven) beat list."""
    b = np.asarray(beats_ms, float)
    t = np.asarray(t_ms, float)
    i = np.arange(b.size, dtype=float)
    out = np.interp(t, b, i)
    first, last = b[1] - b[0], b[-1] - b[-2]
    out = np.where(t < b[0], (t - b[0]) / first, out)
    return np.where(t > b[-1], i[-1] + (t - b[-1]) / last, out)


def to_ms(pos, beats_ms: np.ndarray) -> np.ndarray:
    b = np.asarray(beats_ms, float)
    p = np.asarray(pos, float)
    i = np.arange(b.size, dtype=float)
    out = np.interp(p, i, b)
    out = np.where(p < 0, b[0] + p * (b[1] - b[0]), out)
    return np.where(p > i[-1], b[-1] + (p - i[-1]) * (b[-1] - b[-2]), out)


def feel_evidence(pos: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    """(score, variance) for triplet (+) vs straight (-) off-beat notes.

    Counts notes near thirds/sixths against notes near quarters. The triplet
    zones cover twice the width of the quarter zones, so chance alone puts
    2/3 of the notes there; the score is the loudness-weighted excess over
    that. score / sqrt(variance) is a z-value, 0 on average for random notes."""
    ph, w = np.asarray(pos) % 1.0, np.asarray(w)

    def near(centres):
        return np.any([np.abs(ph - c) < 0.04 for c in centres], axis=0)

    tri, quarter = near((1 / 6, 1 / 3, 2 / 3, 5 / 6)), near((1 / 4, 3 / 4))
    return (float((w[tri] / 3).sum() - (w[quarter] * 2 / 3).sum()),
            float((w[tri | quarter] ** 2).sum() * 2 / 9))


def _repeat_score(pos: np.ndarray, s: np.ndarray, b0: int, b1: int):
    """(bar-to-bar similarity, share of beats with a note) in beats [b0, b1)."""
    n = (b1 - b0) // BAR
    if n < 2:
        return 0.0, 0.0
    m = (pos >= b0 - 0.1) & (pos < b0 + n * BAR - 0.1)
    v = np.zeros(n * BAR * 6)                     # 1/6-beat bins absorb jitter
    k = np.clip(np.round((pos[m] - b0) * 6).astype(int), 0, v.size - 1)
    np.maximum.at(v, k, s[m])
    busy = float((v.reshape(-1, 6).max(axis=1) >= 0.25).mean())
    sm = np.convolve(v, [0.5, 1.0, 0.5], mode="same")
    bars = sm.reshape(n, -1)
    bars = bars - sm.mean()
    sims = []
    for lag in (1, 2):                            # one- or two-bar patterns
        if n <= lag:
            continue
        a, b = bars[:-lag].ravel(), bars[lag:].ravel()
        den = np.sqrt((a * a).sum() * (b * b).sum())
        sims.append(float((a * b).sum() / den) if den > 1e-9 else 0.0)
    return max(0.0, max(sims)), busy


def plan_sections(hits: dict[str, Hits], loudness: dict[str, np.ndarray],
                  beats_ms: np.ndarray, sections, main: str | None = None) -> list[SectionPlan]:
    """Pick the main-rhythm stem and its feel for every section.

    `loudness`: stem -> audible share of the mix, 0..1 per beat.
    `main`: force one stem (used wherever it plays)."""
    pos = {n: to_beats(h.t, beats_ms) for n, h in hits.items()}
    plans: list[SectionPlan] = []
    evidence: list[tuple[float, float]] = []
    for sec in sections:
        b0 = int(round(float(to_beats(sec.start_ms, beats_ms))))
        b1 = int(round(float(to_beats(sec.end_ms, beats_ms))))
        best, best_v, best_rep = None, 0.05, 0.0
        for n in hits:
            if n not in CANDIDATES and n != main:
                continue
            rep, busy = _repeat_score(pos[n], hits[n].s, b0, b1)
            a, z = max(0, b0), max(max(0, b0) + 1, b1)
            loud = float(np.mean(loudness[n][a:z])) if loudness[n][a:z].size else 0.0
            # A riff repeats, plays most of the section, and can be heard.
            v = (0.25 + rep) * min(1.0, busy / 0.6) * np.sqrt(loud)
            if n == main and busy >= 0.2:
                v += 10.0
            if v > best_v:
                best, best_v, best_rep = n, v, rep
        if best is None:
            best = "drums" if "drums" in hits else next(iter(hits))
        # The drums share the band's feel, so they testify too.
        ev = []
        for n in {best, "drums"} & set(hits):
            m = (pos[n] >= b0) & (pos[n] < b1)
            ev.append(feel_evidence(pos[n][m], hits[n].s[m]))
        evidence.append((sum(e for e, _ in ev), sum(v for _, v in ev)))
        plans.append(SectionPlan(sec.start_ms, sec.end_ms, best, "straight", round(best_rep, 2)))
    # Clear sections decide for themselves. Unclear ones follow the song if
    # they lean the same way; otherwise every note keeps its nearest position.
    def z(e, v):
        return e / np.sqrt(v) if v > 0 else 0.0

    song = z(sum(e for e, _ in evidence), sum(v for _, v in evidence))
    for p, (e, v) in zip(plans, evidence):
        own = z(e, v)
        if abs(own) < 2.0:
            own = song if abs(song) >= 2.0 and own * song >= 0 else 0.0
        p.feel = "triplet" if own > 0 else "straight" if own < 0 else "mixed"
    return plans


# ------------------------------------------------------------------- notes

def _snap(pos: np.ndarray, feel: str) -> np.ndarray:
    """Beat position -> tick (12 per beat) legal in this feel."""
    pos = np.asarray(pos, float)
    straight, triplet = np.round(pos * 4) * 3, np.round(pos * 6) * 2
    if feel == "mixed":
        near = np.abs(straight - pos * TICKS) <= np.abs(triplet - pos * TICKS)
        return np.where(near, straight, triplet).astype(int)
    return (triplet if feel == "triplet" else straight).astype(int)


def select_notes(hits: dict[str, Hits], plans: list[SectionPlan], beats_ms: np.ndarray,
                 rule: Rule, end_ms: float) -> list[tuple[int, float, SectionPlan]]:
    """[(tick, strength, section)] sorted by tick: the rhythm to map."""
    pos = {n: to_beats(h.t, beats_ms) for n, h in hits.items()}
    half = TICKS // 2
    out: list[tuple[int, float, SectionPlan]] = []
    taken: set[int] = set()
    gap = int(round(rule.min_gap * TICKS))

    def free(k, g):
        return all(k + d not in taken for d in range(1 - g, g))

    for p in plans:
        def collect(n, feel, floor):
            h = hits[n]
            m = (h.t >= p.start_ms) & (h.t < min(p.end_ms, end_ms)) & (h.s >= floor)
            best: dict[int, float] = {}
            for k, s in zip(_snap(pos[n][m], feel), h.s[m]):
                if k >= 0 and (rule.fine or k % half == 0):
                    best[int(k)] = max(best.get(int(k), 0.0), float(s))
            return best

        main = collect(p.main, p.feel, rule.min_strength)
        drums = collect("drums", p.feel, 0.4) if "drums" in hits else {}
        # Loudest first, so when two notes are too close the accent survives.
        # Beats get a small edge: of two equal notes, keep the one on the pulse.
        chosen: dict[int, float] = {}
        order = sorted(main, key=lambda k: -(main[k] + (0.15 if k % TICKS == 0
                                                        else 0.08 if k % half == 0 else 0.0)))
        for k in order:
            if free(k, gap):
                taken.add(k)
                chosen[k] = min(1.0, main[k] + (0.2 * drums[k] if k in drums else 0.0))
        # Holes in the main rhythm: strong drum hits on the beat or half beat.
        for k in sorted(drums, key=lambda k: -drums[k]):
            if k % half == 0 and drums[k] >= 0.5 and free(k, max(gap, TICKS)):
                taken.add(k)
                chosen[k] = 0.6 * drums[k]
        out += [(k, s, p) for k, s in chosen.items()]
    return sorted(out, key=lambda x: x[0])


# ------------------------------------------------------------------- score

def score(event_ms, hits: dict[str, Hits], plans: list[SectionPlan], tol_ms: float = 35.0) -> dict:
    """Judge a map's clicks and slider ends against the main rhythm.

    riff_mapped  share of the main instrument's strong notes with an event
    empty        share of events with no clear note of ANY instrument under
    chance       riff_mapped for the same events shifted off the rhythm"""
    ev = np.sort(np.asarray(event_ms, float))
    strong = []
    for p in plans:
        h = hits[p.main]
        strong.append(h.t[(h.t >= p.start_ms) & (h.t < p.end_ms) & (h.s >= 0.5)])
    riff = np.sort(np.concatenate(strong)) if strong else np.zeros(0)
    anyh = np.sort(np.concatenate([h.t[h.s >= 0.4] for h in hits.values()]))

    def near(x, ref):
        if not ref.size or not x.size:
            return np.zeros(x.size, bool)
        i = np.clip(np.searchsorted(ref, x), 1, max(1, ref.size - 1))
        i = np.minimum(i, ref.size - 1)
        return np.minimum(np.abs(ref[i] - x), np.abs(ref[np.maximum(i - 1, 0)] - x)) <= tol_ms

    def frac(b):
        return float(b.mean()) if b.size else 0.0

    chance = np.mean([frac(near(riff, ev + d)) for d in np.arange(-990, 1000, 73.0)])
    return {"riff_notes": int(riff.size), "riff_mapped": frac(near(riff, ev)),
            "chance": float(chance), "empty": 1.0 - frac(near(ev, anyh))}
