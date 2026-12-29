"""Stem analysis on synthetic stems with known ground truth (no GPU needed).

    python tests/test_stems.py        (or: pytest tests/test_stems.py)

A 120 BPM, 16 s "separated song": drums on every beat, bass on beats 1 and 3,
a vocal melody (a new pitch every half beat) for the first 8 s, then an
electric-guitar melody for the last 8 s. All other stems hold -60 dB noise,
i.e. separation leakage. Checks: absent stems are detected, onsets land on
the true note starts, the lead hands over from vocals to e_guitar at 8 s,
and the whole pipeline generates a valid map from these stems.
"""
import json
import os
import sys
import tempfile
import zipfile

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from mp3_to_osu import stems  # noqa: E402
from mp3_to_osu.pipeline import generate  # noqa: E402

SR = 44100
BPM = 120
BEAT = 60.0 / BPM
DUR = 16.0
N = int(SR * DUR)
t = np.arange(N) / SR


def _hit(y, start_s, freq, amp, decay=10.0, length=0.12):
    s = int(start_s * SR)
    e = min(N, s + int(length * SR))
    tt = np.arange(e - s) / SR
    env = np.exp(-decay * tt / length)
    env *= np.clip((e - s - np.arange(e - s)) / (0.01 * SR), 0.0, 1.0)  # 10 ms release
    y[s:e] += amp * env * np.sin(2 * np.pi * freq * tt)


def _melody(start_s, end_s, base_midi, amp):
    """Legato tone, a new pitch every half beat (no gaps: pitch-change onsets)."""
    y = np.zeros(N)
    starts = np.arange(start_s, end_s - 1e-9, BEAT / 2)
    phase = 0.0
    for k, s in enumerate(starts):
        a, b = int(s * SR), min(N, int((s + BEAT / 2) * SR))
        f = 440.0 * 2 ** ((base_midi + [0, 3, 5, 7, 10, 7, 5, 3][k % 8] - 69) / 12)
        seg = np.arange(b - a) / SR
        y[a:b] = amp * np.sin(phase + 2 * np.pi * f * seg)
        phase += 2 * np.pi * f * (b - a) / SR
    return y, starts * 1000.0


def make_song(d):
    rng = np.random.default_rng(0)
    out = {n: 1e-3 * rng.standard_normal(N) for n in stems.STEMS}   # ~-60 dB leakage
    drums = np.zeros(N)
    beats = np.arange(0, DUR - 0.01, BEAT)
    for b in beats:
        _hit(drums, b, 60.0, 0.8, decay=6.0)
        drums[int(b * SR):int(b * SR) + 400] += 0.3 * rng.standard_normal(400)
    bass = np.zeros(N)
    for b in beats[::2]:
        _hit(bass, b, 55.0, 0.5, decay=3.0, length=0.4)
    vocals, vox_on = _melody(0.0, 8.0, 64, 0.3)
    gtr, gtr_on = _melody(8.0, DUR, 67, 0.3)
    out.update(drums=drums, bass=bass,
               vocals=vocals + 1e-3 * rng.standard_normal(N),
               e_guitar=gtr + 1e-3 * rng.standard_normal(N))
    mix = sum(out.values())
    mix_rms = float(np.sqrt(np.mean(mix ** 2)))
    levels = {}
    for n, y in out.items():
        sf.write(os.path.join(d, f"{n}.flac"), np.stack([y, y], 1).astype(np.float32), SR,
                 subtype="PCM_16")
        levels[n] = round(20 * np.log10(np.sqrt(np.mean(y ** 2)) / mix_rms), 2)
    info = {"model": "synthetic", "stems": list(stems.STEMS), "levels_db": levels,
            "duration_s": DUR, "separate_s": 0.0}
    with open(os.path.join(d, "stems.json"), "w") as f:
        json.dump(info, f)
    wav = os.path.join(d, "Synthetic - Stems 120.wav")
    sf.write(wav, mix.astype(np.float32) / max(1.0, np.abs(mix).max()), SR)
    truth = {"drums": beats * 1000.0, "bass": beats[::2] * 1000.0,
             "vocals": vox_on, "e_guitar": gtr_on}
    return wav, truth, beats * 1000.0


def _hit_rate(found, truth, tol_ms=35.0):
    """Fraction of true onsets with a detected onset within tol, and extras."""
    found = np.asarray(found)
    if found.size == 0:
        return 0.0, 0
    hits = sum(np.min(np.abs(found - x)) <= tol_ms for x in truth)
    extra = sum(np.min(np.abs(np.asarray(truth) - f)) > tol_ms for f in found)
    return hits / len(truth), int(extra)


def test_stems_end_to_end():
    with tempfile.TemporaryDirectory() as d:
        wav, truth, beat_ms = make_song(d)
        sa = stems.analyze_stems(d, beat_ms)

        assert set(sa.active) == {"drums", "bass", "vocals", "e_guitar"}, sa.active
        for n, tr in truth.items():
            rate, extra = _hit_rate(sa.onsets[n], tr)
            print(f"  {n:9s} recall {rate:.2f}  extras {extra:3d}  "
                  f"(found {sa.onsets[n].size}, true {len(tr)})")
            assert rate >= 0.9, (n, rate)
            assert extra <= 0.15 * len(tr) + 2, (n, extra)
        # the onset lists must not leak into each other: vocal onsets stop at 8 s
        assert sa.onsets["vocals"].max() < 8100, sa.onsets["vocals"].max()
        assert sa.onsets["e_guitar"].min() > 7900, sa.onsets["e_guitar"].min()

        print("  lead:", [(round(s), round(e), n) for s, e, n in sa.lead_segments])
        assert [n for _, _, n in sa.lead_segments] == ["vocals", "e_guitar"], sa.lead_segments
        handover = sa.lead_segments[1][0]
        assert abs(handover - 8000.0) <= BEAT * 1000.0, handover
        rate, _ = _hit_rate(sa.lead_onsets, np.concatenate([truth["vocals"], truth["e_guitar"]]))
        assert rate >= 0.9, rate

        # the full generator runs from these stems and writes a valid map
        r = generate(wav, os.path.join(d, "out"), difficulty="hard", stems_dir=d)
        with zipfile.ZipFile(r.osz_path) as z:
            osu = z.read([n for n in z.namelist() if n.endswith(".osu")][0]).decode()
        objs = osu.split("[HitObjects]")[1].strip().splitlines()
        print(f"  generated {len(objs)} objects at {r.bpm:.1f} BPM")
        assert len(objs) > 20
        assert abs(r.bpm - BPM) < 2.0, r.bpm


if __name__ == "__main__":
    test_stems_end_to_end()
    print("PASS")
