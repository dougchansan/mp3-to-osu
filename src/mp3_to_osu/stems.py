"""Instrument stems from Meta's DeFormer: separation, caching and per-stem onsets.

DeFormer (github.com/facebookresearch/DeFormer) splits a mix into 12 stems:
drums, bass, vocals, piano, ac_guitar, e_guitar, wind, pitched_perc, keys,
sitar, sfx, strings. It needs an NVIDIA GPU, so by default the separation runs
on a GPU host over SSH (`scripts/deformer_separate.py` is copied there and
run in its venv). The stems come back as FLAC and are cached locally by the
audio file's hash, so each song is separated once.

The model and weights are CC BY-NC 4.0: non-commercial use only.

What the toolkit does with the stems (see `analyze_stems`):
  * one onset list per audible stem: real per-instrument note starts instead
    of frequency-band guesses (a band mixes kick with bass, and vocals with
    guitar and keys);
  * a lead timeline: which melodic stem carries the tune in each beat, so the
    map can follow the vocal, then the guitar solo, then the keys;
  * LEAD onsets: pitch changes and attacks of whichever stem is the lead at
    that moment, replacing the old pitch tracker run on the full mix.

Environment:
  MP3_TO_OSU_STEMS_HOST    SSH host for separation (default "vast-3090");
                           "local" runs on this machine (needs CUDA torch and
                           the deformer package installed here).
  MP3_TO_OSU_STEMS_REMOTE  working dir on the host (default "~/deformer-osu",
                           holding venv/, weights/ and tools/).
  MP3_TO_OSU_STEMS_CACHE   local cache root (default ~/.cache/mp3-to-osu/stems).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

STEMS = ("drums", "bass", "vocals", "piano", "ac_guitar", "e_guitar", "wind",
         "pitched_perc", "keys", "sitar", "sfx", "strings")

# Stems that carry a tune; one of them is the "lead" at any moment.
MELODIC = ("vocals", "piano", "ac_guitar", "e_guitar", "wind", "keys",
           "sitar", "strings")

# Published DeFormer-M median cSDR (dB) on the public MoisesDB test windows
# (sitar is not in MoisesDB; the internal-set score is used for it). Higher =
# cleaner stem. Used to trust weak stems less: pitched_perc and sfx are near
# 0 dB, i.e. barely better than the mix itself.
PUBLISHED_CSDR_DB = {
    "drums": 12.26, "bass": 13.55, "vocals": 9.64, "piano": 3.11,
    "ac_guitar": 4.45, "e_guitar": 4.94, "wind": 4.96, "pitched_perc": 0.33,
    "keys": 1.89, "sitar": 4.35, "sfx": 0.66, "strings": 2.36,
}

# A stem quieter than this (relative to the mix, whole song) is treated as
# absent: what's left in it is separation leakage, not an instrument.
ACTIVE_LEVEL_DB = -35.0
# Inside an active stem, frames this far below the stem's own loud level are
# treated as silence/leakage (no onsets there).
LOCAL_GATE_DB = 30.0
# ...and frames this far below the whole mix at that moment are inaudible:
# leakage. Needed for quiet stems, whose own-level gate sits very low.
MASK_GATE_DB = 30.0
# To be the lead, a melodic stem must be within this of its own loud level.
LEAD_GATE_DB = 20.0
# Lead priority for vocals: a listener follows a singer over the backing.
VOCAL_EDGE_DB = 3.0
# Lead is judged over this many beats (odd, so the window is centred):
# phrases, not single syllables.
LEAD_WINDOW_BEATS = 3

DEFAULT_HOST = "vast-3090"
DEFAULT_REMOTE = "~/deformer-osu"
SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "deformer_separate.py"


def reliability(stem: str) -> float:
    """0.2..1 trust factor from the stem's published separation score."""
    return float(np.clip(PUBLISHED_CSDR_DB.get(stem, 3.0) / 8.0, 0.2, 1.0))


# ---------------------------------------------------------------- separation

def _cache_root() -> Path:
    env = os.environ.get("MP3_TO_OSU_STEMS_CACHE")
    return Path(env) if env else Path.home() / ".cache" / "mp3-to-osu" / "stems"


def audio_key(path: str | os.PathLike) -> str:
    """Content hash of the audio file (renames and moves keep their stems)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


def cache_dir_for(audio_path: str | os.PathLike, model: str = "m") -> Path:
    return _cache_root() / f"{audio_key(audio_path)}-deformer_{model}"


def is_complete(stem_dir: str | os.PathLike) -> bool:
    d = Path(stem_dir)
    if not (d / "stems.json").is_file():
        return False
    try:
        names = json.loads((d / "stems.json").read_text())["stems"]
    except (ValueError, KeyError):
        return False
    return all((d / f"{n}.flac").is_file() for n in names)


def _run(cmd: list[str], what: str, timeout: float) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError as e:
        raise RuntimeError(f"stem separation: {what}: {e}") from e
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(f"stem separation: {what} timed out") from e
    if r.returncode != 0:
        tail = (r.stderr or r.stdout).strip().splitlines()[-6:]
        raise RuntimeError(f"stem separation: {what} failed:\n  " + "\n  ".join(tail))
    return r.stdout


def separate(audio_path: str | os.PathLike, *, model: str = "m",
             host: str | None = None, remote_dir: str | None = None,
             force: bool = False, log=print) -> Path:
    """Return a directory of DeFormer stems for `audio_path`, separating if needed.

    `model` is "m" (DeFormer-M, better, ~2.8 s per second of audio on a
    3090) or "s" (DeFormer-S, ~1 s per second). Results are cached by content.
    """
    audio_path = Path(audio_path)
    if not audio_path.is_file():
        raise FileNotFoundError(audio_path)
    if model not in ("m", "s"):
        raise ValueError(f"model must be 'm' or 's', not {model!r}")
    out = cache_dir_for(audio_path, model)
    if is_complete(out) and not force:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    host = host or os.environ.get("MP3_TO_OSU_STEMS_HOST", DEFAULT_HOST)
    remote_dir = remote_dir or os.environ.get("MP3_TO_OSU_STEMS_REMOTE", DEFAULT_REMOTE)
    # The remote dir is spliced into ssh/scp command lines; allow only plain
    # path characters (a leading ~ must stay unquoted to expand).
    if not re.fullmatch(r"[~\w./-]+", remote_dir):
        raise ValueError(f"stem separation: remote dir must be a plain path, not {remote_dir!r}")
    # Separate into a temp dir and rename when complete, so an interrupted or
    # concurrent run never leaves a half-written cache entry that looks done.
    tmp = out.with_name(f"{out.name}.tmp-{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    try:
        _separate_into(audio_path, tmp, model, host, remote_dir, log)
        if not is_complete(tmp):
            raise RuntimeError(f"stem separation: incomplete result in {tmp}")
        if out.exists():
            shutil.rmtree(out)
        os.replace(tmp, out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    info = json.loads((out / "stems.json").read_text())
    log(f"  separated {info['duration_s']:.0f} s of audio in {info['separate_s']:.0f} s "
        f"(peak GPU {info.get('peak_gpu_GB')} GB)")
    return out


def _separate_into(audio_path: Path, dest: Path, model: str, host: str,
                   remote_dir: str, log) -> None:
    if host == "local":
        log(f"separating {audio_path.name} with DeFormer-{model.upper()} locally ...")
        ckpt = os.path.join(os.path.expanduser(remote_dir), "weights", f"deformer_{model}.pt")
        _run([sys.executable, str(SCRIPT), str(audio_path), str(dest), "--ckpt", ckpt],
             "local DeFormer run", timeout=3 * 3600)
        return

    job = f"{remote_dir}/jobs/{dest.name}"
    log(f"separating {audio_path.name} with DeFormer-{model.upper()} on {host} ...")
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", host]
    scp = ["scp", "-q", "-o", "BatchMode=yes"]
    _run(ssh + [f"mkdir -p {job} {remote_dir}/tools"], f"ssh {host}", 60)
    _run(scp + [str(SCRIPT), f"{host}:{remote_dir}/tools/"], "copy separation script", 120)
    # Fixed remote name: ffmpeg probes the format from the content.
    _run(scp + [str(audio_path), f"{host}:{job}/input.audio"], "upload audio", 600)
    # Decode to WAV with ffmpeg on the host: libsndfile builds vary in mp3/m4a
    # support, ffmpeg reads anything.
    remote = (
        f"set -e; cd {job}; "
        f"ffmpeg -nostdin -loglevel error -y -i input.audio input.wav; "
        f"{remote_dir}/venv/bin/python {remote_dir}/tools/deformer_separate.py "
        f"input.wav out --ckpt {remote_dir}/weights/deformer_{model}.pt"
    )
    try:
        _run(ssh + [remote], f"DeFormer on {host}", timeout=3 * 3600)
        _run(scp + [f"{host}:{job}/out/*", str(dest) + "/"], "download stems", 1200)
    finally:
        try:
            _run(ssh + [f"rm -rf {job}"], "clean remote job", 120)
        except RuntimeError as e:
            log(f"  warning: {e}")


# ------------------------------------------------------------------ analysis

@dataclass
class StemAnalysis:
    model: str
    levels_db: dict[str, float]               # whole-song level vs the mix
    active: list[str]                         # stems loud enough to be real
    onsets: dict[str, np.ndarray]             # active stem -> onset times (ms)
    lead_per_beat: list[str | None]           # lead melodic stem at each beat
    lead_segments: list[tuple[float, float, str]] = field(default_factory=list)
    lead_onsets: np.ndarray = field(default_factory=lambda: np.zeros(0))
    stem_dir: str = ""
    hits: dict = field(default_factory=dict)      # stem -> groove.Hits
    # stem -> audible share of the mix (0..1) in fixed time steps
    share: dict[str, np.ndarray] = field(default_factory=dict)
    share_step_ms: float = 0.0


def load_stems(stem_dir: str | os.PathLike, sr: int, names=None) -> dict[str, np.ndarray]:
    """Mono float32 stems resampled to `sr`."""
    import librosa
    d = Path(stem_dir)
    out = {}
    for n in names or STEMS:
        p = d / f"{n}.flac"
        if p.is_file():
            y, _ = librosa.load(str(p), sr=sr, mono=True)
            out[n] = y.astype(np.float32)
    return out


def _frame_db(y: np.ndarray, hop: int) -> np.ndarray:
    import librosa
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop)[0]
    return 20.0 * np.log10(rms + 1e-9)


def _stem_onsets(name: str, y: np.ndarray, sr: int, hop: int,
                 gate_db: np.ndarray) -> np.ndarray:
    """Onset times (ms) of one stem, with leakage frames suppressed."""
    import librosa

    from .audio import _pick_peaks, compute_melody_onsets

    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop,
                                       aggregate=np.median if name == "drums" else np.mean)
    n = min(len(env), len(gate_db))
    env = env[:n] * gate_db[:n]
    m = float(env.max()) if env.size else 0.0
    if m <= 1e-9:
        return np.zeros(0)
    env = env / m
    # Adaptive baseline, as in audio.compute_band_onsets: quiet passages of an
    # instrument still give clear peaks.
    w = max(3, int(0.4 * sr / hop))
    base = np.convolve(env, np.ones(w) / w, mode="same")
    norm = np.maximum(0.0, env - base)
    mm = float(norm.max())
    if mm <= 1e-9:
        return np.zeros(0)
    peaks = _pick_peaks(norm / mm, delta=0.07, wait=4 if name in ("drums", "bass") else 3, win=3)
    times = librosa.frames_to_time(peaks, sr=sr, hop_length=hop) * 1000.0

    # Legato melodies (sung lines, bowed strings, pads) change pitch without a
    # strong attack: add pitch-change onsets from that stem alone, where the
    # stem is audible.
    if name in MELODIC:
        pt = compute_melody_onsets(y, sr)
        if pt.size:
            fr = np.clip(librosa.time_to_frames(pt / 1000.0, sr=sr, hop_length=hop), 0, n - 1)
            pt = pt[gate_db[fr] > 0]
            times = _merge(times, pt, 40.0)
    return times


def _merge(a: np.ndarray, b: np.ndarray, tol_ms: float) -> np.ndarray:
    out: list[float] = []
    for t in np.sort(np.concatenate([a, b])):
        if not out or t - out[-1] > tol_ms:
            out.append(float(t))
    return np.asarray(out)


def analyze_stems(stem_dir: str | os.PathLike, beat_times_ms: np.ndarray,
                  sr: int = 22050) -> StemAnalysis:
    """Per-stem onsets and the lead-instrument timeline for one separated song."""
    import librosa

    from .groove import note_hits

    d = Path(stem_dir)
    info = json.loads((d / "stems.json").read_text())
    levels = {k: float(v) for k, v in info["levels_db"].items()}
    active = [n for n in STEMS if levels.get(n, -120.0) >= ACTIVE_LEVEL_DB]
    ys = load_stems(d, sr, active)
    hop = 256
    onsets: dict[str, np.ndarray] = {}
    frame_db: dict[str, np.ndarray] = {}
    hits: dict = {}
    share: dict[str, np.ndarray] = {}
    loud: dict[str, float] = {}            # each stem's own "playing loudly" level
    # Inactive stems are near-silent, so the active stems' sum stands in for
    # the mix.
    mix_db = _frame_db(np.sum(list(ys.values()), axis=0), hop) if ys else np.zeros(0)
    for n, y in ys.items():
        fdb = _frame_db(y, hop)
        frame_db[n] = fdb
        loud[n] = float(np.percentile(fdb, 95))
        gate = ((fdb > loud[n] - LOCAL_GATE_DB)
                & (fdb > mix_db[:fdb.size] - MASK_GATE_DB)).astype(float)
        onsets[n] = _stem_onsets(n, y, sr, hop, gate)
        hits[n] = note_hits(y, sr, gate, hop)
        share[n] = gate * np.minimum(1.0, 10.0 ** ((fdb - mix_db[:fdb.size]) / 20.0))

    # Lead = the melodic stem playing most strongly *relative to its own loud
    # level* in each beat span, with an edge for vocals. Absolute loudness is
    # the wrong test: on CUTE DEPRESSED the keys sit ~6 dB above the voice in
    # the mix, so an absolute rule handed the whole sung chorus to the keys.
    mel = [n for n in MELODIC if n in frame_db]
    lead: list[str | None] = []
    bt = np.asarray(beat_times_ms, dtype=float)
    if mel and bt.size:
        n_frames = min(len(frame_db[n]) for n in mel)
        ft = librosa.frames_to_time(np.arange(n_frames), sr=sr, hop_length=hop) * 1000.0
        edges = np.append(bt, bt[-1] + (np.median(np.diff(bt)) if bt.size > 1 else 500.0))
        bidx = np.clip(np.searchsorted(edges, ft, side="right") - 1, 0, bt.size - 1)
        valid = (ft >= edges[0]) & (ft < edges[-1])
        # Mean POWER per beat (averaging dB would let the gaps between sung
        # syllables drag the voice far below a sustained pad), then over a few
        # beats (LEAD_WINDOW_BEATS) so the lead follows phrases.
        win = np.ones(LEAD_WINDOW_BEATS)
        rel = {}
        for n in mel:
            pw = 10.0 ** (frame_db[n][:n_frames] / 10.0)
            tot = np.bincount(bidx[valid], weights=pw[valid], minlength=bt.size)
            cnt = np.bincount(bidx[valid], minlength=bt.size)
            sm = np.convolve(tot, win, mode="same") / np.maximum(np.convolve(cnt, win, mode="same"), 1)
            db = 10.0 * np.log10(sm + 1e-12)
            rel[n] = db - float(np.percentile(db, 95))   # vs the stem's own loud level
        for i in range(bt.size):
            best, best_db = None, -1e9
            for n in mel:
                r = float(rel[n][i])
                v = r + (VOCAL_EDGE_DB if n == "vocals" else 0.0)
                if r > -LEAD_GATE_DB and v > best_db:
                    best, best_db = n, v
            lead.append(best)
        lead = _smooth_lead(lead, min_run=2)
    segments = _segments(lead, bt)

    lead_on: list[np.ndarray] = []
    for s, e, n in segments:
        arr = onsets.get(n, np.zeros(0))
        lead_on.append(arr[(arr >= s) & (arr < e)])
    lead_onsets = np.sort(np.concatenate(lead_on)) if lead_on else np.zeros(0)
    return StemAnalysis(model=str(info.get("model", "")), levels_db=levels, active=active,
                        onsets=onsets, lead_per_beat=lead, lead_segments=segments,
                        lead_onsets=lead_onsets, stem_dir=str(d), hits=hits,
                        share=share, share_step_ms=hop / sr * 1000.0)


def _smooth_lead(lead: list, min_run: int) -> list:
    """Absorb lead flips shorter than `min_run` beats into the previous lead."""
    out = list(lead)
    i = 0
    while i < len(out):
        j = i
        while j + 1 < len(out) and out[j + 1] == out[i]:
            j += 1
        if j - i + 1 < min_run and i > 0:
            for k in range(i, j + 1):
                out[k] = out[i - 1]
        i = j + 1
    return out


def _segments(lead: list, beat_times_ms: np.ndarray) -> list[tuple[float, float, str]]:
    segs: list[tuple[float, float, str]] = []
    if not lead:
        return segs
    bt = np.asarray(beat_times_ms, dtype=float)
    beat = float(np.median(np.diff(bt))) if bt.size > 1 else 500.0
    for i, n in enumerate(lead):
        if n is None:
            continue
        s, e = float(bt[i]), float(bt[i + 1]) if i + 1 < bt.size else float(bt[i]) + beat
        if segs and segs[-1][2] == n and abs(segs[-1][1] - s) < 1.0:
            segs[-1] = (segs[-1][0], e, n)
        else:
            segs.append((s, e, n))
    return segs


def report(sa: StemAnalysis) -> str:
    """Human-readable summary: what is in the song and who leads when."""
    lines = [f"DeFormer stems ({sa.model}) in {sa.stem_dir}"]
    for n in STEMS:
        lv = sa.levels_db.get(n)
        if lv is None:
            continue
        mark = "active" if n in sa.active else "absent"
        cnt = f"{sa.onsets[n].size:5d} onsets" if n in sa.onsets else ""
        lines.append(f"  {n:13s} {lv:7.1f} dB  {mark:6s} {cnt}"
                     f"  (published cSDR {PUBLISHED_CSDR_DB[n]:.1f} dB)")
    if sa.lead_segments:
        lines.append("  lead instrument:")
        for s, e, n in sa.lead_segments:
            lines.append(f"    {s / 1000:7.2f}-{e / 1000:7.2f} s  {n}")
    return "\n".join(lines)


def main(argv=None) -> int:
    """python -m mp3_to_osu.stems SONG [--model m|s] [--host H] [--force]"""
    import argparse

    import librosa
    p = argparse.ArgumentParser(prog="python -m mp3_to_osu.stems",
                                description="Separate a song into DeFormer stems and report them.")
    p.add_argument("audio")
    p.add_argument("--model", default="m", choices=["m", "s"])
    p.add_argument("--host", help=f"GPU host (default ${{MP3_TO_OSU_STEMS_HOST}} or {DEFAULT_HOST})")
    p.add_argument("--force", action="store_true", help="separate again even if cached")
    a = p.parse_args(argv)
    d = separate(a.audio, model=a.model, host=a.host, force=a.force)
    y, sr = librosa.load(a.audio, sr=22050, mono=True)
    _, beats = librosa.beat.beat_track(y=y, sr=sr, trim=False)
    sa = analyze_stems(d, librosa.frames_to_time(beats, sr=sr) * 1000.0)
    print(report(sa))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
