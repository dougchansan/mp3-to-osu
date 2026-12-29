"""Separate one song into DeFormer's 12 stems. Runs on the GPU host.

    python deformer_separate.py SONG OUT_DIR --ckpt deformer_m.pt [--groups 4]

Writes OUT_DIR/<stem>.flac (16-bit, the song's sample rate) for every stem and
OUT_DIR/stems.json (model, timings, peak GPU memory, each stem's level relative
to the mix). mp3_to_osu.stems copies this file to the host and runs it there.

Needs Meta's DeFormer (github.com/facebookresearch/DeFormer, `pip install -e .`)
and its checkpoints (huggingface.co/facebook/DeFormer). Model and weights are
CC BY-NC 4.0: non-commercial use only.

Low-memory fusion (on by default, --groups 1 turns it off): DeFormer folds
(12 slots x frequency rows) into the batch axis of its decoder fusion layers,
and every op in JointFusionLayer._fuse acts on each row on its own. Computing
_fuse in row groups is therefore the same function with a lower peak. Measured
on an RTX 3090 (24 GB): the unpatched model runs out of memory for both S and
M; grouped, S peaks at 9.6 GB and M at 14.8 GB. Grouped and unpatched outputs
were checked bit-identical, for each fusion layer on real activations.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch  # noqa: E402
from deformer import Separator, load_model, read_audio, write_audio  # noqa: E402
from deformer.model import blocks  # noqa: E402

_ORIG_FUSE = blocks.JointFusionLayer._fuse


def enable_grouped_fusion(groups: int) -> None:
    """Run each fusion layer over `groups` slices of its batch axis."""
    if groups <= 1:
        blocks.JointFusionLayer._fuse = _ORIG_FUSE
        return

    def _fuse_grouped(self, x, skip):
        n = x.shape[0]
        if n < 2:
            return _ORIG_FUSE(self, x, skip)
        step = -(-n // groups)
        return torch.cat([_ORIG_FUSE(self, x[i:i + step], skip[i:i + step])
                          for i in range(0, n, step)], dim=0)

    blocks.JointFusionLayer._fuse = _fuse_grouped


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("song", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--groups", type=int, default=4,
                   help="fusion row groups (1 = Meta's unpatched path)")
    p.add_argument("--overlap", type=float, default=0.5)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(argv)

    enable_grouped_fusion(a.groups)
    if a.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    sep = Separator(load_model(a.ckpt, a.device), overlap=a.overlap)
    wav, sr = read_audio(a.song)
    t1 = time.time()
    stems = sep.separate(wav, sr)
    t2 = time.time()

    mix_rms = float(wav.pow(2).mean().sqrt()) or 1e-12
    levels = {}
    a.out.mkdir(parents=True, exist_ok=True)
    for name, sig in stems.items():
        rms = float(sig.pow(2).mean().sqrt())
        levels[name] = round(20.0 * torch.log10(torch.tensor(rms / mix_rms + 1e-12)).item(), 2)
        write_audio(a.out / f"{name}.flac", sig, sr, "PCM_16")
    recon = sum(stems.values())
    recon_db = 20.0 * torch.log10((recon - wav).pow(2).mean().sqrt() / mix_rms + 1e-12).item()
    info = {
        "model": Path(a.ckpt).name,
        "groups": a.groups,
        "overlap": a.overlap,
        "device": a.device,
        "sample_rate": sr,
        "duration_s": round(wav.shape[-1] / sr, 3),
        "load_s": round(t1 - t0, 2),
        "separate_s": round(t2 - t1, 2),
        "peak_gpu_GB": (round(torch.cuda.max_memory_allocated() / 1e9, 2)
                        if a.device == "cuda" else None),
        "levels_db": levels,
        "reconstruction_db": round(recon_db, 2),
        "stems": list(stems),
    }
    (a.out / "stems.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))
    return 0


if __name__ == "__main__":
    sys.exit(main())
