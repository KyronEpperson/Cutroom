"""Beat montage: cut clips to the beat of a song, with strip/slide transitions and a color grade."""
from __future__ import annotations

import random
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .pipeline import FPS, H, W, probe, run

SR = 11025
HOP = 256

GRADES = {
    "none": "null",
    "cinematic": "eq=contrast=1.08:saturation=0.9:gamma=0.97,colorbalance=rs=-0.04:bs=0.05:rh=0.05:bh=-0.04,vignette=PI/5",
    "warm": "eq=contrast=1.05:saturation=1.12,colortemperature=temperature=5200,vignette=PI/6",
    "punchy": "eq=contrast=1.15:saturation=1.25:gamma=0.95,unsharp=5:5:0.6",
    "mono": "hue=s=0,eq=contrast=1.2,vignette=PI/5",
}
TRANSITIONS = ["hlslice", "vuslice", "slideleft", "slideup", "smoothleft", "hrslice", "zoomin", "fadewhite", "vdslice"]


@dataclass
class MontageSettings:
    target_seconds: float = 15.0
    beats_per_cut: int = 1          # 1 = cut on every beat, 2 = every other beat
    transition_every: int = 4       # add a transition every N cuts (0 = hard cuts only)
    transition_seconds: float = 0.2
    grade: str = "cinematic"
    music_start: float = 0.0        # where in the song to start
    seed: int = 7
    order: str = "random"           # "random", "custom" (library order), "beatfit" (library order, small swaps to fit the beat)


def _audio(path: Path, start: float = 0.0, dur: float | None = None) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error", "-ss", str(start), "-i", str(path)]
    if dur:
        cmd += ["-t", str(dur)]
    cmd += ["-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def detect_beats(song: Path, start: float, length: float) -> list[float]:
    """Simple onset-envelope beat tracker (no extra dependencies). Times are relative to `start`."""
    y = _audio(song, start, length + 2)
    if len(y) < SR:
        raise RuntimeError("Song is too short")
    frames = np.lib.stride_tricks.sliding_window_view(y, 1024)[::HOP] * np.hanning(1024)
    spec = np.abs(np.fft.rfft(frames, axis=1))
    flux = np.maximum(0, np.diff(np.log1p(spec), axis=0)).sum(axis=1)
    flux = (flux - flux.mean()) / (flux.std() + 1e-9)
    fps = SR / HOP
    # Tempo from autocorrelation, limited to 70-180 BPM.
    ac = np.correlate(flux, flux, mode="full")[len(flux) - 1:]
    lo, hi = int(fps * 60 / 180), int(fps * 60 / 70)
    lags = np.arange(lo, hi)
    bpm = 60 * fps / lags
    prior = np.exp(-0.5 * (np.log2(bpm / 120.0) / 0.9) ** 2)  # favor common tempos, like most beat trackers
    period = int(lags[np.argmax(ac[lo:hi] * prior)])
    # Refine to the exact frame spacing using the full envelope, so long montages don't drift.
    best = max(np.arange(period - 1, period + 1.01, 0.05), key=lambda q: flux[np.round(np.arange(0, len(flux) - 1, q)).astype(int)].sum())
    period = float(best)
    # Phase: the offset whose beat grid lands on the most onset energy.
    def grid(p0: float) -> np.ndarray:
        return np.round(np.arange(p0, len(flux) - 1, period)).astype(int)
    phase = max(range(int(period)), key=lambda p0: flux[grid(p0)].sum())
    latency = (HOP + 512) / SR  # flux frame i sits between windows i and i+1; Hann window peaks at its center
    beats = [float(i / fps + latency) for i in np.arange(phase, len(flux) - 1, period)]
    return [b for b in beats if b <= length]


def scene_moments(clip: Path, dur: float) -> list[float]:
    """Shot changes inside a clip, used to spread picks across different moments."""
    log = run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(clip), "-vf",
               "scale=320:-2,select='gt(scene,0.3)',showinfo", "-an", "-f", "null", "-"])
    cuts = [float(x) for x in re.findall(r"pts_time:([\d.]+)", log)]
    bounds = [0.0] + cuts + [dur]
    return [(a + b) / 2 for a, b in zip(bounds, bounds[1:]) if b - a > 0.6]


def beat_strength(song: Path, start: float, cuts: list[float]) -> list[float]:
    """Loudness right after each cut point, 0..1. Strong hits deserve the most energetic shots."""
    y = _audio(song, start, (cuts[-1] if cuts else 0) + 0.2)
    win = int(0.1 * SR)
    vals = [float(np.sqrt(np.mean(y[int(t * SR):int(t * SR) + win] ** 2))) if int(t * SR) < len(y) else 0.0 for t in cuts]
    top = max(vals) or 1.0
    return [v / top for v in vals]


def fit_to_beats(seq: list[int], energy: list[float], strength: list[float]) -> list[int]:
    """Keep the user's order but allow neighbour swaps (each shot moves at most one slot) when that puts
    a livelier shot on a harder hit. Small nudges only, so the story order survives."""
    seq = list(seq)
    i = 0
    while i < len(seq) - 1:
        a, b = seq[i], seq[i + 1]
        now = energy[a] * strength[i] + energy[b] * strength[i + 1]
        swapped = energy[b] * strength[i] + energy[a] * strength[i + 1]
        if a != b and swapped > now + 0.05:
            seq[i], seq[i + 1] = b, a
            i += 2  # never move the same shot twice
        else:
            i += 1
    return seq


def plan(clips: list[Path], beats: list[float], s: MontageSettings, photos: set[Path] = frozenset(),
         song: Path | None = None) -> list[dict]:
    """Assign a clip moment to every cut, cycling through clips so the montage stays varied."""
    rng = random.Random(s.seed)
    pools = []
    for c in clips:
        dur = probe(c)["duration"]
        moments = [] if c in photos else scene_moments(c, dur)
        # Rough liveliness: photos are calm, videos with lots of shot changes are lively.
        energy = 0.15 if c in photos else min(1.0, 0.45 + len(moments) / max(dur, 1.0))
        if len(moments) < 4:  # long single shot or photo: sample evenly
            moments = list(np.linspace(dur * 0.1, dur * 0.9, max(4, int(dur // 2))))
        rng.shuffle(moments)
        pools.append({"clip": c, "dur": dur, "moments": moments, "energy": energy})
    if s.order == "random":
        rng.shuffle(pools)
    cuts = beats[::max(1, s.beats_per_cut)]
    if cuts[0] > 0.05:
        cuts = [0.0] + cuts
    seq = [i % len(pools) for i in range(len(cuts) - 1)]
    if s.order == "beatfit" and song is not None and len(pools) > 1:
        seq = fit_to_beats(seq, [p["energy"] for p in pools], beat_strength(song, s.music_start, cuts[:-1]))
    shots = []
    for i, (a, b) in enumerate(zip(cuts, cuts[1:])):
        pool = pools[seq[i]]
        if not pool["moments"]:
            pool["moments"] = list(np.linspace(pool["dur"] * 0.1, pool["dur"] * 0.9, 6))
            rng.shuffle(pool["moments"])
        mid = pool["moments"].pop()
        length = b - a
        start = min(max(0.0, mid - length / 2), max(0.0, pool["dur"] - length - 0.05))
        shots.append({"clip": pool["clip"], "start": round(start, 3), "length": round(length, 3)})
    return shots


def render(shots: list[dict], song: Path, dst: Path, work: Path, s: MontageSettings) -> dict:
    grade = GRADES.get(s.grade, "null")
    rng = random.Random(s.seed)
    td = s.transition_seconds
    parts = []
    for i, sh in enumerate(shots):
        # Each shot gets extra tail so a transition can overlap it without shortening the edit.
        extra = td if s.transition_every and (i + 1) % s.transition_every == 0 else 0
        p = work / f"shot_{i:03d}.mp4"
        run(["ffmpeg", "-y", "-hide_banner", "-ss", str(sh["start"]), "-i", str(sh["clip"]),
             "-t", f"{sh['length'] + extra:.3f}", "-an",
             "-vf", f"crop='min(iw,ih*9/16)':'min(ih,iw*16/9)',scale={W}:{H},setsar=1,fps={FPS},{grade}",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", str(p)])
        parts.append((p, sh["length"], extra))

    # Chain shots: hard cuts by concat, transitions by xfade at the planned boundaries.
    inputs, chain, label, t = [], [], None, 0.0
    for i, (p, length, extra) in enumerate(parts):
        inputs += ["-i", str(p)]
        chain.append(f"[{i}:v]settb=1/30000,setpts=PTS-STARTPTS[n{i}]")  # xfade needs matching timebases
        cur = f"[n{i}]"
        if label is None:
            label, t = cur, length
            continue
        prev_extra = parts[i - 1][2]
        out = f"[v{i}]"
        if prev_extra:
            chain.append(f"{label}{cur}xfade=transition={rng.choice(TRANSITIONS)}:duration={td}:offset={t:.3f}{out}")
        else:
            chain.append(f"{label}{cur}concat=n=2:v=1:a=0,settb=1/30000{out}")
        label, t = out, t + length
    total = t
    song_dur = probe(song)["duration"]
    if s.music_start + total > song_dur:
        raise RuntimeError("Song is shorter than the montage; pick an earlier start or shorter length")
    filt = ";".join(chain + [f"{label}null[vout]"])
    vmap = "[vout]"
    run(["ffmpeg", "-y", "-hide_banner", *inputs, "-ss", str(s.music_start), "-i", str(song),
         "-filter_complex", filt + f";[{len(parts)}:a]atrim=0:{total:.3f},afade=t=out:st={max(0, total - 0.6):.3f}:d=0.6[aout]",
         "-map", vmap, "-map", "[aout]", "-t", f"{total:.3f}",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-b:a", "192k", "-ar", "48000", str(dst)])
    return {"shots": len(parts), "seconds": round(total, 2)}


def make_montage(clips: list[Path], song: Path, dst: Path, work: Path, s: MontageSettings,
                 photos: set[Path] = frozenset()) -> dict:
    beats = detect_beats(song, s.music_start, s.target_seconds)
    if len(beats) < 3:
        raise RuntimeError("Couldn't find a beat in that part of the song")
    shots = plan(clips, beats, s, photos, song)
    info = render(shots, song, dst, work, s)
    bpm = 60 / float(np.median(np.diff(beats)))
    return {**info, "bpm": round(bpm)}
