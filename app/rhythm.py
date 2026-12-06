"""Where to cut, beyond a fixed beat grid.

Listens to the song in frequency bands and finds the hits a person would cut on:
  kick    - bass drum / 808 hits (low end)
  snare   - claps and snares (mid crack + noise)
  hats    - hi-hats and cymbals (top end)
  vocal   - the start of sung or rapped phrases (vocal range, smoothed so it follows words, not drums)
  accent  - one-off moments that jump out of the mix: ad-libs, risers, sound effects, drops
"Dynamic" mode moves between these through the song: every couple of bars it follows whichever
element is driving the music right then, and it always takes a cut on standout accents.
No extra dependencies: plain numpy on a short-time spectrum.
"""
from __future__ import annotations

import random
import subprocess
from pathlib import Path

import numpy as np

SR = 22050          # high enough to hear hi-hats (up to ~11 kHz)
N, HOP = 1024, 256
FPS_A = SR / HOP    # analysis frames per second (~86)
KINDS = ["kick", "snare", "hats", "vocal", "accent"]
MIN_GAP = 0.25      # never cut faster than this (a transition needs room)


def _audio(path: Path) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def _norm(x: np.ndarray) -> np.ndarray:
    """Scale an onset envelope by the loud end of its surroundings (~4 s), so quiet intros still register
    but small wiggles next to real hits don't."""
    w = int(FPS_A * 4)
    pad = np.pad(x, w // 2, mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(pad, w)[::8]
    ref = np.repeat(np.percentile(win, 98, axis=1), 8)[:len(x)]
    floor = np.percentile(x, 99) * 0.08 + 1e-9
    return x / np.maximum(ref, floor)


def _peaks(env: np.ndarray, thresh: float, gap: float) -> list[tuple[float, float]]:
    """Local maxima above thresh (fraction of the local loud level), at least `gap` s apart. (time, strength)."""
    g = max(1, int(gap * FPS_A))
    out: list[list] = []
    last = -10 ** 9
    for i in range(1, len(env) - 1):
        if env[i] >= thresh and env[i] >= env[i - 1] and env[i] > env[i + 1]:
            if i - last >= g:
                out.append([i, env[i]]); last = i
            elif env[i] > out[-1][1]:
                out[-1] = [i, env[i]]; last = i
    latency = (N / 2) / SR
    return [(i / FPS_A + latency, float(v)) for i, v in out]


def analyze(song: Path, period: float = 0.0) -> dict[str, list[tuple[float, float]]]:
    y = _audio(song)
    if len(y) < N * 4:
        return {k: [] for k in KINDS}
    frames = np.lib.stride_tricks.sliding_window_view(y, N)[::HOP] * np.hanning(N)
    mag = np.abs(np.fft.rfft(frames, axis=1))
    spec = np.log1p(30 * mag)           # log spectrum: good for finding onsets
    lin = np.sqrt(mag)                  # gentler scale: good for telling which part made the onset
    freqs = np.fft.rfftfreq(N, 1 / SR)

    def sel(lo, hi):
        return (freqs >= lo) & (freqs < hi)

    def flux(b):
        return np.concatenate([[0], np.maximum(0, np.diff(b, axis=0)).mean(axis=1)])

    full = flux(spec)
    low, mid, top = flux(lin[:, sel(35, 150)]), flux(lin[:, sel(1500, 5000)]), flux(lin[:, sel(7000, 11000)])
    kern = np.ones(11) / 11
    voc = flux(lin[:, sel(250, 3400)])
    # Noisy (clap, snare) vs tonal (voice) in the mid range: spectral flatness, 0 = pure tone, ~0.6 = noise.
    mband = mag[:, sel(300, 5000)] + 1e-9
    flat = np.exp(np.log(mband).mean(axis=1)) / mband.mean(axis=1)
    ref = [np.percentile(b, 97) + 1e-9 for b in (low, mid, top, voc)]
    names = ["kick", "snare", "hats", "vocal"]
    onsets = _peaks(_norm(full), 0.15, 0.08)
    res: dict[str, list[tuple[float, float]]] = {k: [] for k in KINDS}
    latency = (N / 2) / SR
    fstr = full / (np.percentile(full, 99) + 1e-9)
    for t, _ in onsets:
        i = int(round((t - latency) * FPS_A))
        j = slice(max(0, i - 1), min(len(full), i + 4))
        fn = float(np.clip(flat[i:i + 4].max() / 0.35, 0, 1)) if i < len(flat) else 0.5
        c = [low[j].max() / ref[0], mid[j].max() / ref[1] * fn, top[j].max() / ref[2],
             voc[j].max() / ref[3] * (1 - fn)]
        k = int(np.argmax(c))
        if c[k] > 0.2:
            res[names[k]].append((t, float(min(c[k], 3.0))))
    # Accents: hits that tower over everything around them (ad-libs, effects, risers, drops).
    strengths = [(t, float(fstr[int(round((t - latency) * FPS_A))])) for t, _ in onsets]
    for t, v in strengths:
        around = [u for x, u in strengths if 0.15 < abs(x - t) < 5]
        if len(around) < 3 or v <= 1.25 * float(np.percentile(around, 85)):
            continue
        # a hit that repeats every bar or two is part of the groove, not a one-off moment
        def rep(off: float) -> bool:
            return any(abs(x - (t + off)) < 0.05 and u > 0.7 * v for x, u in strengths)
        if period and any(rep(period * m) or rep(-period * m) for m in (2, 4)):
            continue
        res["accent"].append((t, v))
    return res


def _thin(hits: list[tuple[float, float]], gap: float) -> list[tuple[float, float]]:
    """Keep the strongest hits so none are closer than `gap`."""
    keep: list[tuple[float, float]] = []
    for t, v in sorted(hits, key=lambda h: -h[1]):
        if all(abs(t - k[0]) >= gap for k in keep):
            keep.append((t, v))
    return sorted(keep)


def pick_cuts(song: Path, length: float, beats: list[float], mode: str, beats_per_cut: int,
              seed: int = 7) -> list[tuple[float, str]]:
    """Cut times (seconds into `song`) with what each one lands on. mode: dynamic, kick, snare, hats, vocal."""
    period = float(np.median(np.diff(beats))) if len(beats) > 2 else 0.5
    hits = analyze(song, period)
    hits = {k: [(t, v) for t, v in h if 0.1 < t < length - 0.1] for k, h in hits.items()}
    target = period * max(1, beats_per_cut)          # average shot length the user asked for
    gap = max(MIN_GAP, target * 0.55)
    rng = random.Random(seed)
    # Grid beats from the tempo tracker can sit a few frames off the real hit (and drift on long songs):
    # pull each one onto the actual onset when there is one within 80 ms.
    onsets = sorted(t for k in ("kick", "snare", "hats", "vocal", "accent") for t, _ in hits[k])

    def snap(g: float) -> float:
        if not onsets:
            return g
        i = int(np.searchsorted(onsets, g))
        near = min(onsets[max(0, i - 1):i + 1], key=lambda o: abs(o - g))
        return near if abs(near - g) <= 0.08 else g

    beats = [snap(b) for b in beats]
    if mode == "beat":
        step = max(1, beats_per_cut)
        return [(b, "beat") for b in beats[::step] if 0.1 < b < length - 0.1]

    def fill(cuts: list[tuple[float, str]]) -> list[tuple[float, str]]:
        """Long stretches with nothing to cut on get grid beats, so a shot never drags."""
        out = sorted(cuts)
        grid = [b for b in beats if 0 < b < length]
        added = True
        while added:
            added = False
            pts = [0.0] + [t for t, _ in out] + [length]
            for a, b in zip(pts, pts[1:]):
                if b - a > target * 2.5:
                    mid = [g for g in grid if a + gap <= g <= b - gap]
                    if mid:
                        best = min(mid, key=lambda g: abs(g - (a + target)))
                        out.append((best, "beat")); out.sort(); added = True
                        break
        return out

    if mode in ("kick", "snare", "hats", "vocal"):
        return fill([(t, mode) for t, _ in _thin(hits[mode], gap)])

    # Dynamic: sections of 2 bars; each follows the element driving it, with variety.
    sec = period * 8
    cuts: list[tuple[float, str]] = []
    means = {k: (np.mean([v for _, v in hits[k]]) if hits[k] else 1.0) for k in ("kick", "snare", "hats", "vocal")}
    prev, streak = None, 0
    t0 = 0.0
    while t0 < length - 0.2:
        t1 = min(length, t0 + sec)
        scores = {}
        for k in ("kick", "snare", "hats", "vocal"):
            inside = [v for t, v in hits[k] if t0 <= t < t1]
            # how present and how strong this element is here, compared with the rest of the song
            scores[k] = (len(inside) ** 0.5) * (np.mean(inside) / means[k] if inside else 0)
        # hats only lead when they clearly stand out; they are busy in almost every song
        scores["hats"] *= 0.7
        order = sorted(scores, key=lambda k: -scores[k])
        pick = order[0]
        if pick == prev and streak >= 2 and scores[order[1]] > scores[pick] * 0.6:
            pick = order[1]           # keep it moving
        elif scores[order[1]] > scores[pick] * 0.9 and rng.random() < 0.35:
            pick = order[1]
        streak = streak + 1 if pick == prev else 1
        prev = pick
        sec_hits = [(t, v) for t, v in hits[pick] if t0 <= t < t1]
        # vocal phrases are sparse: back them with the kick so the section still moves
        if pick == "vocal" and len(sec_hits) < 3:
            sec_hits += [(t, v * 0.6) for t, v in hits["kick"] if t0 <= t < t1]
        cuts += [(t, pick) for t, _ in _thin(sec_hits, gap)]
        if not any(abs(t - t0) < gap for t, _ in cuts) and t0 > 0:
            cuts.append((t0, "beat"))  # land each new section on its downbeat
        t0 = t1
    # Standout moments (ad-libs, effects) always get a cut, replacing anything too close to them.
    for t, _ in hits["accent"]:
        cuts = [c for c in cuts if abs(c[0] - t) >= MIN_GAP]
        cuts.append((t, "accent"))
    cuts.sort()
    tidy: list[tuple[float, str]] = []
    for t, k in cuts:
        if not tidy or t - tidy[-1][0] >= MIN_GAP:
            tidy.append((t, k))
        elif k == "accent":
            tidy[-1] = (t, k)
    return fill(tidy)
