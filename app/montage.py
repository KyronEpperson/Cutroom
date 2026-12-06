"""Beat montage: cut clips to the beat of a song, with strip/slide transitions and a color grade."""
from __future__ import annotations

import random
import re
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from . import rhythm
from .pipeline import FPS, W, probe, run, size

SR = 11025
HOP = 256

GRADES = {
    "none": "null",
    "cinematic": "eq=contrast=1.08:saturation=0.9:gamma=0.97,colorbalance=rs=-0.04:bs=0.05:rh=0.05:bh=-0.04,vignette=PI/5",
    "warm": "eq=contrast=1.05:saturation=1.12,colortemperature=temperature=5200,vignette=PI/6",
    "punchy": "eq=contrast=1.15:saturation=1.25:gamma=0.95,unsharp=5:5:0.6",
    "mono": "hue=s=0,eq=contrast=1.2,vignette=PI/5",
}
GROUP = 40  # shots per render pass
TRANSITIONS = ["hlslice", "vuslice", "slideleft", "slideup", "smoothleft", "hrslice", "zoomin", "fadewhite", "vdslice"]


@dataclass
class MontageSettings:
    target_seconds: float = 15.0      # 0 = full length: every picked song, start to end
    beats_per_cut: int = 1          # 1 = cut on every beat, 2 = every other beat
    transition_every: int = 4       # add a transition every N cuts (0 = hard cuts only)
    transition_seconds: float = 0.2
    grade: str = "cinematic"
    music_start: float = 0.0        # where in the song to start
    seed: int = 7
    width: int = W                  # output width; height is width * 16 / 9
    sync: str = "dynamic"           # what cuts land on: "dynamic", "beat", "kick", "snare", "hats", "vocal"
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
    if beats[-1] > cuts[-1] + 0.15:
        cuts.append(beats[-1])  # keep the end of the music
    # Snap to whole frames so hundreds of shots don't drift off the beat through rounding.
    cuts = sorted({round(c * FPS) / FPS for c in cuts})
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
        start = min(max(0.0, mid - length / 2), max(0.0, pool["dur"] - length - s.transition_seconds - 0.05))
        shots.append({"clip": pool["clip"], "start": round(start, 3), "length": round(length, 3)})
    return shots


def render(shots: list[dict], song: Path, dst: Path, work: Path, s: MontageSettings, log=None) -> dict:
    grade = GRADES.get(s.grade, "null")
    rng = random.Random(s.seed)
    td = s.transition_seconds
    parts = []
    for i, sh in enumerate(shots):
        # Each shot gets extra tail so a transition can overlap it without shortening the edit.
        extra = td if s.transition_every and (i + 1) % s.transition_every == 0 else 0
        p = work / f"shot_{i:03d}.mp4"
        run(["ffmpeg", "-y", "-hide_banner", "-ss", str(sh["start"]), "-i", str(sh["clip"]),
             "-frames:v", str(round((sh["length"] + extra) * FPS)), "-an",
             "-vf", f"crop='min(iw,ih*9/16)':'min(ih,iw*16/9)',scale={size(s.width)[0]}:{size(s.width)[1]}:flags=lanczos,setsar=1,fps={FPS},{grade},tpad=stop_mode=clone:stop=-1",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", str(p)])
        parts.append((p, sh["length"], extra))
        if log and len(shots) > 60 and (i + 1) % 50 == 0:
            log(f"Cutting shots: {i + 1} of {len(shots)}")

    # Chain shots in groups (a full song can mean hundreds of cuts, too many for one ffmpeg command):
    # inside a group, hard cuts by concat and transitions by xfade; groups are then joined end to end.
    groups, total, fades = [], 0.0, []
    for g0 in range(0, len(parts), GROUP):
        grp = parts[g0:g0 + GROUP]
        inputs, chain, label, t = [], [], None, 0.0
        for i, (p, length, extra) in enumerate(grp):
            inputs += ["-i", str(p)]
            chain.append(f"[{i}:v]settb=1/30000,setpts=PTS-STARTPTS[n{i}]")  # xfade needs matching timebases
            cur = f"[n{i}]"
            if label is None:
                label, t = cur, length
                continue
            out = f"[v{i}]"
            if grp[i - 1][2]:
                kind = rng.choice(TRANSITIONS)
                chain.append(f"{label}{cur}xfade=transition={kind}:duration={td}:offset={t:.3f}{out}")
                fades.append({"at": round(total + t, 3), "type": kind, "dur": td})
            else:
                chain.append(f"{label}{cur}concat=n=2:v=1:a=0,settb=1/30000{out}")
            label, t = out, t + length
        gpath = work / f"group_{len(groups):03d}.mp4"
        filt = ";".join(chain + [f"{label}trim=duration={t:.3f},setpts=PTS-STARTPTS[vout]"])
        run(["ffmpeg", "-y", "-hide_banner", *inputs, "-filter_complex", filt, "-map", "[vout]",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-r", str(FPS), str(gpath)])
        groups.append(gpath)
        total += t
    song_dur = probe(song)["duration"]
    if s.music_start + total > song_dur + 0.05:
        raise RuntimeError("Song is shorter than the montage; pick an earlier start or shorter length")
    lst = work / "groups.txt"
    lst.write_text("".join(f"file '{g.resolve().as_posix()}'\n" for g in groups))
    run(["ffmpeg", "-y", "-hide_banner", "-f", "concat", "-safe", "0", "-i", str(lst),
         "-ss", str(s.music_start), "-i", str(song),
         "-filter_complex", f"[1:a]atrim=0:{total:.3f},afade=t=out:st={max(0, total - 0.6):.3f}:d=0.6[aout]",
         "-map", "0:v", "-map", "[aout]", "-t", f"{total:.3f}", "-c:v", "copy",
         "-c:a", "aac", "-b:a", "192k", "-ar", "48000", str(dst)])
    vdur = float(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=duration",
                                 "-of", "csv=p=0", str(dst)], capture_output=True, text=True).stdout.strip() or 0)
    if vdur < total - 0.5:
        raise RuntimeError(f"Montage video came out short ({vdur:.1f}s of {total:.1f}s); please report this")
    for f in [*work.glob("shot_*.mp4"), *groups, lst]:
        f.unlink(missing_ok=True)
    return {"shots": len(parts), "seconds": round(total, 2), "transitions": fades}


def make_montage(clips: list[Path], songs: list[Path] | Path, dst: Path, work: Path, s: MontageSettings,
                 photos: set[Path] = frozenset(), log=None) -> dict:
    """Songs play back to back (the start offset applies to the first one). Each song gets its own beat
    grid, so cuts stay on the beat when the tempo changes between songs."""
    songs = [songs] if isinstance(songs, Path) else list(songs)
    beats, parts, offset, bpms = [], [], 0.0, []
    for i, song in enumerate(songs):
        start = s.music_start if i == 0 else 0.0
        avail = probe(song)["duration"] - start
        if avail < 1:
            if i == 0:
                raise RuntimeError("The song start is past the end of the song")
            continue
        length = avail if s.target_seconds <= 0 else min(avail, s.target_seconds - offset)
        if length < 1:
            break
        b = detect_beats(song, start, length)
        if len(b) >= 2:
            bpms.append(60 / float(np.median(np.diff(b))))
        beats += [offset] + [offset + x for x in b if 0.15 < x < length - 0.15]  # a cut where each song starts
        parts.append((song, start, length))
        offset += length
    if len(beats) < 3:
        raise RuntimeError("Couldn't find a beat in that part of the song")
    if offset - beats[-1] > 0.15:
        beats.append(offset)  # use the tail up to the end of the music
    # One continuous music bed, with tiny fades so song changes don't click.
    mix = work / "music_mix.wav"
    ins, fl = [], []
    for i, (song, start, length) in enumerate(parts):
        ins += ["-ss", f"{start:.3f}", "-t", f"{length:.3f}", "-i", str(song)]
        fl.append(f"[{i}:a]aresample=48000,aformat=channel_layouts=stereo,afade=t=in:d=0.03,"
                  f"afade=t=out:st={max(0, length - 0.05):.3f}:d=0.05[a{i}]")
    fl.append("".join(f"[a{i}]" for i in range(len(parts))) + f"concat=n={len(parts)}:v=0:a=1[out]")
    run(["ffmpeg", "-y", "-hide_banner", *ins, "-filter_complex", ";".join(fl), "-map", "[out]", str(mix)])
    s0 = replace(s, music_start=0.0)
    kinds: dict[float, str] = {}
    cut_points = beats
    if True:  # every style goes through the rhythm pass, which also lines grid beats up with the real hits
        if log and s.sync != "beat":
            log("Listening for kicks, claps, hi-hats, vocals and ad-libs")
        marked = rhythm.pick_cuts(mix, offset, beats, s.sync, s.beats_per_cut, s.seed)
        starts, t = [], 0.0
        for _, _, length in parts:  # every song change is still a cut
            starts.append(t); t += length
        for st in starts[1:]:
            if all(abs(st - m) >= rhythm.MIN_GAP for m, _ in marked):
                marked.append((st, "beat"))
        marked.sort()
        kinds = {round(m * FPS) / FPS: k for m, k in marked}
        cut_points = [0.0] + [m for m, _ in marked if m > 0.1] + [beats[-1]]
        s0 = replace(s0, beats_per_cut=1)
    shots = plan(clips, cut_points, s0, photos, mix)
    if log:
        log(f"Planned {len(shots)} shots over {offset:.0f}s")
    info = render(shots, mix, dst, work, s0, log)
    mix.unlink(missing_ok=True)
    # What the timeline view shows: every shot, transition, song and beat, in master-video time.
    t, tl_shots = 0.0, []
    for sh in shots:
        tl_shots.append({"clip": Path(sh["clip"]).name, "at": round(t, 3), "length": sh["length"],
                         "src": sh["start"], "photo": Path(sh["clip"]) in photos})
        t += sh["length"]
    t, tl_songs = 0.0, []
    for song, start, length in parts:
        tl_songs.append({"name": song.name, "at": round(t, 3), "length": round(length, 3), "from": round(start, 3)})
        t += length
    cuts = []
    for sh in tl_shots[1:]:
        near = min(kinds, key=lambda k: abs(k - sh["at"]), default=None)
        cuts.append({"at": sh["at"], "kind": kinds[near] if near is not None and abs(near - sh["at"]) < 0.05 else "beat"})
    timeline = {"duration": info["seconds"], "shots": tl_shots, "transitions": info.pop("transitions"),
                "songs": tl_songs, "beats": [round(b, 3) for b in beats], "cuts": cuts, "sync": s.sync}
    return {**info, "bpm": round(float(np.median(bpms))) if bpms else 0, "songs": len(parts), "timeline": timeline}
