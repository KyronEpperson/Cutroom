"""FFmpeg auto-edit pipeline: silence cut -> 9:16 reframe -> join -> captions -> loudness -> per-platform export."""
from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

W, H, FPS = 1080, 1920, 30

# Output sizes (all 9:16, named by width like phones do: 1080 = "1080p" vertical).
QUALITIES = {"720": "720p", "1080": "1080p", "1440": "1440p (2K)", "2160": "4K"}
BITRATE_LEVELS = {"small": 0.6, "standard": 1.0, "high": 1.6}
_RES_FACTOR = {720: 0.5, 1080: 1.0, 1440: 1.7, 2160: 3.5}


def size(width: int) -> tuple[int, int]:
    return width, width * 16 // 9


def source_width(w: int | None, h: int | None) -> int:
    """How wide a 9:16 crop of this source can be before it has to be upscaled."""
    if not w or not h:
        return W
    return int(min(w, h * 9 / 16))


def resolve_width(quality: str, src_widths: list[int]) -> int:
    """"auto" picks the biggest size most of the picked sources can fill without upscaling."""
    if quality in QUALITIES:
        return int(quality)
    if not src_widths:
        return W
    med = sorted(src_widths)[len(src_widths) // 2]
    fits = [int(q) for q in QUALITIES if int(q) <= med]
    return max(fits) if fits else 720


def bitrate(platform: str, width: int, level: str) -> str:
    base = float(PLATFORMS[platform]["video_bitrate"].rstrip("M"))
    return f"{base * _RES_FACTOR.get(width, width / 1080) * BITRATE_LEVELS.get(level, 1.0):.1f}M"

# Per-platform export presets. Max durations are conservative defaults; edit to taste.
PLATFORMS = {
    "tiktok": {"label": "TikTok", "max_seconds": 600, "video_bitrate": "8M"},
    "instagram": {"label": "Instagram Reels", "max_seconds": 180, "video_bitrate": "6M"},
    "x": {"label": "X", "max_seconds": 140, "video_bitrate": "5M"},
    "youtube": {"label": "YouTube Shorts", "max_seconds": 180, "video_bitrate": "10M"},
    "full": {"label": "Full video", "max_seconds": 0, "video_bitrate": "10M"},  # 0 = no time limit
}


@dataclass
class EditSettings:
    silence_db: float = -35.0      # anything quieter than this counts as silence
    min_silence: float = 0.6       # seconds of quiet before we cut it
    pad: float = 0.12              # seconds of breathing room kept around speech
    crop_x: float = 0.5            # 0 = left edge, 0.5 = center, 1 = right edge
    trim_start: float = 0.0        # seconds trimmed off the head of each clip
    trim_end: float = 0.0          # seconds trimmed off the tail of each clip
    captions: bool = True
    whisper_model: str = "small"
    loudness_lufs: float = -14.0
    platforms: list[str] = field(default_factory=lambda: list(PLATFORMS))
    quality: str = "1080"          # "auto", "720", "1080", "1440", "2160"
    bitrate: str = "standard"      # "small", "standard", "high"


def run(cmd: list[str]) -> str:
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed:\n{p.stderr[-2000:]}")
    return p.stderr


def probe(path: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type,width,height",
         "-of", "json", str(path)], capture_output=True, text=True, check=True).stdout
    data = json.loads(out)
    streams = data.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), {})
    return {
        "duration": float(data["format"]["duration"]),
        "width": v.get("width"), "height": v.get("height"),
        "has_audio": any(s.get("codec_type") == "audio" for s in streams),
    }


def speech_segments(path: Path, dur: float, s: EditSettings) -> list[tuple[float, float]]:
    """Return the parts of the clip worth keeping (non-silent), after head/tail trims."""
    start, end = s.trim_start, max(s.trim_start + 0.1, dur - s.trim_end)
    log = run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-af",
               f"silencedetect=noise={s.silence_db}dB:d={s.min_silence}", "-f", "null", "-"])
    starts = [float(x) for x in re.findall(r"silence_start: (-?[\d.]+)", log)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", log)]
    silences = list(zip(starts, ends + [dur] * (len(starts) - len(ends))))
    keep, cur = [], start
    for a, b in silences:
        a, b = a + s.pad, b - s.pad
        if b <= a:
            continue
        if a > cur:
            keep.append((cur, min(a, end)))
        cur = max(cur, b)
        if cur >= end:
            break
    if cur < end:
        keep.append((cur, end))
    keep = [(a, b) for a, b in keep if b - a > 0.15]
    return keep or [(start, end)]


def cut_and_reframe(src: Path, dst: Path, s: EditSettings, width: int = W) -> dict:
    info = probe(src)
    segs = speech_segments(src, info["duration"], s) if info["has_audio"] else \
        [(s.trim_start, info["duration"] - s.trim_end)]
    sel = "+".join(f"between(t,{a:.3f},{b:.3f})" for a, b in segs)
    # Crop to 9:16 (crop_x pans the window), then scale to the chosen size.
    w, h = size(width)
    vf = (f"select='{sel}',setpts=N/FRAME_RATE/TB,"
          f"crop='min(iw,ih*9/16)':'min(ih,iw*16/9)':'(iw-min(iw,ih*9/16))*{s.crop_x}':'(ih-min(ih,iw*16/9))/2',"
          f"scale={w}:{h}:flags=lanczos,setsar=1,fps={FPS}")
    cmd = ["ffmpeg", "-y", "-hide_banner", "-i", str(src)]
    if info["has_audio"]:
        cmd += ["-vf", vf, "-af", f"aselect='{sel}',asetpts=N/SR/TB,aresample=48000"]
    else:  # add a silent track so clips concat cleanly
        cmd += ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-vf", vf, "-shortest"]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ac", "2", str(dst)]
    run(cmd)
    kept = sum(b - a for a, b in segs)
    return {"source": src.name, "original": round(info["duration"], 2), "kept": round(kept, 2),
            "cuts": max(0, len(segs) - 1)}


def concat(parts: list[Path], dst: Path) -> None:
    lst = dst.with_suffix(".txt")
    lst.write_text("".join(f"file '{p.resolve().as_posix()}'\n" for p in parts))
    run(["ffmpeg", "-y", "-hide_banner", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(dst)])


def _ts(t: float) -> str:
    h, rem = divmod(t, 3600)
    m, sec = divmod(rem, 60)
    return f"{int(h):02}:{int(m):02}:{int(sec):02},{int((sec % 1) * 1000):03}"


def transcribe(video: Path, srt: Path, model_size: str) -> str:
    """Write short, punchy caption lines with faster-whisper. Returns the full transcript."""
    try:
        from faster_whisper import WhisperModel
    except ImportError as e:
        raise RuntimeError("faster-whisper not installed: pip install faster-whisper") from e
    model = WhisperModel(model_size, device="auto", compute_type="int8")
    segments, _ = model.transcribe(str(video), word_timestamps=True, vad_filter=True)
    lines, words_all = [], []
    for seg in segments:
        chunk: list = []
        for w in seg.words or []:
            chunk.append(w)
            words_all.append(w.word.strip())
            if len(chunk) >= 4 or w.word.strip().endswith((".", "?", "!", ",")):
                lines.append(chunk)
                chunk = []
        if chunk:
            lines.append(chunk)
    out = []
    for i, ch in enumerate(lines, 1):
        text = " ".join(w.word.strip() for w in ch)
        out.append(f"{i}\n{_ts(ch[0].start)} --> {_ts(ch[-1].end)}\n{text}\n")
    srt.write_text("\n".join(out))
    return " ".join(words_all)


CAPTION_STYLE = ("FontName=Arial,FontSize=13,Bold=1,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,"
                 "BorderStyle=1,Outline=2,Shadow=0,Alignment=2,MarginV=70")


def export(master: Path, srt: Path | None, dst: Path, platform: str, s: EditSettings) -> None:
    p = PLATFORMS[platform]
    vf = "null"
    if srt and srt.exists() and srt.read_text().strip():
        esc = str(srt.resolve()).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
        vf = f"subtitles='{esc}':force_style='{CAPTION_STYLE}'"
    cap = ["-t", str(p["max_seconds"])] if p["max_seconds"] else []
    width = int(probe(master)["width"] or W)
    br = bitrate(platform, width, s.bitrate)
    buf = f"{float(br[:-1]) * 2:.1f}M"
    run(["ffmpeg", "-y", "-hide_banner", "-i", str(master), *cap,
         "-vf", vf, "-af", f"loudnorm=I={s.loudness_lufs}:TP=-1.5:LRA=11",
         "-c:v", "libx264", "-preset", "medium", "-b:v", br, "-maxrate", br,
         "-bufsize", buf, "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
         "-movflags", "+faststart", str(dst)])
