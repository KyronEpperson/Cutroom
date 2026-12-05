"""Titles behind the subject: big bold text placed between the background and the person, with a punch-in zoom."""
from __future__ import annotations

import subprocess
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .pipeline import FPS, H, W, probe

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/image_segmenter/"
             "selfie_segmenter/float16/latest/selfie_segmenter.tflite")
MODEL = Path(__file__).parent / "models" / "selfie_segmenter.tflite"
FONTS = [
    "C:/Windows/Fonts/impact.ttf", "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/seguibl.ttf",
    "/System/Library/Fonts/Supplemental/Impact.ttf", "/Library/Fonts/Arial Bold.ttf",
    "/usr/share/fonts/opentype/inter/InterDisplay-Black.otf", "/usr/share/fonts/opentype/inter/InterDisplay-Bold.otf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]
POP = 0.25      # seconds for the title to pop in
PUNCH = 1.07    # zoom amount when a title lands


def _font(size: int) -> ImageFont.FreeTypeFont:
    for f in FONTS:
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default(size)


def _segmenter():
    """Returns a function frame(RGB uint8) -> person mask (float 0..1), or None if unavailable."""
    try:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
    except ImportError:
        return None
    if not MODEL.exists():
        MODEL.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, MODEL)
    seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL)), output_confidence_masks=True))

    def run(rgb: np.ndarray) -> np.ndarray:
        res = seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        return np.squeeze(res.confidence_masks[0].numpy_view()).astype(np.float32)
    return run


POSITIONS = {"top": 0.22, "middle": 0.38, "low": 0.56}


def _title_layer(text: str, color: str, ypos: float = 0.38) -> np.ndarray:
    """RGBA layer with the title fitted to ~92% of the frame width."""
    text = text.strip().upper()
    size = 400 * W // 1080
    while size > 40:
        f = _font(size)
        l, t, r, b = f.getbbox(text)
        if r - l <= W * 0.92:
            break
        size -= 10
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    l, t, r, b = f.getbbox(text)
    x, y = (W - (r - l)) / 2 - l, H * ypos - (b - t) / 2 - t
    d.text((x + 6, y + 8), text, font=f, fill=(0, 0, 0, 90))   # soft drop shadow
    d.text((x, y), text, font=f, fill=color)
    return np.asarray(img).astype(np.float32) / 255.0


def _scale_layer(layer: np.ndarray, s: float) -> np.ndarray:
    if abs(s - 1) < 1e-3:
        return layer
    img = Image.fromarray((layer * 255).astype(np.uint8))
    w, h = int(W * s), int(H * s)
    big = img.resize((w, h), Image.BILINEAR)
    out = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    out.paste(big, ((W - w) // 2, int(H * 0.38 - h * 0.38)))
    return np.asarray(out).astype(np.float32) / 255.0


def _zoom(frame: np.ndarray, z: float) -> np.ndarray:
    if z <= 1.001:
        return frame
    h, w = int(H / z), int(W / z)
    y, x = (H - h) // 2, (W - w) // 2
    return np.asarray(Image.fromarray(frame[y:y + h, x:x + w]).resize((W, H), Image.BILINEAR))


def apply_titles(src: Path, dst: Path, titles: list[dict], log=print) -> None:
    """titles: [{"text", "start", "end", "color"?}] in seconds on the master timeline."""
    global W, H  # work at the master's own size (720p up to 4K)
    info = probe(src)
    if info.get("width") and info.get("height"):
        W, H = int(info["width"]) // 2 * 2, int(info["height"]) // 2 * 2
    titles = [t for t in titles if str(t.get("text", "")).strip() and float(t["end"]) > float(t["start"])]
    if not titles:
        raise ValueError("no titles")
    try:
        segment = _segmenter()
    except Exception as e:  # model download blocked, etc.
        log(f"Person cutout unavailable ({e}); titles will sit on top")
        segment = None
    else:
        if segment is None:
            log("Person cutout unavailable (pip install mediapipe); titles will sit on top")
    layers = [(float(t["start"]), float(t["end"]), _title_layer(t["text"], t.get("color") or "#ffffff", POSITIONS.get(t.get("pos", "middle"), 0.38))) for t in titles]
    dur = probe(src)["duration"]
    dec = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(src), "-vf", f"scale={W}:{H},fps={FPS}",
                            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    enc = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                            "-r", str(FPS), "-i", "-", "-i", str(src), "-map", "0:v", "-map", "1:a?",
                            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
                            "-c:a", "copy", "-t", f"{dur:.3f}", str(dst)], stdin=subprocess.PIPE)
    frame_bytes, i, mask_prev = W * H * 3, 0, None
    try:
        while True:
            buf = dec.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            t = i / FPS
            i += 1
            active = [(s, e, L) for s, e, L in layers if s <= t < e]
            if not active:
                mask_prev = None
                enc.stdin.write(buf)
                continue
            s, e, layer = active[0]
            k = min(1.0, (t - s) / POP)
            ease = 1 - (1 - k) ** 3
            frame = _zoom(np.frombuffer(buf, np.uint8).reshape(H, W, 3), 1 + (PUNCH - 1) * ease)
            L = _scale_layer(layer, 1.25 - 0.25 * ease)
            alpha = L[..., 3:4] * min(1.0, k * 2) * min(1.0, (e - t) / 0.15)
            f = frame.astype(np.float32) / 255.0
            out = f * (1 - alpha) + L[..., :3] * alpha
            if segment is not None:
                small = np.asarray(Image.fromarray(frame).resize((256, 456)))
                m = segment(small)
                m = m if mask_prev is None else 0.6 * m + 0.4 * mask_prev   # steady the edges between frames
                mask_prev = m
                mask = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).resize((W, H), Image.BILINEAR))
                mask = (mask.astype(np.float32) / 255.0)[..., None]
                out = f * mask + out * (1 - mask)   # person goes back on top of the title
            enc.stdin.write((out * 255).clip(0, 255).astype(np.uint8).tobytes())
    finally:
        enc.stdin.close()
        dec.stdout.close()
        dec.wait()
        if enc.wait() != 0:
            raise RuntimeError("title render failed")
