"""iCloud / Apple Photos import.

Apple has no public API for iCloud Photos, so Cutroom reads the folder that the iCloud for Windows app
(or the Photos app on a Mac) keeps in sync on this computer. Only files inside that folder are ever read.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

PHOTO_EXT = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp"}
VIDEO_EXT = {".mov", ".mp4", ".m4v"}


def _candidates() -> list[Path]:
    home = Path.home()
    pics = Path(os.environ.get("USERPROFILE", home)) / "Pictures"
    return [
        pics / "iCloud Photos" / "Photos",      # iCloud for Windows (current)
        pics / "iCloud Photos",
        home / "iCloudPhotos" / "Photos",       # older iCloud for Windows
        home / "iCloud Photos" / "Photos",
        home / "iCloudDrive",
        home / "Pictures" / "Photos Library.photoslibrary" / "originals",  # Mac Photos library
    ]


class ICloud:
    def __init__(self, media: Path):
        self.cfg = media / "icloud.json"
        self.thumbs = media / "_icloud_thumbs"

    def root(self) -> Path | None:
        try:
            p = Path(json.loads(self.cfg.read_text())["folder"])
            if p.is_dir():
                return p
        except Exception:
            pass
        return next((c for c in _candidates() if c.is_dir()), None)

    def set_folder(self, folder: str) -> Path:
        p = Path(folder.strip().strip('"')).expanduser()
        if not p.is_dir():
            raise ValueError("That folder doesn't exist on this computer")
        self.cfg.write_text(json.dumps({"folder": str(p)}))
        return p

    def items(self) -> list[dict]:
        r = self.root()
        if not r:
            return []
        out = []
        for f in r.rglob("*"):
            ext = f.suffix.lower()
            if f.is_file() and (ext in PHOTO_EXT or ext in VIDEO_EXT) and not f.name.startswith("."):
                try:
                    st = f.stat()
                except OSError:
                    continue
                if st.st_size == 0:  # a placeholder iCloud hasn't downloaded yet
                    continue
                out.append({"rel": f.relative_to(r).as_posix(), "name": f.name, "kind": "video" if ext in VIDEO_EXT else "photo",
                            "time": st.st_mtime, "size": st.st_size})
        out.sort(key=lambda x: -x["time"])
        return out

    def path(self, rel: str) -> Path:
        r = self.root()
        if not r:
            raise FileNotFoundError("No iCloud Photos folder found")
        f = (r / rel).resolve()
        if r.resolve() not in f.parents or not f.is_file():
            raise FileNotFoundError("Not in the iCloud Photos folder")
        return f

    def thumb(self, rel: str) -> Path:
        src = self.path(rel)
        self.thumbs.mkdir(parents=True, exist_ok=True)
        key = f"{abs(hash((str(src), src.stat().st_mtime))):x}.jpg"
        out = self.thumbs / key
        if not out.exists():
            if src.suffix.lower() in VIDEO_EXT:
                for ss in ("0.5", "0"):
                    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", ss, "-i", str(src), "-frames:v", "1",
                                    "-vf", "scale=240:240:force_original_aspect_ratio=increase,crop=240:240", str(out)], check=False)
                    if out.exists():
                        break
            else:
                try:
                    from PIL import Image, ImageOps
                    _heif()
                    with Image.open(src) as im:
                        im.draft("RGB", (480, 480))  # fast JPEG decode at reduced size
                        ImageOps.fit(ImageOps.exif_transpose(im).convert("RGB"), (240, 240)).save(out, quality=85)
                except Exception:
                    pass
        if not out.exists():
            raise FileNotFoundError("Couldn't make a preview")
        return out


def _heif() -> None:
    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
    except Exception:
        pass


def to_readable(src: Path, tmp: Path) -> Path:
    """Returns a JPEG FFmpeg can read the right way up: iPhone photos are often HEIC, and many phone JPEGs
    are stored sideways with a rotation tag. Other files come back unchanged."""
    try:
        from PIL import Image, ImageOps
        _heif()
        with Image.open(src) as im:
            heic = (im.format or "").upper() in ("HEIF", "HEIC", "AVIF") or src.suffix.lower() in {".heic", ".heif"}
            rotated = im.getexif().get(0x0112, 1) not in (1, None)
            if not heic and not rotated:
                return src
            ImageOps.exif_transpose(im).convert("RGB").save(tmp, quality=95)
            return tmp
    except Exception:
        return src  # let FFmpeg try
