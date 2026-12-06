"""Google Photos via the Picker API: the user picks photos/videos in Google Photos, Cutroom downloads just those.

Setup (once): create an OAuth client of type "Desktop app" in Google Cloud, enable the "Google Photos Picker API",
download the client JSON and save it as google_client.json next to run.bat (or set CUTROOM_GOOGLE_CLIENT).
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import subprocess
import time
import urllib.parse
from pathlib import Path

import httpx

SCOPE = "https://www.googleapis.com/auth/photospicker.mediaitems.readonly"
AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
PICKER = "https://photospicker.googleapis.com/v1"
ROOT = Path(__file__).resolve().parent.parent


def client_file() -> Path:
    return Path(os.environ.get("CUTROOM_GOOGLE_CLIENT", ROOT / "google_client.json"))


def _client() -> dict:
    data = json.loads(client_file().read_text())
    return data.get("installed") or data.get("web") or data


class GooglePhotos:
    def __init__(self, media: Path, port: int):
        self.token_path = media / "google_token.json"
        self.redirect = f"http://127.0.0.1:{port}/api/google/callback"
        self._pending: dict[str, str] = {}   # state -> PKCE verifier

    # ---- auth ----
    def configured(self) -> bool:
        return client_file().exists()

    def connected(self) -> bool:
        return self.token_path.exists()

    def auth_url(self) -> str:
        c = _client()
        verifier = secrets.token_urlsafe(64)
        state = secrets.token_urlsafe(16)
        self._pending[state] = verifier
        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
        return AUTH_URL + "?" + urllib.parse.urlencode({
            "client_id": c["client_id"], "redirect_uri": self.redirect, "response_type": "code",
            "scope": SCOPE, "access_type": "offline", "prompt": "consent", "state": state,
            "code_challenge": challenge, "code_challenge_method": "S256"})

    def finish(self, code: str, state: str) -> None:
        verifier = self._pending.pop(state, None)
        if not verifier:
            raise ValueError("Sign-in expired, try Connect again")
        c = _client()
        r = httpx.post(TOKEN_URL, data={
            "code": code, "client_id": c["client_id"], "client_secret": c.get("client_secret", ""),
            "redirect_uri": self.redirect, "grant_type": "authorization_code", "code_verifier": verifier}, timeout=30)
        r.raise_for_status()
        tok = r.json()
        tok["expires_at"] = time.time() + tok.get("expires_in", 3600) - 60
        self.token_path.write_text(json.dumps(tok))

    def disconnect(self) -> None:
        self.token_path.unlink(missing_ok=True)

    def _token(self) -> str:
        tok = json.loads(self.token_path.read_text())
        if time.time() > tok.get("expires_at", 0):
            c = _client()
            r = httpx.post(TOKEN_URL, data={
                "client_id": c["client_id"], "client_secret": c.get("client_secret", ""),
                "refresh_token": tok["refresh_token"], "grant_type": "refresh_token"}, timeout=30)
            if r.status_code in (400, 401):
                self.disconnect()
                raise PermissionError("Google sign-in expired; connect again")
            r.raise_for_status()
            new = r.json()
            tok.update(access_token=new["access_token"], expires_at=time.time() + new.get("expires_in", 3600) - 60)
            self.token_path.write_text(json.dumps(tok))
        return tok["access_token"]

    def _h(self) -> dict:
        return {"Authorization": f"Bearer {self._token()}"}

    # ---- picker ----
    def new_session(self) -> dict:
        r = httpx.post(f"{PICKER}/sessions", headers=self._h(), json={}, timeout=30)
        r.raise_for_status()
        s = r.json()
        return {"id": s["id"], "pickerUri": s["pickerUri"].rstrip("/") + "/autoclose"}

    def session_ready(self, sid: str) -> bool:
        r = httpx.get(f"{PICKER}/sessions/{sid}", headers=self._h(), timeout=30)
        r.raise_for_status()
        return bool(r.json().get("mediaItemsSet"))

    def picked(self, sid: str) -> list[dict]:
        items, page = [], None
        while True:
            params = {"sessionId": sid, "pageSize": 100} | ({"pageToken": page} if page else {})
            r = httpx.get(f"{PICKER}/mediaItems", headers=self._h(), params=params, timeout=30)
            r.raise_for_status()
            data = r.json()
            items += data.get("mediaItems", [])
            page = data.get("nextPageToken")
            if not page:
                return items

    def delete_session(self, sid: str) -> None:
        try:
            httpx.delete(f"{PICKER}/sessions/{sid}", headers=self._h(), timeout=30)
        except Exception:
            pass

    def download(self, item: dict, dst_dir: Path, index: int, log=print) -> Path | None:
        """Videos download as MP4. Photos become 3-second clips with a slow zoom so both styles can use them."""
        mf = item.get("mediaFile", {})
        base, mime = mf.get("baseUrl"), mf.get("mimeType", "")
        if not base:
            return None
        is_video = mime.startswith("video/") or item.get("type") == "VIDEO"
        if is_video:
            status = (mf.get("mediaFileMetadata", {}).get("videoMetadata", {}) or {}).get("processingStatus")
            if status and status != "READY":
                log(f"Skipped a video Google is still processing ({status})")
                return None
        url = base + ("=dv" if is_video else "=d")
        stem = f"{index:02d}_gphotos_{item.get('id', 'item')[-8:]}"
        raw = dst_dir / (stem + (".mp4" if is_video else ".img"))
        with httpx.stream("GET", url, headers=self._h(), timeout=120, follow_redirects=True) as r:
            r.raise_for_status()
            with raw.open("wb") as out:
                for chunk in r.iter_bytes(1 << 20):
                    out.write(chunk)
        if is_video:
            return raw
        clip = dst_dir / (stem + ".mp4")
        photo_to_clip(raw, clip)
        return clip  # the original stays next to the clip (same name, .img) for sharper 2K/4K renders


def photo_to_clip(raw: Path, clip: Path, width: int = 1080) -> None:
    """A still photo becomes a 3-second vertical clip with a slow zoom, so both edit styles can use it."""
    fixed = to_readable(raw, raw.with_name(raw.stem + ".fixed.jpg"))
    if fixed != raw:
        fixed.replace(raw)  # keep the upright, readable version as the original
    w, h = width, width * 16 // 9
    big = f"{w * 3 // 2}:{h * 3 // 2}"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-loop", "1", "-i", str(raw), "-t", "3",
                    "-vf", f"scale={big}:force_original_aspect_ratio=increase,crop={big},zoompan=z='min(zoom+0.0012,1.12)':d=90:x='iw/2-(iw/zoom/2)':"
                           f"y='ih/2-(ih/zoom/2)':s={w}x{h}:fps=30,format=yuv420p",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", str(clip)], check=True)


def to_readable(src: Path, tmp: Path) -> Path:
    """Returns a JPEG FFmpeg can read the right way up: iPhone photos are often HEIC, and many phone JPEGs
    are stored sideways with a rotation tag. Other files come back unchanged."""
    try:
        from PIL import Image, ImageOps
        try:
            import pillow_heif
            pillow_heif.register_heif_opener()
        except Exception:
            pass
        with Image.open(src) as im:
            heic = (im.format or "").upper() in ("HEIF", "HEIC", "AVIF")
            if not heic and im.getexif().get(0x0112, 1) in (1, None):
                return src
            ImageOps.exif_transpose(im).convert("RGB").save(tmp, quality=95)
            return tmp
    except Exception:
        return src
