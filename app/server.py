"""Cutroom local server. All files live under one media folder (CUTROOM_MEDIA, default ./media)."""
from __future__ import annotations

import asyncio
import json
import shutil
import time
import os
import re
import subprocess
import threading
import traceback
import uuid
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import fx, montage, pipeline, updater
from .google_photos import GooglePhotos, photo_to_clip
from .icloud import ICloud, to_readable
from .captions import suggest_titles, write_captions

MEDIA = Path(os.environ.get("CUTROOM_MEDIA", "media")).resolve()
MEDIA.mkdir(parents=True, exist_ok=True)
ALLOWED = {".mp4", ".mov", ".m4v", ".webm", ".mkv"}
IMAGES = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}  # noqa
AUDIO = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg"} | ALLOWED

app = FastAPI(title="Cutroom")
GP = GooglePhotos(MEDIA, int(os.environ.get("PORT", "8790")))
IC = ICloud(MEDIA)
_lock = threading.Lock()


def proj_dir(pid: str) -> Path:
    if not re.fullmatch(r"[a-f0-9]{12}", pid):
        raise HTTPException(404, "No such project")
    d = (MEDIA / pid).resolve()
    if d.parent != MEDIA or not d.exists():
        raise HTTPException(404, "No such project")
    return d


def load(d: Path) -> dict:
    return json.loads((d / "state.json").read_text())


def save(d: Path, st: dict) -> None:
    with _lock:
        tmp = d / "state.json.tmp"
        tmp.write_text(json.dumps(st, indent=2))
        tmp.replace(d / "state.json")


def next_index(d: Path) -> int:
    """Next free NN_ prefix in uploads (counting clips would reuse a number after a delete and overwrite a file)."""
    nums = [int(m.group(1)) for f in (d / "uploads").iterdir() if (m := re.match(r"(\d+)_", f.name))]
    return max(nums, default=-1) + 1


def clip_path(d: Path, st: dict, name: str) -> Path:
    if name not in st["clips"]:
        raise HTTPException(404, "No such clip")
    f = (d / "uploads" / name).resolve()
    if f.parent != (d / "uploads").resolve():
        raise HTTPException(404, "No such clip")
    return f


def _reset_stale_jobs() -> None:
    """Jobs run in threads, so none survive a restart. A project still marked running was cut off; free it."""
    for f in MEDIA.glob("*/state.json"):
        try:
            st = json.loads(f.read_text())
            if st.get("status") == "running":
                st["status"] = "idle"
                st.setdefault("log", []).append("Stopped when Cutroom was closed. Run it again if needed.")
                save(f.parent, st)
        except Exception:
            pass


_reset_stale_jobs()
_inflight = [0]  # requests being handled right now (an upload in progress keeps updates waiting)


def _busy() -> bool:
    if _inflight[0] > 0:
        return True
    for f in MEDIA.glob("*/state.json"):
        try:
            if json.loads(f.read_text()).get("status") == "running":
                return True
        except Exception:
            pass
    return False


updater.start(MEDIA, _busy)


@app.post("/api/projects")
def create_project():
    pid = uuid.uuid4().hex[:12]
    d = MEDIA / pid
    for sub in ("uploads", "work", "exports", "music"):
        (d / sub).mkdir(parents=True)
    st = {"id": pid, "clips": [], "status": "idle", "log": [], "settings": asdict(pipeline.EditSettings()),
          "notes": "", "captions": {}, "exports": {}, "summary": [],
          "style": "talking", "music": None, "titles": [], "montage": asdict(montage.MontageSettings())}
    save(d, st)
    return st


@app.get("/api/projects")
def list_projects():
    """Every project, newest first, for the Projects menu."""
    out = []
    for f in MEDIA.glob("*/state.json"):
        try:
            st = json.loads(f.read_text())
        except Exception:
            continue
        if not re.fullmatch(r"[a-f0-9]{12}", st.get("id", "")):
            continue
        out.append({"id": st["id"], "name": st.get("name") or "Untitled project", "clips": len(st.get("clips", [])),
                    "songs": len(st.get("songs", [])), "status": st.get("status"), "saved": st.get("saved_at") or f.stat().st_mtime,
                    "cover": st["clips"][0] if st.get("clips") else None})
    return sorted(out, key=lambda x: -x["saved"])


class Draft(BaseModel):
    name: str | None = None
    settings: dict | None = None
    montage: dict | None = None
    style: str | None = None
    notes: str | None = None
    titles: list[dict] | None = None
    captions: dict | None = None
    srt: str | None = None


@app.put("/api/projects/{pid}/draft")
def save_draft(pid: str, body: Draft):
    """Saves the current settings without rendering, so nothing is lost on refresh or when switching projects."""
    d = proj_dir(pid)
    st = load(d)
    if body.name is not None:
        st["name"] = body.name.strip()[:80] or "Untitled project"
    if body.settings is not None:
        st["settings"] = asdict(pipeline.EditSettings(**{**st["settings"], **{k: v for k, v in body.settings.items()
                                                                              if k in pipeline.EditSettings.__dataclass_fields__}}))
    if body.montage is not None:
        st["montage"] = asdict(montage.MontageSettings(**{**st.get("montage", {}), **{k: v for k, v in body.montage.items()
                                                                                      if k in montage.MontageSettings.__dataclass_fields__}}))
    for k in ("style", "notes", "titles", "captions"):
        if getattr(body, k) is not None:
            st[k] = getattr(body, k)
    if body.srt is not None and st["status"] != "running":
        (d / "work" / "captions.srt").write_text(body.srt)
    st["saved_at"] = time.time()
    save(d, st)
    return {"saved_at": st["saved_at"]}


@app.post("/api/projects/{pid}/draft-beacon")
def save_draft_beacon(pid: str, body: Draft):
    """Same as PUT /draft; browsers send this when the tab closes with unsaved changes."""
    return save_draft(pid, body)


@app.get("/api/projects/{pid}")
def get_project(pid: str):
    d = proj_dir(pid)
    st = load(d)
    if "songs" not in st or "playlist" not in st or any("duration" not in x for x in st["songs"]):
        songs(d, st)
        save(d, st)
    srt = d / "work" / "captions.srt"
    st["srt"] = srt.read_text() if srt.exists() else ""
    return st


def _photo_clip(raw: Path, clip: Path, ext: str) -> None:
    """Photo file -> 3 s zoom clip. HEIC (iPhone) photos and sideways-tagged JPEGs are fixed up first."""
    fixed = to_readable(raw, raw.with_name(raw.stem + ".fixed.jpg"))
    if fixed != raw:
        fixed.replace(raw)  # keep the readable, upright version as the original
    photo_to_clip(raw, clip)


@app.get("/api/icloud")
def icloud_status():
    r = IC.root()
    return {"found": bool(r), "folder": str(r) if r else ""}


@app.post("/api/icloud/folder")
def icloud_folder(body: dict):
    try:
        return {"found": True, "folder": str(IC.set_folder(str(body.get("folder", ""))))}
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/api/icloud/items")
def icloud_items():
    return {"items": IC.items()}


@app.get("/api/icloud/thumb")
def icloud_thumb(rel: str):
    try:
        return FileResponse(IC.thumb(rel), media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"})
    except FileNotFoundError as e:
        raise HTTPException(404, str(e))


class ICloudImport(BaseModel):
    files: list[str]


def _icloud_job(d: Path, files: list[str]) -> None:
    added, skipped = 0, []

    def update(fn) -> None:  # re-read state each time: the page saves settings while this runs
        st = load(d); fn(st); save(d, st)

    try:
        for n, rel in enumerate(files, 1):
            src = IC.path(rel)
            ext = src.suffix.lower()
            is_photo = ext in IMAGES
            safe = re.sub(r"[^A-Za-z0-9._-]", "_", src.stem)[:50]
            dst = d / "uploads" / f"{next_index(d):02d}_icloud_{safe}{'.img' if is_photo else ext}"
            shutil.copyfile(src, dst)
            if is_photo:
                clip = dst.with_suffix(".mp4")
                try:
                    _photo_clip(dst, clip, ext)
                except Exception:
                    clip.unlink(missing_ok=True); dst.unlink(missing_ok=True)
                    skipped.append(src.name)
                    continue
                dst = clip
            added += 1

            def add(st, name=dst.name, photo=is_photo, n=n):
                st["clips"].append(name)
                st.setdefault("meta", {})[name] = {"kind": "photo" if photo else "video"}
                st["import_progress"] = {"done": n, "total": len(files)}
            update(add)
        msg = f"Added {added} item{'s' if added != 1 else ''} from iCloud Photos" + (f"; couldn't read {', '.join(skipped[:5])}" if skipped else "")
    except Exception as e:
        traceback.print_exc()
        msg = f"iCloud import stopped: {e}"

    def finish(st):
        st["status"] = "idle"; st.pop("import_progress", None); st.setdefault("log", []).append(msg)
    update(finish)


@app.post("/api/projects/{pid}/icloud/import")
def icloud_import(pid: str, body: ICloudImport):
    d = proj_dir(pid)
    st = load(d)
    if st["status"] == "running":
        raise HTTPException(409, "Wait for the current job to finish")
    if not body.files:
        raise HTTPException(400, "Pick at least one photo or video")
    for rel in body.files:
        try:
            IC.path(rel)
        except FileNotFoundError:
            raise HTTPException(400, f"Not in the iCloud Photos folder: {rel}")
    st.update(status="running", import_progress={"done": 0, "total": len(body.files)})
    save(d, st)
    threading.Thread(target=_icloud_job, args=(d, body.files), daemon=True).start()
    return st


@app.post("/api/projects/{pid}/clips")
async def upload(pid: str, files: list[UploadFile]):
    d = proj_dir(pid)
    st = load(d)
    for f in files:
        name = Path(f.filename or "clip.mp4").name
        ext = Path(name).suffix.lower()
        if ext not in ALLOWED | IMAGES:
            raise HTTPException(400, f"Unsupported file type: {ext}")
        is_photo = ext in IMAGES
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", Path(name).stem)[:60]
        dst = d / "uploads" / f"{next_index(d):02d}_{safe}{'.img' if is_photo else ext}"
        with dst.open("wb") as out:
            while chunk := await f.read(1 << 20):
                out.write(chunk)
        if is_photo:  # photos become 3 s zoom clips, same as Google Photos imports
            clip = dst.with_suffix(".mp4")
            try:
                await asyncio.to_thread(_photo_clip, dst, clip, ext)
            except Exception:
                clip.unlink(missing_ok=True)
                dst.unlink(missing_ok=True)
                raise HTTPException(400, f"Couldn't read the photo {name}")
            dst = clip  # the original stays as .img for sharper 2K/4K renders
        st["clips"].append(dst.name)
        st.setdefault("meta", {})[dst.name] = {"kind": "photo" if is_photo else "video"}
    save(d, st)
    return st


def songs(d: Path, st: dict) -> list[dict]:
    """The project's song list. Older projects kept one song in st["music"]; fold it in."""
    lst = st.setdefault("songs", [])
    if st.get("music") and not any(x["name"] == st["music"] for x in lst) and (d / "music" / st["music"]).exists():
        lst.append({"name": st["music"], "title": st["music"]})
    if "playlist" not in st:
        st["playlist"] = [st["music"]] if st.get("music") else []
    for x in lst:
        if "duration" not in x:
            try:
                x["duration"] = round(pipeline.probe(d / "music" / x["name"])["duration"], 1)
            except Exception:
                x["duration"] = 0
    return lst


def song_path(d: Path, st: dict, name: str) -> Path:
    if not any(x["name"] == name for x in songs(d, st)):
        raise HTTPException(404, "No such song")
    f = (d / "music" / name).resolve()
    if f.parent != (d / "music").resolve():
        raise HTTPException(404, "No such song")
    return f


@app.post("/api/projects/{pid}/music")
async def upload_music(pid: str, file: UploadFile):
    """Adds a song to the project's music list and makes it the one the montage uses."""
    d = proj_dir(pid)
    st = load(d)
    lst = songs(d, st)
    title = Path(file.filename or "song.mp3").name
    ext = Path(title).suffix.lower()
    if ext not in AUDIO:
        raise HTTPException(400, f"Unsupported audio type: {ext}")
    (d / "music").mkdir(exist_ok=True)
    nums = [int(m.group(1)) for f in (d / "music").iterdir() if (m := re.match(r"(\d+)_", f.name))]
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", Path(title).stem)[:60]
    dst = d / "music" / f"{max(nums, default=-1) + 1:02d}_{safe}{ext}"
    with dst.open("wb") as out:
        while chunk := await file.read(1 << 20):
            out.write(chunk)
    try:
        dur = round(pipeline.probe(dst)["duration"], 1)
    except Exception:
        dst.unlink(missing_ok=True)
        raise HTTPException(400, f"Couldn't read {title} as audio")
    lst.append({"name": dst.name, "title": Path(title).stem, "duration": dur})
    st["playlist"].append(dst.name)  # new songs join the montage, after the ones already picked
    st["music"] = st["playlist"][0]
    save(d, st)
    return st


class Playlist(BaseModel):
    playlist: list[str]


@app.put("/api/projects/{pid}/music")
def set_playlist(pid: str, body: Playlist):
    """The songs the montage plays, in order."""
    d = proj_dir(pid)
    st = load(d)
    for n in body.playlist:
        song_path(d, st, n)
    st["playlist"] = list(dict.fromkeys(body.playlist))
    st["music"] = st["playlist"][0] if st["playlist"] else None
    save(d, st)
    return st


@app.delete("/api/projects/{pid}/music/{name}")
def remove_song(pid: str, name: str):
    """Removes a song from this project and deletes Cutroom's copy."""
    d = proj_dir(pid)
    st = load(d)
    if st["status"] == "running":
        raise HTTPException(409, "Wait for the current job to finish")
    f = song_path(d, st, name)
    st["songs"] = [x for x in st["songs"] if x["name"] != name]
    st["playlist"] = [n for n in st.get("playlist", []) if n != name]
    st["music"] = st["playlist"][0] if st["playlist"] else None
    save(d, st)
    f.unlink(missing_ok=True)
    return st


class Skip(BaseModel):
    skip: list[str]


@app.put("/api/projects/{pid}/skip")
def set_skip(pid: str, body: Skip):
    """Clips and photos left out of the montage (unticked in the library)."""
    d = proj_dir(pid)
    st = load(d)
    st["skip"] = [n for n in body.skip if n in st["clips"]]
    save(d, st)
    return st


class ClipOrder(BaseModel):
    clips: list[str]


@app.put("/api/projects/{pid}/clips")
def reorder(pid: str, body: ClipOrder):
    d = proj_dir(pid)
    st = load(d)
    if sorted(body.clips) != sorted(st["clips"]):
        raise HTTPException(400, "Order must contain the same clips")
    st["clips"] = body.clips
    save(d, st)
    return st


# ---- Library: thumbnails, details, remove ----
@app.get("/api/projects/{pid}/library")
def library(pid: str):
    d = proj_dir(pid)
    st = load(d)
    meta, changed = st.setdefault("meta", {}), False
    items = []
    for name in st["clips"]:
        m = meta.get(name) or {}
        if "duration" not in m or "w" not in m:
            try:
                f = d / "uploads" / name
                info = pipeline.probe(f)
                m["duration"] = round(info["duration"], 2)
                m["w"], m["h"] = info["width"], info["height"]
                raw = f.with_suffix(".img")
                if raw.exists():  # a photo's original is sharper than its 1080p clip
                    try:
                        ri = pipeline.probe(raw)
                        m["w"], m["h"] = ri["width"] or m["w"], ri["height"] or m["h"]
                    except Exception:
                        pass
                if "kind" not in m:  # photos imported before kinds were recorded: 3 s silent zoom clips
                    photo = "_gphotos_" in name and not info["has_audio"] and abs(info["duration"] - 3) < 0.05
                    m["kind"] = "photo" if photo else "video"
            except Exception:
                m["duration"] = 0
            meta[name], changed = m, True
        items.append({"name": name, "kind": m.get("kind", "video"), "duration": m["duration"],
                      "width": pipeline.source_width(m.get("w"), m.get("h"))})
    if changed:
        save(d, st)
    return {"items": items}


@app.get("/api/projects/{pid}/thumb/{name}")
def thumb(pid: str, name: str):
    d = proj_dir(pid)
    src = clip_path(d, load(d), name)
    tdir = d / "work" / "thumbs"
    tdir.mkdir(parents=True, exist_ok=True)
    out = tdir / (name + ".jpg")
    if not out.exists():
        tmp = tdir / f"{name}.{uuid.uuid4().hex[:6]}.jpg"
        for ss in ("1", "0"):  # 1s in skips black first frames; very short clips fall back to the start
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", ss, "-i", str(src), "-frames:v", "1",
                            "-vf", "scale=320:320:force_original_aspect_ratio=increase,crop=320:320", str(tmp)])
            if tmp.exists() and tmp.stat().st_size:
                tmp.replace(out)
                break
    if not out.exists():
        raise HTTPException(404, "No thumbnail")
    return FileResponse(out, media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"})


@app.delete("/api/projects/{pid}/clips/{name}")
def remove_clip(pid: str, name: str):
    """Removes a clip or photo from this project and deletes its local copy. Never touches Google Photos."""
    d = proj_dir(pid)
    st = load(d)
    if st["status"] == "running":
        raise HTTPException(409, "Wait for the current job to finish")
    f = clip_path(d, st, name)
    st["clips"].remove(name)
    st.get("meta", {}).pop(name, None)
    save(d, st)
    for p in (f, f.with_suffix(".img"), d / "work" / "thumbs" / (name + ".jpg")):
        p.unlink(missing_ok=True)
    return st


@app.delete("/api/projects/{pid}/photos")
def remove_photos(pid: str):
    """Removes every photo from this project (local copies only). Videos stay. Never touches Google Photos."""
    library(pid)  # makes sure every clip has a recorded kind
    d = proj_dir(pid)
    st = load(d)
    if st["status"] == "running":
        raise HTTPException(409, "Wait for the current job to finish")
    meta = st.get("meta", {})
    photos = [n for n in st["clips"] if meta.get(n, {}).get("kind") == "photo"]
    for name in photos:
        f = clip_path(d, st, name)
        for p in (f, f.with_suffix(".img"), d / "work" / "thumbs" / (name + ".jpg")):
            p.unlink(missing_ok=True)
        meta.pop(name, None)
    st["clips"] = [n for n in st["clips"] if n not in photos]
    save(d, st)
    return st


class RunBody(BaseModel):
    settings: dict = {}
    notes: str = ""
    stage: str = "full"          # "full" = re-cut everything; "export" = re-render from edited captions
    srt: str | None = None       # edited captions (export stage)
    style: str = "talking"       # "talking" = silence-cut edit; "montage" = beat-synced montage
    montage: dict = {}
    titles: list[dict] | None = None   # big titles behind the subject


def _log(d: Path, st: dict, msg: str) -> None:
    st["log"].append(msg)
    save(d, st)


def _render_width(d: Path, st: dict, s, names: list[str]) -> int:
    """Picks the output size and says in the log when sources will be stretched up to it."""
    library(d.name)  # records each clip's resolution
    meta = load(d).get("meta", {})
    st["meta"] = meta
    widths = [pipeline.source_width(meta.get(n, {}).get("w"), meta.get(n, {}).get("h")) for n in names]
    width = pipeline.resolve_width(s.quality, widths)
    w, h = pipeline.size(width)
    low = sum(1 for x in widths if x < width * 0.9)
    _log(d, st, f"Rendering at {pipeline.QUALITIES[str(width)]} ({w}x{h})"
                + (f"; {low} of {len(widths)} items are lower-res and get upscaled (a bit softer)" if low else ""))
    return width


def _job(d: Path, body: RunBody) -> None:
    st = load(d)
    try:
        s = pipeline.EditSettings(**{**st["settings"], **body.settings})
        st.update(settings=asdict(s), notes=body.notes, status="running", log=[], exports={})
        save(d, st)
        work, master, srt = d / "work", d / "work" / "master.mp4", d / "work" / "captions.srt"
        st["style"] = body.style
        if body.style == "montage" and (body.stage == "full" or not master.exists()):
            if not st["clips"]:
                raise RuntimeError("Upload at least one clip first")
            playlist = [n for n in (st.get("playlist") or ([st["music"]] if st.get("music") else []))
                        if (d / "music" / n).exists()]
            if not playlist:
                raise RuntimeError("Add a song for the montage first")
            ms = montage.MontageSettings(**{**st.get("montage", {}), **body.montage})
            st["montage"] = asdict(ms)
            _log(d, st, "Finding the beat and picking shots")
            skip, meta = set(st.get("skip", [])), st.get("meta", {})
            use = [c for c in st["clips"] if c not in skip]
            if not use:
                raise RuntimeError("Tick at least one clip or photo in the library")
            width = _render_width(d, st, s, use)
            ms = replace(ms, width=width)
            paths, photos = [], set()
            for c in use:
                p = d / "uploads" / c
                if meta.get(c, {}).get("kind") == "photo":
                    raw = p.with_suffix(".img")
                    if width > 1080 and raw.exists():  # rebuild the zoom clip from the original at this size
                        hi = work / f"photos_{width}" / c
                        if not hi.exists():
                            hi.parent.mkdir(parents=True, exist_ok=True)
                            photo_to_clip(raw, hi, width)
                        p = hi
                    photos.add(p)
                paths.append(p)
            info = montage.make_montage(paths, [d / "music" / n for n in playlist],
                                        master, work, ms, photos=photos, log=lambda m: _log(d, st, m))
            st["timeline"] = info["timeline"]
            st["summary"] = [{"source": "00_montage", "original": info["seconds"], "kept": info["seconds"],
                              "cuts": info["shots"], "bpm": info["bpm"]}]
            srt.write_text("")
            st["transcript"] = ""
            _log(d, st, f"Montage: {info['shots']} shots at {info['bpm']} BPM, {info['seconds']}s"
                        + (f", {info['songs']} songs" if info["songs"] > 1 else ""))
            _log(d, st, "Writing platform captions")
            st["captions"] = write_captions("", body.notes)
        elif body.style != "montage" and (body.stage == "full" or not master.exists()):
            st["timeline"] = None
            if not st["clips"]:
                raise RuntimeError("Upload at least one clip first")
            parts, summary = [], []
            width = _render_width(d, st, s, st["clips"])
            for i, name in enumerate(st["clips"]):
                _log(d, st, f"Cutting silence and reframing {name}")
                part = work / f"part_{i:02d}.mp4"
                summary.append(pipeline.cut_and_reframe(d / "uploads" / name, part, s, width))
                parts.append(part)
            st["summary"] = summary
            _log(d, st, "Joining clips")
            pipeline.concat(parts, master)
            transcript = ""
            if s.captions:
                _log(d, st, f"Transcribing with Whisper ({s.whisper_model})")
                try:
                    transcript = pipeline.transcribe(master, srt, s.whisper_model)
                except Exception as e:  # model download or decode failure shouldn't kill the edit
                    _log(d, st, f"Captions skipped: {e}")
                    srt.write_text("")
            else:
                srt.write_text("")
            st["transcript"] = transcript
            _log(d, st, "Writing platform captions")
            st["captions"] = write_captions(transcript, body.notes)
        elif body.srt is not None:
            srt.write_text(body.srt)
        if body.titles is not None:
            st["titles"] = body.titles
        final = master
        if [t for t in st.get("titles", []) if str(t.get("text", "")).strip()]:
            _log(d, st, "Placing titles behind you")
            try:
                fx.apply_titles(master, work / "master_titled.mp4", st["titles"], log=lambda m: _log(d, st, m))
                final = work / "master_titled.mp4"
            except Exception as e:
                _log(d, st, f"Titles skipped: {e}")
        for plat in s.platforms:
            if plat not in pipeline.PLATFORMS:
                continue
            _log(d, st, f"Exporting {pipeline.PLATFORMS[plat]['label']}")
            out = d / "exports" / f"{plat}.mp4"
            pipeline.export(final, srt if (s.captions and body.style != "montage") else None, out, plat, s)
            st["exports"][plat] = out.name
        st["status"] = "done"
        _log(d, st, "Done")
    except Exception as e:  # surface any failure in the UI
        traceback.print_exc()
        st["status"] = "error"
        _log(d, st, f"Error: {e}")


@app.post("/api/projects/{pid}/run")
def run_job(pid: str, body: RunBody):
    d = proj_dir(pid)
    if load(d)["status"] == "running":
        raise HTTPException(409, "Already running")
    threading.Thread(target=_job, args=(d, body), daemon=True).start()
    return {"ok": True}


class CaptionEdit(BaseModel):
    captions: dict


@app.put("/api/projects/{pid}/captions")
def edit_captions(pid: str, body: CaptionEdit):
    d = proj_dir(pid)
    st = load(d)
    st["captions"] = {k: str(v) for k, v in body.captions.items() if k in pipeline.PLATFORMS}
    save(d, st)
    return st


@app.post("/api/projects/{pid}/captions/regenerate")
def regen(pid: str):
    d = proj_dir(pid)
    st = load(d)
    st["captions"] = write_captions(st.get("transcript", ""), st.get("notes", ""))
    save(d, st)
    return st


@app.post("/api/projects/{pid}/titles/suggest")
def titles_suggest(pid: str):
    d = proj_dir(pid)
    st = load(d)
    srt = d / "work" / "captions.srt"
    master = d / "work" / "master.mp4"
    dur = pipeline.probe(master)["duration"] if master.exists() else 15.0
    return {"titles": suggest_titles(srt.read_text() if srt.exists() else "", st.get("notes", ""), dur)}


@app.get("/api/projects/{pid}/file/{kind}/{name}")
def get_file(pid: str, kind: str, name: str):
    d = proj_dir(pid)
    if kind not in ("uploads", "exports", "work", "music"):
        raise HTTPException(404)
    f = (d / kind / name).resolve()
    if f.parent != (d / kind).resolve() or not f.is_file():
        raise HTTPException(404)
    return FileResponse(f)


# ---- Google Photos (Picker API: the user chooses items; Cutroom never sees the rest of the library) ----
@app.get("/api/google/status")
def google_status():
    return {"configured": GP.configured(), "connected": GP.connected()}


@app.get("/api/google/connect")
def google_connect():
    if not GP.configured():
        raise HTTPException(400, "Add google_client.json first (see README)")
    return RedirectResponse(GP.auth_url())


@app.get("/api/google/callback")
def google_callback(code: str = "", state: str = "", error: str = ""):
    if error:
        return HTMLResponse(f"<p>Google sign-in cancelled ({error}). You can close this tab.</p>")
    try:
        GP.finish(code, state)
    except Exception as e:
        return HTMLResponse(f"<p>Sign-in failed: {e}</p>", status_code=400)
    return RedirectResponse(f"http://localhost:{os.environ.get('PORT', '8790')}/?google=connected")


@app.post("/api/google/disconnect")
def google_disconnect():
    GP.disconnect()
    return {"connected": False}


@app.post("/api/projects/{pid}/google/session")
def google_session(pid: str):
    proj_dir(pid)
    try:
        return GP.new_session()
    except PermissionError as e:
        raise HTTPException(401, str(e))


def _gp_import(d: Path, sid: str) -> None:
    st = load(d)
    try:
        items = GP.picked(sid)
        _log(d, st, f"Importing {len(items)} item(s) from Google Photos")
        for it in items:
            st = load(d)
            f = GP.download(it, d / "uploads", next_index(d), log=lambda m: _log(d, st, m))
            if f:
                st["clips"].append(f.name)
                mime = it.get("mediaFile", {}).get("mimeType", "")
                is_photo = not (mime.startswith("video/") or it.get("type") == "VIDEO")
                st.setdefault("meta", {})[f.name] = {"kind": "photo" if is_photo else "video"}
                _log(d, st, f"Added {f.name[3:]}")
        st = load(d)
        st["status"] = "idle"
        _log(d, st, "Google Photos import done")
    except Exception as e:
        st = load(d)
        st["status"] = "idle"
        _log(d, st, f"Google Photos import failed: {e}")
    finally:
        GP.delete_session(sid)


@app.get("/api/projects/{pid}/google/session/{sid}")
def google_poll(pid: str, sid: str):
    d = proj_dir(pid)
    if not re.fullmatch(r"[A-Za-z0-9_-]{4,200}", sid):
        raise HTTPException(400, "Bad session")
    if not GP.session_ready(sid):
        return {"ready": False}
    st = load(d)
    if st["status"] == "running":
        raise HTTPException(409, "Busy")
    st["status"] = "running"
    st["log"] = []
    save(d, st)
    threading.Thread(target=_gp_import, args=(d, sid), daemon=True).start()
    return {"ready": True}


def desktop() -> Path:
    """The user's Desktop (Windows often moves it into OneDrive)."""
    home = Path.home()
    for c in (Path(os.environ.get("OneDrive", home / "OneDrive")) / "Desktop", home / "Desktop"):
        if c.is_dir():
            return c
    (home / "Desktop").mkdir(exist_ok=True)
    return home / "Desktop"


@app.post("/api/projects/{pid}/save/{plat}")
def save_to_desktop(pid: str, plat: str):
    """Copies a finished export to the Desktop, never overwriting an earlier save."""
    d = proj_dir(pid)
    st = load(d)
    name = st.get("exports", {}).get(plat)
    if plat not in pipeline.PLATFORMS or not name or not (d / "exports" / name).is_file():
        raise HTTPException(404, "Export not found; run Auto-edit first")
    label = pipeline.PLATFORMS[plat]["label"]
    base = desktop() / f"Cutroom {label} {time.strftime('%Y-%m-%d %H%M')}"
    dst, n = base.with_suffix(".mp4"), 2
    while dst.exists():
        dst, n = base.parent / f"{base.name} ({n}).mp4", n + 1
    shutil.copy2(d / "exports" / name, dst)
    return {"path": str(dst)}


@app.get("/api/projects/{pid}/waveform/{name}")
def waveform(pid: str, name: str, start: float = 0.0, length: float = 0.0, rate: int = 20):
    """Loudness peaks of a song (0-100), `rate` values per second, for drawing its waveform."""
    d = proj_dir(pid)
    f = song_path(d, load(d), name)
    rate = max(1, min(rate, 50))
    cache = d / "work" / "waves" / f"{name}.{start:.2f}.{length:.2f}.{rate}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    sr = 8000
    cmd = ["ffmpeg", "-v", "error", "-ss", str(start), "-i", str(f)] + (["-t", str(length)] if length > 0 else []) + \
          ["-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    y = np.frombuffer(subprocess.run(cmd, capture_output=True).stdout, dtype=np.float32)
    step = sr // rate
    n = len(y) // step
    peaks = np.abs(y[:n * step]).reshape(n, step).max(axis=1) if n else np.zeros(0)
    top = float(np.percentile(peaks, 99)) if n else 1.0
    out = {"rate": rate, "peaks": [int(v) for v in np.clip(peaks / (top or 1) * 100, 0, 100)]}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out))
    return out


@app.get("/api/platforms")
def platforms():
    return pipeline.PLATFORMS


@app.get("/api/update")
def update_status():
    return {**updater.state, "enabled": updater.enabled()}


@app.middleware("http")
async def _fresh_page(request, call_next):
    """The page itself is never cached, so an update shows up on a normal refresh."""
    counted = request.url.path != "/api/update"
    _inflight[0] += counted
    try:
        resp = await call_next(request)
    finally:
        _inflight[0] -= counted
    if not request.url.path.startswith("/api/"):
        resp.headers["Cache-Control"] = "no-cache"
    return resp


app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="static")
