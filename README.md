# Cutroom

A personal AI video editor. Drop in clips, let it auto-edit, tweak, then export a version for TikTok, Instagram and X with a post caption for each.

## Run it

1. Install FFmpeg and Python 3.10+ (macOS: `brew install ffmpeg python`).
2. Optional, for AI post captions: `export ANTHROPIC_API_KEY=...`
3. `./run.sh`, then open http://localhost:8765

The first auto-edit with captions on downloads the Whisper model you picked (`small` is about 500 MB).

## What the auto-edit does

- **Trims** the head and tail of each clip (sliders).
- **Cuts silences** longer than your threshold, keeping a little breathing room (FFmpeg `silencedetect`).
- **Reframes to 9:16** at 1080x1920, with a left-to-right framing slider.
- **Joins** clips in the order you set.
- **Captions**: local Whisper (faster-whisper) transcribes and burns short, bold lines into the video. Edit the text or timing, then re-render without re-cutting.
- **Loudness**: normalized to -14 LUFS (adjustable).
- **Exports** per platform with duration caps (TikTok 600s, Reels 180s, X 140s; edit `PLATFORMS` in `app/pipeline.py`).
- **Post captions**: Claude Haiku writes one per platform from the transcript plus your notes. Edit, or hit "Rewrite with AI". Change the model with `CUTROOM_CAPTION_MODEL`.

## Files and privacy

Everything stays in one folder: `./media` (or set `CUTROOM_MEDIA=/path/to/folder`). The server only listens on localhost and only reads or writes inside that folder. Nothing is posted anywhere.

## Not built yet

- Auto-posting (planned via Buffer).
- Face or subject tracking for reframing (the framing slider covers it for now).
- Learning your style from your edits.
