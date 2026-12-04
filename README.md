# Cutroom

A personal AI video editor. Drop in clips, let it auto-edit, tweak, then export a version for TikTok, Instagram and X with a post caption for each.

## Run it

### Windows
1. Open PowerShell and install FFmpeg and Python:
   ```
   winget install Gyan.FFmpeg
   winget install Python.Python.3.12
   ```
   Close and reopen PowerShell afterwards so both are on your PATH.
2. Optional, for AI post captions: `setx ANTHROPIC_API_KEY "your-key"` (then reopen the window).
3. Unzip Cutroom and double-click `run.bat`. It sets itself up on first run and opens http://localhost:8790.

### Mac / Linux
1. `brew install ffmpeg python` (or your package manager).
2. Optional: `export ANTHROPIC_API_KEY=...`
3. `./run.sh`, then open http://localhost:8790

Port 8790 taken? Set `PORT` first (`set PORT=9000` on Windows, `PORT=9000 ./run.sh` elsewhere).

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

## Beat montage

Switch to **Beat montage**, add a song, and hit Auto-edit. Cutroom finds the beat, picks varied moments from your clips (using shot changes), cuts on every beat (or every 2 or 4), drops in strip, slide and zoom transitions, applies a look (Cinematic, Warm, Punchy, Black and white), and lays the song under it. **Shuffle shots** gives a different pick of moments.

## Big titles behind you

In **Tweak & export**, add a title (a word or two), its start and end time, and top, middle or low. Cutroom cuts you out of the frame and puts the title behind you, with a pop-in and a quick punch-in zoom. **Suggest with AI** picks moments and words from your captions. Works with both styles. The cutout model (MediaPipe, about 250 KB) downloads on first use.

## Google Photos

**Add from Google Photos** opens Google's own picker. You choose photos or videos there, and Cutroom downloads only those. It can't see the rest of your library (Google's Picker API, scope `photospicker.mediaitems.readonly`). Photos become 3-second clips with a slow zoom, so they work in both styles.

One-time setup (about 5 minutes, free):
1. Go to https://console.cloud.google.com, create a project, and enable **Google Photos Picker API**.
2. In **OAuth consent screen**, choose External, fill in the app name, and add yourself as a **test user**.
3. In **Credentials**, create an **OAuth client ID** of type **Desktop app**, then download the JSON.
4. Save it as `google_client.json` in the Cutroom folder (next to `run.bat`) and restart Cutroom.
5. Click **Connect Google Photos** and sign in.

Your sign-in token stays in the media folder on your PC. **Disconnect** deletes it.

## Files and privacy

Everything stays in one folder: `./media` (or set `CUTROOM_MEDIA=/path/to/folder`). The server only listens on localhost and only reads or writes inside that folder. Nothing is posted anywhere.

## Not built yet

- Auto-posting (planned via Buffer).
- Face or subject tracking for reframing (the framing slider covers it for now).
- Learning your style from your edits.
