#!/usr/bin/env bash
# Start Cutroom at http://localhost:8765. Media stays in ./media unless CUTROOM_MEDIA is set.
set -e
cd "$(dirname "$0")"
command -v ffmpeg >/dev/null || { echo "Install FFmpeg first (macOS: brew install ffmpeg)"; exit 1; }
[ -d .venv ] || python3 -m venv .venv
. .venv/bin/activate
pip install -q -r requirements.txt
exec uvicorn app.server:app --host 127.0.0.1 --port 8765
