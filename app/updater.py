"""Self-update: Cutroom checks GitHub for a newer version and, when nothing is busy, restarts into it.

run.bat does the actual update (git reset to origin/main + pip install) each time it starts, and starts
Cutroom again whenever it finds media/.restart. So applying an update = drop that flag and exit.
"""
import os
import subprocess
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHECK_EVERY = 300  # seconds
state = {"behind": False, "current": "", "latest": "", "checked": 0.0, "error": ""}


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=60, check=True).stdout.strip()


def enabled() -> bool:
    return (ROOT / ".git").exists() and os.environ.get("CUTROOM_NO_UPDATE") != "1"


def check() -> dict:
    try:
        _git("fetch", "-q", "origin", "main")
        cur, new = _git("rev-parse", "HEAD"), _git("rev-parse", "origin/main")
        behind = cur != new and _git("merge-base", "--is-ancestor", "HEAD", "origin/main") == ""
        state.update(behind=behind, current=cur[:7], latest=new[:7], error="")
    except subprocess.CalledProcessError:  # not an ancestor (local commits) counts as not behind
        state.update(behind=False, error="")
    except Exception as e:  # offline, git missing: try again later
        state["error"] = str(e)[:200]
    state["checked"] = time.time()
    return state


def restart(media: Path) -> None:
    """Asks run.bat to update and start Cutroom again, then exits this process."""
    (media / ".restart").write_text(str(time.time()))
    threading.Timer(0.5, lambda: os._exit(0)).start()


def start(media: Path, busy) -> None:
    """Background loop: check every few minutes; apply on its own when no edit or upload is running."""
    if not enabled():
        return

    def loop():
        time.sleep(20)
        while True:
            check()
            if state["behind"]:
                # wait for a quiet moment, checking every 10 s, for up to the next check
                for _ in range(CHECK_EVERY // 10):
                    if not busy():
                        restart(media)
                        return
                    time.sleep(10)
            else:
                time.sleep(CHECK_EVERY)

    threading.Thread(target=loop, daemon=True, name="updater").start()
