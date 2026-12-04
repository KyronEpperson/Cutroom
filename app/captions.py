"""AI-written post captions per platform, using a fast Claude model."""
from __future__ import annotations

import os

import anthropic
from pydantic import BaseModel

MODEL = os.environ.get("CUTROOM_CAPTION_MODEL", "claude-haiku-5-5")


class PlatformCaptions(BaseModel):
    tiktok: str
    instagram: str
    x: str
    youtube: str


PROMPT = """You write social captions for a creator's short vertical video.
Write one caption per platform, in the creator's voice, based on the transcript and notes.

- TikTok: hooky first line, casual, 3-5 relevant hashtags at the end. Under 300 characters.
- Instagram: a strong first line, 1-3 short lines of context, a call to action, 5-8 hashtags. Under 1,000 characters.
- X: one punchy line, at most 1 hashtag, under 270 characters.
- YouTube Shorts: a title line under 90 characters (with #Shorts at the end), then a blank line, then 1-3 sentences of description and 3-5 hashtags.

Don't invent facts that aren't in the transcript or notes. No emojis unless the notes ask for them.

<notes>{notes}</notes>
<transcript>{transcript}</transcript>"""


def write_captions(transcript: str, notes: str = "") -> dict:
    if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
        return {k: "" for k in ("tiktok", "instagram", "x", "youtube")} | {
            "error": "Set ANTHROPIC_API_KEY to generate captions."}
    client = anthropic.Anthropic()
    try:
        resp = client.messages.parse(
            model=MODEL,
            max_tokens=4000,
            output_config={"effort": "low"},
            messages=[{"role": "user", "content": PROMPT.format(
                notes=notes or "(none)", transcript=transcript or "(no speech detected)")}],
            output_format=PlatformCaptions,
        )
    except anthropic.APIError as e:
        return {k: "" for k in ("tiktok", "instagram", "x", "youtube")} | {"error": f"Caption request failed: {e}"}
    if resp.stop_reason == "refusal" or resp.parsed_output is None:
        return {k: "" for k in ("tiktok", "instagram", "x", "youtube")} | {"error": "Model declined; write these by hand."}
    return resp.parsed_output.model_dump()


class Title(BaseModel):
    text: str
    start: float
    end: float


class TitlePlan(BaseModel):
    titles: list[Title]


TITLE_PROMPT = """You place big one- or two-word titles in a short vertical video, the kind that sit huge behind the creator.
Pick 1 to 4 moments that deserve a title (a topic change, a punchline, a place, a reveal). Each title shows for 1.5 to 3 seconds.
Use the caption timings to place them. Titles are 1-2 words, all impact, no punctuation. The video is {dur:.1f} seconds long.

<notes>{notes}</notes>
<captions_srt>{srt}</captions_srt>"""


def suggest_titles(srt: str, notes: str, dur: float) -> list[dict]:
    if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
        return []
    try:
        resp = anthropic.Anthropic().messages.parse(
            model=MODEL, max_tokens=4000, output_config={"effort": "low"},
            messages=[{"role": "user", "content": TITLE_PROMPT.format(
                dur=dur, notes=notes or "(none)", srt=srt or "(no speech)")}],
            output_format=TitlePlan,
        )
    except anthropic.APIError:
        return []
    if resp.stop_reason == "refusal" or resp.parsed_output is None:
        return []
    return [{"text": t.text, "start": round(max(0, t.start), 2), "end": round(min(dur, t.end), 2), "pos": "middle"}
            for t in resp.parsed_output.titles if t.end > t.start]
