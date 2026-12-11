"""Turn whisper.cpp JSON transcripts into training clips (pure logic + ffmpeg commands).

The same algorithm serves short voice notes and long videos: every transcript is
processed independently, consecutive segments are greedily merged while the merged
span stays inside ``max_merge_s`` and the result is kept only when its duration is
inside ``[min_clip_s, max_clip_s]``. Cutting is done by ffmpeg commands returned as
argument lists, so nothing here needs ffmpeg or a model.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

HALLUCINATION_RE = re.compile(r"subt[ií]tul|amara|gracias por ver", re.IGNORECASE)
MAX_MERGE_S = 14.0
MIN_CLIP_S = 2.5
MAX_CLIP_S = 16.0
PAD_BEFORE_S = 0.05
PAD_AFTER_S = 0.15
CLIP_SAMPLE_RATE = 24000


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class ClipPlan:
    """One clip to cut: the ffmpeg command and the manifest row it produces."""

    cmd: list[str]
    row: dict


def parse_whisper_json(path: str | Path) -> list[Segment]:
    """Read ``transcription[].offsets.from/to`` (ms) and ``.text`` from whisper.cpp ``-oj`` output."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        Segment(
            s["offsets"]["from"] / 1000,
            s["offsets"]["to"] / 1000,
            s["text"].strip(),
        )
        for s in data.get("transcription", [])
        if s["text"].strip()
    ]


def merge_segments(
    segments: list[Segment],
    *,
    max_merge_s: float = MAX_MERGE_S,
    min_clip_s: float = MIN_CLIP_S,
    max_clip_s: float = MAX_CLIP_S,
    hallucination: re.Pattern[str] = HALLUCINATION_RE,
) -> list[Segment]:
    """Drop empty/hallucinated lines, greedily merge neighbours, keep clips of valid length."""
    kept = [s for s in segments if s.text.strip() and not hallucination.search(s.text)]
    clips: list[Segment] = []
    cur: Segment | None = None

    def flush(c: Segment | None) -> None:
        if c is not None and min_clip_s <= c.end - c.start <= max_clip_s:
            clips.append(c)

    for s in kept:
        if cur is not None and s.end - cur.start <= max_merge_s:
            cur = Segment(cur.start, s.end, f"{cur.text} {s.text.strip()}")
        else:
            flush(cur)
            cur = Segment(s.start, s.end, s.text.strip())
    flush(cur)
    return clips


def pad_span(
    start: float, end: float, before: float = PAD_BEFORE_S, after: float = PAD_AFTER_S
) -> tuple[float, float]:
    """Widen a span slightly so word edges are not clipped; never goes below 0."""
    return max(0.0, start - before), end + after


def cut_clip_cmd(src: str, dst: str, start: float, end: float) -> list[str]:
    """ffmpeg call cutting ``[start, end]`` to 24 kHz mono WAV (the fine-tuning format)."""
    return [
        "ffmpeg", "-loglevel", "error", "-y",
        "-ss", f"{start:.2f}", "-to", f"{end:.2f}",
        "-i", src, "-ar", str(CLIP_SAMPLE_RATE), "-ac", "1", dst,
    ]


def plan_clips(
    stem: str,
    src_wav: str,
    clips: list[Segment],
    out_dir: str | Path,
    *,
    ref_audio: str,
    language: str = "Spanish",
) -> list[ClipPlan]:
    """Pair each clip with its ffmpeg command and manifest row (files: ``<stem>_NNNN.wav``)."""
    plan: list[ClipPlan] = []
    for i, c in enumerate(clips):
        a, b = pad_span(c.start, c.end)
        dst = f"{Path(out_dir).as_posix()}/{stem}_{i:04d}.wav"
        plan.append(
            ClipPlan(
                cut_clip_cmd(src_wav, dst, a, b),
                {
                    "audio": dst,
                    "text": c.text,
                    "ref_audio": ref_audio,
                    "language": language,
                    "duration": round(b - a, 3),
                },
            )
        )
    return plan


def build_rows(
    whisper_dir: str | Path,
    wav_dir: str | Path,
    out_dir: str | Path,
    *,
    ref_audio: str,
    language: str = "Spanish",
    **merge_kwargs,
) -> list[ClipPlan]:
    """Plan clips for every ``<stem>.json`` that has a matching ``<stem>.wav`` (others are skipped)."""
    plan: list[ClipPlan] = []
    for jpath in sorted(Path(whisper_dir).glob("*.json")):
        wav = Path(wav_dir) / f"{jpath.stem}.wav"
        if not wav.exists():
            continue
        clips = merge_segments(parse_whisper_json(jpath), **merge_kwargs)
        plan += plan_clips(
            jpath.stem, str(wav), clips, out_dir, ref_audio=ref_audio, language=language
        )
    return plan
