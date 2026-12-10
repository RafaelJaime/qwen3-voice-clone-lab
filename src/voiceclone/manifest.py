"""Read, write and validate the official Qwen3-TTS fine-tuning input JSONL.

Raw format (one JSON object per line), see ``finetuning/README.md`` upstream:
``{"audio": <wav>, "text": <transcript>, "ref_audio": <wav>}``. Use the same
``ref_audio`` on every line. ``prepare_data.py`` later adds ``audio_codes``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

REQUIRED_KEYS = ("audio", "text", "ref_audio")
RECOMMENDED_MIN_S = 30 * 60
RECOMMENDED_MAX_S = 60 * 60


@dataclass(frozen=True)
class Utterance:
    audio: str
    text: str


def write_raw_manifest(
    utterances: list[Utterance], ref_audio: str, path: str | Path
) -> None:
    """Write ``train_raw.jsonl`` with a shared ``ref_audio`` for all samples."""
    if not utterances:
        raise ValueError("dataset is empty")
    lines = []
    for u in utterances:
        text = u.text.strip()
        if not text:
            raise ValueError(f"empty transcript for {u.audio}")
        lines.append(
            json.dumps({"audio": u.audio, "text": text, "ref_audio": ref_audio}, ensure_ascii=False)
        )
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_manifest(path: str | Path) -> list[dict]:
    text = Path(path).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def validate_manifest(
    path: str | Path, check_files: bool = True, base_dir: str | Path | None = None
) -> list[str]:
    """Return human-readable problems; an empty list means the manifest looks fine.

    Relative file paths are checked against ``base_dir`` (default: current directory).
    """
    base = Path(base_dir) if base_dir is not None else Path()
    problems: list[str] = []
    for n, row in enumerate(read_manifest(path), start=1):
        for key in REQUIRED_KEYS:
            if not str(row.get(key, "")).strip():
                problems.append(f"line {n}: missing or empty '{key}'")
        if check_files:
            for key in ("audio", "ref_audio"):
                value = row.get(key)
                if value and not (base / value).exists():
                    problems.append(f"line {n}: file not found: {value}")
    return problems


def dataset_advice(total_seconds: float) -> str:
    """One-line sizing advice for the amount of clean single-speaker audio."""
    minutes = total_seconds / 60
    if total_seconds < RECOMMENDED_MIN_S:
        return (
            f"{minutes:.0f} min of audio: below the recommended 30-60 min, "
            "expect overfitting (memorised phrases, unstable voice). Collect more or use zero-shot."
        )
    if total_seconds > RECOMMENDED_MAX_S:
        return f"{minutes:.0f} min of audio: above 60 min is fine, quality of the audio matters more."
    return f"{minutes:.0f} min of audio: inside the recommended 30-60 min range."
