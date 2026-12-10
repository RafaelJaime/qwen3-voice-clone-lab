"""Builders for ffmpeg / whisper.cpp command lines, plus small waveform helpers.

Commands are returned as argument lists (safe for ``subprocess.run`` without a
shell). They are pure functions, so tests do not need ffmpeg installed.
"""

from __future__ import annotations

import numpy as np


def to_wav_cmd(src: str, dst: str, sample_rate: int = 16000) -> list[str]:
    """Convert any input to mono WAV. 16 kHz for whisper, 24 kHz for fine-tuning."""
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    return ["ffmpeg", "-y", "-i", src, "-ac", "1", "-ar", str(sample_rate), dst]


def whatsapp_export_cmd(src: str, dst: str) -> list[str]:
    """Opus/Ogg export that WhatsApp accepts as an audio file (mono, 48 kHz, 32 kbps)."""
    return [
        "ffmpeg", "-y", "-i", src, "-ac", "1", "-ar", "48000",
        "-c:a", "libopus", "-b:a", "32k", "-application", "voip", dst,
    ]


def transcribe_cmd(wav_16k: str, model_path: str, language: str = "es") -> list[str]:
    """whisper.cpp CLI call printing plain text without timestamps."""
    return ["whisper-cli", "-m", model_path, "-l", language, "-nt", "-np", "-f", wav_16k]


def concat_with_silence(
    clips: list[np.ndarray], sample_rate: int, gap_s: float = 0.3
) -> np.ndarray:
    """Join clips with ``gap_s`` seconds of silence between them (none at the ends)."""
    if not clips:
        raise ValueError("need at least one clip")
    gap = np.zeros(int(round(gap_s * sample_rate)), dtype=clips[0].dtype)
    parts: list[np.ndarray] = []
    for i, clip in enumerate(clips):
        if i:
            parts.append(gap)
        parts.append(clip)
    return np.concatenate(parts)
