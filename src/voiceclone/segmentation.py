"""Silence-based utterance segmentation for building a fine-tuning dataset."""

from __future__ import annotations

import numpy as np


def _frame_db(samples: np.ndarray, frame: int) -> np.ndarray:
    n = len(samples) // frame
    if n == 0:
        return np.array([])
    frames = samples[: n * frame].reshape(n, frame).astype(np.float64)
    rms = np.sqrt((frames**2).mean(axis=1))
    peak = rms.max()
    if peak == 0:
        return np.full(n, -np.inf)
    with np.errstate(divide="ignore"):
        return 20 * np.log10(rms / peak)


def segment_by_silence(
    samples: np.ndarray,
    sample_rate: int,
    *,
    min_s: float = 3.0,
    max_s: float = 15.0,
    silence_db: float = -35.0,
    min_silence_s: float = 0.3,
    pad_s: float = 0.1,
    frame_ms: int = 20,
) -> list[tuple[float, float]]:
    """Return ``(start, end)`` seconds of utterances between ``min_s`` and ``max_s``.

    Speech/silence is decided per frame relative to the loudest frame. Cuts are
    placed in the middle of pauses at least ``min_silence_s`` long, choosing the
    farthest cut that keeps a segment within ``max_s``. Unbroken speech is cut at
    the quietest frame inside the allowed window. Edges are trimmed to speech
    plus ``pad_s``; segments shorter than ``min_s`` after trimming are dropped.
    """
    frame = max(1, int(sample_rate * frame_ms / 1000))
    db = _frame_db(np.asarray(samples), frame)
    n = len(db)
    if n == 0:
        return []
    speech = db > silence_db
    if not speech.any():
        return []
    fps = sample_rate / frame  # frames per second
    min_f, max_f = int(min_s * fps), int(max_s * fps)
    min_silence_f = max(1, int(min_silence_s * fps))

    # Candidate cut frames: centre of each long-enough silent run, plus the end.
    cuts: list[int] = []
    i = 0
    while i < n:
        if not speech[i]:
            j = i
            while j < n and not speech[j]:
                j += 1
            if j - i >= min_silence_f and i > 0 and j < n:
                cuts.append((i + j) // 2)
            i = j
        else:
            i += 1
    cuts.append(n)

    bounds: list[tuple[int, int]] = []
    start = 0
    while start < n:
        window = [c for c in cuts if start + min_f <= c <= start + max_f]
        if window:
            end = max(window)
        elif n - start <= max_f:
            end = n
        else:
            lo, hi = start + min_f, min(start + max_f, n)
            end = lo + int(np.argmin(db[lo:hi])) if hi > lo else hi
        bounds.append((start, end))
        start = end

    pad_f = int(pad_s * fps)
    out: list[tuple[float, float]] = []
    for s, e in bounds:
        idx = np.flatnonzero(speech[s:e])
        if idx.size == 0:
            continue
        s2 = max(s, s + int(idx[0]) - pad_f)
        e2 = min(e, s + int(idx[-1]) + 1 + pad_f)
        if (e2 - s2) / fps >= min_s:
            out.append((s2 / fps, e2 / fps))
    return out
