import numpy as np

from voiceclone.segmentation import segment_by_silence

SR = 16000


def tone(seconds: float) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    return (0.5 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def silence(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * SR), dtype=np.float32)


def test_pure_silence_yields_nothing():
    assert segment_by_silence(silence(10), SR) == []


def test_burst_shorter_than_minimum_is_dropped():
    audio = np.concatenate([silence(1), tone(1.0), silence(1)])
    assert segment_by_silence(audio, SR, min_s=3.0) == []


def test_short_total_is_merged_into_one_segment():
    audio = np.concatenate([tone(4), silence(0.6), tone(4)])
    segs = segment_by_silence(audio, SR, min_s=3.0, max_s=15.0)
    assert len(segs) == 1
    start, end = segs[0]
    assert start < 0.2 and end > 8.4


def test_long_audio_is_cut_at_pauses_within_limits():
    audio = np.concatenate([tone(6), silence(0.6), tone(6), silence(0.6), tone(6)])
    segs = segment_by_silence(audio, SR, min_s=3.0, max_s=15.0)
    assert len(segs) == 2
    for start, end in segs:
        assert 3.0 <= end - start <= 15.0
    # the cut falls inside a silence gap (6.0-6.6s or 12.6-13.2s)
    assert 6.0 <= segs[0][1] + 0.0 <= 13.3


def test_segments_are_ordered_and_do_not_overlap():
    audio = np.concatenate([tone(6), silence(0.6), tone(6), silence(0.6), tone(6)])
    segs = segment_by_silence(audio, SR)
    assert segs == sorted(segs)
    for (_, e1), (s2, _) in zip(segs, segs[1:]):
        assert e1 <= s2


def test_unbroken_speech_is_force_cut_at_max_length():
    segs = segment_by_silence(tone(40), SR, min_s=3.0, max_s=15.0)
    assert len(segs) >= 3
    assert all(end - start <= 15.0 + 1e-6 for start, end in segs)


def test_leading_and_trailing_silence_is_trimmed():
    audio = np.concatenate([silence(2), tone(5), silence(2)])
    (start, end), = segment_by_silence(audio, SR, min_s=3.0, pad_s=0.1)
    assert 1.8 <= start <= 2.0
    assert 7.0 <= end <= 7.2
