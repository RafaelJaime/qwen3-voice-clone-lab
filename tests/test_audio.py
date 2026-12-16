import numpy as np
import pytest

from voiceclone.audio import (
    concat_with_silence,
    to_wav_cmd,
    transcribe_cmd,
    whatsapp_export_cmd,
)


def test_to_wav_cmd_defaults_to_16k_mono():
    assert to_wav_cmd("in.opus", "out.wav") == [
        "ffmpeg", "-y", "-i", "in.opus", "-ac", "1", "-ar", "16000", "out.wav",
    ]


def test_to_wav_cmd_24k_for_training():
    cmd = to_wav_cmd("a.wav", "b.wav", sample_rate=24000)
    assert cmd[cmd.index("-ar") + 1] == "24000"


def test_to_wav_cmd_rejects_non_positive_rate():
    with pytest.raises(ValueError):
        to_wav_cmd("a", "b", sample_rate=0)


def test_whatsapp_export_cmd_matches_documented_flags():
    assert whatsapp_export_cmd("in.wav", "out.ogg") == [
        "ffmpeg", "-y", "-i", "in.wav", "-ac", "1", "-ar", "48000",
        "-c:a", "libopus", "-b:a", "32k", "-application", "voip", "out.ogg",
    ]


def test_transcribe_cmd_uses_whisper_cli_flags():
    assert transcribe_cmd("in16k.wav", "/m/ggml.bin") == [
        "whisper-cli", "-m", "/m/ggml.bin", "-l", "es", "-nt", "-np", "-f", "in16k.wav",
    ]


def test_transcribe_cmd_language_override():
    assert transcribe_cmd("a.wav", "m.bin", language="en")[4] == "en"


def test_concat_with_silence_inserts_gaps():
    a = np.ones(100, dtype=np.float32)
    b = np.ones(50, dtype=np.float32) * 2
    out = concat_with_silence([a, b], sample_rate=1000, gap_s=0.02)
    assert len(out) == 100 + 20 + 50
    assert np.all(out[100:120] == 0)
    assert out[-1] == 2


def test_concat_with_silence_single_clip_has_no_gap():
    a = np.ones(10, dtype=np.float32)
    assert len(concat_with_silence([a], sample_rate=1000)) == 10


def test_concat_with_silence_requires_clips():
    with pytest.raises(ValueError):
        concat_with_silence([], sample_rate=1000)


def test_postprocess_cmd_chain_matches_prototype():
    from voiceclone.audio import POSTPROCESS_FILTER, postprocess_cmd

    assert postprocess_cmd("in.wav", "out.wav") == [
        "ffmpeg", "-loglevel", "error", "-y", "-i", "in.wav",
        "-af", POSTPROCESS_FILTER, "-ar", "48000", "out.wav",
    ]
    assert POSTPROCESS_FILTER == (
        "highpass=f=75,afftdn=nf=-28:tn=1,equalizer=f=300:t=q:w=1:g=-2,"
        "equalizer=f=3500:t=q:w=1.2:g=2,deesser=i=0.4,"
        "acompressor=threshold=-20dB:ratio=3:attack=10:release=120:makeup=2,"
        "loudnorm=I=-16:TP=-1.5:LRA=7"
    )
