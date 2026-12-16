import json

import pytest

from voiceclone.clips import (
    Segment,
    build_rows,
    cut_clip_cmd,
    merge_segments,
    pad_span,
    parse_whisper_json,
    plan_clips,
)


def seg(a, b, text="hola mundo"):
    return Segment(a, b, text)


def test_parse_whisper_json_reads_ms_offsets(tmp_path):
    p = tmp_path / "n1.json"
    p.write_text(
        json.dumps(
            {"transcription": [
                {"offsets": {"from": 1500, "to": 4200}, "text": " Hola, ¿qué tal? "},
                {"offsets": {"from": 4200, "to": 5000}, "text": "  "},
            ]}
        ),
        encoding="utf-8",
    )
    assert parse_whisper_json(p) == [Segment(1.5, 4.2, "Hola, ¿qué tal?")]


def test_empty_and_hallucinated_segments_are_dropped():
    segs = [
        seg(0, 3, "   "),
        seg(3, 6, "Subtítulos realizados por la comunidad de Amara.org"),
        seg(6, 9, "Gracias por ver el vídeo"),
        seg(9, 12, "texto real"),
    ]
    assert [c.text for c in merge_segments(segs)] == ["texto real"]


def test_consecutive_segments_merge_within_window():
    segs = [seg(0, 3, "uno"), seg(3, 6, "dos"), seg(6, 9, "tres")]
    clips = merge_segments(segs)
    assert len(clips) == 1
    assert (clips[0].start, clips[0].end, clips[0].text) == (0, 9, "uno dos tres")


def test_merge_window_is_measured_from_clip_start():
    segs = [seg(0, 7, "a"), seg(7, 14, "b"), seg(14, 20, "c")]
    clips = merge_segments(segs, max_merge_s=14)
    assert [(c.start, c.end, c.text) for c in clips] == [(0, 14, "a b"), (14, 20, "c")]


def test_min_duration_filter_drops_short_clips():
    assert merge_segments([seg(0, 2.4)]) == []
    assert len(merge_segments([seg(0, 2.5)])) == 1


def test_max_duration_filter_drops_long_clips():
    assert merge_segments([seg(0, 16.5)]) == []
    assert len(merge_segments([seg(0, 16.0)])) == 1


def test_hallucination_in_middle_breaks_nothing_but_is_removed():
    segs = [seg(0, 4, "antes"), seg(4, 8, "amara.org"), seg(8, 12, "despues")]
    assert [c.text for c in merge_segments(segs)] == ["antes despues"]


def test_pad_span_clamps_at_zero():
    assert pad_span(0.02, 5.0) == (0.0, pytest.approx(5.15))
    assert pad_span(10.0, 12.0) == (pytest.approx(9.95), pytest.approx(12.15))


def test_cut_clip_cmd_is_24k_mono():
    assert cut_clip_cmd("in.wav", "out.wav", 1.234, 5.678) == [
        "ffmpeg", "-loglevel", "error", "-y", "-ss", "1.23", "-to", "5.68",
        "-i", "in.wav", "-ar", "24000", "-ac", "1", "out.wav",
    ]


def test_plan_clips_names_files_per_source_and_pads():
    clips = merge_segments([seg(0, 4, "uno"), seg(20, 24, "dos")])
    plan = plan_clips("v01", "src/v01.wav", clips, "clips", ref_audio="ref.wav")
    assert [p.row["audio"] for p in plan] == ["clips/v01_0000.wav", "clips/v01_0001.wav"]
    assert plan[0].cmd[plan[0].cmd.index("-ss") + 1] == "0.00"  # clamped
    assert plan[0].cmd[plan[0].cmd.index("-to") + 1] == "4.15"
    assert plan[1].row == {
        "audio": "clips/v01_0001.wav", "text": "dos", "ref_audio": "ref.wav",
        "language": "Spanish", "duration": pytest.approx(4.2),
    }


def test_build_rows_runs_the_same_algorithm_for_each_file(tmp_path):
    jd, wd = tmp_path / "json", tmp_path / "wav"
    jd.mkdir(), wd.mkdir()
    for stem in ("a", "b"):
        (wd / f"{stem}.wav").write_bytes(b"x")
        (jd / f"{stem}.json").write_text(
            json.dumps({"transcription": [
                {"offsets": {"from": 0, "to": 4000}, "text": f"texto {stem}"}
            ]}),
            encoding="utf-8",
        )
    (jd / "orphan.json").write_text(json.dumps({"transcription": []}), encoding="utf-8")
    plan = build_rows(jd, wd, tmp_path / "out", ref_audio="ref.wav")
    assert [p.row["text"] for p in plan] == ["texto a", "texto b"]
    assert plan[0].row["audio"].endswith("a_0000.wav")
