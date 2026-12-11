import json

import pytest

from voiceclone.manifest import (
    Utterance,
    dataset_advice,
    read_manifest,
    validate_manifest,
    write_raw_manifest,
)


def test_write_matches_official_raw_format(tmp_path):
    out = tmp_path / "train_raw.jsonl"
    write_raw_manifest(
        [Utterance("data/u1.wav", "Hola, ¿qué tal?"), Utterance("data/u2.wav", "Bien.")],
        ref_audio="data/ref.wav",
        path=out,
    )
    lines = out.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in lines] == [
        {"audio": "data/u1.wav", "text": "Hola, ¿qué tal?", "ref_audio": "data/ref.wav"},
        {"audio": "data/u2.wav", "text": "Bien.", "ref_audio": "data/ref.wav"},
    ]


def test_write_keeps_non_ascii_unescaped(tmp_path):
    out = tmp_path / "m.jsonl"
    write_raw_manifest([Utterance("a.wav", "ñandú")], ref_audio="r.wav", path=out)
    assert "ñandú" in out.read_text(encoding="utf-8")


def test_write_rejects_empty_text(tmp_path):
    with pytest.raises(ValueError):
        write_raw_manifest([Utterance("a.wav", "   ")], ref_audio="r.wav", path=tmp_path / "m")


def test_write_rejects_empty_dataset(tmp_path):
    with pytest.raises(ValueError):
        write_raw_manifest([], ref_audio="r.wav", path=tmp_path / "m")


def test_text_is_stripped(tmp_path):
    out = tmp_path / "m.jsonl"
    write_raw_manifest([Utterance("a.wav", "  hola \n")], ref_audio="r.wav", path=out)
    assert json.loads(out.read_text(encoding="utf-8"))["text"] == "hola"


def test_read_roundtrip(tmp_path):
    out = tmp_path / "m.jsonl"
    write_raw_manifest([Utterance("a.wav", "hola")], ref_audio="r.wav", path=out)
    assert read_manifest(out) == [{"audio": "a.wav", "text": "hola", "ref_audio": "r.wav"}]


def test_validate_reports_missing_files_and_keys(tmp_path):
    out = tmp_path / "m.jsonl"
    out.write_text(
        json.dumps({"audio": "nope.wav", "text": "x", "ref_audio": "nope_ref.wav"}) + "\n"
        + json.dumps({"audio": "a.wav"}) + "\n",
        encoding="utf-8",
    )
    problems = validate_manifest(out)
    assert any("nope.wav" in p for p in problems)
    assert any("nope_ref.wav" in p for p in problems)
    assert any("line 2" in p and "text" in p for p in problems)


def test_validate_passes_for_existing_files(tmp_path):
    (tmp_path / "a.wav").write_bytes(b"x")
    (tmp_path / "r.wav").write_bytes(b"x")
    out = tmp_path / "m.jsonl"
    write_raw_manifest(
        [Utterance(str(tmp_path / "a.wav"), "hola")], ref_audio=str(tmp_path / "r.wav"), path=out
    )
    assert validate_manifest(out) == []


def test_validate_can_skip_file_checks(tmp_path):
    out = tmp_path / "m.jsonl"
    write_raw_manifest([Utterance("ghost.wav", "hola")], ref_audio="ghost_ref.wav", path=out)
    assert validate_manifest(out, check_files=False) == []


def test_dataset_advice_warns_below_thirty_minutes():
    assert "overfit" in dataset_advice(10 * 60).lower()


def test_dataset_advice_ok_in_recommended_range():
    msg = dataset_advice(45 * 60)
    assert "overfit" not in msg.lower()
    assert "45" in msg


def test_validate_resolves_relative_paths_against_base_dir(tmp_path):
    (tmp_path / "dataset").mkdir()
    (tmp_path / "dataset" / "a.wav").write_bytes(b"x")
    (tmp_path / "dataset" / "ref.wav").write_bytes(b"x")
    out = tmp_path / "train_raw.jsonl"
    write_raw_manifest([Utterance("dataset/a.wav", "hola")], ref_audio="dataset/ref.wav", path=out)
    assert validate_manifest(out, base_dir=tmp_path) == []
    assert validate_manifest(out, base_dir=tmp_path / "elsewhere") != []


def test_write_rows_and_total_duration(tmp_path):
    from voiceclone.manifest import total_duration, write_rows

    out = tmp_path / "m.jsonl"
    rows = [
        {"audio": "a.wav", "text": "hola", "ref_audio": "r.wav", "duration": 3.0},
        {"audio": "b.wav", "text": "adios", "ref_audio": "r.wav", "duration": 4.5},
    ]
    write_rows(rows, out)
    assert read_manifest(out) == rows
    assert total_duration(read_manifest(out)) == 7.5


def test_total_duration_requires_duration_field():
    from voiceclone.manifest import total_duration

    with pytest.raises(ValueError):
        total_duration([{"audio": "a.wav", "text": "x", "ref_audio": "r.wav"}])


def test_combine_manifests_concatenates_and_forces_one_ref(tmp_path):
    from voiceclone.manifest import combine_manifests, write_rows

    a, b, out = tmp_path / "a.jsonl", tmp_path / "b.jsonl", tmp_path / "h.jsonl"
    write_rows([{"audio": "a.wav", "text": "x", "ref_audio": "r1.wav"}], a)
    write_rows([{"audio": "b.wav", "text": "y", "ref_audio": "r2.wav"}], b)
    rows = combine_manifests([a, b], out, ref_audio="r1.wav")
    assert [r["audio"] for r in rows] == ["a.wav", "b.wav"]
    assert {r["ref_audio"] for r in read_manifest(out)} == {"r1.wav"}


def test_combine_manifests_keeps_first_ref_by_default(tmp_path):
    from voiceclone.manifest import combine_manifests, write_rows

    a, b, out = tmp_path / "a.jsonl", tmp_path / "b.jsonl", tmp_path / "h.jsonl"
    write_rows([{"audio": "a.wav", "text": "x", "ref_audio": "r1.wav"}], a)
    write_rows([{"audio": "b.wav", "text": "y", "ref_audio": "r2.wav"}], b)
    combine_manifests([a, b], out)
    assert {r["ref_audio"] for r in read_manifest(out)} == {"r1.wav"}
