import json

from voiceclone.prepare import batched, main


def test_batched_splits_in_order():
    assert list(batched(range(5), 2)) == [[0, 1], [2, 3], [4]]
    assert list(batched([], 3)) == []


def test_combine_and_stats_cli(tmp_path, capsys):
    a, b, out = tmp_path / "a.jsonl", tmp_path / "b.jsonl", tmp_path / "h.jsonl"
    a.write_text(json.dumps({"audio": "a", "text": "x", "ref_audio": "r", "duration": 60}) + "\n")
    b.write_text(json.dumps({"audio": "b", "text": "y", "ref_audio": "r", "duration": 30}) + "\n")
    assert main(["combine", "--out", str(out), str(a), str(b)]) == 0
    assert len(out.read_text().splitlines()) == 2
    assert main(["stats", str(out)]) == 0
    assert "2 clips" in capsys.readouterr().out


def test_clips_cli_dry_run_prints_plan(tmp_path, capsys):
    jd, wd = tmp_path / "j", tmp_path / "w"
    jd.mkdir(), wd.mkdir()
    (wd / "n.wav").write_bytes(b"x")
    (jd / "n.json").write_text(
        json.dumps({"transcription": [{"offsets": {"from": 0, "to": 5000}, "text": "hola"}]})
    )
    out = tmp_path / "m.jsonl"
    code = main([
        "clips", "--whisper-dir", str(jd), "--wav-dir", str(wd), "--out-dir", str(tmp_path / "c"),
        "--ref-audio", "ref.wav", "--manifest", str(out), "--dry-run",
    ])
    assert code == 0
    assert "1 clips" in capsys.readouterr().out
    assert not out.exists()


def test_codes_cli_batch_size_defaults_small_and_is_configurable():
    from voiceclone.prepare import build_parser

    base = ["codes", "--input", "i.jsonl", "--output", "o.jsonl"]
    assert build_parser().parse_args(base).batch_size == 4
    assert build_parser().parse_args(base + ["--batch-size", "8"]).batch_size == 8
