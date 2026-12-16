import copy
import json

import pytest

from voiceclone.hub import (
    SKIP_DIR,
    parse_epoch_losses,
    push_adapter,
    render_index_card,
    render_model_card,
    upload_index_card,
)
from voiceclone.lora import build_parser


def make_meta() -> dict:
    return {
        "name": "spk_b-video",
        "speaker": "spk_b",
        "code_url": "https://example.org/lab",
        "dataset": {
            "source_type": "course video audio",
            "clips": 417,
            "minutes": 77.7,
            "clip_seconds_min": 3.0,
            "clip_seconds_max": 15.0,
        },
        "training": {
            "rank": 16,
            "alpha": 32,
            "dropout": 0.05,
            "target_modules": ["q_proj", "v_proj"],
            "trainable_params": 1234567,
            "epochs": 4,
            "lr": 0.0002,
            "accum": 4,
            "batch_size": 1,
            "optimizer": "AdamW",
            "precision": "bf16",
            "device": "Apple MPS",
            "wall_time_s": 8306,
        },
        "losses": [3.084, 2.749, 2.363, 1.970],
        "evaluation": {
            "whisper_notes": "Sample 3 complete.",
            "similarity": [{"label": "epoch 3", "vs_notes": 0.97, "vs_video": 0.975}],
            "baseline": {"vs_notes": 0.953, "vs_video": 0.99},
        },
        "recommended_epoch": 3,
    }


@pytest.mark.parametrize("key", ["name", "speaker", "dataset", "training", "losses"])
def test_required_fields_raise_naming_the_key(key):
    meta = make_meta()
    del meta[key]
    with pytest.raises(ValueError, match=key):
        render_model_card(meta)


def test_front_matter_and_base_model():
    card = render_model_card(make_meta())
    assert card.startswith("---\n")
    head = card.split("---\n")[1]
    for line in [
        "license: apache-2.0",
        "base_model: Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        "library_name: peft",
        "language:\n- es",
        "- text-to-speech",
        "- lora",
        "- qwen3-tts",
        "- voice-cloning",
        "- spanish",
    ]:
        assert line in head


def test_sections_present_and_speaker_code_only():
    card = render_model_card(make_meta())
    for section in [
        "## Summary",
        "## Speaker and consent",
        "## Training data",
        "## Training procedure",
        "## Evaluation",
        "## Recommended checkpoint",
        "## How to use",
        "## Limitations",
    ]:
        assert section in card
    assert "`spk_b`" in card
    assert "explicit consent" in card
    assert "private" in card
    assert "whisper.cpp large-v3-turbo" in card
    assert "QwenLM/Qwen3-TTS#399" in card
    assert "https://example.org/lab" in card


def test_losses_table_rows():
    card = render_model_card(make_meta())
    # Rows are named after the saved checkpoint files (0-based), so the table matches lora_epN.
    assert "| `lora_ep0` | 3.084 |" in card
    assert "| `lora_ep3` | 1.970 |" in card


def test_recommended_checkpoint_text_does_not_assume_later_epochs_exist():
    card = render_model_card(make_meta())
    assert "Later epochs" not in card
    assert "Use `lora_ep3.safetensors`" in card


def test_similarity_table_and_baseline_and_explanation():
    card = render_model_card(make_meta())
    assert "| epoch 3 | 0.970 | 0.975 |" in card
    assert "| Real held-out clips (baseline) | 0.953 | 0.990 |" in card
    assert "timbre" in card


def test_recommended_checkpoint_and_usage_snippet():
    card = render_model_card(make_meta())
    assert "lora_ep3.safetensors" in card
    assert "python -m voiceclone.lora synth" in card
    assert "--rank 16" in card
    for token in ['language="Auto"', "non_streaming_mode=True", "x_vector_only_mode=True", "max_new_tokens=400"]:
        assert token in card


def test_optional_fields_skipped_gracefully():
    meta = make_meta()
    for key in ["code_url", "evaluation", "recommended_epoch"]:
        del meta[key]
    del meta["dataset"]["clip_seconds_min"]
    del meta["training"]["wall_time_s"]
    card = render_model_card(meta)
    assert "## Training procedure" in card
    assert "https://example.org" not in card
    assert "None" not in card


def test_render_does_not_mutate_meta():
    meta = make_meta()
    snapshot = copy.deepcopy(meta)
    render_model_card(meta)
    assert meta == snapshot


def test_parse_epoch_losses():
    log = "noise\nsaved epoch 0 avg loss 3.084\nstep 5 loss 2.0\nsaved epoch 1 avg loss 2.749\nsaved epoch 2 avg loss 2.363\n"
    assert parse_epoch_losses(log) == [3.084, 2.749, 2.363]
    assert parse_epoch_losses("nothing") == []


class FakeApi:
    def __init__(self):
        self.calls = []

    def create_repo(self, repo_id, **kw):
        self.calls.append(("create_repo", repo_id, kw))

    def upload_file(self, **kw):
        self.calls.append(("upload_file", kw))


def test_push_adapter_creates_private_repo_and_uploads(tmp_path):
    adapter = tmp_path / "lora_ep3.safetensors"
    adapter.write_bytes(b"x")
    extra = tmp_path / "args.json"
    extra.write_text("{}")
    api = FakeApi()
    url = push_adapter("me/spk-b", str(adapter), "CARD", extra_files=[str(extra)], api=api)
    assert url == "https://huggingface.co/me/spk-b"
    assert api.calls[0] == ("create_repo", "me/spk-b", {"private": True, "exist_ok": True, "repo_type": "model"})
    uploads = [c[1] for c in api.calls[1:]]
    assert {u["path_in_repo"] for u in uploads} == {"lora_ep3.safetensors", "README.md", "args.json"}
    readme = next(u for u in uploads if u["path_in_repo"] == "README.md")
    assert readme["path_or_fileobj"] == b"CARD"
    assert all(u["repo_id"] == "me/spk-b" and u["repo_type"] == "model" for u in uploads)


def test_push_adapter_public_when_requested(tmp_path):
    adapter = tmp_path / "a.safetensors"
    adapter.write_bytes(b"x")
    api = FakeApi()
    push_adapter("me/x", str(adapter), "C", private=False, api=api)
    assert api.calls[0][2]["private"] is False


def test_push_refuses_data_paths(tmp_path):
    (tmp_path / SKIP_DIR).mkdir()
    bad = tmp_path / SKIP_DIR / "clip.wav"
    bad.write_bytes(b"x")
    good = tmp_path / "a.safetensors"
    good.write_bytes(b"x")
    api = FakeApi()
    with pytest.raises(ValueError, match="data"):
        push_adapter("me/x", str(good), "C", extra_files=[str(bad)], api=api)
    with pytest.raises(ValueError, match="data"):
        push_adapter("me/x", str(bad), "C", api=api)
    assert api.calls == []


def test_cli_push_defaults_private():
    args = build_parser().parse_args(["push", "--repo-id", "me/x", "--adapter", "a.safetensors", "--meta", "m.json"])
    assert args.public is False
    assert args.extra == []
    args = build_parser().parse_args(
        ["push", "--repo-id", "me/x", "--adapter", "a", "--meta", "m", "--extra", "e1", "--extra", "e2", "--public"]
    )
    assert args.public is True
    assert args.extra == ["e1", "e2"]


def test_example_meta_renders():
    from pathlib import Path

    meta = json.loads((Path(__file__).parent.parent / "examples" / "model_meta.example.json").read_text())
    assert "## Summary" in render_model_card(meta)


# --- per-speaker repo with variant subfolders ---------------------------------------------


def make_variant(subfolder: str, **overrides) -> dict:
    meta = make_meta()
    meta["name"] = f"spk_b-{subfolder}"
    meta["subfolder"] = subfolder
    meta.update(overrides)
    return meta


def test_variant_card_usage_uses_subfolder_path():
    card = render_model_card(make_variant("video"))
    assert "--adapter video/lora_ep3.safetensors" in card
    assert 'load_adapter(tts.model, "video/lora_ep3.safetensors"' in card


def test_variant_card_without_subfolder_keeps_plain_path():
    card = render_model_card(make_meta())
    assert "--adapter lora_ep3.safetensors" in card
    assert "video/" not in card


@pytest.mark.parametrize("bad", ["", "a/b", "../x", "Video", "a b", "a.b", "/x"])
def test_push_adapter_rejects_invalid_subfolder(tmp_path, bad):
    adapter = tmp_path / "a.safetensors"
    adapter.write_bytes(b"x")
    api = FakeApi()
    with pytest.raises(ValueError, match="subfolder"):
        push_adapter("me/x", str(adapter), "C", subfolder=bad, api=api)
    assert api.calls == []


def test_push_adapter_with_subfolder_uploads_under_it(tmp_path):
    adapter = tmp_path / "lora_ep3.safetensors"
    adapter.write_bytes(b"x")
    extra = tmp_path / "args.json"
    extra.write_text("{}")
    api = FakeApi()
    url = push_adapter("me/spk-b", str(adapter), "CARD", extra_files=[str(extra)], subfolder="notes", api=api)
    assert url == "https://huggingface.co/me/spk-b"
    assert api.calls[0] == ("create_repo", "me/spk-b", {"private": True, "exist_ok": True, "repo_type": "model"})
    uploads = [c[1] for c in api.calls[1:]]
    assert {u["path_in_repo"] for u in uploads} == {
        "notes/lora_ep3.safetensors",
        "notes/args.json",
        "notes/README.md",
    }
    readme = next(u for u in uploads if u["path_in_repo"] == "notes/README.md")
    assert readme["path_or_fileobj"] == b"CARD"


def test_push_adapter_subfolder_still_refuses_data_paths(tmp_path):
    (tmp_path / SKIP_DIR).mkdir()
    bad = tmp_path / SKIP_DIR / "clip.wav"
    bad.write_bytes(b"x")
    good = tmp_path / "a.safetensors"
    good.write_bytes(b"x")
    api = FakeApi()
    with pytest.raises(ValueError, match="data"):
        push_adapter("me/x", str(good), "C", extra_files=[str(bad)], subfolder="notes", api=api)
    assert api.calls == []


def make_variants() -> list[dict]:
    notes = make_variant(
        "notes",
        recommended_epoch=2,
        losses=[3.1, 2.7, 2.4],
        dataset={"source_type": "voice notes", "clips": 100, "minutes": 12.5},
        training={**make_meta()["training"], "epochs": 3},
        evaluation={
            "similarity": [
                {"label": "epoch 2", "vs_notes": 0.96, "vs_video": 0.94},
                {"label": "epoch 1", "vs_notes": 0.95, "vs_video": 0.93},
            ],
            "baseline": {"vs_notes": 0.953, "vs_video": 0.99},
        },
    )
    video = make_variant("video")
    hybrid = make_variant("hybrid", evaluation={"similarity": []})
    del hybrid["evaluation"]
    return [notes, video, hybrid]


def test_index_card_front_matter_and_sections():
    card = render_index_card("spk_b", make_variants(), code_url="https://example.org/lab")
    assert card.startswith("---\n")
    head = card.split("---\n")[1]
    for line in [
        "license: apache-2.0",
        "base_model: Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        "library_name: peft",
        "language:\n- es",
        "- text-to-speech",
        "- lora",
        "- qwen3-tts",
        "- voice-cloning",
        "- spanish",
    ]:
        assert line in head
    for section in ["## Summary", "## Speaker and consent", "## Variants", "## How to use"]:
        assert section in card
    assert "`spk_b`" in card
    assert "explicit consent" in card
    assert "https://example.org/lab" in card


def test_index_card_variants_table_rows():
    card = render_index_card("spk_b", make_variants())
    assert "| Variant | Source | Clips | Minutes | Epochs | Recommended checkpoint | Final loss | Best sim. vs notes | Best sim. vs video |" in card
    notes_row = next(line for line in card.splitlines() if line.startswith("| [`notes`]"))
    assert "(notes/README.md)" in notes_row
    assert "voice notes" in notes_row
    assert "| 100 |" in notes_row
    assert "| 12.5 |" in notes_row
    assert "| 3 |" in notes_row
    assert "`notes/lora_ep2.safetensors`" in notes_row
    assert "2.400" in notes_row
    assert "0.960" in notes_row and "0.940" in notes_row
    video_row = next(line for line in card.splitlines() if line.startswith("| [`video`]"))
    assert "`video/lora_ep3.safetensors`" in video_row
    assert "1.970" in video_row
    assert "0.970" in video_row and "0.975" in video_row
    hybrid_row = next(line for line in card.splitlines() if line.startswith("| [`hybrid`]"))
    assert hybrid_row.count("| - |") >= 1  # no evaluation: similarity cells skipped
    assert "None" not in card


def test_index_card_baseline_from_first_variant_with_baseline():
    card = render_index_card("spk_b", make_variants())
    assert "Real held-out clips (baseline): 0.953 vs notes, 0.990 vs video" in card


def test_index_card_no_baseline_when_absent():
    variants = make_variants()
    for v in variants:
        v.pop("evaluation", None)
    card = render_index_card("spk_b", variants)
    assert "baseline" not in card.lower()


def test_index_card_usage_snippet_uses_subfolder_download():
    card = render_index_card("spk_b", make_variants())
    assert "hf_hub_download" in card
    assert '"notes/lora_ep2.safetensors"' in card
    assert "python -m voiceclone.lora synth" in card


def test_index_card_requires_subfolder_and_variants():
    with pytest.raises(ValueError, match="subfolder"):
        render_index_card("spk_b", [make_meta()])
    with pytest.raises(ValueError, match="subfolder"):
        render_index_card("spk_b", [make_variant("Bad/Name")])
    with pytest.raises(ValueError, match="variants"):
        render_index_card("spk_b", [])


def test_index_card_does_not_mutate_inputs():
    variants = make_variants()
    snapshot = copy.deepcopy(variants)
    render_index_card("spk_b", variants)
    assert variants == snapshot


def test_upload_index_card_creates_repo_and_uploads_root_readme():
    api = FakeApi()
    url = upload_index_card("me/spk-b", "INDEX", api=api)
    assert url == "https://huggingface.co/me/spk-b"
    assert api.calls[0] == ("create_repo", "me/spk-b", {"private": True, "exist_ok": True, "repo_type": "model"})
    assert len(api.calls) == 2
    up = api.calls[1][1]
    assert up["path_in_repo"] == "README.md"
    assert up["path_or_fileobj"] == b"INDEX"
    assert up["repo_id"] == "me/spk-b" and up["repo_type"] == "model"


def test_upload_index_card_public_when_requested():
    api = FakeApi()
    upload_index_card("me/spk-b", "INDEX", private=False, api=api)
    assert api.calls[0][2]["private"] is False


def test_cli_push_subfolder_option():
    args = build_parser().parse_args(["push", "--repo-id", "me/x", "--adapter", "a", "--meta", "m"])
    assert args.subfolder is None
    args = build_parser().parse_args(
        ["push", "--repo-id", "me/x", "--adapter", "a", "--meta", "m", "--subfolder", "notes"]
    )
    assert args.subfolder == "notes"


def test_cli_index_parses_metas_in_order():
    args = build_parser().parse_args(
        [
            "index", "--repo-id", "me/x", "--speaker", "spk_b",
            "--meta", "notes=n.json", "--meta", "video=v.json", "--code-url", "https://example.org/lab",
        ]
    )
    assert args.repo_id == "me/x"
    assert args.speaker == "spk_b"
    assert args.meta == ["notes=n.json", "video=v.json"]
    assert args.code_url == "https://example.org/lab"
    assert args.public is False


def test_cli_index_renders_and_uploads(tmp_path, monkeypatch):
    import voiceclone.hub as hub
    from voiceclone.lora import main

    for key in ("notes", "video"):
        meta = make_meta()
        meta["name"] = f"spk_b-{key}"
        (tmp_path / f"{key}.json").write_text(json.dumps(meta))
    captured = {}

    def fake_upload(repo_id, card_text, private=True, token=None, api=None):
        captured.update(repo_id=repo_id, card=card_text, private=private)
        return f"https://huggingface.co/{repo_id}"

    monkeypatch.setattr(hub, "upload_index_card", fake_upload)
    main([
        "index", "--repo-id", "me/spk-b", "--speaker", "spk_b",
        "--meta", f"notes={tmp_path / 'notes.json'}", "--meta", f"video={tmp_path / 'video.json'}",
    ])
    assert captured["repo_id"] == "me/spk-b"
    assert captured["private"] is True
    assert "[`notes`](notes/README.md)" in captured["card"]
    assert "[`video`](video/README.md)" in captured["card"]


def test_cli_index_rejects_meta_without_key():
    from voiceclone.lora import main

    with pytest.raises(SystemExit):
        main(["index", "--repo-id", "me/x", "--speaker", "s", "--meta", "nokey.json"])


def test_card_uses_display_name_when_given_and_keeps_code():
    meta = make_meta()
    meta["speaker_name"] = "Alex"
    card = render_model_card(meta)
    assert "voice of Alex" in card
    assert "The speaker is Alex (code `spk_b` in the code repository)" in card
    assert "identified only by the code" not in card


def test_card_without_display_name_keeps_code_only_wording():
    card = render_model_card(make_meta())
    assert "identified only by the code `spk_b`" in card


def test_index_card_uses_display_name():
    card = render_index_card("spk_b", make_variants(), speaker_name="Alex")
    assert "for Alex" in card
    assert "The speaker is Alex (code `spk_b` in the code repository)" in card


def test_index_cli_accepts_speaker_name():
    from voiceclone.lora import build_parser

    args = build_parser().parse_args(
        ["index", "--repo-id", "u/r", "--speaker", "spk_b", "--speaker-name", "Alex", "--meta", "notes=m.json"]
    )
    assert args.speaker_name == "Alex"


def test_usage_tag_is_a_single_shell_token_even_with_spaced_names():
    meta = make_meta()
    meta["name"] = "Alex - notes"
    card = render_model_card(meta)
    assert "--tag Alex - notes" not in card
    assert "--tag spk_b " in card or "--tag spk_b-" in card
