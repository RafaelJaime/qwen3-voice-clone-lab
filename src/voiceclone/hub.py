"""Hugging Face publishing: model card renderer and private adapter upload.

The card renderer is a pure function over a metadata dict (see
``examples/model_meta.example.json``). Uploads never include anything under a ``data`` directory.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable

BASE_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
LICENSE = "apache-2.0"  # same as the base model (Qwen3-TTS is released under Apache-2.0)
SKIP_DIR = "data"
REQUIRED_KEYS = ("name", "speaker", "dataset", "training", "losses")
TRANSCRIBER = "whisper.cpp large-v3-turbo"

_SUBFOLDER_RE = re.compile(r"[a-z0-9_-]+")

_LOSS_RE = re.compile(r"saved epoch \d+ avg loss ([0-9]*\.?[0-9]+)")

UPSTREAM_FIXES = (
    "Text embeddings go through `talker.text_projection` before being added to the codec embeddings.",
    "Talker labels are not shifted a second time (the causal LM already shifts them internally).",
    "The sub-talker loss uses a single shift instead of a double one.",
)

LIMITATIONS = (
    "Brand names and loanwords can be mispronounced; spell them phonetically in the target text.",
    "Channel mismatch: the training audio comes from specific microphones and rooms, so output may carry that sound.",
    "Long texts can be truncated or end with hallucinated tails; keep texts short and cap `max_new_tokens`.",
)


def parse_epoch_losses(log_text: str) -> list[float]:
    """Extract per-epoch average losses from lines like ``saved epoch 2 avg loss 2.363``."""
    return [float(m.group(1)) for m in _LOSS_RE.finditer(log_text)]


def _require(meta: dict[str, Any]) -> None:
    for key in REQUIRED_KEYS:
        if key not in meta or meta[key] in (None, "", [], {}):
            raise ValueError(f"model metadata is missing required key: {key}")


def check_subfolder(subfolder: str) -> str:
    """Return ``subfolder`` if it is a single path segment of ``[a-z0-9_-]``, else raise ValueError."""
    if not isinstance(subfolder, str) or not _SUBFOLDER_RE.fullmatch(subfolder):
        raise ValueError(f"invalid subfolder {subfolder!r}: use a single path segment of [a-z0-9_-]")
    return subfolder


def _ckpt_path(meta: dict[str, Any]) -> str:
    """Repo-relative adapter path for the recommended checkpoint (placeholder if none recommended)."""
    ep = meta.get("recommended_epoch")
    fname = f"lora_ep{ep}.safetensors" if ep is not None else "<adapter>.safetensors"
    sub = meta.get("subfolder")
    return f"{check_subfolder(sub)}/{fname}" if sub is not None else fname


def _fmt(value: Any, spec: str = "") -> str:
    return format(value, spec) if spec else str(value)


def _bullets(pairs: Iterable[tuple[str, Any]]) -> str:
    return "\n".join(f"- {label}: {value}" for label, value in pairs if value is not None)


def _front_matter() -> str:
    return (
        "---\n"
        f"license: {LICENSE}\n"
        f"base_model: {BASE_MODEL}\n"
        "library_name: peft\n"
        "language:\n- es\n"
        "tags:\n- text-to-speech\n- lora\n- qwen3-tts\n- voice-cloning\n- spanish\n"
        "---\n"
    )


def _tag(meta: dict[str, Any]) -> str:
    # Output file prefix for the synth CLI: built from codes, never from display names (must be one shell token).
    sub = meta.get("subfolder")
    return f"{meta['speaker']}-{sub}" if sub else str(meta["speaker"])


def _voice_of(meta: dict[str, Any]) -> str:
    name = meta.get("speaker_name")
    return name if name else f"speaker `{meta['speaker']}`"


def _summary(meta: dict[str, Any]) -> str:
    return (
        f"# {meta['name']}\n\n## Summary\n\n"
        f"LoRA adapter for [{BASE_MODEL}](https://huggingface.co/{BASE_MODEL}) that adapts the talker to the voice "
        f"of {_voice_of(meta)}. It contains only the LoRA tensors (no base weights and no audio) and is "
        "meant to be injected into the base model at inference time."
    )


def _consent(meta: dict[str, Any]) -> str:
    name = meta.get("speaker_name")
    who = (
        f"The speaker is {name} (code `{meta['speaker']}` in the code repository)."
        if name
        else f"The speaker is identified only by the code `{meta['speaker']}`."
    )
    return (
        "## Speaker and consent\n\n"
        f"{who} The speaker gave explicit consent to "
        "train this adapter on their recordings. This repository is private and use is restricted to the "
        "consenting speaker's own projects. Impersonation, fraud, and any use presenting the voice as someone "
        "else's are not allowed."
    )


def _data(meta: dict[str, Any]) -> str:
    d = meta["dataset"]
    lo, hi = d.get("clip_seconds_min"), d.get("clip_seconds_max")
    length = f"{lo:g}-{hi:g} s" if lo is not None and hi is not None else None
    items = _bullets(
        [
            ("Source", d.get("source_type")),
            ("Clips", d.get("clips")),
            ("Total duration", f"{d['minutes']:.1f} min" if "minutes" in d else None),
            ("Clip length", length),
            ("Transcription", d.get("transcription", TRANSCRIBER)),
        ]
    )
    return f"## Training data\n\n{items}\n- Audio is not included in this repository."


def _procedure(meta: dict[str, Any]) -> str:
    t = meta["training"]
    params = t.get("trainable_params")
    wall = t.get("wall_time_s")
    items = _bullets(
        [
            ("LoRA rank / alpha / dropout", f"{t.get('rank')} / {t.get('alpha')} / {t.get('dropout')}"
             if "rank" in t else None),
            ("Target modules", ", ".join(f"`{m}`" for m in t["target_modules"]) if t.get("target_modules") else None),
            ("Trainable parameters", f"{params:,}" if params else None),
            ("Epochs", t.get("epochs")),
            ("Learning rate", t.get("lr")),
            ("Gradient accumulation", t.get("accum")),
            ("Batch size", t.get("batch_size")),
            ("Optimizer", t.get("optimizer")),
            ("Precision", t.get("precision")),
            ("Device", t.get("device")),
            ("Wall time", f"{wall / 60:.0f} min" if wall else None),
        ]
    )
    fixes = "\n".join(f"{i}. {line}" for i, line in enumerate(UPSTREAM_FIXES, 1))
    rows = "\n".join(f"| `lora_ep{i}` | {loss:.3f} |" for i, loss in enumerate(meta["losses"]))
    return (
        f"## Training procedure\n\n{items}\n\n"
        "Training uses the upstream loss fixes from QwenLM/Qwen3-TTS#399:\n\n"
        f"{fixes}\n\n### Loss per epoch\n\n| Checkpoint | Average loss |\n| --- | --- |\n{rows}"
    )


def _evaluation(meta: dict[str, Any]) -> str:
    ev = meta.get("evaluation")
    if not ev:
        return ""
    parts = ["## Evaluation"]
    if ev.get("whisper_notes"):
        parts.append(f"### Text check (Whisper)\n\n{ev['whisper_notes']}")
    rows = [(r["label"], r["vs_notes"], r["vs_video"]) for r in ev.get("similarity", [])]
    base = ev.get("baseline")
    if base:
        rows.append(("Real held-out clips (baseline)", base["vs_notes"], base["vs_video"]))
    if rows:
        table = "\n".join(f"| {label} | {a:.3f} | {b:.3f} |" for label, a, b in rows)
        parts.append(
            "### Speaker similarity\n\n"
            "| Sample | vs notes centroid | vs video centroid |\n| --- | --- | --- |\n"
            f"{table}\n\n"
            "Values are the cosine similarity of Qwen x-vector speaker embeddings against the centroid of real "
            "clips. They measure timbre only: they say nothing about prosody, pronunciation, or intelligibility, "
            "and all values are high by construction, so read differences relative to the baseline row."
        )
    return "\n\n".join(parts)


def _checkpoint(meta: dict[str, Any]) -> str:
    ep = meta.get("recommended_epoch")
    if ep is None:
        return ""
    return (
        "## Recommended checkpoint\n\n"
        f"Use `lora_ep{ep}.safetensors`, chosen by listening and the Whisper text check; lower loss alone does not guarantee better audio."
    )


def _usage(meta: dict[str, Any]) -> str:
    rank = meta["training"].get("rank", 16)
    fname = _ckpt_path(meta)
    return (
        "## How to use\n\n"
        "Load the base model, inject this adapter with the `voiceclone.lora` helpers, and generate with the same "
        "layout used in training. From the code repository:\n\n"
        "```bash\n"
        f"python -m voiceclone.lora synth --adapter {fname} --ref ref.wav --text-file text.txt \\\n"
        f"    --out-dir out --tag {_tag(meta)} --rank {rank} --n 3\n"
        "```\n\n"
        "Equivalent Python:\n\n"
        "```python\n"
        "import torch\n"
        "from qwen_tts import Qwen3TTSModel\n"
        "from voiceclone.lora import load_adapter\n\n"
        f'tts = Qwen3TTSModel.from_pretrained("{BASE_MODEL}", device_map="mps", dtype=torch.bfloat16)\n'
        f'load_adapter(tts.model, "{fname}", rank={rank})\n'
        "tts.model.eval()\n"
        'prompt = tts.create_voice_clone_prompt(ref_audio="ref.wav", x_vector_only_mode=True)\n'
        "wavs, sr = tts.generate_voice_clone(\n"
        '    text="...", voice_clone_prompt=prompt,\n'
        '    language="Auto", non_streaming_mode=True, max_new_tokens=400,\n'
        ")\n"
        "```"
    )


def _limitations(meta: dict[str, Any]) -> str:
    items = list(LIMITATIONS) + list(meta.get("limitations", []))
    body = "\n".join(f"- {x}" for x in items)
    out = f"## Limitations\n\n{body}"
    if meta.get("code_url"):
        out += f"\n\n## Code\n\nTraining and synthesis code: {meta['code_url']}"
    return out


def render_model_card(meta: dict[str, Any]) -> str:
    """Render the Hugging Face README.md (YAML front matter + body) from a metadata dict."""
    _require(meta)
    sections = [
        _summary(meta),
        _consent(meta),
        _data(meta),
        _procedure(meta),
        _evaluation(meta),
        _checkpoint(meta),
        _usage(meta),
        _limitations(meta),
    ]
    return _front_matter() + "\n" + "\n\n".join(s for s in sections if s) + "\n"


def _best_similarity(meta: dict[str, Any]) -> tuple[float | None, float | None]:
    rows = (meta.get("evaluation") or {}).get("similarity") or []
    notes = [r["vs_notes"] for r in rows if "vs_notes" in r]
    video = [r["vs_video"] for r in rows if "vs_video" in r]
    return (max(notes) if notes else None, max(video) if video else None)


def _cell(value: Any, spec: str = "") -> str:
    return "-" if value is None else _fmt(value, spec)


def _variant_row(meta: dict[str, Any]) -> str:
    sub = check_subfolder(meta["subfolder"])
    ds, tr = meta.get("dataset", {}), meta.get("training", {})
    losses = meta.get("losses") or []
    best_notes, best_video = _best_similarity(meta)
    ckpt = f"`{_ckpt_path(meta)}`" if meta.get("recommended_epoch") is not None else None
    cells = [
        f"[`{sub}`]({sub}/README.md)",
        _cell(ds.get("source_type")),
        _cell(ds.get("clips")),
        _cell(ds.get("minutes"), ".1f"),
        _cell(tr.get("epochs")),
        _cell(ckpt),
        _cell(losses[-1] if losses else None, ".3f"),
        _cell(best_notes, ".3f"),
        _cell(best_video, ".3f"),
    ]
    return "| " + " | ".join(cells) + " |"


def _index_variants(variants: list[dict[str, Any]]) -> str:
    header = (
        "| Variant | Source | Clips | Minutes | Epochs | Recommended checkpoint | Final loss "
        "| Best sim. vs notes | Best sim. vs video |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"
    )
    body = "\n".join(_variant_row(v) for v in variants)
    out = f"## Variants\n\nEach variant lives in its own subfolder with its own model card.\n\n{header}\n{body}"
    base = next((v["evaluation"]["baseline"] for v in variants if (v.get("evaluation") or {}).get("baseline")), None)
    if base:
        out += (
            f"\n\nReal held-out clips (baseline): {base['vs_notes']:.3f} vs notes, {base['vs_video']:.3f} vs video. "
            "Similarity values are Qwen x-vector cosine similarities (timbre only) and are high by construction; "
            "read them relative to the baseline."
        )
    return out


def _index_usage(variants: list[dict[str, Any]]) -> str:
    first = variants[0]
    rank = (first.get("training") or {}).get("rank", 16)
    path = _ckpt_path(first)
    return (
        "## How to use\n\n"
        "Download one variant's checkpoint from this repository, then synthesize with the code repository:\n\n"
        "```python\n"
        "from huggingface_hub import hf_hub_download\n\n"
        f'adapter = hf_hub_download(repo_id="<this-repo-id>", filename="{path}")\n'
        "```\n\n"
        "```bash\n"
        "python -m voiceclone.lora synth --adapter \"$ADAPTER\" --ref ref.wav --text-file text.txt \\\n"
        f"    --out-dir out --tag {_tag(first)} --rank {rank} --n 3\n"
        "```\n\n"
        "Each variant's card documents its data, training, evaluation, and the exact inference layout."
    )


def render_index_card(
    speaker: str,
    variants: list[dict[str, Any]],
    code_url: str | None = None,
    speaker_name: str | None = None,
) -> str:
    """Render the root README.md of a per-speaker repo whose variants live in subfolders."""
    if not variants:
        raise ValueError("render_index_card needs at least one entry in variants")
    for v in variants:
        if "subfolder" not in v:
            raise ValueError("every variant needs a 'subfolder' key")
        check_subfolder(v["subfolder"])
    meta = {"speaker": speaker, "speaker_name": speaker_name}
    meta["name"] = f"Qwen3-TTS LoRA adapters for {speaker_name or 'speaker ' + speaker}"
    summary = (
        f"# {meta['name']}\n\n## Summary\n\n"
        f"LoRA adapters for [{BASE_MODEL}](https://huggingface.co/{BASE_MODEL}) that adapt the talker to the voice "
        f"of {_voice_of(meta)}. Each variant (trained on a different data source) lives in its own subfolder "
        "with the LoRA tensors only (no base weights and no audio) and its own model card."
    )
    sections = [summary, _consent(meta), _index_variants(variants), _index_usage(variants), _limitations({})]
    out = _front_matter() + "\n" + "\n\n".join(sections)
    if code_url:
        out += f"\n\n## Code\n\nTraining and synthesis code: {code_url}"
    return out + "\n"


def _check_path(path: str) -> Path:
    p = Path(path)
    if SKIP_DIR in p.resolve().parts or SKIP_DIR in p.parts:
        raise ValueError(f"refusing to upload from a '{SKIP_DIR}' directory: {path}")
    return p


def push_adapter(
    repo_id: str,
    adapter_path: str,
    card_text: str,
    extra_files: Iterable[str] = (),
    private: bool = True,
    token: str | None = None,
    api: Any = None,
    subfolder: str | None = None,
) -> str:
    """Create (or reuse) a model repo and upload adapter, README.md and extra files. Returns the repo URL.

    With ``subfolder`` every file (and the card as ``<subfolder>/README.md``) goes under that folder, so one
    repo can hold several variants of the same speaker.
    """
    prefix = f"{check_subfolder(subfolder)}/" if subfolder is not None else ""
    files = [_check_path(adapter_path)] + [_check_path(f) for f in extra_files]
    if api is None:
        from huggingface_hub import HfApi  # lazy: optional dependency

        api = HfApi(token=token)
    api.create_repo(repo_id, private=private, exist_ok=True, repo_type="model")
    common = {"repo_id": repo_id, "repo_type": "model"}
    for f in files:
        api.upload_file(path_or_fileobj=str(f), path_in_repo=prefix + f.name, **common)
    api.upload_file(path_or_fileobj=card_text.encode("utf-8"), path_in_repo=prefix + "README.md", **common)
    return f"https://huggingface.co/{repo_id}"


def upload_index_card(
    repo_id: str,
    card_text: str,
    private: bool = True,
    token: str | None = None,
    api: Any = None,
) -> str:
    """Create (or reuse) a model repo and upload ``card_text`` as its root README.md. Returns the repo URL."""
    if api is None:
        from huggingface_hub import HfApi  # lazy: optional dependency

        api = HfApi(token=token)
    api.create_repo(repo_id, private=private, exist_ok=True, repo_type="model")
    api.upload_file(
        path_or_fileobj=card_text.encode("utf-8"), path_in_repo="README.md", repo_id=repo_id, repo_type="model"
    )
    return f"https://huggingface.co/{repo_id}"
