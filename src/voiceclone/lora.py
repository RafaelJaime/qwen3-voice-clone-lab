"""LoRA fine-tuning of Qwen3-TTS-12Hz-1.7B-Base on Apple Silicon (MPS) and synthesis.

CLI: ``python -m voiceclone.lora {train,synth} ...``.

The official ``sft_12hz.py`` needs CUDA/flash-attn and has three loss bugs (open upstream
PR QwenLM/Qwen3-TTS#399); ``train`` applies those fixes:

1. text embeddings go through ``talker.text_projection``;
2. talker labels are ``codec_0_labels[:, :-1]`` (HF causal LMs shift labels internally);
3. sub-talker hidden states are selected with the codec mask shifted one step left;
4. the sub-talker loss is a plain cross-entropy over ``forward_sub_talker_finetune`` logits
   against ``codec_ids[:, 1:]`` (those logits already predict the next codebook).

The helpers below are pure (numpy/torch agnostic) and unit-tested; the functions that
touch the model import torch lazily and are exercised by real runs only.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
SUB_TALKER_WEIGHT = 0.3
# Inference must mirror the training layout (x-vector speaker slot, no ICL, no streaming);
# a Spanish language tag or streaming mode produced garbage with the LoRA adapters.
GENERATION_KWARGS = {"language": "Auto", "non_streaming_mode": True, "max_new_tokens": 400}
SEED_BASE = 100
GRAD_CLIP = 1.0
WEIGHT_DECAY = 0.01


# --- pure helpers -----------------------------------------------------------------------


def lora_config_kwargs(rank: int = 16, alpha: int | None = None, dropout: float = 0.05) -> dict:
    """Arguments for ``peft.LoraConfig`` (alpha defaults to ``2 * rank``)."""
    return {
        "r": rank,
        "lora_alpha": 2 * rank if alpha is None else alpha,
        "lora_dropout": dropout,
        "target_modules": list(TARGET_MODULES),
    }


def subtalker_pred_mask(codec_mask):
    """Mask of positions whose hidden state predicts a codec frame (PR #399, fix 3).

    ``out[:, t] = codec_mask[:, t + 1]`` and the last position is False. Works on numpy
    arrays and torch tensors holding booleans. Select hidden states (computed on the
    ``t - 1`` shifted inputs) with ``hidden[mask[:, :-1]]``.
    """
    pm = codec_mask & False
    pm[:, :-1] = codec_mask[:, 1:]
    return pm


def shift_for_causal_lm(x):
    """Drop the last step: inputs/labels are fed as ``x[:, :-1]`` (PR #399, fix 2)."""
    return x[:, :-1]


def filter_lora_state(named: dict) -> dict:
    """Keep only LoRA parameters (the base model stays untouched on disk)."""
    return {k: v for k, v in named.items() if "lora_" in k}


def adapter_filename(epoch: int) -> str:
    return f"lora_ep{epoch}.safetensors"


def is_step_boundary(i: int, n: int, accum: int) -> bool:
    """True when micro-batch ``i`` (0-based) of ``n`` completes an optimizer step."""
    return (i + 1) % accum == 0 or i + 1 == n


def seed_for(i: int) -> int:
    return SEED_BASE + i


def output_name(tag: str, i: int) -> str:
    return f"{tag}_{i + 1}.wav"


def check_adapter_load(result) -> None:
    """Fail loudly if the adapter has keys the injected LoRA model does not know."""
    if result.unexpected_keys:
        raise ValueError(f"adapter has unexpected keys: {list(result.unexpected_keys)[:5]}")


def post_commands(wav: str, post: bool, opus: bool) -> list[list[str]]:
    """ffmpeg commands applied to one generated WAV: optional clean-up, then optional Opus export."""
    from .audio import postprocess_cmd, whatsapp_export_cmd

    cmds: list[list[str]] = []
    src = wav
    if post:
        dst = str(Path(wav).with_suffix(".post.wav"))
        cmds.append(postprocess_cmd(src, dst))
        src = dst
    if opus:
        stem = src[: -len(".wav")] if src.endswith(".wav") else src
        cmds.append(whatsapp_export_cmd(src, f"{stem}.ogg"))
    return cmds


# --- model-dependent code (thin) ----------------------------------------------------------


def inject_lora(model, rank: int = 16, dropout: float = 0.05):
    """Inject LoRA into ``model.talker``; returns the trainable params (fp32)."""
    from peft import LoraConfig, inject_adapter_in_model

    inject_adapter_in_model(LoraConfig(**lora_config_kwargs(rank, dropout=dropout)), model.talker)
    params = [p for n, p in model.talker.named_parameters() if "lora_" in n]
    for p in params:
        p.data = p.data.float()
        p.requires_grad_(True)
    return params


def _forward_loss(model, b):
    import torch

    spk = model.speaker_encoder(b["ref_mels"].to(model.dtype)).detach()
    ids = b["input_ids"]
    # collate masks are already (b, t, 1): do not unsqueeze them
    text = model.talker.text_projection(model.talker.model.text_embedding(ids[:, :, 0]))
    emb = text * b["text_embedding_mask"]
    cemb = model.talker.model.codec_embedding(ids[:, :, 1]) * b["codec_embedding_mask"]
    cemb[:, 6, :] = spk
    x = emb + cemb
    for j in range(1, 16):
        x = x + (
            model.talker.code_predictor.get_input_embeddings()[j - 1](b["codec_ids"][:, :, j])
            * b["codec_mask"].unsqueeze(-1)
        )
    out = model.talker(
        inputs_embeds=shift_for_causal_lm(x),
        attention_mask=shift_for_causal_lm(b["attention_mask"]),
        labels=shift_for_causal_lm(b["codec_0_labels"]),
        output_hidden_states=True,
    )
    pm = subtalker_pred_mask(b["codec_mask"])
    hidden = out.hidden_states[0][-1][pm[:, :-1]]
    codec_ids = b["codec_ids"][b["codec_mask"]]
    sub_logits, _ = model.talker.forward_sub_talker_finetune(codec_ids, hidden)
    sub = torch.nn.functional.cross_entropy(
        sub_logits.float().reshape(-1, sub_logits.shape[-1]), codec_ids[:, 1:].reshape(-1)
    )
    return out.loss + SUB_TALKER_WEIGHT * sub


def train(args: argparse.Namespace) -> None:
    import torch
    from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel
    from safetensors.torch import save_file
    from torch.utils.data import DataLoader
    from transformers import AutoConfig

    from .manifest import read_manifest
    from .vendor.qwen_ft_dataset import TTSDataset

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tts = Qwen3TTSModel.from_pretrained(MODEL_ID, device_map=args.device, dtype=torch.bfloat16)
    model = tts.model
    for p in model.parameters():
        p.requires_grad_(False)
    params = inject_lora(model, args.rank)
    print(f"LoRA params: {sum(p.numel() for p in params) / 1e6:.1f}M", flush=True)

    rows = read_manifest(args.manifest)
    ds = TTSDataset(rows, tts.processor, AutoConfig.from_pretrained(MODEL_ID))
    dl = DataLoader(ds, batch_size=1, shuffle=True, collate_fn=ds.collate_fn)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=WEIGHT_DECAY)
    model.train()
    step, t0 = 0, time.time()
    for ep in range(args.epochs):
        total, i = 0.0, -1
        for i, batch in enumerate(dl):
            batch = {k: v.to(args.device) for k, v in batch.items()}
            loss = _forward_loss(model, batch)
            (loss / args.accum).backward()
            total += loss.item()
            if is_step_boundary(i, len(dl), args.accum):
                torch.nn.utils.clip_grad_norm_(params, GRAD_CLIP)
                opt.step()
                opt.zero_grad()
                step += 1
                print(
                    f"ep {ep} it {i + 1}/{len(dl)} step {step} "
                    f"loss {total / (i + 1):.3f} {time.time() - t0:.0f}s",
                    flush=True,
                )
                if args.max_steps and step >= args.max_steps:
                    break
        state = filter_lora_state(dict(model.talker.named_parameters()))
        state = {k: v.detach().cpu().contiguous() for k, v in state.items()}
        save_file(state, str(out_dir / adapter_filename(ep)))
        print(f"saved epoch {ep} avg loss {total / (i + 1):.3f}", flush=True)
        if args.max_steps and step >= args.max_steps:
            break
    (out_dir / "args.json").write_text(json.dumps(vars(args), default=str), encoding="utf-8")


def load_adapter(model, adapter_path: str, rank: int = 16):
    """Inject the same LoRA config as training and load the adapter (bf16, strict on unknown keys)."""
    import torch
    from peft import LoraConfig, inject_adapter_in_model
    from safetensors.torch import load_file

    inject_adapter_in_model(LoraConfig(**lora_config_kwargs(rank, dropout=0.0)), model.talker)
    state = {k: v.to(torch.bfloat16) for k, v in load_file(adapter_path).items()}
    check_adapter_load(model.talker.load_state_dict(state, strict=False))


def synth(args: argparse.Namespace) -> None:
    import subprocess

    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    text = Path(args.text_file).read_text(encoding="utf-8").strip()
    tts = Qwen3TTSModel.from_pretrained(MODEL_ID, device_map=args.device, dtype=torch.bfloat16)
    load_adapter(tts.model, args.adapter, args.rank)
    tts.model.eval()
    prompt = tts.create_voice_clone_prompt(ref_audio=args.ref, x_vector_only_mode=True)
    kwargs = {**GENERATION_KWARGS, "max_new_tokens": args.max_new_tokens}
    for i in range(args.n):
        torch.manual_seed(seed_for(i))
        wavs, sr = tts.generate_voice_clone(text=text, voice_clone_prompt=prompt, **kwargs)
        path = str(out_dir / output_name(args.tag, i))
        sf.write(path, wavs[0], sr)
        for cmd in post_commands(path, args.post, args.opus):
            subprocess.run(cmd, check=True)
        print(f"wrote {path}", flush=True)


def push(args: argparse.Namespace) -> None:
    from voiceclone.hub import push_adapter, render_model_card

    meta = json.loads(Path(args.meta).read_text(encoding="utf-8"))
    url = push_adapter(
        args.repo_id,
        args.adapter,
        render_model_card(meta),
        extra_files=args.extra,
        private=not args.public,
        subfolder=args.subfolder,
    )
    print(f"published {url} ({'public' if args.public else 'private'})", flush=True)


def index(args: argparse.Namespace) -> None:
    from voiceclone.hub import render_index_card, upload_index_card

    variants = []
    for spec in args.meta:
        sub, _, path = spec.partition("=")
        meta = json.loads(Path(path).read_text(encoding="utf-8"))
        meta["subfolder"] = sub
        variants.append(meta)
    card = render_index_card(args.speaker, variants, code_url=args.code_url, speaker_name=args.speaker_name)
    url = upload_index_card(args.repo_id, card, private=not args.public)
    print(f"published index {url} ({'public' if args.public else 'private'})", flush=True)


def _meta_spec(value: str) -> str:
    sub, sep, path = value.partition("=")
    if not sep or not sub or not path:
        raise argparse.ArgumentTypeError("expected SUBFOLDER=path.json, e.g. notes=meta_notes.json")
    return value


# --- CLI --------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="voiceclone.lora")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="LoRA fine-tune on a manifest with audio_codes")
    t.add_argument("--manifest", required=True, help="JSONL produced by `prepare codes`")
    t.add_argument("--out", required=True, help="directory for lora_ep{N}.safetensors")
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--rank", type=int, default=16)
    t.add_argument("--accum", type=int, default=4)
    t.add_argument("--max-steps", type=int, default=0, help="stop after N optimizer steps (0 = off)")
    t.add_argument("--device", default="mps")
    t.set_defaults(fn=train)

    y = sub.add_parser("synth", help="generate speech with a trained adapter")
    y.add_argument("--adapter", required=True, help="lora_ep{N}.safetensors")
    y.add_argument("--ref", required=True, help="reference wav (same speaker as training)")
    y.add_argument("--text-file", required=True)
    y.add_argument("--out-dir", required=True)
    y.add_argument("--n", type=int, default=3, help="samples (seeds 100, 101, ...)")
    y.add_argument("--tag", default="sample", help="output prefix, e.g. spk_b-video")
    y.add_argument("--rank", type=int, default=16, help="must match the training rank")
    y.add_argument("--max-new-tokens", type=int, default=GENERATION_KWARGS["max_new_tokens"])
    y.add_argument("--post", action="store_true", help="also write <name>.post.wav (ffmpeg chain)")
    y.add_argument("--opus", action="store_true", help="also export Opus/Ogg for WhatsApp")
    y.add_argument("--device", default="mps")
    y.set_defaults(fn=synth)

    u = sub.add_parser("push", help="publish an adapter + model card to a Hugging Face model repo (private by default)")
    u.add_argument("--repo-id", required=True, help="e.g. your-user/spk-b-hybrid")
    u.add_argument("--adapter", required=True, help="lora_ep{N}.safetensors")
    u.add_argument("--meta", required=True, help="model metadata JSON (see examples/model_meta.example.json)")
    u.add_argument("--extra", action="append", default=[], help="extra file to upload (repeatable), e.g. args.json")
    u.add_argument("--public", action="store_true", help="make the repo public (default: private)")
    u.add_argument("--subfolder", default=None, help="upload under <subfolder>/ (one repo per speaker, one folder per variant)")
    u.set_defaults(fn=push)

    x = sub.add_parser("index", help="render and upload the root README of a per-speaker repo from variant metas")
    x.add_argument("--repo-id", required=True, help="e.g. your-user/qwen3-tts-lora-spk-b")
    x.add_argument("--speaker", required=True, help="speaker code used in the code repository")
    x.add_argument("--speaker-name", default=None, help="display name for private model cards (optional)")
    x.add_argument("--meta", action="append", required=True, type=_meta_spec, metavar="SUBFOLDER=PATH",
                   help="variant meta JSON, subfolder = key before '=' (repeatable), e.g. notes=meta_notes.json")
    x.add_argument("--code-url", default=None, help="link to the code repository")
    x.add_argument("--public", action="store_true", help="make the repo public (default: private)")
    x.set_defaults(fn=index)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.fn(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
