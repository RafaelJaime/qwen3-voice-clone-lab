"""Data-preparation CLI: ``python -m voiceclone.prepare {clips,combine,stats,codes}``."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Iterable, Iterator

from .clips import build_rows
from .manifest import combine_manifests, dataset_advice, read_manifest, total_duration, write_rows

TOKENIZER_ID = "Qwen/Qwen3-TTS-Tokenizer-12Hz"
# Small batches: 32 clips of up to 16 s exhausted 24 GB unified memory on MPS (swap thrash).
BATCH_SIZE = 4


def batched(items: Iterable, n: int) -> Iterator[list]:
    batch: list = []
    for item in items:
        batch.append(item)
        if len(batch) >= n:
            yield batch
            batch = []
    if batch:
        yield batch


def encode_codes(
    input_jsonl: str,
    output_jsonl: str,
    device: str = "mps",
    tokenizer_id: str = TOKENIZER_ID,
    batch_size: int = BATCH_SIZE,
) -> int:
    """Add ``audio_codes`` to every row (same as upstream ``prepare_data.py``). Needs the model."""
    from qwen_tts import Qwen3TTSTokenizer

    tokenizer = Qwen3TTSTokenizer.from_pretrained(tokenizer_id, device_map=device)
    rows = read_manifest(input_jsonl)
    out_rows: list[dict] = []
    for batch in batched(rows, batch_size):
        enc = tokenizer.encode([r["audio"] for r in batch])
        for code, row in zip(enc.audio_codes, batch):
            out_rows.append({**row, "audio_codes": code.cpu().tolist()})
        _release_device_cache(device)
        print(f"encoded {len(out_rows)}/{len(rows)}", flush=True)
    Path(output_jsonl).write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + "\n", encoding="utf-8"
    )
    return len(out_rows)


def _cmd_clips(a: argparse.Namespace) -> int:
    plan = build_rows(
        a.whisper_dir, a.wav_dir, a.out_dir, ref_audio=a.ref_audio, language=a.language
    )
    if not plan:
        print("no clips produced")
        return 1
    rows = [p.row for p in plan]
    print(f"{len(rows)} clips, {total_duration(rows) / 60:.1f} min")
    if a.dry_run:
        return 0
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    for p in plan:
        subprocess.run(p.cmd, check=True)
    write_rows(rows, a.manifest)
    print(f"wrote {a.manifest}")
    return 0


def _cmd_combine(a: argparse.Namespace) -> int:
    rows = combine_manifests(a.inputs, a.out, ref_audio=a.ref_audio)
    print(f"{len(rows)} clips -> {a.out}")
    return 0


def _cmd_stats(a: argparse.Namespace) -> int:
    rows = read_manifest(a.manifest)
    secs = total_duration(rows)
    print(f"{len(rows)} clips, {secs / 60:.1f} min. {dataset_advice(secs)}")
    return 0


def _release_device_cache(device: str) -> None:
    if device.startswith("mps"):
        import torch

        torch.mps.empty_cache()


def _cmd_codes(a: argparse.Namespace) -> int:
    n = encode_codes(
        a.input, a.output, device=a.device, tokenizer_id=a.tokenizer, batch_size=a.batch_size
    )
    print(f"encoded {n} clips -> {a.output}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="voiceclone.prepare")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("clips", help="whisper JSON + wavs -> clips + raw manifest")
    c.add_argument("--whisper-dir", required=True)
    c.add_argument("--wav-dir", required=True)
    c.add_argument("--out-dir", required=True)
    c.add_argument("--manifest", required=True)
    c.add_argument("--ref-audio", required=True)
    c.add_argument("--language", default="Spanish")
    c.add_argument("--dry-run", action="store_true")
    c.set_defaults(fn=_cmd_clips)

    m = sub.add_parser("combine", help="concatenate manifests (hybrid experiment)")
    m.add_argument("inputs", nargs="+")
    m.add_argument("--out", required=True)
    m.add_argument("--ref-audio")
    m.set_defaults(fn=_cmd_combine)

    s = sub.add_parser("stats", help="clip count and total duration of a manifest")
    s.add_argument("manifest")
    s.set_defaults(fn=_cmd_stats)

    k = sub.add_parser("codes", help="add audio_codes with the 12Hz tokenizer")
    k.add_argument("--input", required=True)
    k.add_argument("--output", required=True)
    k.add_argument("--device", default="mps")
    k.add_argument("--tokenizer", default=TOKENIZER_ID)
    k.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    k.set_defaults(fn=_cmd_codes)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
