# Local LoRA fine-tune on Apple Silicon (MPS)

## Objective
Fine-tune Qwen3-TTS 12Hz 1.7B Base with LoRA on a Mac (MPS, no CUDA, no rented GPU),
reproducibly from this repository, and compare three training sets for one consenting
speaker: voice notes only, video audio only, and a hybrid of both.

## Problem / why
- The official `finetuning/sft_12hz.py` needs flash-attn/CUDA and full fine-tuning of 1.7B
  does not fit in 24 GB unified memory.
- The official script also has three loss bugs (open upstream PR QwenLM/Qwen3-TTS#399):
  missing `text_projection` on text embeddings, double-shifted talker labels and a
  double-shifted sub-talker loss. With them the base model scores loss ~9 (worse than
  chance, ~7.6) and the trained adapter produces noise; with the fixes the base model
  scores ~2 and training converges.
- Prototype (scratchpad) proved it: 97 clips / 14 min, 6 epochs, ~13 min total on M-series,
  adapter ~75 MB, speaker similarity 0.984 (zero-shot) -> ~0.99 (LoRA epoch 3).

## Scope
- Library code in `src/voiceclone/` with tests (pure logic unit-tested; model code thin).
- CLI entry points for long runs (train / synthesize) so they can run in background.
- Notebook `notebooks/03_local_lora_mps.ipynb` documenting the three experiments.
- Optional light post-processing chain (ffmpeg) for generated audio.
- No personal data in the repo: speakers are `spk_a`, `spk_b`; all audio under `data/`
  and `outputs/` (gitignored).

## Constraints
- Python 3.12 venv, `qwen-tts` 0.0.6, `peft`; device `mps` with `PYTORCH_ENABLE_MPS_FALLBACK=1`.
- Inference must mirror the training layout: `language="Auto"`, `non_streaming_mode=True`,
  x-vector-only prompt; cap `max_new_tokens`.
- Strict TDD: RED -> GREEN -> REFACTOR. Runner: `~/.claude/bin/testsem -- 'cd <repo> && .venv/bin/python -m pytest -q'`.
- Work-unit commits, Conventional Commits, no AI attribution lines.
- Push / PR are the user's decision.

## TDD
- Mode: strict, source: user global config (Strict TDD Mode: enabled). Runner: pytest via testsem.

## Tasks
- [x] T1 Whisper-JSON segment merging + training manifest builder (from voice notes or long videos), tests. Route: delegated writer (2+ non-trivial files).
- [x] T2 LoRA trainer module + CLI with PR #399 loss fixes (mask/label alignment helpers unit-tested), LoRA save/load. Route: delegated writer.
- [x] T3 LoRA synthesis CLI (Auto language, non-streaming, x-vector prompt, token cap) + post-processing command builder, tests. Route: delegated writer.
- [x] T4 Notebook 03 + README section. Route: delegated writer.
- [x] T5 Run experiment B-video (video-only) from the repo code; record losses, samples, similarity. Route: inline (runs only).
- [x] T6 Run experiment B-hybrid (notes + video); record and compare with B-notes and B-video. Scheduled by the user for 2026-12-12 00:00 (detached waiter, `caffeinate -i`).
- [x] T7 Hugging Face publishing: `voiceclone.hub` (model card renderer from a metadata JSON + private upload of adapter/args/card), `lora push` CLI, notebook cells for upload, tests. Route: delegated writer (2+ non-trivial files).
- [x] T8 Publish the repository on GitHub, account RafaelJaime, **private** for now (user: "Sí, en privado"); no data or models (gitignore + history scan clean).
- [ ] T9 Upload the three adapters (notes, video, hybrid) to private HF repos with full cards; pick which experiment to improve from the comparison.

## Acceptance criteria
- `pytest` green; notebook runs top to bottom on MPS given `data/` inputs.
- Three adapters trained from repo code with logged per-epoch loss.
- Comparison table (Whisper text accuracy + speaker similarity) in the notebook/README.

## Data (local, gitignored)
- `data/spk_b/video24/` 9 video audio tracks, 24 kHz mono, ~80.8 min.
- `data/spk_b/whisper_video/` whisper.cpp JSON transcripts (in progress).
- Voice notes set for spk_b: 82 notes (~17 min) -> 97 clips (~14 min), prototype in scratchpad.

## Progress / evidence
- Branch `feat/local-lora-mps` created from `main` (c26e924).
- T1 a573de7: `clips.py`, `prepare.py` (clips/combine/stats/codes), manifest helpers. RED: collection errors (no `voiceclone.clips`/`prepare`); GREEN after fix of empty-segment drop in parser: suite 74 passed.
- T2 94899e5: `lora.py` train + vendored upstream dataset (`vendor/qwen_ft_dataset.py`), `lora` extra in pyproject. RED: ModuleNotFoundError `voiceclone.lora`; GREEN: 89 passed. Imports and mask helper verified with torch in the prototype venv. Training smoke run NOT done: a whisper-cli job was running (pgrep), so no GPU smoke per instructions.
- T3 3079c47: synth subcommand, `audio.postprocess_cmd`, `post_commands`. RED: ImportError GENERATION_KWARGS; GREEN: 95 passed. Real ffmpeg run of post + opus chain on a synthetic tone worked. Synth model path not exercised (no model run).
- T4 6f5b866: `notebooks/03_local_lora_mps.ipynb` (16 cells, no outputs, nbformat valid) + README section.
- Note: manifest rows carry an extra `duration` key (used by `stats`); `language` defaults to `Spanish` in rows as in the prototype (inference still uses `Auto`).

- T5 (2026-12-11): `outputs/spk_b/spk_b-video2`, 417 clips / 77.7 min, 4 epochs, avg loss per epoch 3.084 / 2.749 / 2.363 / 1.970, 8306 s (swap thrash slowed epoch 1; ~10 min/epoch normally). First attempt `spk_b-video` killed by the Claude Code background-shell reaper at epoch 3 (kept, ep0-2); relaunched with `nohup ... & disown`.
  - Whisper check (Flowmode ad text): ep3 sample 3 complete text, sample 2 complete with small errors, sample 1 truncated; ep2 samples add hallucinated tails. Brand heard as "Flumaut/Flumod" (notes model: "Flumode").
  - Speaker similarity (Qwen x-vector cosine vs centroids; real held-out clips: notes 0.989/0.943, video 0.953/0.990 [notes-centroid/video-centroid]): video ep3 samples 0.969-0.971 / 0.972-0.977; notes-prototype ep3 samples 0.985-0.991 / 0.941-0.956; zero-shot 0.982-0.984 / 0.948-0.955.
- Hybrid data: `hybrid_raw.jsonl` 514 clips / 91.8 min, `hybrid_codes.jsonl` encoded (514 rows).

- T7 413419f + 5b9438f (writer; RED: ModuleNotFoundError voiceclone.hub; GREEN 114) + card fix (loss rows named after `lora_epN` files, no "later epochs" claim; RED 2 failures, GREEN 115).
- T8: private repo https://github.com/RafaelJaime/qwen3-voice-clone-lab, main + feat/local-lora-mps pushed.

- T9 partial (2026-12-11): private HF repos RafaelJaime/qwen3-tts-lora-spk-b-notes (prototype notes adapter lora_ep3, copied to outputs/spk_b/spk_b-notes-proto) and RafaelJaime/qwen3-tts-lora-spk-b-video (lora_ep3 + args.json), cards from outputs/spk_b/meta_{notes,video}.json; verified private=True via model_info. Hybrid sample synthesis chained after HYBRID_DONE (outputs/spk_b/synth_hybrid.log).

- User asked to keep variants together: bb4579e (writer; RED ImportError render_index_card; GREEN 139) adds `push --subfolder` and `index`. Published private RafaelJaime/qwen3-tts-lora-spk-b with notes/ and video/ subfolders + root index card (verified private=True and file list). The two per-variant repos (-notes, -video) were deleted on 2026-12-16 at the user's request after verifying identical adapter sha256 in the combined repo. The combined repo was then renamed to RafaelJaime/qwen3-tts-lora-david (private); cards show the display name via the optional `speaker_name` meta key / `index --speaker-name`, while this public code repo keeps the code `spk_b`.

- T6 (2026-12-12 00:00-00:28): spk_b-hybrid 514 clips / 91.8 min, losses 3.163/2.816/2.416/2.030, 1667 s (no memory pressure). Whisper: ep3 samples 1-2 full script (no hallucinated tails), sample 3 stops before last sentence; ep2 stops early. Similarity ep3: 0.965-0.980 vs notes, 0.971-0.977 vs video (best average of all samples, 0.976). Pushed to RafaelJaime/qwen3-tts-lora-spk-b/hybrid + index updated (private verified).

## Next step
- User listens and picks which variant to improve. Previously planned (done): Whisper + similarity on hybrid samples, meta_hybrid.json (subfolder hybrid), push to RafaelJaime/qwen3-tts-lora-spk-b --subfolder hybrid, re-run index, then compare all three and decide which to improve.
