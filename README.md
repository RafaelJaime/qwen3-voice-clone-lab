# qwen3-voice-clone-lab

A documented experiment: clone a consenting speaker's voice from WhatsApp-style voice notes with [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS), first **zero-shot** (no training), then by **fine-tuning** with the official scripts, and compare.

| Notebook | What it does | Hardware |
| --- | --- | --- |
| [`notebooks/01_zero_shot_clone.ipynb`](notebooks/01_zero_shot_clone.ipynb) | Extract notes, keep one speaker, build a ~90 s reference, generate, verify, export Opus for WhatsApp | Apple Silicon (MPS) or CUDA |
| [`notebooks/02_finetune.ipynb`](notebooks/02_finetune.ipynb) | Build a single-speaker dataset, fine-tune `Qwen3-TTS-12Hz-1.7B-Base` with upstream `finetuning/`, compare with zero-shot | Dataset on a laptop, training on a rented CUDA GPU |

The notebooks are thin: the logic lives in [`src/voiceclone`](src/voiceclone) and is covered by tests that need no model, network or real chat data.

## Consent and responsible use

- **Clone only voices whose owner agreed**, ideally in writing and for a stated purpose.
- **Check the speaker of every note.** Chats contain forwarded notes from other people. Do not train on or clone anyone who did not agree.
- **Disclose AI-generated audio** whenever you share it. Do not use it to deceive, impersonate or defraud.
- Voice notes, transcripts, speaker embeddings and checkpoints are personal data. They stay local: `data/`, `outputs/`, `models/` and all audio and database files are git-ignored. Do not publish them.
- This repo contains no real names, numbers, chats, transcripts or audio. Notebooks ship with cleared outputs; keep them that way (`jupyter nbconvert --clear-output --inplace notebooks/*.ipynb` before committing).

## Requirements

- Python **3.12** (3.13+ is too new for the torch builds this stack needs), [uv](https://docs.astral.sh/uv/)
- `ffmpeg`, and [whisper.cpp](https://github.com/ggml-org/whisper.cpp) (`whisper-cli`) with a model such as `ggml-large-v3-turbo-q5_0.bin`
- ~4 GB of disk for `Qwen/Qwen3-TTS-12Hz-1.7B-Base` (Apache-2.0), downloaded on first use
- Reading WhatsApp Desktop data: macOS with the desktop app signed in; the terminal may need Full Disk Access
- Fine-tuning: a rented **CUDA** GPU (the 1.7B full fine-tune does not fit a 24 GB Mac)

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install -e ".[dev,tts]"
.venv/bin/jupyter lab
```

Warnings about a missing SoX binary or `flash-attn` are harmless for inference. On Apple Silicon set `PYTORCH_ENABLE_MPS_FALLBACK=1` (the notebooks do).

Run the tests (they need only the `dev` extra):

```bash
.venv/bin/python -m pytest -q
```

## Step by step

1. **Read the notes.** `voiceclone.whatsapp` opens `ChatStorage.sqlite` read-only and lists received voice notes (`ZMESSAGETYPE = 3`, `ZISFROMME = 0`) of one chat. Convert them to 16 kHz mono WAV.
2. *(Optional)* **Recover expired media.** `voiceclone.decrypt` decrypts CDN downloads with the stored key (HKDF `"WhatsApp Audio Keys"` + AES-CBC + truncated HMAC). CDN links expire after a few weeks (HTTP 403), so this only works for recent notes.
3. **Filter by speaker.** Embed each note with the Qwen3-TTS speaker encoder (`x_vector_only_mode=True`), group them (`voiceclone.speakers`), confirm by ear, keep the target group.
4. **Reference.** Transcribe with whisper.cpp, correct every transcript, concatenate ~80-90 s of clean speech.
5. **Generate** with `create_voice_clone_prompt` and `generate_voice_clone`, verify by transcribing the output back.
6. **Export** with `ffmpeg -c:a libopus -b:a 32k -application voip` (`voiceclone.audio.whatsapp_export_cmd`).
7. **Fine-tune** (notebook 02): segment into 3-15 s utterances at 24 kHz, transcribe, write `train_raw.jsonl` (`audio`, `text`, `ref_audio`), run upstream `prepare_data.py` then `sft_12hz.py` on a CUDA GPU, generate with `generate_custom_voice`.

## Results and lessons

- **Speaker filtering is essential.** Same-speaker embedding similarity was ~0.98-0.99 and different speakers ~0.94-0.96. Everything is high, so the clustering is *relative*: choose the cut from your own data and verify by ear.
- **Reference matters more than quantity.** ~80-90 s of clean concatenated speech with an accurate, punctuated transcript worked well (in-context mode uses the transcript).
- **Write the target text the way the speaker talks**: fillers, short clauses. Polished prose sounds read aloud and "AI".
- **Loanwords** from another language may be mispronounced; spell them phonetically in the target language.
- **Always verify** by transcribing the generated audio.
- Defaults: temperature 0.9, top_k 50, repetition_penalty 1.05; vary the seed (`torch.manual_seed`) for different takes.
- Speed on an M5 (bf16, MPS): model load ~10-80 s, ~9 s of audio in ~15-50 s.

## Limitations

- **WhatsApp shows exported audio as a file, not a voice note.** The voice-note bubble only appears for audio recorded in the app. A documented workaround is a virtual microphone (for example BlackHole) plus recording in WhatsApp Desktop. This repo does not use unofficial WhatsApp APIs.
- The media-recovery helper only works while CDN links are alive.
- The WhatsApp database layout is undocumented and may change between app versions. `ZFLAGS` did not reliably identify forwarded notes, hence the speaker filter.
- Fine-tuning needs roughly **30-60 minutes** of clean single-speaker audio. With much less, expect overfitting; zero-shot is the better choice there.
- The upstream fine-tuning scripts support **single-speaker** SFT only, produce a custom-voice model (one speaker id), and `sft_12hz.py` expects `flash_attention_2`.
- GPU memory needs of the 1.7B fine-tune were not measured here.

## Layout

```
src/voiceclone/   whatsapp, decrypt, audio, segmentation, speakers, manifest, tts
tests/            pytest, synthetic fixtures only
notebooks/        01_zero_shot_clone, 02_finetune (no outputs committed)
```

## License

Code in this repository: Apache-2.0. [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) and its models are Apache-2.0, copyright the Qwen team; the fine-tuning commands follow the upstream scripts. You are responsible for lawful, consented use of any voice you process.
