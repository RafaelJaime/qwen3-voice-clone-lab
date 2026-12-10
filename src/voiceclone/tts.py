"""Thin glue around ``qwen_tts`` so notebooks stay short.

Heavy imports (torch, qwen_tts) are lazy: the rest of the package and its tests
work without them. These helpers need the model and are exercised in the
notebooks; ``speaker_embedding`` and ``pick_device`` are unit-tested with fakes.
"""

from __future__ import annotations

import numpy as np

BASE_MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"


def pick_device(cuda: bool, mps: bool) -> str:
    if cuda:
        return "cuda:0"
    return "mps" if mps else "cpu"


def detect_device() -> str:
    import torch

    return pick_device(torch.cuda.is_available(), torch.backends.mps.is_available())


def load_base_model(model_id: str = BASE_MODEL_ID, device: str | None = None):
    """Load a Qwen3-TTS model in bfloat16 on the best available device."""
    import torch
    from qwen_tts import Qwen3TTSModel

    return Qwen3TTSModel.from_pretrained(
        model_id, device_map=device or detect_device(), dtype=torch.bfloat16
    )


def speaker_embedding(model, wav_path: str) -> np.ndarray:
    """Unit-norm speaker embedding of one note (x-vector only mode, no transcript needed)."""
    prompt = model.create_voice_clone_prompt(ref_audio=wav_path, x_vector_only_mode=True)
    vec = prompt[0].ref_spk_embedding.float().flatten().cpu().numpy()
    return vec / np.linalg.norm(vec)


def build_prompt(model, ref_wav: str, ref_text: str):
    """Reusable in-context-learning prompt: reference audio plus its exact transcript."""
    return model.create_voice_clone_prompt(ref_audio=ref_wav, ref_text=ref_text)


def synthesize(model, prompt, text: str, language: str = "Spanish", seed: int | None = None):
    """Generate speech with a cloned voice. Returns ``(waveform, sample_rate)``."""
    if seed is not None:
        import torch

        torch.manual_seed(seed)
    wavs, sr = model.generate_voice_clone(text=text, language=language, voice_clone_prompt=prompt)
    return wavs[0], sr
