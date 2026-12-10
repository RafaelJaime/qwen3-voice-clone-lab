import numpy as np

from voiceclone.tts import pick_device, speaker_embedding


class FakeTensor:
    def __init__(self, arr):
        self._arr = np.asarray(arr)

    def float(self):
        return self

    def flatten(self):
        return FakeTensor(self._arr.flatten())

    def cpu(self):
        return self

    def numpy(self):
        return self._arr


class FakeItem:
    def __init__(self, arr):
        self.ref_spk_embedding = FakeTensor(arr)


class FakeModel:
    def __init__(self, arr):
        self.arr = arr
        self.calls = []

    def create_voice_clone_prompt(self, **kwargs):
        self.calls.append(kwargs)
        return [FakeItem(self.arr)]


def test_speaker_embedding_is_flat_and_unit_norm():
    model = FakeModel([[3.0, 4.0]])
    emb = speaker_embedding(model, "note.wav")
    assert emb.shape == (2,)
    assert np.isclose(np.linalg.norm(emb), 1.0)


def test_speaker_embedding_uses_x_vector_only_mode():
    model = FakeModel([[1.0, 0.0]])
    speaker_embedding(model, "note.wav")
    assert model.calls == [{"ref_audio": "note.wav", "x_vector_only_mode": True}]


def test_pick_device_prefers_cuda_then_mps_then_cpu():
    assert pick_device(cuda=True, mps=True) == "cuda:0"
    assert pick_device(cuda=False, mps=True) == "mps"
    assert pick_device(cuda=False, mps=False) == "cpu"
