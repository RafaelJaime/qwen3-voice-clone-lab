import numpy as np
import pytest

from voiceclone.lora import (
    TARGET_MODULES,
    adapter_filename,
    build_parser,
    filter_lora_state,
    is_step_boundary,
    lora_config_kwargs,
    shift_for_causal_lm,
    subtalker_pred_mask,
)


def test_lora_config_defaults_match_prototype():
    cfg = lora_config_kwargs()
    assert cfg == {
        "r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    }
    assert cfg["target_modules"] == list(TARGET_MODULES)


def test_lora_alpha_follows_rank_and_inference_has_no_dropout():
    assert lora_config_kwargs(rank=8)["lora_alpha"] == 16
    assert lora_config_kwargs(rank=8, dropout=0.0)["lora_dropout"] == 0.0


def test_subtalker_mask_is_codec_mask_shifted_one_step_left():
    codec_mask = np.array([[False, False, True, True, True, False]])
    pm = subtalker_pred_mask(codec_mask)
    assert pm.tolist() == [[False, True, True, True, False, False]]
    assert pm.shape == codec_mask.shape
    assert codec_mask.tolist() == [[False, False, True, True, True, False]]  # input untouched


def test_subtalker_mask_last_position_is_false():
    pm = subtalker_pred_mask(np.array([[True, True, True]]))
    assert pm.tolist() == [[True, True, False]]


def test_subtalker_hidden_selection_uses_input_without_last_step():
    codec_mask = np.array([[False, True, True, False]])
    hidden = np.arange(3)[None, :]  # model ran on t-1 positions
    selected = hidden[subtalker_pred_mask(codec_mask)[:, :-1]]
    assert selected.tolist() == [0, 1]
    assert len(selected) == codec_mask.sum()


def test_shift_for_causal_lm_drops_last_step_only():
    x = np.arange(8).reshape(1, 4, 2)
    assert shift_for_causal_lm(x).shape == (1, 3, 2)
    assert np.array_equal(shift_for_causal_lm(x), x[:, :-1])
    labels = np.array([[-100, 5, 6, 7]])
    assert shift_for_causal_lm(labels).tolist() == [[-100, 5, 6]]


def test_filter_lora_state_keeps_only_lora_params():
    named = {
        "layers.0.q_proj.base_layer.weight": 1,
        "layers.0.q_proj.lora_A.default.weight": 2,
        "layers.0.q_proj.lora_B.default.weight": 3,
        "norm.weight": 4,
    }
    assert filter_lora_state(named) == {
        "layers.0.q_proj.lora_A.default.weight": 2,
        "layers.0.q_proj.lora_B.default.weight": 3,
    }


def test_adapter_filename():
    assert adapter_filename(0) == "lora_ep0.safetensors"
    assert adapter_filename(12) == "lora_ep12.safetensors"


@pytest.mark.parametrize(
    "i,n,accum,expected",
    [(0, 10, 4, False), (3, 10, 4, True), (7, 10, 4, True), (9, 10, 4, True), (8, 10, 4, False)],
)
def test_step_boundary_every_accum_and_at_epoch_end(i, n, accum, expected):
    assert is_step_boundary(i, n, accum) is expected


def test_train_parser_defaults():
    a = build_parser().parse_args(["train", "--manifest", "m.jsonl", "--out", "o"])
    assert (a.epochs, a.lr, a.rank, a.accum, a.max_steps) == (3, 2e-4, 16, 4, 0)
    assert a.device == "mps"


def test_train_parser_overrides():
    a = build_parser().parse_args(
        ["train", "--manifest", "m", "--out", "o", "--epochs", "6", "--lr", "1e-4",
         "--rank", "32", "--accum", "2", "--max-steps", "1"]
    )
    assert (a.epochs, a.lr, a.rank, a.accum, a.max_steps) == (6, 1e-4, 32, 2, 1)
