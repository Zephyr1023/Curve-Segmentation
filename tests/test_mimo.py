"""Tests for MIMO forward/step parity and parameter growth."""

import pytest
import torch

from mamba3 import create_toy_model, get_device


DEVICE = get_device()
SEQLEN = 64
PREFIX_LEN = 32
THRESHOLD = 1e-3


def _make_tokens() -> torch.Tensor:
    torch.manual_seed(42)
    return torch.randint(0, 32, (1, SEQLEN), device=DEVICE)


def _forward_step_max_diff(model) -> float:
    tokens = _make_tokens()
    model.eval()
    with torch.no_grad():
        logits_fwd, _ = model(tokens)
        logits_prefix, cache = model(tokens[:, :PREFIX_LEN])
        step_logits = [logits_prefix]
        for t in range(PREFIX_LEN, SEQLEN):
            logit_t, cache = model(tokens[:, t:t + 1], cache)
            step_logits.append(logit_t)
        logits_step = torch.cat(step_logits, dim=1)
    return float((logits_fwd - logits_step).abs().max().item())


@pytest.mark.parametrize(
    ("label", "model"),
    [
        ("mimo", create_toy_model(d_model=64, n_layer=1, vocab_size=32, use_mimo=True, mimo_rank=4)),
        ("siso", create_toy_model(d_model=64, n_layer=1, vocab_size=32, use_mimo=False)),
    ],
)
def test_fwd_step_parity(label, model):
    max_diff = _forward_step_max_diff(model)
    assert max_diff < THRESHOLD, f"{label} forward/step max diff {max_diff:.2e} >= {THRESHOLD:.2e}"


def test_mimo_has_more_parameters_than_siso():
    model_mimo = create_toy_model(d_model=64, n_layer=1, vocab_size=32, use_mimo=True, mimo_rank=4)
    model_siso = create_toy_model(d_model=64, n_layer=1, vocab_size=32, use_mimo=False)
    n_mimo = sum(p.numel() for p in model_mimo.parameters())
    n_siso = sum(p.numel() for p in model_siso.parameters())
    assert n_mimo > n_siso
