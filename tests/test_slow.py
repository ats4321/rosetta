"""Checks against the real model, SAE and dataset. Run with `pytest -m slow`."""

import pytest
import torch

from rosetta.core import load_gpt2_small, load_pretrained_sae, logits_from_residual, residual_at
from rosetta.data import BOS, gpt2_tokenize, iter_token_batches

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def tokens():
    from transformers import AutoTokenizer

    tokenize = gpt2_tokenize(AutoTokenizer.from_pretrained("gpt2"))
    return next(iter_token_batches(tokenize, "train", 0, batch_size=4, shards=[0]))


@pytest.mark.parametrize("processed", [True, False])
def test_split_forward_pass_equals_full_pass(tokens, processed):
    model = load_gpt2_small(weights_processed=processed)
    assert (tokens[:, 0] == BOS).all()
    with torch.no_grad():
        full = model.bridge(tokens.to(model.device), prepend_bos=False)
    for layer, hook in ((8, "hook_resid_pre"), (11, "hook_resid_post")):
        resumed = logits_from_residual(model, residual_at(model, tokens, layer, hook), layer, hook)
        torch.testing.assert_close(resumed, full, atol=2e-3, rtol=1e-4)


def test_pretrained_sae_loads_at_pinned_revision():
    sae = load_pretrained_sae(
        "gpt2-small-res-jb",
        "blocks.8.hook_resid_pre",
        "57d08a4fd333fbf18caf3fbea63ceeb88e2f50d9",
        weights_processed=True,
    )
    assert (sae.n_features, sae.metadata.layer, sae.metadata.hook) == (24576, 8, "hook_resid_pre")
    with pytest.raises(Exception, match="Revision|revision|404"):
        load_pretrained_sae(
            "gpt2-small-res-jb", "blocks.8.hook_resid_pre", "0" * 40, weights_processed=True
        )
