import pytest
import torch
from transformer_lens.config import TransformerBridgeConfig
from transformer_lens.model_bridge import TransformerBridge

from rosetta.core import ActivationSpec, LanguageModel, SAEMetadata


@pytest.fixture
def tiny_model():
    """Two-layer random transformer; no download. d_vocab covers the real BOS id."""
    cfg = TransformerBridgeConfig(
        n_layers=2,
        d_model=16,
        n_ctx=16,
        d_head=8,
        n_heads=2,
        d_vocab=50257,
        d_mlp=32,
        act_fn="gelu",
        normalization_type="LN",
        seed=0,
    )
    return LanguageModel(TransformerBridge.boot_native(cfg, device="cpu"), "tiny", "none", True)


class IdentitySAE:
    """Perfect reconstruction: features are the positive and negative parts of x."""

    n_features = 32

    def __init__(self, layer=1, hook="hook_resid_pre", weights_processed=True):
        self.metadata = SAEMetadata(
            "identity", "tiny", layer, hook, 16, weights_processed, 8, "test", "none"
        )

    def encode(self, x):
        return torch.cat([x.relu(), (-x).relu()], -1)

    def decode(self, features):
        return features[..., :16] - features[..., 16:]


@pytest.fixture
def identity_sae():
    return IdentitySAE


@pytest.fixture
def spec():
    return ActivationSpec(
        model="tiny",
        model_revision="none",
        weights_processed=True,
        layer=1,
        hook="hook_resid_pre",
        dataset="random",
        dataset_revision="none",
        split="test",
        context_size=8,
        n_tokens=64,
        dtype="float32",
        seed=0,
    )
