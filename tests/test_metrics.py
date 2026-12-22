import math

import pytest
import torch

from rosetta.core import SAE, residual_at
from rosetta.data import BOS
from rosetta.metrics import EvalStats, evaluate, next_token_loss

# Three tokens, d=2. Errors: (0,0), (0,1), (1,0) -> squared 0, 1, 1.
X = torch.tensor([[1.0, 0.0], [0.0, 2.0], [2.0, 1.0]])
X_HAT = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
# Active features per token: 1, 2, 0. Feature 3 never fires.
FEATURES = torch.tensor([[1.0, 0, 0, 0], [0.5, 3.0, 0, 0], [0, 0, 0, 0]])
ALL = torch.ones(3, dtype=torch.bool)


def test_reconstruction_metrics_by_hand():
    stats = EvalStats()
    stats.update(X, X_HAT, FEATURES, ALL)
    r = stats.summarize()
    assert r["n_tokens"] == 3
    assert r["l0"] == pytest.approx(3 / 3)
    assert r["mse"] == pytest.approx(2 / 6)  # squared error 2 over 3 tokens x 2 dims
    # mean (1, 1); squared deviations 1, 2, 1 -> total variance 4
    assert r["fve"] == pytest.approx(1 - 2 / 4)
    # per token: 1 - 0/1, 1 - 1/4, 1 - 1/5
    assert r["fve_uncentered"] == pytest.approx((1 + 0.75 + 0.8) / 3)
    assert r["n_dead"] == 2
    assert r["alive_fraction"] == pytest.approx(0.5)
    assert r["n_dense"] == 2  # features 0 and 1 fire on 2/3 and 1/3 of tokens


def test_batching_does_not_change_results():
    whole, split = EvalStats(), EvalStats()
    whole.update(X, X_HAT, FEATURES, ALL)
    split.update(X[:1], X_HAT[:1], FEATURES[:1], ALL[:1])
    split.update(X[1:], X_HAT[1:], FEATURES[1:], ALL[1:])
    assert split.summarize() == pytest.approx(whole.summarize())


def test_mask_drops_tokens():
    stats = EvalStats()
    stats.update(X, X_HAT, FEATURES, torch.tensor([True, True, False]))
    r = stats.summarize()
    assert r["n_tokens"] == 2
    assert r["l0"] == pytest.approx(1.5)
    assert r["mse"] == pytest.approx(1 / 4)


def test_dense_threshold():
    features = torch.zeros(10, 2)
    features[0, 0] = 1  # exactly 10%: not dense
    features[:2, 1] = 1  # 20%: dense
    stats = EvalStats()
    x = torch.randn(10, 2)
    stats.update(x, x, features, torch.ones(10, dtype=torch.bool))
    assert stats.summarize()["n_dense"] == 1


def test_loss_recovered_by_hand():
    stats = EvalStats()
    ce = {"clean": (4.0, 2), "sae": (6.0, 2), "zero": (12.0, 2)}  # means 2, 3, 6
    stats.update(X, X_HAT, FEATURES, ALL, ce)
    r = stats.summarize()
    assert r["ce_increase"] == pytest.approx(1.0)
    assert r["loss_recovered"] == pytest.approx((6 - 3) / (6 - 2))


def test_next_token_loss_by_hand():
    logits = torch.zeros(1, 3, 4)  # uniform over 4 tokens
    logits[0, 1, 2] = math.log(3)  # position 1: p(token 2) = 3/6
    loss, count = next_token_loss(logits, torch.tensor([[0, 1, 2]]))
    assert count == 2
    assert loss == pytest.approx(math.log(4) + math.log(2))


def test_bootstrap_interval_contains_estimate():
    stats = EvalStats()
    for i in range(20):
        x = torch.randn(50, 4, generator=torch.manual_seed(i))
        stats.update(x, 0.9 * x, x, torch.ones(50, dtype=torch.bool))
    r = stats.summarize(n_bootstrap=200)
    for name, (low, high) in r["ci95"].items():
        assert low <= r[name] + 1e-9 and high >= r[name] - 1e-9, name


@pytest.mark.parametrize("hook", ["hook_resid_pre", "hook_resid_post"])
def test_perfect_sae_recovers_all_loss(tiny_model, identity_sae, hook):
    sae = identity_sae(layer=1, hook=hook)
    assert isinstance(sae, SAE)
    for r in evaluate(tiny_model, sae, [torch.randint(0, 100, (4, 8))]).values():
        r = r.summarize()
        assert r["fve"] == pytest.approx(1, abs=1e-6)
        assert r["l0"] == pytest.approx(16)  # exactly one sign per dimension
        assert r["ce_increase"] == pytest.approx(0, abs=1e-6)
        assert r["loss_recovered"] == pytest.approx(1, abs=1e-4)


def test_losses_match_hooked_forward_passes(tiny_model, identity_sae):
    """The split forward pass equals an ordinary full run with a replacement hook."""
    sae = identity_sae()
    sae.decode = lambda f: 0.5 * (f[..., :16] - f[..., 16:])
    tokens = torch.randint(0, 100, (4, 8))
    tokens[:, 0] = BOS
    result = {k: v.summarize() for k, v in evaluate(tiny_model, sae, [tokens]).items()}
    x = residual_at(tiny_model, tokens, 1, "hook_resid_pre")

    def loss(replacement):
        logits = tiny_model.bridge.run_with_hooks(
            tokens,
            fwd_hooks=[("blocks.1.hook_resid_pre", lambda v, hook: replacement)],
            prepend_bos=False,
        )
        total, n = next_token_loss(logits, tokens)
        return total / n

    keep_bos = 0.5 * x
    keep_bos[:, 0] = x[:, 0]
    zero_keep_bos = torch.zeros_like(x)
    zero_keep_bos[:, 0] = x[:, 0]
    assert result["all"]["ce_clean"] == pytest.approx(loss(x))
    assert result["all"]["ce_sae"] == pytest.approx(loss(0.5 * x))
    assert result["all"]["ce_zero_ablation"] == pytest.approx(loss(torch.zeros_like(x)))
    assert result["exclude_bos"]["ce_sae"] == pytest.approx(loss(keep_bos))
    assert result["exclude_bos"]["ce_zero_ablation"] == pytest.approx(loss(zero_keep_bos))
    assert result["all"]["n_tokens"] == 32 and result["exclude_bos"]["n_tokens"] == 28


def test_weight_processing_mismatch_is_an_error(tiny_model, identity_sae):
    sae = identity_sae(weights_processed=False)
    batches = [torch.randint(0, 100, (2, 8))]
    with pytest.raises(ValueError, match="weights_processed"):
        evaluate(tiny_model, sae, batches)
    evaluate(tiny_model, sae, batches, allow_weight_mismatch=True)
