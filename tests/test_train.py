import json

import pytest
import torch

from rosetta.core import SAEMetadata
from rosetta.metrics import evaluate
from rosetta.train.sae import SAEConfig, TrainableSAE, load_trained_sae
from rosetta.train.trainer import ShuffleBuffer, Trainer, lr_at, training_token_batches

D, N_TRUE, ACTIVE = 32, 64, 4  # synthetic: 64 true features in 32 dims, 4 active per token
CTX, POS = 4, 64  # one source batch = 256 tokens
META = SAEMetadata("test", "synthetic", 0, "hook_resid_pre", D, True, POS, "test", "none")


def true_features() -> torch.Tensor:
    w = torch.randn(N_TRUE, D, generator=torch.Generator().manual_seed(123))
    return torch.nn.functional.normalize(w, dim=-1)


def synthetic_source(skip: int):
    """Batch i depends only on i, so skipping is exact. Token id 1 is never BOS."""
    dictionary = true_features()

    def gen():
        i = skip
        while True:
            g = torch.Generator().manual_seed(i)
            idx = torch.rand(CTX * POS, N_TRUE, generator=g).argsort(-1)[:, :ACTIVE]
            coef = torch.zeros(CTX * POS, N_TRUE).scatter(
                -1, idx, 1 + torch.rand(CTX * POS, ACTIVE, generator=g)
            )
            yield torch.ones(CTX, POS, dtype=torch.long), (coef @ dictionary).view(CTX, POS, D)
            i += 1

    return gen()


def topk_config(**kw) -> SAEConfig:
    base = dict(
        name="topk",
        kind="topk",
        n_features=128,
        k=ACTIVE,
        lr=3e-3,
        warmup_steps=20,
        decay_fraction=0.2,
        k_aux=16,
        dead_tokens=20_000,
    )
    return SAEConfig(**(base | kw))


def read_log(directory) -> list[dict]:
    return [json.loads(r) for r in (directory / "train_log.jsonl").read_text().splitlines()]


def make_trainer(configs, total_steps) -> Trainer:
    return Trainer(configs, META, total_steps, ShuffleBuffer(2048, 256, seed=0), "cpu")


def test_trainer_recovers_known_sparse_features(tmp_path):
    trainer = make_trainer([topk_config()], total_steps=1500)
    trainer.train(synthetic_source, tmp_path, checkpoint_every=400, log_every=10)
    rows = read_log(tmp_path)
    assert rows[-1]["nmse"] < 0.15 * rows[0]["nmse"]
    cos = true_features() @ trainer.saes[0].W_dec.detach().T  # [true, learned]
    recovered = (cos.max(-1).values > 0.9).float().mean()
    assert recovered >= 0.9, f"only {recovered:.0%} of true features recovered"


def test_relu_l1_reduces_loss(tmp_path):
    cfg = SAEConfig("relu", "relu", 128, lr=1e-3, warmup_steps=0, decay_fraction=0.0, l1=1e-3)
    trainer = make_trainer([cfg], total_steps=300)
    trainer.train(synthetic_source, tmp_path, checkpoint_every=100, log_every=10)
    rows = read_log(tmp_path)
    assert rows[-1]["loss"] < 0.5 * rows[0]["loss"]


def test_resume_after_interruption_is_exact(tmp_path):
    configs = [topk_config(), topk_config(name="topk8", k=8, seed=1)]
    whole = make_trainer(configs, total_steps=48)
    whole.train(synthetic_source, tmp_path / "whole", checkpoint_every=8)

    first = make_trainer(configs, total_steps=48)
    first.train(synthetic_source, tmp_path / "split", checkpoint_every=8, stop_after=24)
    assert first.step == 24
    resumed = make_trainer(configs, total_steps=48)  # a fresh process would do the same
    resumed.train(synthetic_source, tmp_path / "split", checkpoint_every=8)

    assert resumed.step == 48
    for a, b in zip(whole.saes, resumed.saes, strict=True):
        for (name, x), y in zip(a.state_dict().items(), b.state_dict().values(), strict=True):
            assert torch.equal(x, y), name
    for a, b in zip(whole.optimizers, resumed.optimizers, strict=True):
        for sa, sb in zip(a.state.values(), b.state.values(), strict=True):
            assert all(torch.equal(sa[k], sb[k]) for k in sa)
    whole_log = (tmp_path / "whole" / "train_log.jsonl").read_text().splitlines()
    split_log = (tmp_path / "split" / "train_log.jsonl").read_text().splitlines()
    strip = [{k: v for k, v in json.loads(r).items() if k != "seconds"} for r in whole_log]
    assert strip == [{k: v for k, v in json.loads(r).items() if k != "seconds"} for r in split_log]


def test_checkpoints_must_fall_on_buffer_boundaries(tmp_path):
    with pytest.raises(ValueError, match="multiple"):
        make_trainer([topk_config()], 16).train(synthetic_source, tmp_path, checkpoint_every=6)


@pytest.mark.parametrize("kind", ["topk", "relu"])
def test_saved_and_reloaded_sae_give_identical_metrics(tiny_model, tmp_path, kind):
    meta = SAEMetadata("t", "tiny", 1, "hook_resid_pre", 16, True, 8, "test", "none")
    cfg = SAEConfig(kind, kind, 64, lr=1e-3, warmup_steps=0, decay_fraction=0, k=4, l1=1e-3)
    sae = TrainableSAE(cfg, meta)
    sample = torch.randn(512, 16)
    sae.initialize(sample, torch.ones(512, dtype=torch.bool))
    with torch.no_grad():
        sae.b_enc.normal_()  # make sure every tensor round-trips, not just the defaults
    reloaded = load_trained_sae(sae.save(tmp_path / kind))

    tokens = torch.randint(0, 1000, (4, 8), generator=torch.Generator().manual_seed(0))
    tokens[:, 0] = 50256
    batches = [tokens[:2], tokens[2:]]
    before = {k: v.summarize() for k, v in evaluate(tiny_model, sae, batches).items()}
    after = {k: v.summarize() for k, v in evaluate(tiny_model, reloaded, batches).items()}
    assert before == after


def test_training_loader_refuses_heldout_and_validation_shards():
    def never(texts):
        raise AssertionError("must fail before reading any data")

    with pytest.raises(ValueError, match="not 79"):
        training_token_batches(never, [0, 79], seed=0, context_size=128, batch_contexts=32)
    with pytest.raises(ValueError, match="validation"):
        training_token_batches(never, [78], seed=0, context_size=128, batch_contexts=32)


def test_lr_schedule():
    cfg = topk_config(lr=1.0, warmup_steps=10, decay_fraction=0.2)
    assert lr_at(cfg, 0, 100) == pytest.approx(0.1)
    assert lr_at(cfg, 9, 100) == pytest.approx(1.0)
    assert lr_at(cfg, 79, 100) == pytest.approx(1.0)
    assert lr_at(cfg, 80, 100) == pytest.approx(1.0)
    assert lr_at(cfg, 90, 100) == pytest.approx(0.5)
    assert lr_at(cfg, 99, 100) == pytest.approx(0.05)


def test_shuffle_buffer_emits_every_token_once_per_half():
    buffer = ShuffleBuffer(1024, 256, seed=0)
    source = (
        (
            torch.ones(1, 256, dtype=torch.long),
            torch.arange(i * 256, (i + 1) * 256.0).view(1, 256, 1),
        )
        for i in range(8)
    )
    seen = torch.cat([x for x, _ in buffer.batches(source)]).flatten()
    # 8 source batches = 2048 tokens; halves emitted: 512 + 512 + 512 (last 512 stay kept)
    assert len(seen) == 1536 and len(seen.unique()) == 1536
