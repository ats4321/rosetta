"""Measure activation and SAE throughput on this machine and estimate SAE training time.

The training-step timing uses random inputs and a throwaway SAE; no SAE is trained or saved.
Run it with nothing else using the GPU.
"""

import json
import statistics
import tempfile
import time
from collections.abc import Callable
from itertools import islice
from pathlib import Path

import torch

from rosetta import data
from rosetta.core import (
    GPT2_REVISION,
    GPT2_SMALL,
    ActivationSource,
    ActivationSpec,
    load_gpt2_small,
    load_pretrained_sae,
    pick_device,
    synchronize,
    write_cache,
)
from rosetta.metrics import evaluate
from rosetta.provenance import run_manifest

LAYER, HOOK, CONTEXT, D_MODEL, D_SAE = 8, "hook_resid_pre", 128, 768, 24_576
REPEATS, BATCH = 3, 32
CACHE_TOKENS, EVAL_TOKENS = 262_144, 65_536
TRAIN_BATCH, TRAIN_STEPS = 4096, 40
TARGET_TOKENS = 300_000_000  # training length of the published SAE
OUT = Path(__file__).parents[1] / "results" / "throughput"

# Sourced inputs to the GPU estimate; nothing here was measured by us.
GPU = {
    "published_hours": 3.0,
    "published_tokens": 300_000_000,
    "published_note": "Bloom (2024): ~3 hours for a 25k-feature SAE on 300M tokens. The GPU for "
    "that run is not stated; an A6000 is named for an earlier 20-hour, 1B-token run.",
    "price_usd_per_hour": 0.89,
    "price_note": "RunPod on-demand RTX 4090, https://www.runpod.io/pricing, read 2026-12-21",
}


def rate(tokens: int, device: str, work: Callable[[], object]) -> dict:
    """Tokens per second over REPEATS timed runs, after one untimed run."""
    work()
    rates = []
    for _ in range(REPEATS):
        synchronize(device)
        start = time.perf_counter()
        work()
        synchronize(device)
        rates.append(tokens / (time.perf_counter() - start))
    return {
        "tokens_per_run": tokens,
        "tokens_per_second": round(statistics.median(rates)),
        "runs": [round(r) for r in rates],
    }


def training_step(device: str) -> Callable[[], None]:
    """TRAIN_STEPS Adam steps of a plain ReLU + L1 SAE on random data."""
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(TRAIN_BATCH, D_MODEL, generator=gen).to(device)
    w_dec = torch.nn.functional.normalize(torch.randn(D_SAE, D_MODEL, generator=gen), dim=-1)
    params = [w_dec.T.clone(), w_dec, torch.zeros(D_SAE), torch.zeros(D_MODEL)]
    params = [p.to(device).requires_grad_() for p in params]
    w_enc, w_dec, b_enc, b_dec = params
    optimizer = torch.optim.Adam(params, lr=4e-4)

    def steps() -> None:
        for _ in range(TRAIN_STEPS):
            features = torch.relu((x - b_dec) @ w_enc + b_enc)
            error = features @ w_dec + b_dec - x
            loss = error.pow(2).sum(-1).mean() + 8e-5 * features.sum(-1).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    return steps


def main() -> None:
    device = pick_device()
    manifest = run_manifest(device)
    model = load_gpt2_small(device)
    spec = ActivationSpec(
        model=GPT2_SMALL,
        model_revision=GPT2_REVISION,
        weights_processed=True,
        layer=LAYER,
        hook=HOOK,
        dataset=data.DATASET,
        dataset_revision=data.DATASET_REVISION,
        split=data.split_id("train", [0]),
        context_size=CONTEXT,
        n_tokens=CACHE_TOKENS,
        dtype="float16",
        seed=0,
    )
    tokenize = data.gpt2_tokenize(model.bridge.tokenizer)

    def token_batches(n_tokens: int) -> list[torch.Tensor]:
        stream = data.iter_token_batches(tokenize, "train", 0, CONTEXT, BATCH, shards=[0])
        return list(islice(stream, n_tokens // (BATCH * CONTEXT)))

    batches = token_batches(CACHE_TOKENS)

    def cache_to_disk() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            write_cache(ActivationSource(model, batches, spec), Path(tmp) / "cache")

    def activations_only() -> None:
        for _ in ActivationSource(model, batches, spec):
            pass

    measured = {
        "tokenization": rate(CACHE_TOKENS, device, lambda: token_batches(CACHE_TOKENS)),
        "activations_only": rate(CACHE_TOKENS, device, activations_only),
        "activation_caching_float16": rate(CACHE_TOKENS, device, cache_to_disk),
    }
    sae = load_pretrained_sae(
        "gpt2-small-res-jb",
        "blocks.8.hook_resid_pre",
        "57d08a4fd333fbf18caf3fbea63ceeb88e2f50d9",
        weights_processed=True,
        device=device,
    )
    eval_batches = batches[: EVAL_TOKENS // (BATCH * CONTEXT)]
    measured["sae_evaluation"] = rate(
        EVAL_TOKENS, device, lambda: evaluate(model, sae, eval_batches)
    )
    measured["sae_training_step_random_data"] = rate(
        TRAIN_BATCH * TRAIN_STEPS, device, training_step(device)
    )

    seconds_per_token = sum(
        1 / measured[k]["tokens_per_second"]
        for k in ("tokenization", "activations_only", "sae_training_step_random_data")
    )
    gpu_hours = GPU["published_hours"] * TARGET_TOKENS / GPU["published_tokens"]
    result = {
        "settings": {
            "layer": LAYER,
            "hook": HOOK,
            "context_size": CONTEXT,
            "batch_contexts": BATCH,
            "d_sae": D_SAE,
            "train_batch_tokens": TRAIN_BATCH,
            "repeats": REPEATS,
        },
        "measured": measured,
        "estimate_300M_tokens": {
            "this_machine_hours": round(TARGET_TOKENS * seconds_per_token / 3600, 1),
            "this_machine_basis": "tokenization, activations and training steps run one after "
            "another; excludes shuffling, logging and evaluation",
            "rented_gpu_hours": gpu_hours,
            "rented_gpu_usd": round(gpu_hours * GPU["price_usd_per_hour"], 2),
            "rented_gpu_basis": GPU,
            "float16_cache_gigabytes": round(TARGET_TOKENS * D_MODEL * 2 / 1e9),
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
