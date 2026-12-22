"""Evaluate the published layer-8 SAE on held-out text.

Protocol, fixed before the run: results/reproduction/PROTOCOL.md
"""

import json
import time
from dataclasses import asdict
from itertools import islice
from pathlib import Path

from rosetta import data
from rosetta.core import load_gpt2_small, load_pretrained_sae, pick_device
from rosetta.metrics import evaluate
from rosetta.provenance import run_manifest

RELEASE, SAE_ID = "gpt2-small-res-jb", "blocks.8.hook_resid_pre"
SAE_REVISION = "57d08a4fd333fbf18caf3fbea63ceeb88e2f50d9"
CONTEXT, BATCH, SEED, BOOTSTRAP = 128, 32, 0, 2000
MAIN_BATCHES = 256  # 256 * 32 * 128 = 1,048,576 tokens
CONTROL_BATCHES = 32  # 131,072 tokens
OUT = Path(__file__).parents[1] / "results" / "reproduction"

# Layer 8 row of the table in Bloom (2024), and the tolerances in PROTOCOL.md.
PUBLISHED = {
    "source": "https://www.lesswrong.com/posts/f9EgfLSurAiqRJySD/"
    "open-source-sparse-autoencoders-for-all-residual-stream",
    "variance_explained": 0.9257,
    "l0": 65.47,
    "alive_fraction": 1.0,
    "ce_sae": 3.45,
    "ce_clean": 3.3,
}


def main() -> None:
    device = pick_device()
    manifest = run_manifest(device)
    sae = load_pretrained_sae(RELEASE, SAE_ID, SAE_REVISION, weights_processed=True, device=device)

    def run(processed: bool, n_batches: int) -> tuple[dict, float]:
        model = load_gpt2_small(device, weights_processed=processed)
        batches = data.iter_token_batches(
            data.gpt2_tokenize(model.bridge.tokenizer), "heldout", SEED, CONTEXT, BATCH
        )
        start = time.perf_counter()
        stats = evaluate(
            model, sae, islice(batches, n_batches), allow_weight_mismatch=not processed
        )
        seconds = time.perf_counter() - start
        return {k: v.summarize(BOOTSTRAP, SEED) for k, v in stats.items()}, seconds

    main_result, seconds = run(True, MAIN_BATCHES)
    control, _ = run(False, CONTROL_BATCHES)

    primary = main_result["all"]
    published_increase = PUBLISHED["ce_sae"] - PUBLISHED["ce_clean"]
    checks = [
        ("variance_explained", primary["fve_uncentered"], PUBLISHED["variance_explained"], 0.01),
        ("l0", primary["l0"], PUBLISHED["l0"], 0.1 * PUBLISHED["l0"]),
        ("ce_increase", primary["ce_increase"], published_increase, 0.05),
        ("alive_fraction", primary["alive_fraction"], PUBLISHED["alive_fraction"], 0.01),
    ]
    comparison = {
        name: {
            "ours": ours,
            "published": round(published, 4),
            "difference": ours - published,
            "tolerance": round(tolerance, 4),
            "agrees": abs(ours - published) <= tolerance,
        }
        for name, ours, published, tolerance in checks
    }
    result = {
        "sae": asdict(sae.metadata) | {"n_features": sae.n_features},
        "data": {
            "dataset": data.DATASET,
            "revision": data.DATASET_REVISION,
            "split": data.split_id("heldout"),
            "context_size": CONTEXT,
            "batch_size": BATCH,
            "seed": SEED,
            "tokens_main": MAIN_BATCHES * BATCH * CONTEXT,
            "tokens_control": CONTROL_BATCHES * BATCH * CONTEXT,
        },
        "published": PUBLISHED,
        "comparison": comparison,
        "main": main_result,
        "control_raw_weights": control,
        "eval_seconds_main": round(seconds, 1),
    }
    (OUT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
