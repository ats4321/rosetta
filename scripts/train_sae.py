"""Train SAEs on GPT-2 small, layer 8, hook_resid_pre. Protocol: results/training/PROTOCOL.md

  train_sae.py pilot --concurrent TEXT                 learning-rate pilot, 10M tokens per rate,
                                                       plus one extra rate if the best is at an edge
  train_sae.py sweep --lr-from-pilot --concurrent TEXT topk_k64 and the ReLU replica, 300M tokens
  train_sae.py short --lr-from-pilot --concurrent TEXT k=32, k=128 and 12,288 features, 50M tokens

Every mode resumes from its last checkpoint when rerun.

Results go to results/training/<run>/; checkpoints and SAE weights to
$ROSETTA_CACHE/training/<run>/ (not committed).
"""

import argparse
import hashlib
import json
import math
import os
import shutil
from dataclasses import asdict
from itertools import islice
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # deterministic cuBLAS

import torch  # noqa: E402

from rosetta import data  # noqa: E402
from rosetta.core import (  # noqa: E402
    GPT2_REVISION,
    GPT2_SMALL,
    ActivationSource,
    ActivationSpec,
    SAEMetadata,
    load_gpt2_small,
    pick_device,
)
from rosetta.metrics import evaluate  # noqa: E402
from rosetta.provenance import run_manifest  # noqa: E402
from rosetta.train.sae import SAEConfig  # noqa: E402
from rosetta.train.trainer import (  # noqa: E402
    VALIDATION_SHARD,
    ShuffleBuffer,
    Trainer,
    training_token_batches,
)

LAYER, HOOK, CONTEXT, SEED = 8, "hook_resid_pre", 128, 0
SHARDS = [0, 1, 2, 3]  # 458,333,440 tokens: results/training/token_counts.json
BATCH_TOKENS = 4096
SWEEP_STEPS = 73_243  # 300,003,328 tokens
SHORT_STEPS = 12_208  # 50,003,968 tokens
PILOT_STEPS = 2_442  # 10,002,432 tokens
PILOT_LRS = (5.4e-5, 1.63e-4, 4.9e-4)  # centred on 2e-4 / sqrt(24576 / 2**14)
VAL_TOKENS = 131_072
CHECKPOINT_STEPS = 2_560  # 10,485,760 tokens
SWEEP_MARKS = sorted({*range(25_000_000, 300_000_001, 25_000_000), 215_000_000, 240_000_000})
SHORT_MARKS = [15_000_000, 25_000_000, 40_000_000, 50_000_000]
# Convergence window (millions of tokens): the last 25M before the decay, and the end.
WINDOWS = {"sweep": (215, 240, 300), "short": (15, 40, 50)}
ROOT = Path(__file__).parents[1]
RESULTS = ROOT / "results" / "training"
CACHE = Path(os.environ.get("ROSETTA_CACHE", Path.home() / ".cache" / "rosetta")) / "training"


def topk(name: str, n: int, k: int, lr_24k: float, warmup: int = 1000) -> SAEConfig:
    """TopK settings from PROTOCOL.md; learning rate scaled as 1/sqrt(n) (Gao et al. 3.1.2)."""
    return SAEConfig(
        name, "topk", n, lr=lr_24k * math.sqrt(24_576 / n), warmup_steps=warmup,
        decay_fraction=0.2, k=k,
    )  # fmt: skip


def relu_replica(name: str = "relu_l1_replica", n: int = 24_576) -> SAEConfig:
    """The gpt2-small-res-jb recipe: constant LR 4e-4, L1 8e-5, raw inputs, torch Adam eps."""
    return SAEConfig(
        name, "relu", n, lr=4e-4, warmup_steps=0, decay_fraction=0.0, l1=8e-5,
        adam_eps=1e-8, normalize_input=False,
    )  # fmt: skip


def pilot_settings(lrs) -> dict:
    configs = [topk(f"topk_k64_lr{lr:.2e}", 24_576, 64, lr) for lr in lrs]
    return dict(configs=configs, steps=PILOT_STEPS, buffer=524_288, forward=128,
                ckpt=1280, log_every=100, val_tokens=VAL_TOKENS,
                marks=[PILOT_STEPS * BATCH_TOKENS])  # fmt: skip


def run_settings(mode: str, lr: float) -> dict:
    if mode == "sweep":
        configs = [topk("topk_k64", 24_576, 64, lr), relu_replica()]
        steps, marks = SWEEP_STEPS, SWEEP_MARKS
    else:  # short: reported as shorter-budget runs
        configs = [
            topk("topk_k32", 24_576, 32, lr),
            topk("topk_k128", 24_576, 128, lr),
            topk("topk_k64_n12288", 12_288, 64, lr),
        ]
        steps, marks = SHORT_STEPS, SHORT_MARKS
    return dict(configs=configs, steps=steps, buffer=524_288, forward=128,
                ckpt=CHECKPOINT_STEPS, log_every=100, val_tokens=VAL_TOKENS,
                marks=marks)  # fmt: skip


def train(run: str, settings: dict, device: str, model) -> Trainer:
    tokenize = data.gpt2_tokenize(model.bridge.tokenizer)
    metadata = SAEMetadata(
        name=f"rosetta/{run}", model=GPT2_SMALL, layer=LAYER, hook=HOOK, d_in=768,
        weights_processed=True, context_size=CONTEXT, source="local", revision="unreleased",
    )  # fmt: skip
    total, forward = settings["steps"], settings["forward"]
    read = (total * BATCH_TOKENS + settings["buffer"]) // (forward * CONTEXT) + 1

    def make_source(skip: int):
        batches = training_token_batches(tokenize, SHARDS, SEED, CONTEXT, forward, skip=skip)
        spec = ActivationSpec(
            model=GPT2_SMALL, model_revision=GPT2_REVISION, weights_processed=True, layer=LAYER,
            hook=HOOK, dataset=data.DATASET, dataset_revision=data.DATASET_REVISION,
            split=data.split_id("train", SHARDS), context_size=CONTEXT,
            n_tokens=(read - skip) * forward * CONTEXT, dtype="float32", seed=SEED,
        )  # fmt: skip
        return ActivationSource(model, batches, spec)

    val = []
    if settings["val_tokens"]:
        stream = data.iter_token_batches(
            tokenize, "train", SEED, CONTEXT, 32, shards=[VALIDATION_SHARD]
        )
        val = list(islice(stream, settings["val_tokens"] // (32 * CONTEXT)))

    def validate(saes) -> dict:
        out = {}
        for sae in saes:
            stats = evaluate(model, sae, val)
            ex, al = stats["exclude_bos"].summarize(), stats["all"].summarize()
            out[sae.config.name] = {
                "fve": ex["fve"], "l0": ex["l0"], "ce_increase": ex["ce_increase"],
                "fve_uncentered_all": al["fve_uncentered"], "n_dead_val": ex["n_dead"],
            }  # fmt: skip
        return out

    buffer = ShuffleBuffer(settings["buffer"], BATCH_TOKENS, seed=SEED)
    trainer = Trainer(settings["configs"], metadata, total, buffer, device)
    trainer.train(
        make_source, CACHE / run, checkpoint_every=settings["ckpt"],
        log_every=settings["log_every"], eval_at_tokens=settings["marks"],
        evaluate=validate if val else None,
    )  # fmt: skip
    return trainer


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def finish(run: str, trainer: Trainer, manifest: dict, extra: dict) -> dict:
    """Save final SAEs to the cache; copy logs and write results to results/training/run."""
    out = RESULTS / run
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for sae in trainer.saes:
        path = sae.save(CACHE / run / "final" / sae.config.name) / "sae.safetensors"
        files[sae.config.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    for log in ("train_log.jsonl", "val_log.jsonl"):
        if (CACHE / run / log).exists():
            shutil.copy(CACHE / run / log, out / log)
    last = {r["sae"]: r for r in read_jsonl(out / "train_log.jsonl")}
    result = {
        "run": run,
        "configs": [asdict(c) for c in trainer.configs],
        "seed": SEED,
        "shards": SHARDS,
        "batch_tokens": BATCH_TOKENS,
        "steps": trainer.step,
        "tokens_trained": trainer.step * BATCH_TOKENS,
        "wall_clock_seconds": round(trainer.elapsed, 1),
        "final_train_log": last,
        "sae_sha256": files,
        **extra,
    }
    (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return result


def convergence(val_log: list[dict], window: tuple[int, int, int]) -> dict:
    """PROTOCOL.md criteria over the last 25M tokens at constant LR (window[0] to window[1]
    million tokens), plus the change over the decay phase for information."""
    m0, m1, m2 = window
    by = {}
    for r in val_log:
        by.setdefault(r["sae"], {})[r["tokens"] // 1_000_000] = r
    out = {}
    for name, rows in by.items():
        if not {m0, m1, m2} <= rows.keys():
            out[name] = {"complete": False}
            continue
        a, b, end = rows[m0], rows[m1], rows[m2]
        d_fve, d_ce = b["fve"] - a["fve"], b["ce_increase"] - a["ce_increase"]
        d_l0 = (b["l0"] - a["l0"]) / a["l0"]
        out[name] = {
            "window_million_tokens": [m0, m1], "fve_gain": d_fve, "ce_increase_change": d_ce,
            "l0_rel_change": d_l0,
            "converged": d_fve < 0.005 and abs(d_ce) < 0.005 and abs(d_l0) < 0.05,
            "fve_gain_decay_phase": end["fve"] - b["fve"],
        }  # fmt: skip
    return out


def run_pilot(device: str, model, manifest: dict) -> float:
    """The grid, plus one rate a factor of 3 beyond the edge if the best is at an edge."""
    lrs = list(PILOT_LRS)
    trainer = train("pilot", settings := pilot_settings(lrs), device, model)
    final = {r["sae"]: r for r in read_jsonl(CACHE / "pilot" / "val_log.jsonl")}
    names = [c.name for c in settings["configs"]]
    best = max(names, key=lambda k: final[k]["fve"])
    extra_lr = {names[0]: lrs[0] / 3, names[-1]: lrs[-1] * 3}.get(best)
    if extra_lr:
        extra = train("pilot_extra", pilot_settings([extra_lr]), device, model)
        final |= {r["sae"]: r for r in read_jsonl(CACHE / "pilot_extra" / "val_log.jsonl")}
        finish("pilot_extra", extra, manifest, {})
        lrs.append(extra_lr)
        names.append(extra.configs[0].name)
        best = max(names, key=lambda k: final[k]["fve"])
    chosen = lrs[names.index(best)]
    finish("pilot", trainer, manifest, {
        "validation": final, "best": best, "extra_rate_run": extra_lr, "chosen_lr": chosen,
    })  # fmt: skip
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=["pilot", "sweep", "short"])
    parser.add_argument("--concurrent", required=True, help="other GPU work during the run")
    parser.add_argument("--lr", type=float, help="TopK LR at n=24,576")
    parser.add_argument("--lr-from-pilot", action="store_true", help="use the pilot's choice")
    args = parser.parse_args()

    device = pick_device()
    torch.manual_seed(SEED)
    manifest = run_manifest(device) | {"concurrent_gpu_work": args.concurrent}
    model = load_gpt2_small(device)
    if args.mode == "pilot":
        print(json.dumps({"chosen_lr": run_pilot(device, model, manifest)}))
        return
    lr = args.lr
    if args.lr_from_pilot:
        lr = json.loads((RESULTS / "pilot" / "results.json").read_text())["chosen_lr"]
    if lr is None:
        parser.error("give --lr or --lr-from-pilot")
    trainer = train(args.mode, run_settings(args.mode, lr), device, model)
    val_log = read_jsonl(CACHE / args.mode / "val_log.jsonl")
    extra = {"convergence": convergence(val_log, WINDOWS[args.mode])}
    if args.mode == "short":
        extra["note"] = "shorter-budget runs: 50M tokens, not the pretrained SAE's 300M"
    result = finish(args.mode, trainer, manifest, extra)
    print(json.dumps({k: v for k, v in result.items() if k != "configs"}, indent=2))


if __name__ == "__main__":
    main()
