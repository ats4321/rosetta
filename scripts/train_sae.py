"""Train SAEs on GPT-2 small, layer 8, hook_resid_pre. Protocol: results/training/PROTOCOL.md

  train_sae.py equivalence --concurrent TEXT   tiny run; on CUDA, compare with the MPS reference
  train_sae.py smoke --concurrent TEXT         256 steps of the sweep, interrupted and resumed;
                                               measures speed and projects the cost
  train_sae.py pilot --concurrent TEXT         learning-rate pilot, 10M tokens
  train_sae.py sweep --lr LR --concurrent TEXT the five configs, 300M tokens; rerun to resume

Results go to results/training/<run>/; checkpoints and SAE weights to
$ROSETTA_CACHE/training/<run>/ (not committed).
"""

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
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
PILOT_STEPS = 2_442  # 10,002,432 tokens
PILOT_LRS = (5.4e-5, 1.63e-4, 4.9e-4)  # centred on 2e-4 / sqrt(24576 / 2**14)
MAC_RATE_5_CONFIGS = 3_014  # tokens/s, the five-config estimate in PROTOCOL.md
USD_PER_HOUR = 0.89  # RunPod RTX 4090, Secure Cloud
VAL_TOKENS = 131_072
EVAL_MARKS = sorted({*range(25_000_000, 300_000_001, 25_000_000), 215_000_000, 240_000_000})
ROOT = Path(__file__).parents[1]
RESULTS = ROOT / "results" / "training"
CACHE = Path(os.environ.get("ROSETTA_CACHE", Path.home() / ".cache" / "rosetta")) / "training"
EQUIVALENCE_TOLERANCE = {"loss_rel": 0.02, "fve_abs": 0.005, "l0_rel": 0.05, "ce_abs": 0.01}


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


def sweep_configs(lr: float) -> list[SAEConfig]:
    return [
        topk("topk_k32", 24_576, 32, lr),
        topk("topk_k64", 24_576, 64, lr),
        topk("topk_k128", 24_576, 128, lr),
        topk("topk_k64_n12288", 12_288, 64, lr),
        relu_replica(),
    ]


def run_settings(mode: str, args) -> dict:
    if mode == "equivalence":
        configs = [topk("topk_tiny", 1024, 16, 1e-3, warmup=10), relu_replica("relu_tiny", 1024)]
        return dict(configs=configs, steps=128, buffer=131_072, forward=32, ckpt=128,
                    log_every=1, val_tokens=32_768, marks=[128 * BATCH_TOKENS])  # fmt: skip
    if mode == "smoke":
        return dict(configs=sweep_configs(args.lr), steps=256, buffer=524_288, forward=128,
                    ckpt=128, log_every=64, val_tokens=0, marks=[])  # fmt: skip
    if mode == "pilot":
        configs = [topk(f"topk_k64_lr{lr:.2e}", 24_576, 64, lr) for lr in args.lrs]
        return dict(configs=configs, steps=PILOT_STEPS, buffer=524_288, forward=128,
                    ckpt=1280, log_every=100, val_tokens=VAL_TOKENS,
                    marks=[PILOT_STEPS * BATCH_TOKENS])  # fmt: skip
    return dict(configs=sweep_configs(args.lr), steps=SWEEP_STEPS, buffer=524_288, forward=128,
                ckpt=2560, log_every=100, val_tokens=VAL_TOKENS, marks=EVAL_MARKS)  # fmt: skip


def train(mode: str, run: str, settings: dict, device: str, model, stop_after=None) -> Trainer:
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
        evaluate=validate if val else None, stop_after=stop_after,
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


def compare_equivalence(result: dict) -> dict:
    ref = json.loads((RESULTS / "equivalence" / "mps" / "results.json").read_text())
    ours, theirs = result["train_losses"], ref["train_losses"]
    report, tol = {}, EQUIVALENCE_TOLERANCE
    for name in theirs:
        a, b = torch.tensor(ours[name]), torch.tensor(theirs[name])
        va, vb = result["validation"][name], ref["validation"][name]
        report[name] = {
            "max_loss_rel_diff": ((a - b).abs() / b.abs()).max().item(),
            "fve_diff": va["fve"] - vb["fve"],
            "l0_rel_diff": (va["l0"] - vb["l0"]) / vb["l0"],
            "ce_increase_diff": va["ce_increase"] - vb["ce_increase"],
        }
        r = report[name]
        r["agrees"] = (
            r["max_loss_rel_diff"] <= tol["loss_rel"] and abs(r["fve_diff"]) <= tol["fve_abs"]
            and abs(r["l0_rel_diff"]) <= tol["l0_rel"]
            and abs(r["ce_increase_diff"]) <= tol["ce_abs"]
        )  # fmt: skip
    return report


def convergence(val_log: list[dict]) -> dict:
    """PROTOCOL.md criteria over the last 25M tokens at constant LR (215M to 240M), plus the
    change over the decay phase for information."""
    by = {}
    for r in val_log:
        by.setdefault(r["sae"], {})[r["tokens"] // 1_000_000] = r
    out = {}
    for name, rows in by.items():
        if not {215, 240, 300} <= rows.keys():
            out[name] = {"complete": False}
            continue
        a, b, end = rows[215], rows[240], rows[300]
        d_fve, d_ce = b["fve"] - a["fve"], b["ce_increase"] - a["ce_increase"]
        d_l0 = (b["l0"] - a["l0"]) / a["l0"]
        out[name] = {
            "fve_gain_215_240M": d_fve, "ce_increase_change_215_240M": d_ce,
            "l0_rel_change_215_240M": d_l0,
            "converged": d_fve < 0.005 and abs(d_ce) < 0.005 and abs(d_l0) < 0.05,
            "fve_gain_decay_phase_240_300M": end["fve"] - b["fve"],
        }  # fmt: skip
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=["equivalence", "smoke", "pilot", "sweep"])
    parser.add_argument("--concurrent", required=True, help="other GPU work during the run")
    parser.add_argument("--lr", type=float, default=PILOT_LRS[1], help="TopK LR at n=24,576")
    parser.add_argument("--lrs", type=float, nargs="+", default=list(PILOT_LRS))
    parser.add_argument("--tag", default="", help="suffix for the run directory")
    args = parser.parse_args()

    device = pick_device()
    torch.manual_seed(SEED)
    manifest = run_manifest(device) | {"concurrent_gpu_work": args.concurrent}
    model = load_gpt2_small(device)
    settings = run_settings(args.mode, args)
    run = args.mode + (f"_{args.tag}" if args.tag else "")
    if args.mode == "equivalence":
        run = f"equivalence/{device}"
    if args.mode in ("equivalence", "smoke"):  # always from scratch; pilot and sweep resume
        shutil.rmtree(CACHE / run, ignore_errors=True)

    if args.mode == "smoke":
        whole = train("smoke", "smoke/whole", settings, device, model)
        train("smoke", "smoke/split", settings, device, model, stop_after=128)
        resumed = train("smoke", "smoke/split", settings, device, model)
        identical = all(
            torch.equal(x, y)
            for a, b in zip(whole.saes, resumed.saes, strict=True)
            for x, y in zip(a.state_dict().values(), b.state_dict().values(), strict=True)
        )
        log = {r["step"]: r["seconds"] for r in read_jsonl(CACHE / "smoke/whole/train_log.jsonl")}
        rate = (256 - 64) * BATCH_TOKENS / (log[256] - log[64])
        hours = (SWEEP_STEPS * BATCH_TOKENS + PILOT_STEPS * BATCH_TOKENS) / rate / 3600
        extra = {
            "resume_identical": identical,
            "tokens_per_second_5_configs": round(rate),
            "speedup_vs_mac_estimate": round(rate / MAC_RATE_5_CONFIGS, 2),
            "projected_pilot_plus_sweep_hours": round(hours, 2),
            "projected_pilot_plus_sweep_usd": round(hours * USD_PER_HOUR, 2),
            "stop_rule": "stop and ask if speedup < 5 or projected total cost > $8",
        }
        print(json.dumps(finish("smoke", whole, manifest, extra), indent=2))
        sys.exit(0 if identical else 1)

    trainer = train(args.mode, run, settings, device, model)
    extra = {}
    val_log = read_jsonl(CACHE / run / "val_log.jsonl")
    if args.mode == "equivalence":
        rows = read_jsonl(CACHE / run / "train_log.jsonl")
        extra["train_losses"] = {
            c.name: [r["loss"] for r in rows if r["sae"] == c.name] for c in trainer.configs
        }
        extra["validation"] = {r["sae"]: r for r in val_log}
    if args.mode == "pilot":
        final = {r["sae"]: r for r in val_log}
        best = max(final, key=lambda k: final[k]["fve"])
        edges = (trainer.configs[0].name, trainer.configs[-1].name)
        extra |= {"validation": final, "best": best, "best_at_grid_edge": best in edges}
    if args.mode == "sweep":
        extra["convergence"] = convergence(val_log)
    result = finish(run, trainer, manifest, extra)
    if args.mode == "equivalence" and device != "mps":
        report = compare_equivalence(result)
        (RESULTS / run / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
        sys.exit(0 if all(r["agrees"] for r in report.values()) else 1)
    print(json.dumps({k: v for k, v in result.items() if k != "configs"}, indent=2))


if __name__ == "__main__":
    main()
