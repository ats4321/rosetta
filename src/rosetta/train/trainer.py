"""Train several SAEs on one shared, shuffled activation stream, with exact resume.

Every SAE sees the same tokens in the same order. Activations are streamed from the model and
shuffled in a memory buffer; nothing is cached to disk except checkpoints.
"""

import itertools
import json
import math
import os
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import asdict
from pathlib import Path

import torch

from rosetta import data
from rosetta.core import SAEMetadata
from rosetta.train.sae import SAEConfig, TrainableSAE

VALIDATION_SHARD = 78  # convergence checks only; never trained on


def training_token_batches(
    tokenize: Callable[[list[str]], list[list[int]]],
    shards: Sequence[int],
    seed: int,
    context_size: int,
    batch_contexts: int,
    skip: int = 0,
) -> Iterator[torch.Tensor]:
    """Training token batches, after skipping `skip` batches (for resume).

    Refuses the held-out shard (via rosetta.data) and the validation shard.
    """
    if VALIDATION_SHARD in shards:
        raise ValueError(f"shard {VALIDATION_SHARD} is reserved for validation")
    data.split_id("train", shards)  # checked here, not lazily on the first batch
    stream = data.iter_token_batches(tokenize, "train", seed, context_size, batch_contexts, shards)
    return itertools.islice(stream, skip, None)


def lr_at(config: SAEConfig, step: int, total_steps: int) -> float:
    """Linear warmup from 0, constant, then linear decay to 0 over the final decay_fraction."""
    warm = min(1.0, (step + 1) / config.warmup_steps) if config.warmup_steps else 1.0
    decay_start = total_steps * (1 - config.decay_fraction)
    decay = 1.0
    if config.decay_fraction and step >= decay_start:
        decay = max(0.0, (total_steps - step) / (total_steps - decay_start))
    return config.lr * warm * decay


class ShuffleBuffer:
    """Hold `size` tokens, shuffle, emit the first half in batches, refill that half.

    The same scheme as the gpt2-small-res-jb training code. State at a half boundary
    (the kept half, the generator and the number of source batches read) is enough to resume.
    `source` yields (tokens [context, position], activations [context, position, d]).
    """

    def __init__(self, size: int, batch_tokens: int, seed: int):
        if size % 2 or (size // 2) % batch_tokens:
            raise ValueError("half the buffer must be a whole number of training batches")
        self.size, self.batch_tokens = size, batch_tokens
        self.generator = torch.Generator().manual_seed(seed)
        self.kept: tuple[torch.Tensor, torch.Tensor] | None = None  # (activations, not_bos)
        self.source_batches = 0

    def state(self) -> dict:
        return {
            "kept": self.kept,
            "generator": self.generator.get_state(),
            "source_batches": self.source_batches,
        }

    def load_state(self, state: dict, device: torch.device) -> None:
        self.kept = tuple(t.to(device) for t in state["kept"]) if state["kept"] else None
        self.generator.set_state(state["generator"].cpu())  # map_location moves it
        self.source_batches = state["source_batches"]

    def batches(
        self, source: Iterable[tuple[torch.Tensor, torch.Tensor]]
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Yield (activations [batch_tokens, d], not_bos [batch_tokens]). Each half of the
        buffer is completely consumed before the next refill."""
        source = iter(source)
        while True:
            acts, masks = ([self.kept[0]], [self.kept[1]]) if self.kept else ([], [])
            have = sum(len(a) for a in acts)
            while have < self.size:
                try:
                    tokens, activations = next(source)
                except StopIteration:
                    return
                self.source_batches += 1
                acts.append(activations.flatten(0, 1))
                masks.append(tokens.flatten().to(activations.device) != data.BOS)
                have += acts[-1].shape[0]
            if have != self.size:
                raise ValueError("buffer refills must be a whole number of source batches")
            perm = torch.randperm(self.size, generator=self.generator)
            buffer, not_bos = torch.cat(acts), torch.cat(masks)
            perm = perm.to(buffer.device)
            buffer, not_bos = buffer[perm], not_bos[perm]
            half = self.size // 2
            self.kept = (buffer[half:], not_bos[half:])
            for i in range(0, half, self.batch_tokens):
                yield buffer[i : i + self.batch_tokens], not_bos[i : i + self.batch_tokens]


class Trainer:
    """Adam per SAE; decoder gradient projection and renormalization every step."""

    def __init__(
        self,
        configs: Sequence[SAEConfig],
        metadata: SAEMetadata,
        total_steps: int,
        buffer: ShuffleBuffer,
        device: str | torch.device,
    ):
        names = [c.name for c in configs]
        if len(set(names)) != len(names):
            raise ValueError("SAE names must be unique")
        self.device = torch.device(device)
        self.configs, self.total_steps, self.buffer = list(configs), total_steps, buffer
        self.saes = [TrainableSAE(c, metadata).to(self.device) for c in configs]
        self.optimizers = [
            torch.optim.Adam(s.parameters(), lr=c.lr, betas=(0.9, 0.999), eps=c.adam_eps)
            for s, c in zip(self.saes, configs, strict=True)
        ]
        self.since_fired = [
            torch.zeros(c.n_features, dtype=torch.long, device=self.device) for c in configs
        ]
        self.step, self.elapsed, self.initialized = 0, 0.0, False

    @property
    def batch_tokens(self) -> int:
        return self.buffer.batch_tokens

    def train_step(self, x: torch.Tensor) -> list[dict]:
        rows = []
        for i, (sae, opt, cfg) in enumerate(
            zip(self.saes, self.optimizers, self.configs, strict=True)
        ):
            lr = lr_at(cfg, self.step, self.total_steps)
            for group in opt.param_groups:
                group["lr"] = lr
            loss, info = sae.loss(x, self.since_fired[i] >= cfg.dead_tokens)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            sae.remove_parallel_gradient()
            opt.step()
            sae.normalize_decoder()
            self.since_fired[i] += len(x)
            self.since_fired[i][info.pop("fired")] = 0
            info["dead"] = (self.since_fired[i] >= cfg.dead_tokens).sum()
            rows.append({"sae": cfg.name, "lr": lr, **info})
        self.step += 1
        return rows

    # --- checkpoints ----------------------------------------------------------

    def state(self) -> dict:
        return {
            "step": self.step,
            "elapsed": self.elapsed,
            "configs": [asdict(c) for c in self.configs],
            "saes": [s.state_dict() for s in self.saes],
            "optimizers": [o.state_dict() for o in self.optimizers],
            "since_fired": self.since_fired,
            "buffer": self.buffer.state(),
        }

    def save_checkpoint(self, path: Path) -> None:
        tmp = path.with_suffix(".tmp")
        torch.save(self.state(), tmp)
        os.replace(tmp, path)

    def load_checkpoint(self, path: Path) -> None:
        state = torch.load(path, map_location=self.device, weights_only=False)
        if state["configs"] != [asdict(c) for c in self.configs]:
            raise ValueError(f"{path} was written with different SAE configs")
        for sae, s in zip(self.saes, state["saes"], strict=True):
            sae.load_state_dict(s)
        for opt, s in zip(self.optimizers, state["optimizers"], strict=True):
            opt.load_state_dict(s)
        self.since_fired = [t.to(self.device) for t in state["since_fired"]]
        self.buffer.load_state(state["buffer"], self.device)
        self.step, self.elapsed, self.initialized = state["step"], state["elapsed"], True

    # --- loop -----------------------------------------------------------------

    def train(
        self,
        make_source: Callable[[int], Iterable[tuple[torch.Tensor, torch.Tensor]]],
        out_dir: Path,
        checkpoint_every: int,
        log_every: int = 100,
        eval_at_tokens: Sequence[int] = (),
        evaluate: Callable[[list[TrainableSAE]], dict] | None = None,
        stop_after: int | None = None,
        init_tokens: int = 65_536,
    ) -> None:
        """Train to total_steps, resuming from out_dir/checkpoint.pt if it exists.

        `make_source(skip)` returns the activation stream after `skip` source batches.
        Checkpoints are only written at buffer half boundaries, so resume is exact.
        `stop_after` ends the run early at that step (to test interruption).
        """
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt, log, val_log = (
            out_dir / "checkpoint.pt",
            out_dir / "train_log.jsonl",
            out_dir / "val_log.jsonl",
        )
        steps_per_half = self.buffer.size // 2 // self.batch_tokens
        if checkpoint_every % steps_per_half:
            raise ValueError("checkpoint_every must be a multiple of the steps per buffer half")
        if ckpt.exists():
            self.load_checkpoint(ckpt)
        for path, key in ((log, "step"), (val_log, "step")):  # drop rows after the checkpoint
            if path.exists():
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                kept = [r for r in rows if r[key] <= self.step]
                path.write_text("".join(json.dumps(r) + "\n" for r in kept))
        eval_steps = {math.ceil(t / self.batch_tokens) for t in eval_at_tokens}

        stream = self.buffer.batches(make_source(self.buffer.source_batches))
        start = time.perf_counter() - self.elapsed
        while self.step < self.total_steps and (stop_after is None or self.step < stop_after):
            x, not_bos = next(stream)
            if not self.initialized:
                sample, mask = self.buffer.kept  # first fill, not yet trained on
                for sae in self.saes:
                    sae.initialize(sample[:init_tokens], mask[:init_tokens])
                self.initialized = True
            rows = self.train_step(x)
            if self.step % log_every == 0 or self.step == self.total_steps:
                self._append(log, rows, start)
            if evaluate and self.step in eval_steps:
                result = evaluate(self.saes)
                self._append(val_log, [{"sae": k, **v} for k, v in result.items()], start)
            if self.step % checkpoint_every == 0 or self.step == self.total_steps:
                self.elapsed = time.perf_counter() - start
                self.save_checkpoint(ckpt)
        self.elapsed = time.perf_counter() - start

    def _append(self, path: Path, rows: list[dict], start: float) -> None:
        common = {
            "step": self.step,
            "tokens": self.step * self.batch_tokens,
            "seconds": round(time.perf_counter() - start, 1),
        }
        with path.open("a") as f:
            for row in rows:
                clean = {k: (v.item() if torch.is_tensor(v) else v) for k, v in row.items()}
                f.write(json.dumps(common | clean) + "\n")
