# Rosetta

Rosetta uses sparse autoencoders (SAEs) on GPT-2 small's residual stream to find
human-interpretable features, tests whether automatically generated feature labels can be
trusted, and checks causally that features do what their labels claim.

## Standards

- Every number in prose traces to a committed file under `results/`.
- Baselines and controls come before conclusions. Fix the protocol in a commit before the run.
- Report negative results plainly. No hype language.
- Check library APIs, model and SAE release names, and citations against current sources.
- Results scripts refuse to run with uncommitted code, because the manifest records a git SHA.

## Commands

```bash
scripts/setup.sh                          # install (native arm64 Python on Apple Silicon)
uv run --no-sync ruff check && uv run --no-sync ruff format --check
uv run --no-sync pytest                   # fast, offline; what CI runs
uv run --no-sync pytest -m slow           # real GPT-2, SAE and dataset
uv run --no-sync python scripts/reproduce.py
uv run --no-sync python scripts/throughput.py   # with nothing else using the GPU
```

## Interfaces

`src/rosetta/core.py`

- `load_gpt2_small(device, weights_processed=True) -> LanguageModel`: a TransformerLens 4
  `TransformerBridge` plus its name, revision and weight-processing flag.
- `residual_at(model, tokens, layer, hook)` and `logits_from_residual(model, resid, layer, hook)`:
  the forward pass split at a hook point. Replace the residual in between to splice in an SAE or a
  steering vector.
- `SAE` protocol: `n_features`, `metadata: SAEMetadata`, `encode(x)`, `decode(features)`. Any
  object with these works with `evaluate`; no base class is needed. `encode` must return
  nonnegative activations, zero when inactive.
- `load_pretrained_sae(release, sae_id, revision, weights_processed=...)`: a SAELens release,
  checked against a pinned Hugging Face revision.
- `ActivationSpec`: everything that determines a set of activations. `ActivationSource(model,
  batches, spec)` yields `(tokens, activations)` computed on the fly.
- `write_cache(source)` and `CachedActivations(spec)`: safetensors shards plus `manifest.json`
  under `$ROSETTA_CACHE` (default `~/.cache/rosetta`), shared by all worktrees. The manifest is
  written last, and reading with a different spec is an error.

`src/rosetta/data.py`

- `iter_token_batches(tokenize, split, seed, ..., shards=[...])`: token batches from the pinned
  OpenWebText revision. `split="train"` rejects the held-out shard.

`src/rosetta/metrics.py`

- `evaluate(model, sae, batches) -> {"all": EvalStats, "exclude_bos": EvalStats}`; call
  `.summarize(n_bootstrap)` on each.

`src/rosetta/provenance.py`

- `run_manifest(device)`: git SHA, library versions and hardware. Save it next to every result.

## Units and conventions

- Tokens are `[context, position]`; activations are `[context, position, d_model]`.
- `layer` is 0-11. `hook` is `hook_resid_pre` (input to the block) or `hook_resid_post`.
- Every 128-token context starts with BOS (`<|endoftext|>`, id 50256), which also separates
  documents. Nothing adds BOS implicitly.
- Losses are in nats per token.
- `mse` is averaged over tokens **and** dimensions. SAELens sums over dimensions; multiply by 768
  to compare.
- `fve` is centered: 1 - squared error / total variance. `fve_uncentered` averages
  `1 - ‖x - x̂‖² / ‖x‖²` over tokens and is always reported separately.
- Default for new work: **`fve` with the `exclude_bos` policy**. BOS activations have a very large
  norm and inflate variance explained. The reproduction uses `fve_uncentered` with `all` only to
  match the published definition.
- `loss_recovered` = (zero-ablation - SAE) / (zero-ablation - clean).
- Dead: never active in the evaluated tokens, so always state the token count. Dense: active on
  more than 10% of tokens.
- `weights_processed` changes residual-stream values without changing the model's predictions. An
  SAE only works with the setting it was trained under, and `evaluate` raises on a mismatch.

## Data

`Skylion007/openwebtext`, revision `79d93d786212f7344586290adb811d4ae6a1762c`, 80 shards. The
packaging is tagged CC0; the underlying web pages keep their authors' copyright, so do not commit
dataset text beyond short excerpts.

Held-out split: shard 79, documents 0-99,871. The shard's last 300 documents were used in a
feasibility check and are never evaluated. **No training run may read shard 79**, and
`iter_token_batches("train", ...)` refuses to.

## For Workspace 2 (training)

**Stream activations; do not cache a full training run.** 300M tokens at 768 dimensions in
float16 is 461 GB, and this Mac had about 325 GB free on 2026-12-21. Iterate over
`ActivationSource` and shuffle in a memory buffer. Caching suits small fixed sets: 1M tokens is
about 1.5 GB.

Measured on the M5 Pro with MPS at layer 8 (`results/throughput/results.json`):

| Work | Tokens/s |
|---|---|
| Activations only | 28,024 |
| Activations cached to disk (float16) | 28,015 |
| SAE evaluation, both BOS policies | 2,330 |
| SAE training steps, 24,576 features, random data | 21,218 |

Disk writes are not the bottleneck; the forward pass is.

Estimated time for a 24,576-feature SAE on 300M tokens:

- **This Mac: about 6.9 hours**, from the measured rates run one after another. It excludes
  shuffling, logging and evaluation, so treat it as a lower bound.
- **Rented GPU: about 3 hours, roughly $2.67.** This is not a measurement. The time is the
  published figure for the reproduced SAEs, whose GPU is not stated; the price is a RunPod RTX
  4090 at $0.89/hour. Time a short run before committing money.

Compare against the pretrained layer-8 SAE at `fve` 85.27% and L0 67.1 (`exclude_bos`), and do not
rely on `loss_recovered` alone: a control SAE that explained 4.6% of variance still scored 94.6%.

## Known limitations

- The pretrained SAE was trained on 300M OpenWebText tokens from unspecified documents, so our
  held-out shard may overlap its training data. The split is only guaranteed held-out for SAEs
  trained in this repository.
- One model, one dataset, 128-token contexts. Only `resid_pre` and `resid_post` are supported.
- The published SAE's variance-explained formula is inferred from its training code, not stated by
  its author.
- Every GPU figure is an estimate from published numbers. The CUDA path has not been run.
- The bootstrap intervals cover sampling of evaluation text, not SAE training variation.

## Directory ownership

| Workspace | Owns |
|---|---|
| 2 (training) | `src/rosetta/train/`, `results/training/` |
| 3 (feature labels) | `src/rosetta/interpret/`, `results/interpret/` |
| 4 (steering, later) | `src/rosetta/steer/`, `results/steer/` |

Nobody changes the interfaces in `core.py` or `metrics.py` without recording why in the change log
below.

## Change log

| Date | Change | Why |
|---|---|---|
| 2026-12-21 | Initial `core.py` and `metrics.py` interfaces | Foundation workspace |
