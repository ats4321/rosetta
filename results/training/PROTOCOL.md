# Protocol for training our own layer-8 SAEs

Committed before any training run. The commit history shows the order.

**Question.** Does an SAE trained in this repository match or beat the pretrained
`gpt2-small-res-jb` layer-8 SAE on the sparsity/fidelity trade-off, at the same layer, hook point,
dictionary size and token budget?

**Compute.** One rented RunPod RTX 4090 (Secure Cloud, $0.89/hour, read 2026-12-21 from
https://www.runpod.io/pricing). Evaluation runs on the M5 Pro Mac, the same machine as the
reproduction.

## Data

- Training: OpenWebText shards 0, 1, 2 and 3, read once in one stream (seed 0, 128-token contexts
  starting with BOS). They hold 458,333,440 packed tokens
  ([token_counts.json](token_counts.json)). Each sweep SAE trains on 73,243 batches of 4,096
  tokens = 300,003,328 tokens, plus at most a 524,288-token shuffle buffer read but not trained
  on. **No token is repeated.**
- Validation (learning-rate pilot and convergence checks only): the first 131,072 tokens of shard
  78, seed 0. Shard 78 is never trained on; `training_token_batches` refuses it.
- Held-out evaluation: shard 79 documents 0-99,871, used only for the final evaluation on the Mac.
  The pod never reads it; the training loader refuses it.

## Shared training settings

- GPT-2 small with processed weights, layer 8, `hook_resid_pre`, float32.
- Batch: 4,096 tokens, as in the pretrained SAE's `cfg.json`.
- Shuffle buffer: 524,288 tokens in GPU memory. Shuffle, train on one half, refill that half with
  fresh activations. The same scheme as the reference code below. Activations are never written to
  disk.
- All SAEs train side by side on the same batches in the same order.
- BOS positions are included in training, as they were for the pretrained SAE.
- Checkpoints every 2,560 steps at buffer-half boundaries. A checkpoint holds the SAEs, Adam
  states, dead-latent counters, the kept half of the buffer, its generator and the number of
  token batches read, so resume is exact (tested in `tests/test_train.py`).

## Configurations

| Name | Architecture | Features | Sparsity |
|---|---|---|---|
| `topk_k32` | TopK | 24,576 | k = 32 |
| `topk_k64` | TopK | 24,576 | k = 64 |
| `topk_k128` | TopK | 24,576 | k = 128 |
| `topk_k64_n12288` | TopK | 12,288 | k = 64 |
| `relu_l1_replica` | ReLU + L1 | 24,576 | L1 = 8e-5 |

`topk_k64` is the closest to the pretrained SAE's L0 (66.56 on our held-out set).
`relu_l1_replica` is the control: the pretrained SAE's recipe run through our pipeline, so that
differences from the pretrained SAE can be split into pipeline effects and architecture effects.

### TopK

Gao et al. (2024), "Scaling and evaluating sparse autoencoders", arXiv:2406.04093 v1:

- `z = ReLU(TopK(W_enc (s·x − b_pre) + b_enc))`, `x̂ = (W_dec z + b_pre) / s` (sec. 2.3 and
  footnote 3). `s` is one input scale factor, set at initialization so non-BOS training tokens
  have mean squared norm 768, and stored with the weights. Gao et al. normalize every token to
  unit norm instead; one scalar keeps the SAE a fixed linear-affine map of the raw residual.
- Initialization (A.1): random unit-norm decoder rows; encoder = decoder transpose, rescaled so
  reconstructions match the input norm on average; `b_pre` at the geometric median of 65,536
  training tokens (Weiszfeld).
- Decoder rows renormalized to unit norm after every step; the gradient component parallel to each
  row removed before the step (A.1, A.3, C.4).
- Loss: squared error divided by the squared error of predicting the mean, computed once at
  initialization (sec. 2.1, A.6).
- Dead latents: AuxK (A.2) with k_aux = 512, coefficient 1/32, dead = no activation in the last
  10M training tokens. The auxiliary loss is normalized per token and set to zero if NaN.
- Adam, betas (0.9, 0.999), eps 6.25e-10 (A.3, A.3.1). No gradient clipping (A.3.2: not used for
  GPT-2 small).
- Learning rate scaled as 1/√n with the number of latents (sec. 3.1.2). The 12,288-feature SAE uses
  √2 times the chosen 24,576-feature rate.

**Schedule (our choice).** Linear warmup over 1,000 steps (the default `lr_warmup_steps` in
EleutherAI's `sparsify/config.py`), constant, then linear decay to zero over the final 20% of
steps. Gao et al. use a constant rate. We could not verify a published source for the final-20%
decay, so it is our own choice, not a reproduction of anyone's.

**Learning-rate pilot.** Before the sweep, `topk_k64` (24,576 features) trains at three rates,
5.4e-5, 1.63e-4 and 4.9e-4, for 10,002,432 tokens each with the same schedule shape. The middle
value is EleutherAI sparsify's default, `2e-4 / sqrt(num_latents / 2**14)` (`sparsify/trainer.py`).
We pick the rate with the highest validation `fve` (centered, BOS excluded). If the best is at an
edge of the grid, we run one more rate a factor of 3 beyond it and pick the best of all four. The
chosen rate is used for every TopK config. The pilot uses the start of the sweep's training stream.

### ReLU + L1 replica

The training code behind `gpt2-small-res-jb`, SAELens commit
[`b4546db`](https://github.com/decoderesearch/SAELens/tree/b4546dbdcea26d8812131572aa2c15fdfe4b4d28/sae_training)
(the commit the reproduction protocol cites), with the values from the SAE's pinned `cfg.json`:

- `f = ReLU(W_enc (x − b_dec) + b_enc)`, `x̂ = W_dec f + b_dec`, raw (unscaled) activations.
- Loss: mean over tokens and dimensions of `(x̂ − x)² / ‖x‖` (per-token input norm), plus
  8e-5 × the L1 norm of `f` averaged over tokens.
- Kaiming-uniform `W_enc` and `W_dec`, decoder rows then set to unit norm; `b_dec` at the geometric
  median.
- Adam with PyTorch defaults (eps 1e-8), learning rate 4e-4, constant. `cfg.json` lists 5,000
  warmup steps, but with `lr_scheduler_name: null` that code ignores them, so there is no warmup.
- No resampling, no ghost grads (`feature_sampling_method: null`, `use_ghost_grads: false`).
- Gradient parallel to decoder rows removed before each step.

Known differences from the reference code, all deliberate:

- We renormalize decoder rows after each step; it renormalizes at the start of the next. Training is
  identical except that our final decoder rows are unit-norm.
- The reference shuffle buffer appears to train on the half it keeps and never on the other half
  (a reading of `activations_store.py`, not a run). We train on every token once.
- Geometric median over 65,536 tokens instead of the whole initial buffer.
- Its exact training data is not known (see the reproduction's limitations).

## Pod procedure and stop rules

Run in this order from a clean checkout of a pushed commit:

1. `pytest` (fast tests).
2. **Equivalence.** The same tiny run (TopK 1,024 features k=16, and the ReLU replica at 1,024
   features, 128 steps) on the Mac (reference, committed in `equivalence/mps/`) and on the pod. They
   agree if, for each SAE: the training loss at every step differs by at most 2% (relative); and on
   the 32,768 validation tokens, `fve` differs by at most 0.5 percentage points, L0 by at most 5%
   (relative), and the CE increase by at most 0.01 nats. If not, stop and ask.
3. **Smoke test.** All five sweep configs at full size for 256 steps, once straight through and
   once interrupted at step 128 and resumed. The resumed weights must equal the uninterrupted ones
   exactly. Speed is measured on steps 64-256. **Stop and ask** if the speed is below 5× the Mac
   estimate for five configs (3,014 tokens/s) or the projected total pod cost exceeds $8.
4. Learning-rate pilot.
5. Sweep, under `nohup`, resumable by rerunning the same command.

## Convergence check

Validation runs every 25M tokens and at 215M and 240M tokens. A config counts as converged if,
between 215M and 240M tokens (the last 25M before the learning-rate decay begins):

- `fve` (centered, BOS excluded) gains less than 0.5 percentage points;
- the CE increase changes by less than 0.005 nats;
- L0 changes by less than 5% (which only matters for the ReLU replica; TopK fixes L0).

The window ends where the decay begins because the decay itself lowers the loss, which would
otherwise count as non-convergence. The change over the decay phase (240M to 300M) is reported
separately. A config that fails is reported as not converged.

## Final evaluation (on the Mac)

- All five SAEs and the pretrained SAE, with `rosetta.metrics.evaluate`, on the same 1,048,576
  held-out tokens as the reproduction (seed 0, 256 batches of 32 contexts), 2,000 bootstrap
  resamples.
- **Primary:** `fve` (centered) with `exclude_bos`, L0 and CE increase over clean.
- **Published-style:** `fve_uncentered` with `all`, for a like-for-like comparison with the
  published table.
- Also: alive and dense features (with the token count), loss recovered. Loss recovered is never
  used alone.
- Plot: L0 against CE increase (`exclude_bos`), with our SAEs and the pretrained one. A second
  panel shows L0 against `fve`.
- **Token budget:** every trained SAE uses 300,003,328 tokens; the pretrained SAE used 300M of
  unspecified documents. The budgets match; the data does not.

**What "better" means.** We call one of our SAEs better than the pretrained SAE only if it wins on
the trade-off: L0 no higher, and both a lower CE increase and a higher `fve`, with 95% bootstrap
intervals that do not overlap. If it wins on one measure but not the other, or the intervals
overlap, we report the numbers without a ranking. A single metric never decides.

## Manifest

Each run records the git SHA, library versions, hardware, configs, seed, shards, tokens trained,
wall-clock time, and whether other GPU work was running at the same time (`concurrent_gpu_work`,
required on the command line). The pod is dedicated to this run. The Mac evaluation records
whether another workspace was using the GPU.

## Known limitations, stated in advance

- One seed per config. Differences smaller than seed-to-seed variation cannot be detected, and we
  have not measured that variation.
- The bootstrap intervals cover evaluation text, not training variation.
- The held-out shard may overlap the pretrained SAE's training data; it does not overlap ours.
- The learning-rate pilot is tuned only for `topk_k64`; the other TopK configs reuse its rate.

## Changes after the first commit

**2026-12-22: no GPU budget, so training moves to the Mac (option (b) of the compute plan).**
Committed before any training run. Nothing in the definitions, metrics, criteria or the meaning of
"better" changed.

- **Tonight, at 300,003,328 tokens on one shared stream:** `topk_k64` and `relu_l1_replica`.
  These two match the pretrained SAE's token budget.
- **Learning-rate pilot first, on the Mac,** exactly as designed above (three rates at 10,002,432
  tokens each, one extra rate if the best is at an edge). `scripts/overnight.sh` runs the pilot and
  then the sweep with the chosen rate.
- **Later, optional, at 50,003,968 tokens:** `topk_k32`, `topk_k128` and `topk_k64_n12288`, on the
  same stream start, with the same schedule shape scaled to 12,208 steps. **These are
  shorter-budget runs, one sixth of the pretrained SAE's 300M tokens, and every table and plot
  labels them so.** Their convergence window is 15M to 40M tokens (the last 25M before their
  decay), with validation at 15M, 25M, 40M and 50M.
- Checkpoints every 2,560 steps (10,485,760 tokens), so an interruption loses at most that much.
- The CUDA equivalence check and the pod smoke test are dropped because no CUDA run happens; their
  code and the MPS reference are removed (still in the git history). The $8 stop rule no longer
  applies.
- Estimated time on the Mac, from the measured rates above (35.9 µs per token for the forward pass,
  71.2 for a 24,576-feature TopK step, 47.1 for a ReLU step): pilot about 42 minutes, sweep about
  12.9 hours, plus validation passes. Not a measurement; the logs record the real wall-clock time.
- **Concurrency:** Workspace 3 may use the GPU during the run. The driver records every other Python
  process every 5 minutes in `other_gpu_jobs.log`, saved with the results.
