# Protocol for the layer-8 reproduction

Committed before the full run (`scripts/reproduce.py`). The commit history shows the order.

**Target.** `gpt2-small-res-jb`, `blocks.8.hook_resid_pre`, 24,576 features, against the
layer-8 row of the table in [Bloom (2024)](https://www.lesswrong.com/posts/f9EgfLSurAiqRJySD/open-source-sparse-autoencoders-for-all-residual-stream):
variance explained 92.57%, L0 65.47, 100% alive features, CE 3.45 with the SAE, 3.3 for the
original model.

**Data.** 1,048,576 tokens from the held-out split (`rosetta/data.py`), 128-token contexts that
each start with BOS, seed 0.

## Primary measures

| Measure | Definition | Agreement means |
|---|---|---|
| Variance explained | uncentered: mean over tokens of `1 - ‖x - x̂‖² / ‖x‖²` | within 1 percentage point |
| L0 | mean active features per token | within 10% |
| CE increase | CE with SAE spliced in, minus clean CE | within 0.05 nats of 0.15 |
| Alive features | fraction that fire at least once in the run | within 1 percentage point |

**Primary BOS policy: `all`.** BOS positions are counted, and the SAE replaces them too.

### Reasoning

- The post does not define variance explained. The training code in the author's repository two
  days before publication (SAELens commit
  [`b4546db`](https://github.com/decoderesearch/SAELens/blob/b4546dbdcea26d8812131572aa2c15fdfe4b4d28/sae_training/train_sae_on_language_model.py),
  lines 167-172) uses the uncentered formula. A commit by 2024-02-10 centers it. We infer that
  the table used the formula from the first; the post does not confirm it.
- That code starts every context with BOS, does not mask BOS in any metric, and splices the SAE in
  at every position. The `all` policy does the same.
- The uncentered formula is primary **because it is the like-for-like comparison, not because it
  is the better metric**. It is flattering: predicting from the origin instead of the mean gives
  credit for the large constant part of the residual stream.
- CE is compared as an increase over clean because absolute CE depends on the evaluation text,
  which the post does not identify. The published increase, 0.15, comes from numbers rounded to
  3.45 and 3.3, so it is only known to within about 0.055.

## Secondary measures

- Centered fraction of variance explained (`fve`), under both BOS policies. With `exclude_bos`,
  this is the project's standard measure for later workspaces.
- All other metrics under `exclude_bos`; loss recovered against zero-ablation; absolute CE.
- Dense features (active on more than 10% of tokens).

**Control.** The same SAE on 131,072 tokens with unprocessed GPT-2 weights. It should fail; if it
does not, the evaluation is not sensitive to the activations it is given.

**Uncertainty.** 95% bootstrap intervals over batches of 32 contexts, 2,000 resamples. They cover
sampling of the evaluation text only.

## What was already known

A feasibility check on 65,536 tokens from the last 300 documents of the held-out shard (which this
run excludes) gave L0 of about 67, centered variance explained of 98.9% with BOS and 85.2%
without, and a CE increase of 0.16. The primary uncentered formula had not been computed when this
file was written. The L0 and CE tolerances were therefore set with knowledge of rough values.

## Known limitation

The SAE was trained on 300M OpenWebText tokens, and the release does not say which documents.
Our held-out shard is from the same dataset, so some of it may have been in the SAE's training
data. "Held-out" is guaranteed for this project's own training, not for this SAE.

## Changes after the first commit

- The source commit is dated 2024-01-31 and the post 2024-02-02, so "the day before publication"
  was corrected to "two days before publication". No definition or tolerance changed.
