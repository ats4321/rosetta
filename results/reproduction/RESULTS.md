# Layer-8 reproduction: results

`gpt2-small-res-jb`, `blocks.8.hook_resid_pre`, on 1,048,576 held-out OpenWebText tokens. Numbers
come from `results.json`; code version, libraries and hardware are in `manifest.json`. Definitions
and tolerances were committed first, in `PROTOCOL.md`.

## Primary comparison

| Measure | Ours (95% interval) | Published | Difference | Tolerance | Agrees |
|---|---|---|---|---|---|
| Variance explained (uncentered, with BOS) | 91.89% (91.76-92.00) | 92.57% | -0.68 pp | 1 pp | yes |
| L0 | 66.56 (66.23-66.91) | 65.47 | +1.09 | 6.55 | yes |
| CE increase over clean (nats) | 0.151 (0.146-0.158) | 0.15 | +0.001 | 0.05 | yes |
| Alive features | 99.97% (7 of 24,576 dead) | 100% | -0.03 pp | 1 pp | yes |

All four agree within the tolerances. For variance explained and L0 the gap is small but larger
than our sampling error, so it is not explained by the size of our sample. Plausible causes, none
tested: the published numbers were measured on different text or a small batch, and our contexts do
not truncate documents at 1,024 tokens. The published CE increase comes from rounded values
and is only known to about ±0.055, so that match is less precise than it looks.

Absolute CE differs: ours is 3.578 clean and 3.729 with the SAE, against 3.3 and 3.45. The post
does not identify its evaluation text, so we cannot say why.

## Secondary measures

| Measure | All positions | Excluding BOS |
|---|---|---|
| Variance explained, centered | 98.92% | **85.27%** |
| Variance explained, uncentered | 91.89% | 91.82% |
| L0 | 66.56 | 67.08 |
| Loss recovered vs. zero-ablation | 98.06% | 98.00% |
| CE increase (nats) | 0.151 | 0.151 |
| Dense features (over 10% of tokens) | 1 | 1 |

Variance explained runs from 85% to 99% for the same SAE and the same text, depending only on the
definition. The 85.27% figure is the one later workspaces should compare against.

## Control: unprocessed GPT-2 weights (131,072 tokens)

| Measure | All positions | Excluding BOS |
|---|---|---|
| L0 | 359.66 | 165.43 |
| Variance explained, centered | -10,688 (as a fraction) | 4.6% |
| CE increase (nats) | 1.349 | 0.406 |
| Loss recovered vs. zero-ablation | 82.5% | 94.6% |

The control fails, as it should. Loss recovered still reads 94.6% for an SAE that explains almost no
variance, because zero-ablation is a very weak baseline. Do not use it alone as evidence
of a good SAE.

## Limitations

- **Possible overlap with the SAE's training data.** This SAE was trained on 300M tokens of
  OpenWebText, and the release does not say which documents. Our held-out shard comes from the same
  dataset, so some of it may have been in that training data, which would make these numbers
  slightly optimistic. The split is only guaranteed held-out for SAEs trained in this repository.
- The published definition of variance explained is inferred from the author's code, not stated.
- One layer of one release. The author later reported a bug in the ghost-gradient training used for
  these SAEs; that affects how they were trained, not this evaluation.
- SAELens' own registry lists rounded values for this SAE (L0 60, variance explained 0.9) that
  differ from the post. We compared against the post.
