# Rosetta

Can we trust automatically generated labels for the features inside a language model?

Rosetta uses sparse autoencoders (SAEs) on GPT-2 small's residual stream to find
human-interpretable features, tests whether their generated labels hold up, and checks causally
that features do what the labels claim.

**Status:** foundation only. This repository has the shared interfaces, evaluation metrics and one
reproduced published result. It has not trained an SAE, labeled a feature or run a steering
experiment yet.

## Reproduction

We evaluated the layer-8 SAE from
[Bloom (2024)](https://www.lesswrong.com/posts/f9EgfLSurAiqRJySD/open-source-sparse-autoencoders-for-all-residual-stream)
(`gpt2-small-res-jb`, 24,576 features) on 1,048,576 tokens of OpenWebText.

| Measure | Ours | Published |
|---|---|---|
| Variance explained (uncentered, with BOS) | 91.89% | 92.57% |
| L0 (active features per token) | 66.56 | 65.47 |
| Cross-entropy increase with SAE (nats) | 0.151 | 0.15 |
| Alive features | 99.97% | 100% |

All four fall within tolerances [committed before the run](results/reproduction/PROTOCOL.md).

- **The definition matters.** The post does not define variance explained; we inferred the formula
  from the author's code. The standard centered version, excluding BOS tokens, gives 85.27% for the
  same SAE.
- **Possible data overlap.** The SAE was trained on 300M tokens of the same dataset, and the release
  does not say which documents. Our held-out text may overlap them.

Full tables, the control and the other limitations are in
[results/reproduction/RESULTS.md](results/reproduction/RESULTS.md).

## Run it

You need [uv](https://docs.astral.sh/uv/) and about 1 GB for the model, SAE and text, plus the Python packages.

```bash
git clone https://github.com/ats4321/rosetta && cd rosetta
scripts/setup.sh
uv run --no-sync pytest
uv run --no-sync python scripts/reproduce.py    # about 9 minutes on an M5 Pro
```

It uses CUDA if available, then Apple's MPS, then the CPU. The CUDA path has not been tested yet.

## Conductor setup

Conductor does not read setup scripts from committed files such as `.conductor/settings.toml` or
`conductor.json`; it keeps them in the app. On a new Mac, open this repository's settings in
Conductor, go to **Scripts**, and set the setup script to:

```bash
./scripts/setup.sh
```

The script installs dependencies and links `.env` from the main checkout if there is one. On Apple
Silicon it also picks native Python, because current PyTorch has no Intel Mac builds.

## License

Code is [MIT](LICENSE). The SAE is MIT. OpenWebText's packaging is tagged CC0, but the web pages in
it keep their original copyright; no dataset text is included here.

Interfaces, conventions and directory ownership for contributors are in [CLAUDE.md](CLAUDE.md).
