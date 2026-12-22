"""Trainable SAEs: TopK (Gao et al. 2024) and ReLU + L1 (the gpt2-small-res-jb recipe).

TopK follows "Scaling and evaluating sparse autoencoders", arXiv:2406.04093, sections 2.3-2.4
and appendix A:
  z = ReLU(TopK(W_enc (s x - b_pre) + b_enc)),  x_hat = (W_dec z + b_pre) / s
where s is one input scale factor fixed at initialization and stored with the weights.
Decoder rows have unit norm after every step, and the gradient component parallel to each row
is removed before the step. Dead latents are trained with the AuxK loss.

The ReLU + L1 model reproduces the training code behind gpt2-small-res-jb (see PROTOCOL.md).
Both satisfy rosetta.core.SAE.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn

from rosetta.core import SAEMetadata


@dataclass(frozen=True)
class SAEConfig:
    """Architecture and training settings of one SAE."""

    name: str
    kind: str  # "topk" or "relu"
    n_features: int
    lr: float
    warmup_steps: int
    decay_fraction: float  # final fraction of training with a linear decay to zero
    k: int = 0  # topk: active latents per token
    l1: float = 0.0  # relu: L1 coefficient
    k_aux: int = 512  # topk: AuxK latents (Gao et al. A.2)
    aux_coef: float = 1 / 32
    dead_tokens: int = 10_000_000  # a latent is dead after this many tokens without firing
    adam_eps: float = 6.25e-10  # Gao et al. A.3.1
    normalize_input: bool = True  # scale inputs so non-BOS tokens have mean squared norm d_in
    seed: int = 0

    def __post_init__(self) -> None:
        if self.kind not in ("topk", "relu"):
            raise ValueError(f"kind must be topk or relu, got {self.kind!r}")
        if self.kind == "topk" and not 0 < self.k <= self.n_features:
            raise ValueError("topk needs 0 < k <= n_features")
        if not 0 <= self.decay_fraction <= 1:
            raise ValueError("decay_fraction must be in [0, 1]")


def geometric_median(x: torch.Tensor, iterations: int = 100, tol: float = 1e-6) -> torch.Tensor:
    """Weiszfeld's algorithm."""
    median = x.mean(0)
    for _ in range(iterations):
        weights = 1 / (x - median).norm(dim=-1).clamp_min(1e-8)
        new = (weights[:, None] * x).sum(0) / weights.sum()
        if (new - median).norm() < tol * median.norm().clamp_min(1e-8):
            return new
        median = new
    return median


class TrainableSAE(nn.Module):
    def __init__(self, config: SAEConfig, metadata: SAEMetadata):
        super().__init__()
        self.config, self._metadata = config, metadata
        n, d = config.n_features, metadata.d_in
        gen = torch.Generator().manual_seed(config.seed)
        if config.kind == "topk":  # encoder parallel to the decoder (Gao et al. A.1)
            w_dec = nn.functional.normalize(torch.randn(n, d, generator=gen), dim=-1)
            w_enc = w_dec.T.clone()
        else:  # the reference code: Kaiming-uniform both, then unit-norm decoder rows
            w_enc = nn.init.kaiming_uniform_(torch.empty(d, n), generator=gen)
            w_dec = nn.init.kaiming_uniform_(torch.empty(n, d), generator=gen)
            w_dec = w_dec / w_dec.norm(dim=-1, keepdim=True)
        self.W_dec = nn.Parameter(w_dec)  # [n_features, d_in], unit-norm rows
        self.W_enc = nn.Parameter(w_enc)  # [d_in, n_features]
        self.b_enc = nn.Parameter(torch.zeros(n))
        self.b_pre = nn.Parameter(torch.zeros(d))
        self.register_buffer("scale", torch.tensor(1.0))  # input scale s
        self.register_buffer("loss_norm", torch.tensor(1.0))  # MSE of predicting the mean

    # --- rosetta.core.SAE ---------------------------------------------------

    @property
    def n_features(self) -> int:
        return self.config.n_features

    @property
    def metadata(self) -> SAEMetadata:
        return self._metadata

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self._features(self._pre(x))

    @torch.no_grad()
    def decode(self, features: torch.Tensor) -> torch.Tensor:
        return (features @ self.W_dec + self.b_pre) / self.scale

    # --- training -------------------------------------------------------------

    def _pre(self, x: torch.Tensor) -> torch.Tensor:
        return (x * self.scale - self.b_pre) @ self.W_enc + self.b_enc

    def _features(self, pre: torch.Tensor) -> torch.Tensor:
        if self.config.kind == "relu":
            return pre.relu()
        values, indices = pre.topk(self.config.k, dim=-1)
        return torch.zeros_like(pre).scatter(-1, indices, values.relu())

    @torch.no_grad()
    def initialize(self, x: torch.Tensor, not_bos: torch.Tensor) -> None:
        """Data-dependent initialization from a sample x [tokens, d_in].

        Input scale from non-BOS tokens; b_pre at the geometric median (Gao et al. A.1);
        TopK encoder rescaled so reconstructions match the input norm on average (A.1).
        """
        if self.config.normalize_input:
            self.scale.fill_((x.shape[-1] / x[not_bos].pow(2).sum(-1).mean()).sqrt())
        xs = x * self.scale
        self.b_pre.copy_(geometric_median(xs))
        self.loss_norm.fill_((xs - xs.mean(0)).pow(2).sum(-1).mean())
        if self.config.kind == "topk":
            centered = xs - self.b_pre
            recon_norm = torch.cat(
                [  # chunks: [tokens, n_features] at once can exhaust memory
                    (self._features(c @ self.W_enc + self.b_enc) @ self.W_dec).norm(dim=-1)
                    for c in centered.split(4096)
                ]
            )
            self.W_enc.mul_(centered.norm(dim=-1).mean() / recon_norm.mean())

    def loss(self, x: torch.Tensor, dead: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """Training loss on x [tokens, d_in]. `dead` [n_features] marks dead latents."""
        xs = x * self.scale
        pre = self._pre(x)
        features = self._features(pre)
        x_hat = features @ self.W_dec + self.b_pre
        error = xs - x_hat
        sq_error = error.pow(2).sum(-1)
        if self.config.kind == "relu":
            loss, aux = self._relu_loss(xs, x_hat, features), torch.zeros((), device=x.device)
        else:
            loss = sq_error.mean() / self.loss_norm
            aux = self._aux_loss(pre, error.detach(), dead)
            loss = loss + self.config.aux_coef * aux
        info = {
            "loss": loss.detach(),
            "aux": aux.detach(),
            "nmse": sq_error.mean().detach() / self.loss_norm,
            "l0": (features > 0).sum(-1).float().mean().detach(),
            "fired": (features > 0).any(0),
        }
        return loss, info

    def _aux_loss(self, pre: torch.Tensor, error: torch.Tensor, dead: torch.Tensor):
        """AuxK (Gao et al. A.2): model the residual with the top k_aux dead latents.

        Normalized per token, and set to zero if it is NaN, as the paper describes.
        """
        k_aux = min(self.config.k_aux, int(dead.sum()))
        if k_aux == 0:
            return torch.zeros((), device=pre.device)
        dead_pre = pre.masked_fill(~dead, float("-inf"))
        values, indices = dead_pre.topk(k_aux, dim=-1)
        aux_features = torch.zeros_like(pre).scatter(-1, indices, values.relu())
        aux_error = (error - aux_features @ self.W_dec).pow(2).sum(-1)
        aux = (aux_error / error.pow(2).sum(-1).clamp_min(1e-12)).mean()
        return torch.nan_to_num(aux, nan=0.0)

    def _relu_loss(self, xs, x_hat, features):
        """The reference code's loss: squared error divided by each token's input norm,
        averaged over tokens and dimensions, plus L1 of the feature activations."""
        mse = ((x_hat - xs).pow(2) / xs.norm(dim=-1, keepdim=True)).mean()
        return mse + self.config.l1 * features.abs().sum(-1).mean()

    @torch.no_grad()
    def remove_parallel_gradient(self) -> None:
        """Project out the gradient component along each unit-norm decoder row."""
        if self.W_dec.grad is not None:
            parallel = (self.W_dec.grad * self.W_dec).sum(-1, keepdim=True)
            self.W_dec.grad.sub_(parallel * self.W_dec)

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        self.W_dec.div_(self.W_dec.norm(dim=-1, keepdim=True))

    # --- files ----------------------------------------------------------------

    def save(self, directory: Path) -> Path:
        """sae.safetensors plus sae.json (config and metadata)."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        tensors = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        save_file(tensors, directory / "sae.safetensors")
        info = {"config": asdict(self.config), "metadata": asdict(self.metadata)}
        (directory / "sae.json").write_text(json.dumps(info, indent=2) + "\n")
        return directory


def load_trained_sae(directory: Path, device: str | torch.device = "cpu") -> TrainableSAE:
    directory = Path(directory)
    info = json.loads((directory / "sae.json").read_text())
    sae = TrainableSAE(SAEConfig(**info["config"]), SAEMetadata(**info["metadata"]))
    sae.load_state_dict(load_file(directory / "sae.safetensors"))
    return sae.to(device).eval()
