"""SAE evaluation metrics.

Every metric is reported under two BOS policies:
  all          every position; the SAE (or zero-ablation) replaces every position
  exclude_bos  <|endoftext|> positions are left out of the averages and keep their clean
               activation in the spliced and ablated runs
GPT-2's BOS residual has a norm far above other positions, so the policies differ a lot.

Changing anything here requires an entry in the CLAUDE.md change log.
"""

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn.functional as F

from rosetta.core import SAE, LanguageModel, logits_from_residual, residual_at
from rosetta.data import BOS

POLICIES = ("all", "exclude_bos")
DENSE_THRESHOLD = 0.1  # a feature firing on more than 10% of tokens is "dense"


@dataclass
class EvalStats:
    """Per-batch totals for one BOS policy. Ratios are formed only in `summarize`."""

    rows: list[dict[str, float]] = field(default_factory=list)
    sum_x: list[torch.Tensor] = field(default_factory=list)
    fires: torch.Tensor | None = None  # tokens on which each feature is active

    def update(
        self,
        x: torch.Tensor,
        x_hat: torch.Tensor,
        features: torch.Tensor,
        mask: torch.Tensor,
        ce: dict[str, tuple[float, int]] | None = None,
    ) -> None:
        """x, x_hat: [..., d]; features: [..., n_features]; mask: [...], True where counted.

        `ce` maps "clean", "sae" and "zero" to (summed loss, number of predictions).
        """
        x, x_hat, features = x[mask], x_hat[mask], features[mask]
        err = (x - x_hat).pow(2).sum(-1)
        sq = x.pow(2).sum(-1)
        active = features > 0
        row = {
            "n": float(len(x)),
            "sse": err.sum().item(),
            "sum_sq": sq.sum().item(),
            "ev_uncentered": (1 - err / sq).sum().item(),
            "l0": float(active.sum().item()),
        }
        for name, (loss, count) in (ce or {}).items():
            row[f"ce_{name}"], row["n_pred"] = loss, float(count)
        self.rows.append(row)
        self.sum_x.append(x.sum(0).cpu().double())
        fires = active.sum(0).cpu()
        self.fires = fires if self.fires is None else self.fires + fires

    def _metrics(self, weights: torch.Tensor) -> dict[str, torch.Tensor]:
        """Metrics for each row of `weights` [replicate, batch] (how often a batch counts)."""
        total = {
            k: weights @ torch.tensor([r[k] for r in self.rows], dtype=torch.float64)
            for k in self.rows[0]
        }
        n, sum_x = total["n"], weights @ torch.stack(self.sum_x)
        variance = total["sum_sq"] - sum_x.pow(2).sum(-1) / n
        out = {
            "l0": total["l0"] / n,
            "mse": total["sse"] / n / sum_x.shape[-1],
            "fve": 1 - total["sse"] / variance,
            "fve_uncentered": total["ev_uncentered"] / n,
        }
        if "n_pred" in total:
            clean, sae, zero = (
                total[f"ce_{k}"] / total["n_pred"] for k in ("clean", "sae", "zero")
            )
            out |= {
                "ce_clean": clean,
                "ce_sae": sae,
                "ce_zero_ablation": zero,
                "ce_increase": sae - clean,
                "loss_recovered": (zero - sae) / (zero - clean),
            }
        return out

    def summarize(self, n_bootstrap: int = 0, seed: int = 0) -> dict[str, Any]:
        """Point estimates, feature counts and optional 95% bootstrap intervals over batches.

        Batches, not tokens, are resampled because tokens within a document are correlated.
        """
        k = len(self.rows)
        point = self._metrics(torch.ones(1, k, dtype=torch.float64))
        n = sum(r["n"] for r in self.rows)
        result: dict[str, Any] = {"n_tokens": int(n), **{m: v.item() for m, v in point.items()}}
        result["n_dead"] = int((self.fires == 0).sum())
        result["n_dense"] = int((self.fires > DENSE_THRESHOLD * n).sum())
        result["alive_fraction"] = 1 - result["n_dead"] / len(self.fires)
        if n_bootstrap:
            draws = torch.randint(k, (n_bootstrap, k), generator=torch.manual_seed(seed))
            weights = F.one_hot(draws, k).sum(1).double()
            q = torch.tensor([0.025, 0.975], dtype=torch.float64)
            result["ci95"] = {
                m: torch.quantile(v, q).tolist() for m, v in self._metrics(weights).items()
            }
        return result


def next_token_loss(logits: torch.Tensor, tokens: torch.Tensor) -> tuple[float, int]:
    """Summed next-token cross-entropy (nats) and the number of predictions."""
    targets = tokens[:, 1:].flatten()
    loss = F.cross_entropy(logits[:, :-1].flatten(0, 1), targets, reduction="sum")
    return loss.item(), targets.numel()


@torch.no_grad()
def evaluate(
    model: LanguageModel,
    sae: SAE,
    batches: Iterable[torch.Tensor],
    allow_weight_mismatch: bool = False,
) -> dict[str, EvalStats]:
    """Evaluate an SAE on token batches under both BOS policies.

    `allow_weight_mismatch` exists for the raw-weights control only.
    """
    meta = sae.metadata
    if meta.weights_processed != model.weights_processed and not allow_weight_mismatch:
        raise ValueError(
            f"{meta.name} needs weights_processed={meta.weights_processed}, "
            f"but the model has {model.weights_processed}"
        )

    def loss_from(resid: torch.Tensor) -> tuple[float, int]:
        return next_token_loss(logits_from_residual(model, resid, meta.layer, meta.hook), tokens)

    stats = {policy: EvalStats() for policy in POLICIES}
    for batch in batches:
        tokens = batch.to(model.device)
        x = residual_at(model, tokens, meta.layer, meta.hook)
        features = sae.encode(x)
        x_hat = sae.decode(features)
        clean = loss_from(x)
        not_bos = tokens != BOS
        for policy, mask in (("all", torch.ones_like(not_bos)), ("exclude_bos", not_bos)):
            keep = mask[..., None]
            ce = {
                "clean": clean,
                "sae": loss_from(torch.where(keep, x_hat, x)),
                "zero": loss_from(torch.where(keep, 0.0, x)),
            }
            stats[policy].update(x, x_hat, features, mask, ce)
    if not stats["all"].rows:
        raise ValueError("no batches to evaluate")
    return stats
