"""Interfaces shared by every workspace: model loading, SAEs, activations, caching.

Shapes: tokens are [context, position]; activations are [context, position, d_model].
Changing anything here requires an entry in the CLAUDE.md change log.
"""

import hashlib
import json
import os
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import torch
from safetensors.torch import load_file, save_file

GPT2_SMALL = "gpt2"
GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
HOOKS = ("hook_resid_pre", "hook_resid_post")
MANIFEST = "manifest.json"


def pick_device() -> str:
    """CUDA if present, else MPS, else CPU."""
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def synchronize(device: str | torch.device) -> None:
    """Wait for queued GPU work; needed before reading a clock."""
    kind = torch.device(device).type
    if kind == "cuda":
        torch.cuda.synchronize()
    elif kind == "mps":
        torch.mps.synchronize()


# --- model ------------------------------------------------------------------


@dataclass(frozen=True)
class LanguageModel:
    """A TransformerBridge plus the facts needed to reproduce its activations."""

    bridge: Any
    name: str
    revision: str
    weights_processed: bool

    @property
    def n_layers(self) -> int:
        return self.bridge.cfg.n_layers

    @property
    def device(self) -> torch.device:
        return next(self.bridge.parameters()).device


def load_gpt2_small(device: str | None = None, weights_processed: bool = True) -> LanguageModel:
    """Load GPT-2 small in float32.

    `weights_processed` applies TransformerLens weight processing (LayerNorm folding,
    centered writing weights and unembedding). Outputs are equivalent, but residual-stream
    values are not, so an SAE only works with the setting it was trained under.
    """
    from transformer_lens.model_bridge import TransformerBridge

    bridge = TransformerBridge.boot_transformers(
        GPT2_SMALL, device=device or pick_device(), dtype=torch.float32, revision=GPT2_REVISION
    )
    if weights_processed:
        bridge.enable_compatibility_mode(disable_warnings=True)
    bridge.eval()
    return LanguageModel(bridge, GPT2_SMALL, GPT2_REVISION, weights_processed)


def _boundary(layer: int, hook: str, n_layers: int) -> int:
    """Number of blocks that run before a residual-stream hook point."""
    if hook not in HOOKS:
        raise ValueError(f"hook must be one of {HOOKS}, got {hook!r}")
    if not 0 <= layer < n_layers:
        raise ValueError(f"layer must be in [0, {n_layers}), got {layer}")
    return layer + (hook == "hook_resid_post")


@torch.no_grad()
def residual_at(model: LanguageModel, tokens: torch.Tensor, layer: int, hook: str) -> torch.Tensor:
    """Residual stream at a hook point. Tokens are used as given; no BOS is added."""
    stop = _boundary(layer, hook, model.n_layers)
    return model.bridge(
        tokens.to(model.device), stop_at_layer=stop, return_type=None, prepend_bos=False
    )


@torch.no_grad()
def logits_from_residual(
    model: LanguageModel, resid: torch.Tensor, layer: int, hook: str
) -> torch.Tensor:
    """Finish the forward pass from a (possibly replaced) residual stream."""
    start = _boundary(layer, hook, model.n_layers)
    if start == model.n_layers:  # the bridge rejects a start after the last block
        return model.bridge.unembed(model.bridge.ln_final(resid))
    return model.bridge(resid, start_at_layer=start, return_type="logits")


# --- SAEs -------------------------------------------------------------------


@dataclass(frozen=True)
class SAEMetadata:
    name: str
    model: str
    layer: int
    hook: str
    d_in: int
    weights_processed: bool  # must match LanguageModel.weights_processed
    context_size: int
    source: str  # repo id or local path
    revision: str


@runtime_checkable
class SAE(Protocol):
    """What metrics and later workspaces rely on. `encode` returns nonnegative activations."""

    @property
    def n_features(self) -> int: ...

    @property
    def metadata(self) -> SAEMetadata: ...

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """[..., d_in] -> [..., n_features]"""
        ...

    def decode(self, features: torch.Tensor) -> torch.Tensor:
        """[..., n_features] -> [..., d_in]"""
        ...


class PretrainedSAE:
    """A SAELens SAE behind the `SAE` protocol."""

    def __init__(self, sae: Any, metadata: SAEMetadata):
        self._sae = sae
        self._metadata = metadata

    @property
    def n_features(self) -> int:
        return self._sae.cfg.d_sae

    @property
    def metadata(self) -> SAEMetadata:
        return self._metadata

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self._sae.encode(x)

    @torch.no_grad()
    def decode(self, features: torch.Tensor) -> torch.Tensor:
        return self._sae.decode(features)


def load_pretrained_sae(
    release: str, sae_id: str, revision: str, *, weights_processed: bool, device: str | None = None
) -> PretrainedSAE:
    """Load a GPT-2 small residual-stream SAE from a SAELens release.

    SAELens cannot pin a Hugging Face revision, so the encoder and decoder are compared
    with the pinned file and a mismatch is an error.
    """
    from huggingface_hub import hf_hub_download
    from sae_lens import SAE as LensSAE
    from sae_lens.loading.pretrained_saes_directory import get_repo_id_and_folder_name

    repo, folder = get_repo_id_and_folder_name(release, sae_id)
    sae = LensSAE.from_pretrained(release, sae_id, device=device or pick_device())
    pinned = load_file(
        hf_hub_download(repo, f"{folder}/sae_weights.safetensors", revision=revision)
    )
    for key in ("W_enc", "W_dec", "b_enc", "b_dec"):
        if not torch.equal(getattr(sae, key).detach().cpu(), pinned[key]):
            raise ValueError(f"{release}/{sae_id}: {key} differs from pinned revision {revision}")

    _, layer, hook = sae.cfg.metadata.hook_name.split(".")
    if hook not in HOOKS:
        raise ValueError(f"unsupported hook point {hook!r}")
    return PretrainedSAE(
        sae,
        SAEMetadata(
            name=f"{release}/{sae_id}",
            model=GPT2_SMALL,
            layer=int(layer),
            hook=hook,
            d_in=sae.cfg.d_in,
            weights_processed=weights_processed,
            context_size=sae.cfg.metadata.context_size,
            source=repo,
            revision=revision,
        ),
    )


# --- activations ------------------------------------------------------------


@dataclass(frozen=True)
class ActivationSpec:
    """Everything that determines a set of activations. Equal specs mean equal activations."""

    model: str
    model_revision: str
    weights_processed: bool
    layer: int
    hook: str
    dataset: str
    dataset_revision: str
    split: str  # exact shard and document range, from rosetta.data
    context_size: int
    n_tokens: int
    dtype: str  # on-disk dtype: "float16" or "float32"
    seed: int

    def __post_init__(self) -> None:
        if self.dtype not in ("float16", "float32"):
            raise ValueError(f"dtype must be float16 or float32, got {self.dtype!r}")
        if self.n_tokens <= 0 or self.n_tokens % self.context_size:
            raise ValueError("n_tokens must be a positive multiple of context_size")

    def default_dir(self) -> Path:
        """Cache directory shared by all worktrees; override the root with ROSETTA_CACHE."""
        root = Path(os.environ.get("ROSETTA_CACHE", Path.home() / ".cache" / "rosetta"))
        digest = hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()
        return root / "activations" / digest[:16]


class ActivationSource:
    """Yields (tokens, activations) batches computed on the fly, float32 on the model's device.

    `batches` must yield [context, position] token tensors matching `spec`.
    """

    def __init__(self, model: LanguageModel, batches: Iterable[torch.Tensor], spec: ActivationSpec):
        actual = (model.name, model.revision, model.weights_processed)
        if actual != (spec.model, spec.model_revision, spec.weights_processed):
            raise ValueError(f"model {actual} does not match the activation spec")
        self.model, self.batches, self.spec = model, batches, spec

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        remaining = self.spec.n_tokens
        for tokens in self.batches:
            if tokens.shape[1] != self.spec.context_size:
                raise ValueError(f"context size {tokens.shape[1]} != {self.spec.context_size}")
            tokens = tokens[: remaining // self.spec.context_size].to(self.model.device)
            yield tokens, residual_at(self.model, tokens, self.spec.layer, self.spec.hook)
            remaining -= tokens.numel()
            if remaining == 0:
                return
        raise ValueError(f"dataset ran out {remaining} tokens short of {self.spec.n_tokens}")


def write_cache(
    source: ActivationSource, directory: Path | None = None, shard_tokens: int = 262_144
) -> Path:
    """Write activations as safetensors shards. The manifest goes last, so its presence
    means the cache is complete."""
    directory = Path(directory) if directory else source.spec.default_dir()
    if (directory / MANIFEST).exists():
        raise FileExistsError(f"{directory} already holds a complete cache")
    directory.mkdir(parents=True, exist_ok=True)
    dtype = getattr(torch, source.spec.dtype)
    shards: list[dict[str, Any]] = []
    pending: list[tuple[torch.Tensor, torch.Tensor]] = []

    def flush() -> None:
        tokens = torch.cat([t for t, _ in pending])
        acts = torch.cat([a for _, a in pending])
        name = f"shard-{len(shards):05d}.safetensors"
        save_file({"tokens": tokens, "activations": acts}, directory / name)
        shards.append({"file": name, "n_tokens": tokens.numel()})
        pending.clear()

    for tokens, acts in source:
        stored = acts.to(dtype)
        if not torch.isfinite(stored).all():
            raise ValueError(f"activations overflow {source.spec.dtype}")
        pending.append((tokens.cpu(), stored.cpu()))
        if sum(t.numel() for t, _ in pending) >= shard_tokens:
            flush()
    if pending:
        flush()

    partial = directory / (MANIFEST + ".partial")
    partial.write_text(json.dumps({"spec": asdict(source.spec), "shards": shards}, indent=2) + "\n")
    partial.rename(directory / MANIFEST)
    return directory


class CachedActivations:
    """Reads a cache back as (tokens, activations) CPU shards in the stored dtype."""

    def __init__(self, spec: ActivationSpec, directory: Path | None = None):
        self.directory = Path(directory) if directory else spec.default_dir()
        manifest = json.loads((self.directory / MANIFEST).read_text())
        wanted, found = asdict(spec), manifest["spec"]
        differs = {
            k: (found.get(k), wanted.get(k))
            for k in wanted.keys() | found.keys()
            if found.get(k) != wanted.get(k)
        }
        if differs:
            raise ValueError(f"cache does not match spec (found, wanted): {differs}")
        self.spec, self._shards = spec, manifest["shards"]

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        for shard in self._shards:
            data = load_file(self.directory / shard["file"])
            if data["tokens"].numel() != shard["n_tokens"]:
                raise ValueError(f"{shard['file']} does not hold the token count in the manifest")
            yield data["tokens"], data["activations"]
