import dataclasses
import json

import pytest
import torch

from rosetta.core import (
    MANIFEST,
    ActivationSource,
    CachedActivations,
    residual_at,
    write_cache,
)


def batches():
    gen = torch.Generator().manual_seed(0)
    return [torch.randint(0, 100, (3, 8), generator=gen) for _ in range(4)]


@pytest.mark.parametrize("layer", [0, 1])
@pytest.mark.parametrize("hook", ["hook_resid_pre", "hook_resid_post"])
def test_residual_matches_named_hook(tiny_model, layer, hook):
    tokens = batches()[0]
    name = f"blocks.{layer}.{hook}"
    with torch.no_grad():
        _, cache = tiny_model.bridge.run_with_cache(tokens, names_filter=[name], prepend_bos=False)
    assert torch.equal(residual_at(tiny_model, tokens, layer, hook), cache[name])


def test_unknown_hook_and_layer(tiny_model):
    with pytest.raises(ValueError, match="hook"):
        residual_at(tiny_model, batches()[0], 0, "hook_mlp_out")
    with pytest.raises(ValueError, match="layer"):
        residual_at(tiny_model, batches()[0], 2, "hook_resid_pre")


def test_source_stops_at_token_count(tiny_model, spec):
    assert sum(t.numel() for t, _ in ActivationSource(tiny_model, batches(), spec)) == 64


def test_source_rejects_short_data_and_wrong_model(tiny_model, spec):
    with pytest.raises(ValueError, match="ran out"):
        list(ActivationSource(tiny_model, batches()[:1], spec))
    with pytest.raises(ValueError, match="does not match"):
        ActivationSource(tiny_model, [], dataclasses.replace(spec, weights_processed=False))


@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_cache_round_trip(tiny_model, spec, tmp_path, dtype):
    spec = dataclasses.replace(spec, dtype=dtype)
    write_cache(ActivationSource(tiny_model, batches(), spec), tmp_path, shard_tokens=24)
    shards = list(CachedActivations(spec, tmp_path))
    assert len(shards) == 3
    tokens = torch.cat([t for t, _ in shards])
    acts = torch.cat([a for _, a in shards])
    assert torch.equal(tokens, torch.cat(batches())[:8])
    fresh = residual_at(tiny_model, tokens, 1, "hook_resid_pre")
    assert acts.dtype == getattr(torch, dtype)
    torch.testing.assert_close(
        acts.float(), fresh, atol=1e-3 if dtype == "float16" else 1e-6, rtol=0
    )
    with pytest.raises(FileExistsError):
        write_cache(ActivationSource(tiny_model, batches(), spec), tmp_path)


def test_cache_mismatch_and_incomplete_are_errors(tiny_model, spec, tmp_path):
    write_cache(ActivationSource(tiny_model, batches(), spec), tmp_path)
    with pytest.raises(ValueError, match="seed"):
        CachedActivations(dataclasses.replace(spec, seed=1), tmp_path)
    assert json.loads((tmp_path / MANIFEST).read_text())["spec"]["n_tokens"] == 64
    (tmp_path / MANIFEST).unlink()  # an interrupted write leaves no manifest
    with pytest.raises(FileNotFoundError):
        CachedActivations(spec, tmp_path)


def test_default_dir_depends_on_spec(spec, monkeypatch, tmp_path):
    monkeypatch.setenv("ROSETTA_CACHE", str(tmp_path))
    assert spec.default_dir().is_relative_to(tmp_path)
    assert spec.default_dir() != dataclasses.replace(spec, layer=0).default_dir()
