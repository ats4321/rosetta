"""OpenWebText token stream with a fixed held-out split.

Held-out text is shard 79 of 80. `iter_token_batches("train", ...)` cannot reach it.
"""

import random
from collections.abc import Callable, Iterable, Iterator, Sequence

import torch

DATASET = "Skylion007/openwebtext"
DATASET_REVISION = "79d93d786212f7344586290adb811d4ae6a1762c"
N_SHARDS = 80
HELDOUT_SHARD = 79
# The last 300 documents of the held-out shard were used in a feasibility check before the
# evaluation protocol was fixed, so evaluation never reads them.
HELDOUT_DOCS = 99_872
BOS = 50256  # GPT-2's <|endoftext|>, used as BOS and document separator


def split_id(split: str, shards: Sequence[int] = (0,)) -> str:
    """Exact description of a split, for ActivationSpec.split."""
    if split == "heldout":
        return f"heldout:shard={HELDOUT_SHARD},docs=0-{HELDOUT_DOCS - 1}"
    if split != "train":
        raise ValueError(f"split must be 'train' or 'heldout', got {split!r}")
    if not shards or any(not 0 <= s < N_SHARDS or s == HELDOUT_SHARD for s in shards):
        raise ValueError(f"train shards must be in [0, {N_SHARDS}) and not {HELDOUT_SHARD}")
    return "train:shards=" + ",".join(map(str, shards))


def iter_documents(split: str, seed: int, shards: Sequence[int] = (0,)) -> Iterator[str]:
    """Documents with row groups, and rows within each group, shuffled by `seed`."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    split_id(split, shards)  # validates
    rng = random.Random(seed)
    for shard in (HELDOUT_SHARD,) if split == "heldout" else shards:
        path = hf_hub_download(
            DATASET,
            f"plain_text/train-{shard:05d}-of-{N_SHARDS:05d}.parquet",
            repo_type="dataset",
            revision=DATASET_REVISION,
        )
        parquet = pq.ParquetFile(path)
        starts, row = [], 0
        for g in range(parquet.num_row_groups):
            starts.append((g, row))
            row += parquet.metadata.row_group(g).num_rows
        rng.shuffle(starts)
        for group, first in starts:
            texts = parquet.read_row_group(group, columns=["text"])["text"].to_pylist()
            if split == "heldout":
                texts = texts[: max(0, HELDOUT_DOCS - first)]
            rng.shuffle(texts)
            yield from texts


def pack_contexts(documents: Iterable[Sequence[int]], context_size: int) -> Iterator[list[int]]:
    """Fixed-length contexts that all start with BOS.

    Documents are joined with BOS; a document that is split continues after a fresh BOS.
    This matches how the gpt2-small-res-jb SAEs' training contexts were built, except that
    those also truncated documents at 1,024 tokens.
    """
    if context_size < 2:
        raise ValueError("context_size must be at least 2")
    context: list[int] = []
    for doc in documents:
        rest = list(doc)
        while rest:
            room = context_size - len(context) - 1
            context += [BOS, *rest[:room]]
            rest = rest[room:]
            if len(context) >= context_size - 1:
                # A single leftover slot cannot hold BOS plus a token; pad it with BOS.
                yield context + [BOS] * (context_size - len(context))
                context = []


def iter_token_batches(
    tokenize: Callable[[list[str]], list[list[int]]],
    split: str,
    seed: int,
    context_size: int = 128,
    batch_size: int = 32,
    shards: Sequence[int] = (0,),
) -> Iterator[torch.Tensor]:
    """[batch_size, context_size] token batches. The final partial batch is dropped."""

    def tokenized() -> Iterator[list[int]]:
        texts: list[str] = []
        for text in iter_documents(split, seed, shards):
            texts.append(text)
            if len(texts) == 256:
                yield from tokenize(texts)
                texts = []
        if texts:
            yield from tokenize(texts)

    batch: list[list[int]] = []
    for context in pack_contexts(tokenized(), context_size):
        batch.append(context)
        if len(batch) == batch_size:
            yield torch.tensor(batch)
            batch = []


def gpt2_tokenize(tokenizer) -> Callable[[list[str]], list[list[int]]]:
    """Adapt a Hugging Face tokenizer: no special tokens, no truncation."""
    return lambda texts: tokenizer(texts, add_special_tokens=False, verbose=False)["input_ids"]
