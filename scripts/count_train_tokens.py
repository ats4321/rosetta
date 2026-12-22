"""Count the packed training tokens in OpenWebText shards, to size the training stream.

Usage: count_train_tokens.py SHARD [SHARD ...]
Counts 128-token contexts exactly as `iter_token_batches` packs them, one shard at a time.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from rosetta import data
from rosetta.provenance import run_manifest

CONTEXT = 128
OUT = Path(__file__).parents[1] / "results" / "training" / "token_counts.json"


def count(shard: int) -> dict:
    from transformers import AutoTokenizer

    from rosetta.core import GPT2_REVISION, GPT2_SMALL

    tokenize = data.gpt2_tokenize(AutoTokenizer.from_pretrained(GPT2_SMALL, revision=GPT2_REVISION))
    docs = 0

    def tokenized():
        nonlocal docs
        texts = []
        for text in data.iter_documents("train", 0, [shard]):
            docs += 1
            texts.append(text)
            if len(texts) == 256:
                yield from tokenize(texts)
                texts = []
        yield from tokenize(texts)

    contexts = sum(1 for _ in data.pack_contexts(tokenized(), CONTEXT))
    return {"shard": shard, "documents": docs, "contexts": contexts, "tokens": contexts * CONTEXT}


def main() -> None:
    shards = [int(s) for s in sys.argv[1:]]
    data.split_id("train", shards)  # rejects the held-out shard
    manifest = run_manifest("cpu")
    with ProcessPoolExecutor(len(shards)) as pool:
        rows = list(pool.map(count, shards))
    result = {
        "context_size": CONTEXT,
        "note": "contexts as packed per shard with seed 0; a multi-shard stream differs by at most "
        "one context per shard boundary",
        "shards": rows,
        "total_tokens": sum(r["tokens"] for r in rows),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result | {"manifest": manifest}, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
