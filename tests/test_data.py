import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from rosetta import data
from rosetta.data import BOS, iter_documents, iter_token_batches, pack_contexts, split_id


def test_pack_contexts_by_hand():
    packed = list(pack_contexts([[1, 2], [3, 4, 5, 6], [7]], context_size=5))
    # BOS 1 2 BOS 3 | BOS 4 5 6 + one slot too small for BOS+token | leftover [BOS 7] dropped
    assert packed == [[BOS, 1, 2, BOS, 3], [BOS, 4, 5, 6, BOS]]


def test_train_split_cannot_reach_heldout_shard():
    for shards in ([data.HELDOUT_SHARD], [0, data.HELDOUT_SHARD], [80], [-1], []):
        with pytest.raises(ValueError):
            split_id("train", shards)
        with pytest.raises(ValueError):
            next(iter_documents("train", seed=0, shards=shards))


@pytest.fixture
def fake_hub(tmp_path, monkeypatch):
    path = tmp_path / "shard.parquet"
    pq.write_table(pa.table({"text": [str(i) for i in range(50)]}), path, row_group_size=7)
    requested = []

    def download(repo, filename, **kwargs):
        assert kwargs["revision"] == data.DATASET_REVISION
        requested.append(filename)
        return str(path)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    monkeypatch.setattr(data, "HELDOUT_DOCS", 40)
    return requested


def test_heldout_documents(fake_hub):
    docs = list(iter_documents("heldout", seed=0))
    assert sorted(map(int, docs)) == list(range(40))  # the reserved tail is never read
    assert docs == list(iter_documents("heldout", seed=0))
    assert docs != list(iter_documents("heldout", seed=1))
    assert set(fake_hub) == {"plain_text/train-00079-of-00080.parquet"}


def test_token_batches(fake_hub):
    tokenize = lambda texts: [[int(t)] * 5 for t in texts]  # noqa: E731
    batches = list(iter_token_batches(tokenize, "train", 0, context_size=6, batch_size=4))
    assert len(batches) == 12  # 50 contexts, last 2 dropped
    assert all(b.shape == (4, 6) and (b[:, 0] == BOS).all() for b in batches)
