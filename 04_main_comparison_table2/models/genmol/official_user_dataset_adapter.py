"""Run pinned GenMol with audited dataset and rank-seeding patches.

The source-visible dataset adapter returns one newline-delimited SAFE record
per scalar index and propagates through Lightning DDP ranks. Model, tokenizer,
collator, loss, optimizer, scheduler, EMA, and checkpointing remain upstream.
"""

import hashlib
import numbers
import runpy
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_ROOT = ROOT / "external" / "genmol_official"
OFFICIAL_UTILS = OFFICIAL_ROOT / "src" / "genmol" / "utils" / "utils_data.py"
OFFICIAL_TRAIN = OFFICIAL_ROOT / "scripts" / "train.py"
UPSTREAM_ORIGINAL_UTILS_SHA256 = "9c2b07daa1577844aea8ec0597b14cb46b3149c2ea0d137aa21d25231fe4edf5"
UPSTREAM_ORIGINAL_TRAIN_SHA256 = "8212dc9f3f8ebf37b2d3676e39971321ae456bda6fde43e9b5e514689ca6df29"
EXPECTED_UTILS_SHA256 = "1d6c6bf355952abec5a90703a00428d48f14c0b0dc551bc6a59bfe481172ba60"
EXPECTED_TRAIN_SHA256 = "1b3252f1d66ca364faafd6fd37c5e97fc85788ddb85a30759b1e1198210e48ed"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class CorrectedUserDataset(torch.utils.data.Dataset):
    """Map one integer index to one complete newline-delimited SAFE record."""

    def __init__(self, data_path):
        with Path(data_path).open() as stream:
            self.safe_list = [line.rstrip("\n") for line in stream]

    def __len__(self):
        return len(self.safe_list)

    def __getitem__(self, index):
        if not isinstance(index, numbers.Integral):
            raise TypeError("CorrectedUserDataset requires scalar integer indices")
        return {"input": self.safe_list[int(index)]}


def verify_pinned_upstream():
    observed = {
        "utils_data_sha256": sha256(OFFICIAL_UTILS),
        "train_script_sha256": sha256(OFFICIAL_TRAIN),
    }
    expected = {
        "utils_data_sha256": EXPECTED_UTILS_SHA256,
        "train_script_sha256": EXPECTED_TRAIN_SHA256,
    }
    if observed != expected:
        raise RuntimeError(f"pinned GenMol source drift: {observed} != {expected}")
    return {
        "patched": observed,
        "upstream_original": {
            "utils_data_sha256": UPSTREAM_ORIGINAL_UTILS_SHA256,
            "train_script_sha256": UPSTREAM_ORIGINAL_TRAIN_SHA256,
        },
    }


def audit_dataset_contract(data_path, batch_size=128):
    sys.path.insert(0, str(OFFICIAL_ROOT / "src"))
    from genmol.utils.utils_data import UserDataset

    dataset = UserDataset(data_path)
    if not dataset or not dataset[0]["input"]:
        raise ValueError("GenMol training dataset is empty")
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda examples: [example["input"] for example in examples],
    )
    first_batch = next(iter(loader))
    expected = dataset.safe_list[:batch_size]
    if first_batch != expected or len(first_batch) != batch_size:
        raise RuntimeError("corrected GenMol loader failed record-level batch audit")
    return {
        "status": "PASS",
        "dataset_rows": len(dataset),
        "smoke_batch_size": batch_size,
        "first_batch_records": len(first_batch),
        "batch_semantics": "one complete newline-delimited SAFE record per example",
    }


def main():
    verify_pinned_upstream()
    runpy.run_path(str(OFFICIAL_TRAIN), run_name="__main__")


if __name__ == "__main__":
    main()
