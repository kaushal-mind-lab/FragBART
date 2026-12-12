"""Generate fixed pools through SAFE's released de-novo sampler.

The adapter uses safe-mol 0.1.14's native random sampling, ``max_length=100``,
and checkpoint generation defaults. These native settings intentionally differ
from the matched cross-model sampler and are recorded in output metadata.
"""

import argparse
import hashlib
import importlib.metadata
import os
import sys
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path = [p for p in sys.path if ".local" not in p]

import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from safe.sample import SAFEDesign
from safe.tokenizer import SAFETokenizer
from safe.trainer.model import SAFEDoubleHeadsModel
from transformers import set_seed

COMP_ROOT = Path(__file__).resolve().parent.parent.parent
MODEL_ID = "datamol-io/safe-gpt"
REVISION = "3d5fa0988383e898d5ac5db7cd52bf715bc37061"
PROTOCOL_ID = "safe_gpt_official_denovo_safemol_0p1p14_v1"
DEFAULT_SEEDS = (42, 43, 44, 45, 46)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--attempts", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--out-dir", type=Path, default=COMP_ROOT / "results_as_released" / "safegpt_style"
    )
    parser.add_argument("--tag", default="10k")
    args = parser.parse_args()
    if args.attempts < 1 or args.batch_size < 1:
        parser.error("--attempts and --batch-size must be positive")
    return args


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    tokenizer = SAFETokenizer.from_pretrained(MODEL_ID, revision=REVISION, local_files_only=True)
    model = (
        SAFEDoubleHeadsModel.from_pretrained(MODEL_ID, revision=REVISION, local_files_only=True)
        .to(device)
        .eval()
    )
    designer = SAFEDesign(model=model, tokenizer=tokenizer, verbose=False)
    weights = hf_hub_download(
        MODEL_ID, "pytorch_model.bin", revision=REVISION, local_files_only=True
    )
    checkpoint_sha256 = sha256(weights)
    safe_version = importlib.metadata.version("safe-mol")
    config = designer.generation_config
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"checkpoint={MODEL_ID}@{REVISION}")
    print(f"checkpoint_sha256={checkpoint_sha256}")
    print(f"safe-mol={safe_version}; params={model.num_parameters():,}")

    for seed in args.seeds:
        set_seed(seed)
        raw_safe, decoded = [], []
        while len(raw_safe) < args.attempts:
            batch = min(args.batch_size, args.attempts - len(raw_safe))
            batch_safe = designer._generate(n_samples=batch, max_length=100, how="random")
            batch_smiles = designer._decode_safe(batch_safe, canonical=True, remove_invalid=False)
            if len(batch_safe) != batch or len(batch_smiles) != batch:
                raise RuntimeError(
                    f"official sampler returned {len(batch_safe)}/{len(batch_smiles)} "
                    f"rows for requested batch {batch}"
                )
            raw_safe.extend(batch_safe)
            decoded.extend(batch_smiles)
            print(f"seed {seed}: {len(raw_safe)}/{args.attempts}", flush=True)

        frame = pd.DataFrame(
            {
                "raw_safe": raw_safe,
                "decoded_smiles_or_none": decoded,
                "generation_seed": seed,
                "checkpoint_revision": REVISION,
                "checkpoint_sha256": checkpoint_sha256,
                "safe_mol_version": safe_version,
                "protocol_id": PROTOCOL_ID,
                "sampling_how": "random",
                "max_length": 100,
                "do_sample": True,
                "temperature": float(config.temperature),
                "top_k": int(config.top_k),
                "top_p": float(config.top_p),
                "official_api_defaults": True,
                "generation_batch_size": args.batch_size,
                "generation_device": device.type,
                "torch_version": torch.__version__,
            }
        )
        output = args.out_dir / f"gen_seed_{seed}_raw_pool_{args.tag}.parquet"
        frame.to_parquet(output, compression="zstd", index=False)
        print(f"PASS seed {seed}: {output}", flush=True)


if __name__ == "__main__":
    main()
