"""Generate fixed-attempt pools from the official GenMol V1 checkpoint.

Run this file with ``external/envs/genmol/bin/python``. The official sampler's
diffusion procedure and defaults are retained, but failed SAFE decodes are kept
as null attempts rather than silently removed.
"""

import argparse
import os
import random
import tempfile
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("WANDB_MODE", "disabled")

import numpy as np
import pandas as pd
import torch

from genmol.sampler import Sampler
from genmol.utils.bracket_safe_converter import bracketsafe2safe
from genmol.utils.utils_chem import safe_to_smiles

ROOT = Path(__file__).resolve().parents[2]
SEEDS = (42, 43, 44, 45, 46)
PROTOCOL_ID = "released_fixed10000_largest_component_v1"
OFFICIAL_V1_SOFTMAX_TEMP = 0.5
OFFICIAL_V1_RANDOMNESS = 0.5
OFFICIAL_V1_MIN_ADD_LEN = 40


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def generate_attempt_batch(
    sampler,
    batch_size,
    min_add_len=OFFICIAL_V1_MIN_ADD_LEN,
    softmax_temp=OFFICIAL_V1_SOFTMAX_TEMP,
    randomness=OFFICIAL_V1_RANDOMNESS,
):
    """Official de-novo diffusion path with one output slot per attempt."""
    model = sampler.model
    x = torch.hstack(
        [
            torch.full((1, 1), model.bos_index),
            torch.full((1, 1), model.eos_index),
        ]
    )
    x = sampler._insert_mask(x, batch_size, min_add_len=min_add_len)
    x = x.to(model.device)
    num_steps = max(sampler.mdlm.get_num_steps_confidence(x), 2)
    attention_mask = x != sampler.pad_index
    for step in range(num_steps):
        logits = model(x, attention_mask)
        x = sampler.mdlm.step_confidence(logits, x, step, num_steps, softmax_temp, randomness)

    raw_safe = model.tokenizer.batch_decode(x, skip_special_tokens=True)
    decoded = []
    bracket_safe = bool(model.config.training.get("use_bracket_safe"))
    for value in raw_safe:
        try:
            ordinary_safe = bracketsafe2safe(value) if bracket_safe else value
            decoded.append(safe_to_smiles(ordinary_safe, fix=True))
        except Exception:
            decoded.append(None)
    if len(decoded) != batch_size:
        raise RuntimeError("GenMol attempt accounting changed batch cardinality")
    return raw_safe, decoded


def atomic_parquet(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.stem}_", suffix=".parquet", delete=False
    ) as stream:
        temporary = Path(stream.name)
    try:
        frame.to_parquet(temporary, index=False)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, default=ROOT / "external/genmol_official/checkpoints/model.ckpt"
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results_as_released/genmol_v1")
    parser.add_argument("--attempts", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--softmax-temp", type=float, default=OFFICIAL_V1_SOFTMAX_TEMP)
    parser.add_argument("--randomness", type=float, default=OFFICIAL_V1_RANDOMNESS)
    parser.add_argument("--min-add-len", type=int, default=OFFICIAL_V1_MIN_ADD_LEN)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS), choices=SEEDS)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    if args.attempts <= 0 or args.batch_size <= 0 or args.min_add_len <= 0:
        parser.error("attempts, batch-size and min-add-len must be positive")
    checkpoint_sha256 = __import__("hashlib").sha256(args.checkpoint.read_bytes()).hexdigest()

    sampler = Sampler(str(args.checkpoint))
    sampler.model.to(torch.device(args.device))
    sampler.mdlm.to_device(sampler.model.device)

    for seed in args.seeds:
        output = args.output_dir / f"gen_seed_{seed}_raw_pool_10k.parquet"
        if output.exists():
            existing = pd.read_parquet(output)
            metadata_matches = (
                len(existing) == args.attempts
                and {
                    "softmax_temp",
                    "randomness",
                    "min_add_len",
                    "checkpoint_sha256",
                    "protocol_id",
                }.issubset(existing.columns)
                and existing["softmax_temp"].eq(args.softmax_temp).all()
                and existing["randomness"].eq(args.randomness).all()
                and existing["min_add_len"].eq(args.min_add_len).all()
                and existing["checkpoint_sha256"].eq(checkpoint_sha256).all()
                and existing["protocol_id"].eq(PROTOCOL_ID).all()
            )
            if metadata_matches:
                print(f"SKIP complete seed {seed}: {output}", flush=True)
                continue
            raise ValueError(
                f"refusing to reuse pool with incomplete or mismatched metadata: {output}"
            )
        seed_everything(seed)
        raw_safe, decoded = [], []
        while len(raw_safe) < args.attempts:
            current = min(args.batch_size, args.attempts - len(raw_safe))
            batch_safe, batch_decoded = generate_attempt_batch(
                sampler,
                current,
                min_add_len=args.min_add_len,
                softmax_temp=args.softmax_temp,
                randomness=args.randomness,
            )
            raw_safe.extend(batch_safe)
            decoded.extend(batch_decoded)
            print(f"seed {seed}: {len(raw_safe)}/{args.attempts}", flush=True)
        atomic_parquet(
            pd.DataFrame(
                {
                    "raw_safe": raw_safe,
                    "decoded_smiles_or_none": decoded,
                    "generation_seed": seed,
                    "softmax_temp": args.softmax_temp,
                    "randomness": args.randomness,
                    "min_add_len": args.min_add_len,
                    "checkpoint_sha256": checkpoint_sha256,
                    "protocol_id": PROTOCOL_ID,
                    "generation_batch_size": args.batch_size,
                    "generation_device": str(args.device),
                    "torch_version": torch.__version__,
                }
            ),
            output,
        )
        print(f"PASS seed {seed}: {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
