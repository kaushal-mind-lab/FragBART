"""Generate 10,000-attempt pools from the sealed GenMol GuacaMol run."""

import argparse
import json
import sys
from pathlib import Path

sys.path = [path for path in sys.path if ".local" not in path]

import pandas as pd
import torch
from genmol.sampler import Sampler

from generate_as_released import (
    OFFICIAL_V1_MIN_ADD_LEN,
    OFFICIAL_V1_RANDOMNESS,
    OFFICIAL_V1_SOFTMAX_TEMP,
    atomic_parquet,
    generate_attempt_batch,
    seed_everything,
)
from provenance import (
    OFFICIAL_COMMIT,
    TOKENIZER_REVISION,
    audit_runtime_provenance,
    verify_file_sha256,
)


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "models" / "genmol" / "run_seed42"
CHECKPOINT = RUN / "checkpoints" / "50000.ckpt"
MANIFEST = RUN / "launch_manifest.json"
OUTPUT = ROOT / "results" / "genmol_published50k"
SEEDS = (42, 43, 44, 45, 46)
PROTOCOL_ID = "released_fixed10000_largest_component_v1"
EXPECTED_DATA_SHA256 = "45a6d94b942863baeaa9cdb97a22ee3f5c5014e697321366ce4433bceb096415"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--attempts", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=list(SEEDS))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.attempts != 10_000:
        parser.error("the fixed-attempt native protocol requires exactly 10,000 attempts")
    if args.batch_size != 256:
        parser.error("the sealed GenMol protocol requires generation batch size 256")
    return args


def validate_manifest(path, checkpoint):
    if not path.is_file() or not checkpoint.is_file():
        raise FileNotFoundError("sealed GenMol run is incomplete")
    manifest = json.loads(path.read_text())
    expected = {
        "status": "complete",
        "recipe_policy": "published_50k",
        "max_steps": 50_000,
        "data_sha256": EXPECTED_DATA_SHA256,
        "completion_audit": "PASS",
        "training_seed": 42,
        "source_patch_audit": "PASS",
        "loader_semantics": "one complete newline-delimited SAFE record per example",
        "generation_weights": "official Sampler loads the EMA shadow parameters",
        "official_source_commit": OFFICIAL_COMMIT,
        "tokenizer_revision": TOKENIZER_REVISION,
        "completion_data_sha256_reverified": EXPECTED_DATA_SHA256,
        "completion_runtime_provenance_audit.status": "PASS",
    }

    def nested_value(document, dotted_path):
        value = document
        for part in dotted_path.split("."):
            value = value[part]
        return value

    mismatches = {}
    for key, expected_value in expected.items():
        try:
            actual = nested_value(manifest, key)
        except (KeyError, TypeError):
            actual = None
        if actual != expected_value:
            mismatches[key] = {"expected": expected_value, "actual": actual}
    if manifest.get("final_checkpoint") != str(checkpoint.resolve()):
        mismatches["final_checkpoint"] = manifest.get("final_checkpoint")
    expected_checkpoint_hash = manifest.get("final_checkpoint_sha256")
    if not isinstance(expected_checkpoint_hash, str) or len(expected_checkpoint_hash) != 64:
        mismatches["final_checkpoint_sha256"] = expected_checkpoint_hash
    if mismatches:
        raise ValueError(f"GenMol training seal mismatch: {mismatches}")
    verify_file_sha256(checkpoint, expected_checkpoint_hash, "sealed GenMol final checkpoint")
    audit_runtime_provenance()
    return manifest


def expected_pool_metadata(manifest, seed):
    return {
        "generation_seed": seed,
        "softmax_temp": OFFICIAL_V1_SOFTMAX_TEMP,
        "randomness": OFFICIAL_V1_RANDOMNESS,
        "min_add_len": OFFICIAL_V1_MIN_ADD_LEN,
        "checkpoint_sha256": manifest["final_checkpoint_sha256"],
        "protocol_id": PROTOCOL_ID,
        "generation_batch_size": 256,
        "training_regime": "guacamol_retrained_published_50k",
        "training_recipe_policy": manifest["recipe_policy"],
        "training_data_sha256": manifest["data_sha256"],
        "optimizer_steps": manifest["max_steps"],
        "uses_ema_weights": True,
        "tokenizer_revision": manifest["tokenizer_revision"],
        "official_source_commit": manifest["official_source_commit"],
        "runtime_source_audit": "PASS",
    }


def validate_existing_pool(path, manifest, seed):
    frame = pd.read_parquet(path)
    if len(frame) != 10_000:
        raise ValueError(f"existing GenMol pool has {len(frame)} rows, expected 10,000")
    required_columns = {"raw_safe", "decoded_smiles_or_none"}
    missing = required_columns - set(frame.columns)
    if missing:
        raise ValueError(f"existing GenMol pool lacks columns {sorted(missing)}")
    for column, expected in expected_pool_metadata(manifest, seed).items():
        if column not in frame or not frame[column].eq(expected).all():
            raise ValueError(f"existing GenMol pool metadata {column} does not equal {expected!r}")
    return frame


def main():
    args = parse_args()
    manifest = validate_manifest(args.manifest, args.checkpoint)
    sampler = Sampler(str(args.checkpoint))
    sampler.model.to(torch.device(args.device))
    sampler.mdlm.to_device(sampler.model.device)

    for seed in args.seeds:
        output = args.output_dir / f"gen_seed_{seed}_raw_pool_10k.parquet"
        if output.exists():
            validate_existing_pool(output, manifest, seed)
            print(f"SKIP sealed complete seed {seed}: {output}", flush=True)
            continue
        seed_everything(seed)
        raw_safe, decoded = [], []
        while len(raw_safe) < args.attempts:
            current = min(args.batch_size, args.attempts - len(raw_safe))
            batch_safe, batch_decoded = generate_attempt_batch(
                sampler,
                current,
                min_add_len=OFFICIAL_V1_MIN_ADD_LEN,
                softmax_temp=OFFICIAL_V1_SOFTMAX_TEMP,
                randomness=OFFICIAL_V1_RANDOMNESS,
            )
            raw_safe.extend(batch_safe)
            decoded.extend(batch_decoded)
            print(f"seed {seed}: {len(raw_safe)}/{args.attempts}", flush=True)
        metadata = expected_pool_metadata(manifest, seed)
        atomic_parquet(
            pd.DataFrame(
                {
                    "raw_safe": raw_safe,
                    "decoded_smiles_or_none": decoded,
                    "generation_device": str(args.device),
                    "torch_version": torch.__version__,
                    **metadata,
                }
            ),
            output,
        )
        print(f"PASS seed {seed}: {output}", flush=True)


if __name__ == "__main__":
    main()
