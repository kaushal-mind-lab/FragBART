"""Launch official GenMol V1 training on the audited GuacaMol TRAIN corpus.

The launcher has no implicit recipe choice.  Callers must choose the published
50k-step recipe or the study's 287,790-step matched-budget adaptation. It then
executes NVIDIA's trainer through the audited record-level dataset adapter with
explicit Hydra overrides.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path = [p for p in sys.path if ".local" not in p]
import torch
from huggingface_hub.constants import HF_HUB_CACHE

from official_user_dataset_adapter import (
    EXPECTED_TRAIN_SHA256,
    EXPECTED_UTILS_SHA256,
    UPSTREAM_ORIGINAL_TRAIN_SHA256,
    UPSTREAM_ORIGINAL_UTILS_SHA256,
    audit_dataset_contract,
    sha256 as adapter_sha256,
    verify_pinned_upstream,
)
from provenance import audit_runtime_provenance

ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_ROOT = ROOT / "external" / "genmol_official"
DEFAULT_DATA = ROOT / "data" / "genmol" / "guacamol_v1_train.safe"
OFFICIAL_COMMIT = "add09fc83b7255bd09c797e527c0f4b51f5fb7c1"
TOKENIZER_REVISION = "3d5fa0988383e898d5ac5db7cd52bf715bc37061"
LOADER_ADAPTER = Path(__file__).with_name("official_user_dataset_adapter.py")
POLICY_STEPS = {"published_50k": 50_000, "matched_287790": 287_790}
EXPECTED_TRAIN_ROWS = 1_227_883


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe-policy", required=True, choices=sorted(POLICY_STEPS))
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "models" / "genmol" / "run_seed42"
    )
    parser.add_argument("--devices", type=int, default=2)
    parser.add_argument("--per-device-batch", type=int, default=256)
    parser.add_argument("--global-batch", type=int, default=2048)
    parser.add_argument("--num-workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not args.data.is_file():
        raise FileNotFoundError(f"audited GenMol training corpus is missing: {args.data}")
    if min(args.devices, args.per_device_batch, args.global_batch, args.num_workers) < 1:
        parser.error("device, batch and worker counts must be positive")
    if args.global_batch % (args.devices * args.per_device_batch) != 0:
        parser.error("global batch must be divisible by devices * per-device batch")

    current_commit = subprocess.check_output(
        ["git", "-C", str(OFFICIAL_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()
    if current_commit != OFFICIAL_COMMIT:
        raise RuntimeError(
            f"GenMol source drift: expected {OFFICIAL_COMMIT}, found {current_commit}"
        )
    upstream_hashes = verify_pinned_upstream()
    runtime_provenance = audit_runtime_provenance()

    tokenizer_ref = Path(HF_HUB_CACHE) / "models--datamol-io--safe-gpt" / "refs" / "main"
    if not tokenizer_ref.is_file() or tokenizer_ref.read_text().strip() != TOKENIZER_REVISION:
        raise RuntimeError(
            "offline datamol-io/safe-gpt main ref is not the pinned tokenizer "
            f"revision {TOKENIZER_REVISION}"
        )

    if not args.dry_run:
        if not torch.cuda.is_available():
            raise RuntimeError("GenMol training requires CUDA")
        if "sm_120" not in torch.cuda.get_arch_list():
            raise RuntimeError(
                f"PyTorch {torch.__version__} lacks Blackwell sm_120 kernels; "
                "use a validated Blackwell-capable environment"
            )
        if torch.cuda.device_count() != args.devices:
            raise RuntimeError(
                f"CUDA_VISIBLE_DEVICES exposes {torch.cuda.device_count()} GPUs, "
                f"but --devices={args.devices}"
            )

    max_steps = POLICY_STEPS[args.recipe_policy]
    loader_audit = audit_dataset_contract(args.data, args.per_device_batch)
    if loader_audit["dataset_rows"] != EXPECTED_TRAIN_ROWS:
        raise RuntimeError(
            f"GenMol loader saw {loader_audit['dataset_rows']} records, "
            f"expected {EXPECTED_TRAIN_ROWS}"
        )
    output = args.output_dir.resolve()
    checkpoints = output / "checkpoints"
    command = [
        sys.executable,
        str(LOADER_ADAPTER),
        f"hydra.run.dir={output}",
        f"data={args.data.resolve()}",
        "wandb.name=null",
        f"trainer.devices={args.devices}",
        f"trainer.max_steps={max_steps}",
        f"loader.batch_size={args.per_device_batch}",
        f"loader.global_batch_size={args.global_batch}",
        f"loader.num_workers={args.num_workers}",
        f"callback.dirpath={checkpoints}",
        f"+seed={args.seed}",
    ]
    manifest = {
        "status": "dry_run" if args.dry_run else "launching",
        "recipe_policy": args.recipe_policy,
        "max_steps": max_steps,
        "scientific_label": (
            "published_step_count"
            if args.recipe_policy == "published_50k"
            else "matched_budget_adaptation_not_exact_original_recipe"
        ),
        "data_path": str(args.data.resolve()),
        "data_sha256": sha256(args.data),
        "official_source_commit": current_commit,
        "upstream_original_train_sha256": UPSTREAM_ORIGINAL_TRAIN_SHA256,
        "upstream_original_utils_data_sha256": UPSTREAM_ORIGINAL_UTILS_SHA256,
        "patched_train_sha256": EXPECTED_TRAIN_SHA256,
        "patched_utils_data_sha256": EXPECTED_UTILS_SHA256,
        "observed_upstream_hashes": upstream_hashes,
        "source_patch_audit": "PASS",
        "launch_runtime_provenance_audit": runtime_provenance,
        "loader_adapter_path": str(LOADER_ADAPTER.resolve()),
        "loader_adapter_sha256": adapter_sha256(LOADER_ADAPTER),
        "loader_adapter_audit": loader_audit,
        "tokenizer_revision": TOKENIZER_REVISION,
        "python": sys.executable,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "devices": args.devices,
        "per_device_batch": args.per_device_batch,
        "global_batch": args.global_batch,
        "gradient_accumulation": args.global_batch // (args.devices * args.per_device_batch),
        "training_seed": args.seed,
        "training_example_exposures": max_steps * args.global_batch,
        "equivalent_train_passes": max_steps * args.global_batch / EXPECTED_TRAIN_ROWS,
        "command": command,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "launch_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    if args.dry_run:
        return
    # Lightning's spawned DDP children do not inherit Python's ``-s`` flag.
    # Disable the user site explicitly so unrelated ~/.local packages cannot
    # shadow this audited environment in child ranks.
    os.environ["PYTHONNOUSERSITE"] = "1"
    os.environ.setdefault("WANDB_MODE", "disabled")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.execv(sys.executable, command)


if __name__ == "__main__":
    main()
