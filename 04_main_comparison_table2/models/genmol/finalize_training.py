"""Validate and seal the completed official GenMol V1 GuacaMol run."""

import argparse
import json
import os
import tempfile
from pathlib import Path

import torch

from provenance import (
    OFFICIAL_COMMIT,
    TOKENIZER_REVISION,
    audit_runtime_provenance,
    sha256_file,
    verify_file_sha256,
)


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "models" / "genmol" / "run_seed42"
EXPECTED_STEPS = 50_000
EXPECTED_DATA_SHA256 = "45a6d94b942863baeaa9cdb97a22ee3f5c5014e697321366ce4433bceb096415"
EXPECTED_STATE_NUMEL = 88_737_712
EXPECTED_EMA_NUMEL = 87_291_992
EXPECTED_LOADER_SEMANTICS = "one complete newline-delimited SAFE record per example"


def atomic_json(path, document):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        json.dump(document, stream, indent=2, allow_nan=False)
        stream.write("\n")
        temporary = Path(stream.name)
    os.replace(temporary, path)


def tensors_are_finite(value):
    """Recursively reject NaN/Inf in floating checkpoint tensors."""
    if isinstance(value, torch.Tensor):
        return not torch.is_floating_point(value) or bool(torch.isfinite(value).all())
    if isinstance(value, dict):
        return all(tensors_are_finite(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(tensors_are_finite(item) for item in value)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    args = parser.parse_args()
    manifest_path = args.run_dir / "launch_manifest.json"
    checkpoint = args.run_dir / "checkpoints" / f"{EXPECTED_STEPS}.ckpt"
    if not manifest_path.is_file() or not checkpoint.is_file():
        raise FileNotFoundError("the launch manifest or final 50,000-step checkpoint is absent")
    manifest = json.loads(manifest_path.read_text())
    launch_contract = {
        "recipe_policy": "published_50k",
        "max_steps": EXPECTED_STEPS,
        "scientific_label": "published_step_count",
        "data_sha256": EXPECTED_DATA_SHA256,
        "devices": 4,
        "per_device_batch": 128,
        "global_batch": 2048,
        "gradient_accumulation": 4,
        "training_seed": 42,
        "source_patch_audit": "PASS",
        "official_source_commit": OFFICIAL_COMMIT,
        "tokenizer_revision": TOKENIZER_REVISION,
    }
    launch_mismatches = {
        key: {"expected": value, "actual": manifest.get(key)}
        for key, value in launch_contract.items()
        if manifest.get(key) != value
    }
    if launch_mismatches:
        raise ValueError(f"GenMol launch contract mismatch: {launch_mismatches}")
    loader_contract = manifest.get("loader_adapter_audit", {})
    expected_loader = {
        "status": "PASS",
        "dataset_rows": 1_227_883,
        "smoke_batch_size": 128,
        "first_batch_records": 128,
        "batch_semantics": EXPECTED_LOADER_SEMANTICS,
    }
    if loader_contract != expected_loader:
        raise ValueError(
            f"GenMol corrected loader contract mismatch: {loader_contract} != {expected_loader}"
        )

    runtime_provenance = audit_runtime_provenance()
    data_path = Path(manifest["data_path"])
    verify_file_sha256(data_path, EXPECTED_DATA_SHA256, "GenMol training corpus")

    saved = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    config = saved["hyper_parameters"]["config"]
    model_config = config["model"]
    checkpoint_contract = {
        "global_step": saved.get("global_step"),
        "max_steps": config["trainer"]["max_steps"],
        "training_seed": config["seed"],
        "global_batch_size": config["loader"]["global_batch_size"],
        "per_device_batch_size": config["loader"]["batch_size"],
        "devices": config["trainer"]["devices"],
        "precision": config["trainer"]["precision"],
        "learning_rate": config["optim"]["lr"],
        "weight_decay": config["optim"]["weight_decay"],
        "adam_beta1": config["optim"]["beta1"],
        "adam_beta2": config["optim"]["beta2"],
        "adam_epsilon": config["optim"]["eps"],
        "scheduler_last_epoch": saved["lr_schedulers"][0]["last_epoch"],
        "scheduler_step_count": saved["lr_schedulers"][0]["_step_count"],
        "scheduler_base_lr": saved["lr_schedulers"][0]["base_lrs"][0],
        "noise_schedule": config["noise"]["type"],
        "antithetic_sampling": config["training"]["antithetic_sampling"],
        "sampling_epsilon": config["training"]["sampling_eps"],
        "global_mean_loss": config["training"]["global_mean_loss"],
        "use_bracket_safe": config["training"]["use_bracket_safe"],
        "vocab_size": model_config["vocab_size"],
        "hidden_size": model_config["hidden_size"],
        "hidden_layers": model_config["num_hidden_layers"],
        "attention_heads": model_config["num_attention_heads"],
        "intermediate_size": model_config["intermediate_size"],
        "max_position_embeddings": model_config["max_position_embeddings"],
        "ema_decay": saved["ema"]["decay"],
        "ema_updates": saved["ema"]["num_updates"],
        "state_numel": sum(value.numel() for value in saved["state_dict"].values()),
        "ema_numel": sum(value.numel() for value in saved["ema"]["shadow_params"]),
        "state_tensors_finite": tensors_are_finite(saved["state_dict"]),
        "ema_tensors_finite": tensors_are_finite(saved["ema"]["shadow_params"]),
        "optimizer_tensors_finite": tensors_are_finite(saved["optimizer_states"]),
    }
    expected_checkpoint = {
        "global_step": EXPECTED_STEPS,
        "max_steps": EXPECTED_STEPS,
        "training_seed": 42,
        "global_batch_size": 2048,
        "per_device_batch_size": 128,
        "devices": 4,
        "precision": "bf16",
        "learning_rate": 0.0003,
        "weight_decay": 0,
        "adam_beta1": 0.9,
        "adam_beta2": 0.999,
        "adam_epsilon": 1e-8,
        "scheduler_last_epoch": EXPECTED_STEPS,
        "scheduler_step_count": EXPECTED_STEPS + 1,
        "scheduler_base_lr": 0.0003,
        "noise_schedule": "loglinear",
        "antithetic_sampling": True,
        "sampling_epsilon": 0.001,
        "global_mean_loss": True,
        "use_bracket_safe": False,
        "vocab_size": 1880,
        "hidden_size": 768,
        "hidden_layers": 12,
        "attention_heads": 12,
        "intermediate_size": 3072,
        "max_position_embeddings": 256,
        "ema_decay": 0.9999,
        "ema_updates": EXPECTED_STEPS,
        "state_numel": EXPECTED_STATE_NUMEL,
        "ema_numel": EXPECTED_EMA_NUMEL,
        "state_tensors_finite": True,
        "ema_tensors_finite": True,
        "optimizer_tensors_finite": True,
    }
    mismatches = {
        key: {"expected": value, "actual": checkpoint_contract.get(key)}
        for key, value in expected_checkpoint.items()
        if checkpoint_contract.get(key) != value
    }
    if config["data"] != manifest["data_path"]:
        mismatches["data_path"] = {"manifest": manifest["data_path"], "checkpoint": config["data"]}
    if mismatches:
        raise ValueError(f"GenMol final checkpoint mismatch: {mismatches}")

    manifest.update(
        {
            "status": "complete",
            "final_checkpoint": str(checkpoint.resolve()),
            "final_checkpoint_sha256": sha256_file(checkpoint),
            "checkpoint_contract": checkpoint_contract,
            "generation_weights": "official Sampler loads the EMA shadow parameters",
            "loader_semantics": EXPECTED_LOADER_SEMANTICS,
            "completion_runtime_provenance_audit": runtime_provenance,
            "completion_data_sha256_reverified": EXPECTED_DATA_SHA256,
            "completion_audit": "PASS",
        }
    )
    atomic_json(manifest_path, manifest)
    print(f"PASS: sealed GenMol step {EXPECTED_STEPS:,} at {checkpoint}")


if __name__ == "__main__":
    main()
