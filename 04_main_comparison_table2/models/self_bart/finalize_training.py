"""Validate and seal a completed SELF-BART GuacaMol reconstruction."""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import torch
from transformers import BartConfig, BartForConditionalGeneration


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "models" / "self_bart" / "run_seed42"
EXPECTED_STEPS = 1_600
EXPECTED_PARAMETERS = 358_055_936
EXPECTED_DATA_SHA256 = "ac5fb77f4e7d9979e2624b75c90bcbe14fea4d394eac899aa73090caa13f7cad"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, document):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        json.dump(document, stream, indent=2, allow_nan=False)
        stream.write("\n")
        temporary = Path(stream.name)
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    args = parser.parse_args()
    manifest_path = args.run_dir / "launch_manifest.json"
    final_directory = args.run_dir / "final-checkpoint"
    final_model = final_directory / "model.safetensors"
    step_directory = args.run_dir / f"checkpoint-{EXPECTED_STEPS}"
    state_path = step_directory / "trainer_state.json"
    if not all(path.exists() for path in (manifest_path, final_model, state_path)):
        raise FileNotFoundError("completed SELF-BART final and step checkpoints are absent")
    manifest = json.loads(manifest_path.read_text())
    manifest_expected = {
        "status": "complete",
        "scientific_label": "SELF-BART artifact-informed reconstruction on GuacaMol v1 train",
        "not_an_exact_original_pretraining_reproduction": True,
        "optimizer_steps_completed": EXPECTED_STEPS,
    }
    mismatches = {
        key: {"expected": expected, "actual": manifest.get(key)}
        for key, expected in manifest_expected.items()
        if manifest.get(key) != expected
    }
    if manifest.get("data", {}).get("sha256") != EXPECTED_DATA_SHA256:
        mismatches["data_sha256"] = manifest.get("data", {}).get("sha256")
    if manifest.get("training", {}).get("effective_global_batch") != 1536:
        mismatches["effective_global_batch"] = manifest.get("training", {}).get(
            "effective_global_batch"
        )
    if manifest.get("training", {}).get("epochs") != 2.0:
        mismatches["epochs"] = manifest.get("training", {}).get("epochs")

    state = json.loads(state_path.read_text())
    if state.get("global_step") != EXPECTED_STEPS:
        mismatches["trainer_global_step"] = state.get("global_step")
    if state.get("epoch") != 2.0:
        mismatches["trainer_epoch"] = state.get("epoch")
    config = BartConfig.from_pretrained(final_directory, local_files_only=True)
    expected_config = {
        "vocab_size": 3160,
        "d_model": 1024,
        "encoder_layers": 12,
        "decoder_layers": 12,
        "encoder_attention_heads": 16,
        "decoder_attention_heads": 16,
        "encoder_ffn_dim": 4096,
        "decoder_ffn_dim": 4096,
        "max_position_embeddings": 1024,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 3,
    }
    for key, expected in expected_config.items():
        if getattr(config, key) != expected:
            mismatches[f"config.{key}"] = getattr(config, key)

    training_args = torch.load(
        step_directory / "training_args.bin", map_location="cpu", weights_only=False
    )
    expected_arguments = {
        "num_train_epochs": 2.0,
        "max_steps": -1,
        "per_device_train_batch_size": 128,
        "gradient_accumulation_steps": 3,
        "learning_rate": 5e-5,
        "weight_decay": 0.0,
        "adam_beta1": 0.9,
        "adam_beta2": 0.999,
        "adam_epsilon": 1e-8,
        "warmup_steps": 0,
        "fp16": False,
        "bf16": False,
        "seed": 42,
        "data_seed": 42,
        "optim": "adamw_torch",
    }
    for key, expected in expected_arguments.items():
        actual = getattr(training_args, key)
        actual = actual.value if hasattr(actual, "value") else actual
        if actual != expected:
            mismatches[f"training_args.{key}"] = actual

    scheduler = torch.load(step_directory / "scheduler.pt", map_location="cpu", weights_only=False)
    if scheduler.get("last_epoch") != EXPECTED_STEPS:
        mismatches["scheduler.last_epoch"] = scheduler.get("last_epoch")
    if scheduler.get("_step_count") != EXPECTED_STEPS + 1:
        mismatches["scheduler.step_count"] = scheduler.get("_step_count")
    if mismatches:
        raise ValueError(f"SELF-BART completion seal failed: {mismatches}")

    model = BartForConditionalGeneration.from_pretrained(
        final_directory, local_files_only=True, torch_dtype=torch.float32
    )
    parameters = model.num_parameters()
    if parameters != EXPECTED_PARAMETERS:
        raise ValueError(f"expected {EXPECTED_PARAMETERS:,} parameters, found {parameters:,}")
    del model

    model_hash = sha256(final_model)
    if manifest.get("final_model_sha256") != model_hash:
        raise ValueError("final model hash disagrees with the training manifest")
    manifest.update(
        {
            "completion_audit": "PASS",
            "completion_checkpoint": str(step_directory.resolve()),
            "completion_checkpoint_model_sha256": sha256(step_directory / "model.safetensors"),
            "completion_checkpoint_trainer_state_sha256": sha256(state_path),
            "sealed_parameter_count": parameters,
            "sealed_scheduler_last_epoch": scheduler["last_epoch"],
        }
    )
    atomic_json(manifest_path, manifest)
    print(f"PASS: sealed SELF-BART step {EXPECTED_STEPS:,} at {final_directory}")


if __name__ == "__main__":
    main()
