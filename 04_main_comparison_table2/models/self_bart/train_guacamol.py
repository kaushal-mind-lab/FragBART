"""Train the SELF-BART GuacaMol reconstruction from the released checkpoint.

This is deliberately not described as an exact reproduction of IBM's
one-billion-molecule pretraining run.  It combines the methods stated in the
SELF-BART paper, the configuration and TrainingArguments serialized with the
released 354M checkpoint, and the preprocessing behaviour in IBM's public
``models/selfies_ted/train.py``.  Every material choice is written to a launch
manifest before optimization starts.
"""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import transformers
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    BartConfig,
    BartForConditionalGeneration,
    Trainer,
    TrainingArguments,
)
from transformers.trainer_utils import get_last_checkpoint


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "self_bart" / "guacamol_v1_train_selfies.parquet"
DATA_AUDIT = ROOT / "verification" / "self_bart_training_data_audit.json"
ARTIFACT = ROOT / "external" / "ibm_materials_official" / "checkpoints" / "materials.selfies-ted"
OUTPUT = ROOT / "models" / "self_bart" / "run_seed42"

EXPECTED_SOURCE_ROWS = 1_227_883
EXPECTED_EXCLUSIONS = 6
EXPECTED_TRAIN_ROWS = EXPECTED_SOURCE_ROWS - EXPECTED_EXCLUSIONS
EXPECTED_PARAMETERS = 358_055_936
EXPECTED_VOCAB = 3_160
EXPECTED_TOKENIZER_SHA256 = "29b3568f4721f2c8635f8c8468e3c5bacddc58e5970f7a7a323d549c296e23c8"
EXPECTED_CONFIG_SHA256 = "edc5e04f4e75902b79269bbfa2bb6fdf410f80e02e1652e81d77db3a7ab1f2d6"
SEED = 42
MASK_PROBABILITY = 0.15
MAX_LENGTH = 128
EPOCHS = 2.0
TARGET_GLOBAL_BATCH = 1_536


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, document):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        json.dump(document, stream, indent=2, allow_nan=False)
        stream.write("\n")
        temporary = Path(stream.name)
    os.replace(temporary, path)


class SelfiesParquetDataset(Dataset):
    """Memory-mapped, random-access view of the audited SELFIES corpus."""

    def __init__(self, path):
        self.table = pq.read_table(
            path, columns=["source_row_index", "selfies_spaced"], memory_map=True
        )

    def __len__(self):
        return self.table.num_rows

    def __getitem__(self, index):
        return {
            "source_row_index": self.table.column("source_row_index")[index].as_py(),
            "selfies_spaced": self.table.column("selfies_spaced")[index].as_py(),
        }


def splitmix64(values):
    """Vectorized stable 64-bit mixing, independent of worker/rank ordering."""
    values = values.astype(np.uint64, copy=False)
    values = values + np.uint64(0x9E3779B97F4A7C15)
    values = (values ^ (values >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    values = (values ^ (values >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return values ^ (values >> np.uint64(31))


def deterministic_mask(source_row_index, sequence_length, eligible):
    positions = np.arange(sequence_length, dtype=np.uint64)
    # Construct the key with Python integers so intentional 64-bit wraparound
    # is explicit and NumPy does not emit scalar-overflow warnings.
    key_integer = ((int(source_row_index) * 0xD6E8FEB86659FD93) ^ (SEED * 0xA0761D6478BD642F)) & (
        (1 << 64) - 1
    )
    key = np.uint64(key_integer)
    random_bits = splitmix64(key ^ positions)
    threshold = np.uint64(int(MASK_PROBABILITY * (1 << 64)))
    return (random_bits < threshold) & eligible


@dataclass
class StaticSelfBartCollator:
    tokenizer: object

    def __call__(self, examples):
        encoded = self.tokenizer(
            [example["selfies_spaced"] for example in examples],
            add_special_tokens=True,
            max_length=MAX_LENGTH,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
            return_token_type_ids=False,
        )
        original = encoded["input_ids"].clone()
        corrupted = original.clone()
        special_ids = {
            self.tokenizer.pad_token_id,
            self.tokenizer.cls_token_id,
            self.tokenizer.sep_token_id,
        }
        for row, example in enumerate(examples):
            ids = original[row].numpy()
            eligible = ~np.isin(ids, list(special_ids))
            mask = deterministic_mask(example["source_row_index"], len(ids), eligible)
            corrupted[row, torch.from_numpy(mask)] = self.tokenizer.mask_token_id
        encoded["input_ids"] = corrupted
        # IBM's public trainer copies the already padded input_ids into labels.
        # DataCollatorForSeq2Seq does not convert these existing PAD targets to
        # -100.  Preserving that behaviour is material to recipe fidelity.
        encoded["labels"] = original
        return dict(encoded)


def validate_artifacts(data_path, audit_path, artifact_path):
    if not data_path.is_file() or not audit_path.is_file():
        raise FileNotFoundError("run prepare_guacamol.py --incompatible-policy drop first")
    audit = json.loads(audit_path.read_text())
    expected = {
        "status": "PASS_WITH_DOCUMENTED_EXCLUSIONS",
        "source_rows": EXPECTED_SOURCE_ROWS,
        "output_rows": EXPECTED_TRAIN_ROWS,
        "conversion_failures": EXPECTED_EXCLUSIONS,
        "unknown_symbol_count": 0,
        "roundtrip_mismatch_count": 0,
    }
    mismatches = {
        key: {"expected": value, "actual": audit.get(key)}
        for key, value in expected.items()
        if audit.get(key) != value
    }
    if audit.get("output_sha256") != sha256(data_path):
        mismatches["output_sha256"] = "audit does not match the current corpus"
    if mismatches:
        raise ValueError(f"SELF-BART data audit mismatch: {mismatches}")
    if sha256(artifact_path / "tokenizer.json") != EXPECTED_TOKENIZER_SHA256:
        raise ValueError("released tokenizer hash changed")
    if sha256(artifact_path / "config.json") != EXPECTED_CONFIG_SHA256:
        raise ValueError("released model configuration hash changed")
    return audit


def validate_model_contract(config, tokenizer, model):
    fields = {
        "vocab_size": EXPECTED_VOCAB,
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
    mismatches = {
        field: {"expected": expected, "actual": getattr(config, field)}
        for field, expected in fields.items()
        if getattr(config, field) != expected
    }
    if len(tokenizer) != EXPECTED_VOCAB or tokenizer.mask_token_id != 4:
        mismatches["tokenizer"] = {
            "vocabulary": len(tokenizer),
            "mask_token_id": tokenizer.mask_token_id,
        }
    parameters = sum(parameter.numel() for parameter in model.parameters())
    if parameters != EXPECTED_PARAMETERS:
        mismatches["parameters"] = {"expected": EXPECTED_PARAMETERS, "actual": parameters}
    if mismatches:
        raise ValueError(f"SELF-BART architecture contract mismatch: {mismatches}")
    return parameters


def mask_audit(dataset, collator, sample_size=10_000):
    requested = min(sample_size, len(dataset))
    eligible_count = masked_count = 0
    for start in range(0, requested, 128):
        examples = [dataset[index] for index in range(start, min(requested, start + 128))]
        batch = collator(examples)
        labels = batch["labels"]
        eligible = (
            (labels != collator.tokenizer.pad_token_id)
            & (labels != collator.tokenizer.cls_token_id)
            & (labels != collator.tokenizer.sep_token_id)
        )
        eligible_count += int(eligible.sum())
        masked_count += int(
            ((batch["input_ids"] == collator.tokenizer.mask_token_id) & eligible).sum()
        )
    fraction = masked_count / eligible_count
    # Use at least a five-standard-error binomial interval for tiny smoke
    # subsets, while retaining a strict +/-0.005 production audit bound.
    tolerance = max(
        0.005, 5 * math.sqrt(MASK_PROBABILITY * (1 - MASK_PROBABILITY) / eligible_count)
    )
    if abs(fraction - MASK_PROBABILITY) > tolerance:
        raise ValueError(f"realized mask fraction {fraction:.6f} is outside the audit bound")
    return {
        "examples": requested,
        "eligible_tokens": eligible_count,
        "masked_tokens": masked_count,
        "realized_fraction": fraction,
        "acceptance_tolerance": tolerance,
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--data-audit", type=Path, default=DATA_AUDIT)
    parser.add_argument("--artifact", type=Path, default=ARTIFACT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--per-device-batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=48)
    parser.add_argument("--expected-world-size", type=int, default=4)
    parser.add_argument("--dataloader-workers", type=int, default=4)
    parser.add_argument("--save-steps", type=int, default=200)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=-1,
        help="Testing override; production must leave this at -1.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Testing override; production must leave this unset.",
    )
    parser.add_argument(
        "--allow-smoke-test",
        action="store_true",
        help="Required acknowledgement for max-steps/max-samples overrides.",
    )
    args = parser.parse_args()
    if (
        min(
            args.per_device_batch_size,
            args.gradient_accumulation_steps,
            args.expected_world_size,
            args.dataloader_workers + 1,
            args.save_steps,
        )
        < 1
    ):
        parser.error("batch, accumulation, world-size, workers and save arguments are invalid")
    if (args.max_steps != -1 or args.max_samples is not None) and not args.allow_smoke_test:
        parser.error("testing overrides require --allow-smoke-test")
    return args


def main():
    args = parse_args()
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size != args.expected_world_size:
        raise ValueError(f"expected WORLD_SIZE={args.expected_world_size}, found {world_size}")
    effective_batch = world_size * args.per_device_batch_size * args.gradient_accumulation_steps
    if not args.allow_smoke_test and effective_batch != TARGET_GLOBAL_BATCH:
        raise ValueError(
            f"production global batch must be {TARGET_GLOBAL_BATCH}, found {effective_batch}"
        )

    audit = validate_artifacts(args.data, args.data_audit, args.artifact)
    tokenizer = AutoTokenizer.from_pretrained(args.artifact, local_files_only=True)
    config = BartConfig.from_pretrained(args.artifact, local_files_only=True)
    config.use_cache = False
    model = BartForConditionalGeneration(config)
    parameters = validate_model_contract(config, tokenizer, model)
    dataset = SelfiesParquetDataset(args.data)
    if len(dataset) != EXPECTED_TRAIN_ROWS:
        raise ValueError(f"expected {EXPECTED_TRAIN_ROWS:,} training rows, found {len(dataset):,}")
    if args.max_samples is not None:
        dataset = torch.utils.data.Subset(dataset, range(min(args.max_samples, len(dataset))))
    collator = StaticSelfBartCollator(tokenizer)
    corruption_audit = mask_audit(dataset, collator, min(10_000, len(dataset)))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "launch_manifest.json"
    existing_checkpoint = get_last_checkpoint(str(args.output_dir))
    if args.resume and not existing_checkpoint:
        raise ValueError("--resume requested but no checkpoint exists")
    if not args.resume and existing_checkpoint:
        raise ValueError(f"checkpoint already exists; use --resume: {existing_checkpoint}")

    training_arguments = TrainingArguments(
        output_dir=str(args.output_dir),
        overwrite_output_dir=False,
        do_train=True,
        eval_strategy="no",
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        logging_strategy="steps",
        logging_steps=10,
        logging_first_step=True,
        report_to=[],
        num_train_epochs=EPOCHS,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=5e-5,
        weight_decay=0.0,
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_epsilon=1e-8,
        lr_scheduler_type="linear",
        warmup_steps=0,
        fp16=False,
        bf16=False,
        tf32=False,
        max_grad_norm=1.0,
        seed=SEED,
        data_seed=SEED,
        optim="adamw_torch",
        dataloader_num_workers=args.dataloader_workers,
        dataloader_pin_memory=True,
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
        gradient_checkpointing=False,
    )

    manifest = {
        "status": "running",
        "scientific_label": "SELF-BART artifact-informed reconstruction on GuacaMol v1 train",
        "not_an_exact_original_pretraining_reproduction": True,
        "evidence_basis": {
            "paper": "SELF-BART, NeurIPS 2024 AI4Mat, OpenReview v2mtqQmF8y",
            "paper_method": "15% random token masking; autoregressive denoising",
            "released_artifact": str(args.artifact.resolve()),
            "public_trainer": "external/ibm_materials_official/models/selfies_ted/train.py",
            "padding_target_policy": "fixed_length_128_and_preserve_pad_targets_as_in_public_trainer",
            "optimizer_compatibility": "adamw_torch with zero weight decay; released adamw_hf name is removed in current Transformers",
        },
        "architecture": {
            "parameters": parameters,
            **{
                field: getattr(config, field)
                for field in (
                    "vocab_size",
                    "d_model",
                    "encoder_layers",
                    "decoder_layers",
                    "encoder_attention_heads",
                    "decoder_attention_heads",
                    "encoder_ffn_dim",
                    "decoder_ffn_dim",
                    "max_position_embeddings",
                )
            },
        },
        "data": {
            "path": str(args.data.resolve()),
            "sha256": sha256(args.data),
            "rows": len(dataset),
            "full_audit": str(args.data_audit.resolve()),
            "documented_exclusions": audit["conversion_failure_examples"],
        },
        "corruption_audit": corruption_audit,
        "training": {
            "seed": SEED,
            "epochs": EPOCHS,
            "max_length": MAX_LENGTH,
            "mask_probability": MASK_PROBABILITY,
            "world_size": world_size,
            "per_device_batch_size": args.per_device_batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "effective_global_batch": effective_batch,
            "estimated_optimizer_steps": math.ceil(len(dataset) / effective_batch) * int(EPOCHS),
            "learning_rate": 5e-5,
            "scheduler": "linear",
            "warmup_steps": 0,
            "weight_decay": 0.0,
            "adam_betas": [0.9, 0.999],
            "adam_epsilon": 1e-8,
            "precision": "float32",
            "max_steps_override": args.max_steps,
        },
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "pyarrow": importlib.metadata.version("pyarrow"),
            "numpy": np.__version__,
            "world_rank": rank,
        },
        "resume_from_checkpoint": existing_checkpoint if args.resume else None,
        "trainer_source_sha256": sha256(Path(__file__)),
    }
    if rank == 0:
        atomic_json(manifest_path, manifest)

    trainer = Trainer(
        model=model,
        args=training_arguments,
        train_dataset=dataset,
        data_collator=collator,
        processing_class=tokenizer,
    )
    result = trainer.train(resume_from_checkpoint=existing_checkpoint if args.resume else None)
    if trainer.is_world_process_zero():
        final_directory = args.output_dir / "final-checkpoint"
        trainer.save_model(str(final_directory))
        tokenizer.save_pretrained(final_directory)
        manifest["status"] = "complete"
        manifest["train_metrics"] = result.metrics
        manifest["optimizer_steps_completed"] = trainer.state.global_step
        manifest["peak_cuda_memory_allocated_bytes_rank0"] = (
            torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None
        )
        manifest["final_checkpoint"] = str(final_directory.resolve())
        manifest["final_config_sha256"] = sha256(final_directory / "config.json")
        manifest["final_model_sha256"] = sha256(final_directory / "model.safetensors")
        atomic_json(manifest_path, manifest)


if __name__ == "__main__":
    main()
