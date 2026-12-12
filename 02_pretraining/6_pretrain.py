"""Pretrain FragBART with whole-fragment SAFE denoising."""

import os

os.environ["WANDB_MODE"] = os.environ.get("WANDB_MODE", "offline")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TORCH_NCCL_TIMEOUT"] = "1800"

_FM_ROOT = os.path.join(os.environ["FRAGBART_DATA_ROOT"], "FM")
_TMP_SCRATCH = os.path.join(_FM_ROOT, "tmp_scratch")
os.makedirs(_TMP_SCRATCH, exist_ok=True)
os.environ["TMPDIR"] = os.environ.get("TMPDIR", _TMP_SCRATCH)
import tempfile

tempfile.tempdir = None

import sys

sys.path = [
    p for p in sys.path if ".local" not in p
]  # Prevent user-site packages from shadowing the pinned environment.

import math
import json
import time
import random
import hashlib
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

from transformers import (
    BartConfig,
    BartForConditionalGeneration,
    TrainingArguments,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint

sys.path.insert(0, str(Path(__file__).parent))
from utils import (
    load_config,
    save_config,
    time_elapsed,
    get_total_steps,
    build_tokenizer,
    verify_bos_eos_wrapping,
    FragSAFEDataset,
    DataCollatorForFragmentMasking,
    DeterministicEvalTrainer,
    EpochTrackingCallback,
    print_example_corruptions,
    preprocess_logits_for_metrics,
    reconstruction_accuracy,
    save_checkpoint,
)

t_start = time.time()

import importlib.metadata as _im


def _sha256_of_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _package_versions():
    versions = {}
    for pkg in [
        "torch",
        "transformers",
        "numpy",
        "pandas",
        "pyarrow",
        "rdkit",
        "guacamol",
        "fcd",
        "safe-mol",
    ]:
        try:
            versions[pkg] = _im.version(pkg)
        except _im.PackageNotFoundError:
            versions[pkg] = "unknown"
    return versions


def main():
    parser = argparse.ArgumentParser(description="FM FragBART pretraining -- fragment masking only")
    parser.add_argument("--config", required=True, help="configs/<run_id>.yaml")
    args, _ = parser.parse_known_args()

    cfg = load_config(args.config)

    assert (
        cfg["MASKING_SCHEME"] == "fragment"
    ), f"FM only trains the fragment arm; got MASKING_SCHEME={cfg['MASKING_SCHEME']!r}"

    train_parquet = cfg["DATA_TRAIN_PARQUET"]
    valid_parquet = cfg["DATA_VALID_PARQUET"]

    # Fail fast if either configured dataset changed.
    for _key, _path in (
        ("DATA_TRAIN_PARQUET", train_parquet),
        ("DATA_VALID_PARQUET", valid_parquet),
    ):
        _expected_sha = cfg.get(f"{_key}_SHA256")
        if not _expected_sha:
            raise RuntimeError(
                f"config is missing {_key}_SHA256 -- cannot verify dataset integrity before training. "
                f"Re-run 5_generate_configs.py to regenerate this config."
            )
        if not Path(_path).is_file():
            raise RuntimeError(f"{_key} does not exist on disk: {_path}")
        _actual_sha = _sha256_of_file(_path)
        if _actual_sha != _expected_sha:
            raise RuntimeError(
                f"DATASET FINGERPRINT MISMATCH for {_key}: {_path} currently hashes to {_actual_sha}, but "
                f"this config recorded {_expected_sha} at config-generation time. Refusing to train on data "
                f"that may have changed since the experiment was configured."
            )

    tokenizer_name = cfg.get("TOKENIZER_NAME", "datamol-io/safe-gpt")
    tokenizer_revision = cfg.get("TOKENIZER_REVISION", None)
    output_dir = cfg["OUTPUT_DIR"]
    output_dir_best = cfg["OUTPUT_DIR_BEST"]

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    Path(output_dir_best).mkdir(parents=True, exist_ok=True)

    d_model = int(cfg["D_MODEL"])
    encoder_layers = int(cfg["ENCODER_LAYERS"])
    decoder_layers = int(cfg["DECODER_LAYERS"])
    encoder_heads = int(cfg["ENCODER_ATTENTION_HEADS"])
    decoder_heads = int(cfg["DECODER_ATTENTION_HEADS"])
    encoder_ffn_dim = int(cfg["ENCODER_FFN_DIM"])
    decoder_ffn_dim = int(cfg["DECODER_FFN_DIM"])
    max_pos_emb = int(cfg["MAX_POSITION_EMBEDDINGS"])
    activation_function = cfg["ACTIVATION_FUNCTION"]
    dropout = float(cfg["DROPOUT"])
    attention_dropout = float(cfg["ATTENTION_DROPOUT"])
    activation_dropout = float(cfg["ACTIVATION_DROPOUT"])
    scale_embedding = bool(cfg["SCALE_EMBEDDING"])

    mask_fraction = float(cfg["MASK_FRACTION"])
    p_full = float(cfg["P_FULL"])
    max_len = int(cfg["MAX_LEN"])
    n_rows = int(cfg.get("N_ROWS", 0))
    seed_cfg = int(cfg["SEED"])
    eval_seed_cfg = int(cfg.get("EVAL_SEED", seed_cfg))

    train_bs = int(cfg["TRAIN_BATCH_SIZE"])
    valid_bs = int(cfg["VALID_BATCH_SIZE"])
    epochs = int(cfg["TRAIN_EPOCHS"])
    # Optional fixed 287,790-step budget for comparison with FragBART-G.
    max_steps_cfg = int(cfg.get("MAX_STEPS", 0))
    lr = float(cfg["LEARNING_RATE"])
    weight_decay = float(cfg["WEIGHT_DECAY"])
    grad_accum = int(cfg["GRADIENT_ACCUMULATION_STEPS"])
    warmup_steps = int(cfg["WARMUP_STEPS"])
    fp16 = bool(cfg["FP16"])
    bf16 = bool(cfg["BF16"])
    logging_steps = int(cfg["LOGGING_STEPS"])
    save_total = int(cfg["SAVE_TOTAL_LIMIT"])
    load_best = bool(cfg["LOAD_BEST_MODEL_AT_END"])
    n_workers = int(cfg["DATALOADER_NUM_WORKERS"])
    pred_loss_only = bool(cfg["PREDICTION_LOSS_ONLY"])
    wandb_project = cfg["WANDB_PROJECT"]
    wandb_run_name = cfg["WANDB_RUN_NAME"]

    disable_early_stopping = bool(cfg.get("DISABLE_EARLY_STOPPING", False))
    assert disable_early_stopping, "FM always trains the full TRAIN_EPOCHS budget"

    eval_save_strategy = cfg.get("EVAL_SAVE_STRATEGY", "epoch")
    assert eval_save_strategy == "epoch", f"got EVAL_SAVE_STRATEGY={eval_save_strategy!r}"

    set_seed(seed_cfg)

    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", init_method="env://")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        is_dist = True
    else:
        rank = 0
        world_size = 1
        local_rank = -1
        is_dist = False

    if rank == 0:
        import wandb

        wandb.init(
            project=wandb_project,
            name=wandb_run_name,
            config=cfg,
            mode=os.environ.get("WANDB_MODE", "offline"),
        )
    else:
        os.environ["WANDB_DISABLED"] = "true"

    tokenizer = build_tokenizer(tokenizer_name, revision=tokenizer_revision)
    vocab_size = len(tokenizer)

    pad_token_id = tokenizer.pad_token_id
    bos_token_id = tokenizer.bos_token_id
    eos_token_id = tokenizer.eos_token_id
    decoder_start_token_id = eos_token_id
    forced_eos_token_id = eos_token_id

    if rank == 0:
        print("=" * 60)
        print("FM FragBART pretraining -- fragment arm")
        print(f"  tokenizer:            {tokenizer_name}  (revision={tokenizer_revision})")
        print(f"  vocab_size:           {vocab_size}")
        print(
            f"  bos/eos/pad/mask/unk: {bos_token_id}/{eos_token_id}/{pad_token_id}/"
            f"{tokenizer.mask_token_id}/{tokenizer.unk_token_id}"
        )
        print(f"  mask_fraction:        {mask_fraction}")
        print(f"  p_full:               {p_full}")
        print(f"  train_parquet:        {train_parquet}")
        print(f"  valid_parquet:        {valid_parquet}")
        print("=" * 60, flush=True)

    set_seed(seed_cfg)

    bart_cfg = BartConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        encoder_layers=encoder_layers,
        decoder_layers=decoder_layers,
        encoder_attention_heads=encoder_heads,
        decoder_attention_heads=decoder_heads,
        encoder_ffn_dim=encoder_ffn_dim,
        decoder_ffn_dim=decoder_ffn_dim,
        max_position_embeddings=max_pos_emb,
        activation_function=activation_function,
        dropout=dropout,
        attention_dropout=attention_dropout,
        activation_dropout=activation_dropout,
        scale_embedding=scale_embedding,
        pad_token_id=pad_token_id,
        bos_token_id=bos_token_id,
        eos_token_id=eos_token_id,
        decoder_start_token_id=decoder_start_token_id,
        forced_eos_token_id=forced_eos_token_id,
    )

    # Never resume a checkpoint created from a different configuration.
    cfg_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]
    fingerprint_path = Path(output_dir) / "fm_run_config_fingerprint.json"
    resume_checkpoint = get_last_checkpoint(output_dir)
    if resume_checkpoint is not None:
        if not fingerprint_path.is_file():
            raise RuntimeError(
                f"Found an existing checkpoint to resume from at {resume_checkpoint}, but no "
                f"{fingerprint_path} recording which config started this run -- refusing to resume "
                f"blindly. If this output_dir predates this safety check, or its fingerprint file was "
                f"removed, delete {output_dir} and retrain from scratch."
            )
        with open(fingerprint_path) as f:
            existing_fingerprint = json.load(f)
        if existing_fingerprint.get("config_hash") != cfg_hash:
            raise RuntimeError(
                f"REFUSING TO RESUME: {fingerprint_path} recorded config_hash="
                f"{existing_fingerprint.get('config_hash')!r} when this output_dir's training was first "
                f"started, but the CURRENT config ({args.config}) hashes to {cfg_hash!r}. Resuming would "
                f"silently continue training under a different configuration than this checkpoint was "
                f"started with. Fix the config mismatch or start a fresh output_dir."
            )
        if rank == 0:
            print(
                f"[Resume] config fingerprint verified: {cfg_hash} matches this checkpoint's run.",
                flush=True,
            )
    elif rank == 0:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        with open(fingerprint_path, "w") as f:
            json.dump({"config_hash": cfg_hash, "config_path": str(args.config)}, f, indent=2)

    model = BartForConditionalGeneration(bart_cfg)
    model.config.forced_eos_token_id = forced_eos_token_id

    if rank == 0:
        total_params = sum(p.numel() for p in model.parameters())
        print(f"  d_model={d_model}  enc_layers={encoder_layers}  dec_layers={decoder_layers}")
        print(f"  heads={encoder_heads}/{decoder_heads}  ffn={encoder_ffn_dim}/{decoder_ffn_dim}")
        print(f"  total params: {total_params:,}", flush=True)

    train_ds = FragSAFEDataset(train_parquet, tokenizer, max_len, n_rows=n_rows, seed=seed_cfg)
    val_ds = FragSAFEDataset(valid_parquet, tokenizer, max_len, n_rows=0, seed=seed_cfg)

    if rank == 0:
        print(f"  train: {len(train_ds):,}  |  val: {len(val_ds):,}", flush=True)
        print("\n[Sanity] BOS/EOS wrapping check on train parquet", flush=True)
        n_checked, n_ok, first_bad = verify_bos_eos_wrapping(
            train_parquet, tokenizer, n_check=20_000
        )
        print(f"  checked {n_checked:,} rows: {n_ok:,} wrapped correctly, {n_checked - n_ok:,} bad")
        if first_bad is not None:
            print(f"  [WARN] first bad row: {first_bad}")
        assert n_ok == n_checked, "BOS/EOS wrapping check FAILED"

    train_collator = DataCollatorForFragmentMasking(
        tokenizer,
        mask_fraction=mask_fraction,
        p_full=p_full,
        base_seed=seed_cfg,
        deterministic=False,
    )
    eval_collator = DataCollatorForFragmentMasking(
        tokenizer,
        mask_fraction=mask_fraction,
        p_full=p_full,
        base_seed=eval_seed_cfg,
        deterministic=True,
    )
    if rank == 0:
        print(
            f"DATA COLLATOR: fragment-level masking, mask_fraction={mask_fraction}  p_full={p_full}"
        )
        print(f"  dot_token_id: {train_collator.dot_id}   mask_token_id: {train_collator.mask_id}")
        if eval_seed_cfg != seed_cfg:
            print(
                f"  [Note] EVAL_SEED={eval_seed_cfg} differs from train SEED={seed_cfg} -- "
                f"deterministic validation corruption uses EVAL_SEED, held fixed across "
                f"training-seed replicates so checkpoint selection is comparable.",
                flush=True,
            )
        print_example_corruptions(train_ds, train_collator, tokenizer, n_examples=5, seed=seed_cfg)

    ta_kwargs = {
        "output_dir": output_dir,
        "run_name": wandb_run_name,
        "num_train_epochs": epochs,
        "per_device_train_batch_size": train_bs,
        "per_device_eval_batch_size": valid_bs,
        "learning_rate": lr,
        "weight_decay": weight_decay,
        "eval_strategy": eval_save_strategy,
        "save_strategy": eval_save_strategy,
        "save_total_limit": save_total,
        "logging_steps": logging_steps,
        "gradient_accumulation_steps": grad_accum,
        "warmup_steps": warmup_steps,
        "fp16": fp16,
        "bf16": bf16,
        "prediction_loss_only": pred_loss_only,
        "report_to": "wandb" if rank == 0 else "none",
        "load_best_model_at_end": load_best,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "dataloader_num_workers": n_workers,
        "dataloader_pin_memory": True,
        "seed": seed_cfg,
        "data_seed": seed_cfg,
        "adam_beta1": 0.9,
        "adam_beta2": 0.98,
        "adam_epsilon": 1e-6,
    }
    if max_steps_cfg > 0:
        ta_kwargs["max_steps"] = max_steps_cfg
        if rank == 0:
            print(
                f"[MAX_STEPS override] fixed optimizer-step budget: {max_steps_cfg} "
                f"(num_train_epochs={epochs} is now just an upper-bound hint; "
                f"HF's own max_steps precedence governs both the stop condition and "
                f"the LR scheduler's num_training_steps horizon)",
                flush=True,
            )
    if is_dist:
        ta_kwargs["ddp_find_unused_parameters"] = False
        ta_kwargs["ddp_backend"] = "nccl"
        ta_kwargs["local_rank"] = local_rank
    training_args = TrainingArguments(**ta_kwargs)

    if rank == 0:
        eff_batch = train_bs * world_size * grad_accum
        print(f"  per-device batch: {train_bs}  eff batch: {eff_batch}")
        print(f"  lr: {lr}  warmup: {warmup_steps}  epochs: {epochs}", flush=True)

    callbacks = [EpochTrackingCallback(train_collator)]

    trainer = DeterministicEvalTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=train_collator,
        eval_data_collator=eval_collator,
        compute_metrics=reconstruction_accuracy,
        preprocess_logits_for_metrics=preprocess_logits_for_metrics,
        callbacks=callbacks,
    )

    train_steps = get_total_steps(world_size, len(train_ds), train_bs, grad_accum, epochs)
    if rank == 0:
        print(f"\n[Training] ~{train_steps:,} total optimizer steps", flush=True)
        if resume_checkpoint is not None:
            print(f"[Resume] resuming from: {resume_checkpoint}", flush=True)
        else:
            print("[Resume] no checkpoint found, training from scratch", flush=True)

    trainer.train(resume_from_checkpoint=resume_checkpoint)

    if is_dist:
        dist.barrier()

    eval_metrics = trainer.evaluate()

    if rank == 0:
        ppl = math.exp(eval_metrics.get("eval_loss", float("nan")))
        print(f"\n[Eval] {eval_metrics}")
        print(f"[Eval] perplexity: {ppl:.4f}")

        meta = {
            "masking_scheme": "fragment",
            "train_seed": seed_cfg,
            "eval_seed": eval_seed_cfg,
            "tokenizer_name": tokenizer_name,
            "tokenizer_revision": tokenizer_revision,
            "package_versions": _package_versions(),
            "n_rows_trained_on": n_rows if n_rows > 0 else len(train_ds),
            "train_length_filter_stats": train_ds.length_filter_stats,
            "valid_length_filter_stats": val_ds.length_filter_stats,
            "eval_metrics": eval_metrics,
            "perplexity": ppl,
            "total_runtime": time_elapsed(t_start),
            "total_params": sum(p.numel() for p in model.parameters()),
            "checkpoint_selection": (
                f"BEST-by-eval_loss (load_best_model_at_end=True) -- SAVED checkpoint is from "
                f"global_step={trainer.state.best_global_step}, NOT final_global_step below."
            ),
            "final_global_step": trainer.state.global_step,
            "selected_checkpoint_global_step": trainer.state.best_global_step,
            "selected_checkpoint_epoch_equiv": (
                trainer.state.best_global_step
                / max(1, get_total_steps(world_size, len(train_ds), train_bs, grad_accum, 1))
            ),
            "selected_checkpoint_eval_loss": trainer.state.best_metric,
            "selected_checkpoint_path": trainer.state.best_model_checkpoint,
            "lr_scheduler_horizon_epochs": epochs,
            "lr_scheduler_horizon_steps_actual": (
                max_steps_cfg if max_steps_cfg > 0 else trainer.state.max_steps
            ),
            "max_steps_override_applied": max_steps_cfg if max_steps_cfg > 0 else None,
            "config": cfg,
        }
        save_checkpoint(trainer, tokenizer, output_dir_best, extra_meta=meta)
        save_config(cfg, Path(output_dir_best) / "config_pretrain.yaml")

        print(f"\n[Done] {time_elapsed(t_start)}")
        print("[Done] FM pretraining complete -- fragment arm")

    if is_dist:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
