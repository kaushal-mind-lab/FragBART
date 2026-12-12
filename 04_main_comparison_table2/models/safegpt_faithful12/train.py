"""Retrain SAFE-GPT's native 12-layer architecture on GuacaMol TRAIN.

The model starts from random weights and uses the shared SAFE tokenizer,
dataset, and FragBART-matched optimization budget. ``n_positions=202`` matches
the corpus limit while other GPT-2 defaults match the released configuration.
"""

#
# Run as:
#   CUDA_VISIBLE_DEVICES=0 python train.py
import os

os.environ["WANDB_MODE"] = "disabled"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import sys

sys.path = [
    p for p in sys.path if ".local" not in p
]  # avoid a broken botocore/s3fs shadow (matches FM/scripts convention)
from pathlib import Path

import random
import numpy as np
import torch

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

from transformers import (
    GPT2Config,
    TrainingArguments,
    Trainer,
    set_seed,
    DataCollatorForLanguageModeling,
)
from safe.trainer.model import SAFEDoubleHeadsModel

COMP_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(
    0, str(COMP_ROOT / "common")
)  # local utils.py, same tokenizer/dataset/collator code as 02_pretraining
from utils import build_tokenizer, FragSAFEDataset, save_checkpoint

TRAIN_PARQUET = str(COMP_ROOT / "data" / "train.parquet")
VALID_PARQUET = str(COMP_ROOT / "data" / "valid.parquet")
TOKENIZER_NAME = "datamol-io/safe-gpt"
TOKENIZER_REVISION = "3d5fa0988383e898d5ac5db7cd52bf715bc37061"
MAX_LEN = 200

# Released SAFE-GPT architecture: 768 hidden units, 12 layers, 12 heads.
N_EMBD, N_LAYER, N_HEAD, N_POSITIONS = 768, 12, 12, 202
LR = 2e-4
WARMUP_STEPS = 2000
TRAIN_BS = 64
EPOCHS = 15
WEIGHT_DECAY = 0.01
BF16 = True

OUTPUT_DIR = str(COMP_ROOT / "models" / "safegpt_faithful12" / "run_seed42")


def main():
    set_seed(SEED)
    tokenizer = build_tokenizer(TOKENIZER_NAME, revision=TOKENIZER_REVISION)

    config = GPT2Config(
        vocab_size=tokenizer.vocab_size,
        n_positions=N_POSITIONS,
        n_embd=N_EMBD,
        n_layer=N_LAYER,
        n_head=N_HEAD,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        num_labels=0,  # disables the property-regression head (see safegpt_style/train.py's docstring)
    )
    model = SAFEDoubleHeadsModel(config)
    print(f"Model params: {model.num_parameters():,} (real SAFE-GPT reference: 87,335,553)")

    train_dataset = FragSAFEDataset(TRAIN_PARQUET, tokenizer, max_len=MAX_LEN)
    valid_dataset = FragSAFEDataset(VALID_PARQUET, tokenizer, max_len=MAX_LEN)

    class _CollatorHidingTokenizer:
        def __init__(self, inner):
            self._inner = inner

        def __call__(self, *args, **kwargs):
            return self._inner(*args, **kwargs)

    collator = _CollatorHidingTokenizer(
        DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    )

    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=TRAIN_BS,
        adam_beta1=0.9,
        adam_beta2=0.98,
        adam_epsilon=1e-6,
        weight_decay=WEIGHT_DECAY,
        bf16=BF16,
        per_device_eval_batch_size=64,
        learning_rate=LR,
        warmup_steps=WARMUP_STEPS,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        label_names=["labels"],
        seed=SEED,
        report_to=[],
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        data_collator=collator,
    )
    trainer.train()
    save_checkpoint(
        trainer,
        tokenizer,
        os.path.join(OUTPUT_DIR, "best-checkpoint"),
        extra_meta={"tokenizer_name": TOKENIZER_NAME, "tokenizer_revision": TOKENIZER_REVISION},
    )


if __name__ == "__main__":
    main()
