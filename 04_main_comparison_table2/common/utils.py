"""Fragment-masking FragBART training and evaluation helpers.

Corruption and seed separation follow the FragBART training setup.
"""

import math
import json
import time
import yaml
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import Trainer, TrainerCallback


# ========================================
# Small helpers
# ========================================


def time_elapsed(t0):
    s = int(time.time() - t0)
    return f"{s//3600:02d}h {(s%3600)//60:02d}m {s%60:02d}s"


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def save_config(cfg, path):
    with open(path, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False)


def get_total_steps(num_gpus, n, batch, accum, epochs):
    per_epoch = math.ceil(n / (batch * num_gpus * accum))
    return per_epoch * epochs


# ========================================
# Tokenizer — official SAFE-GPT tokenizer
# ========================================


def build_tokenizer(tokenizer_name="datamol-io/safe-gpt", revision=None):
    """Load the SAFE-GPT tokenizer, optionally at a pinned revision."""
    import safe as sf

    kwargs = {"revision": revision} if revision else {}
    st = sf.SAFETokenizer.from_pretrained(tokenizer_name, **kwargs)
    return st.get_pretrained()


# ========================================
# Dataset
# ========================================


def tokenize_and_filter_by_length(bodies, tokenizer, max_len):
    enc = tokenizer(bodies, add_special_tokens=True, truncation=False, padding=False)
    all_ids = enc["input_ids"]
    keep_mask = [len(ids) <= max_len + 2 for ids in all_ids]
    kept_ids = [ids for ids, k in zip(all_ids, keep_mask) if k]
    return kept_ids, keep_mask


def load_filtered_reference_smiles(parquet_path, tokenizer, max_len, n_sample=0, seed=42):
    df = pd.read_parquet(parquet_path, columns=["safe", "canonical_smiles"]).dropna()
    if n_sample > 0 and len(df) > n_sample:
        df = df.sample(n_sample, random_state=seed)
    bodies = df["safe"].astype(str).tolist()
    smiles = df["canonical_smiles"].astype(str).tolist()
    _, keep_mask = tokenize_and_filter_by_length(bodies, tokenizer, max_len)
    kept_smiles = [s for s, k in zip(smiles, keep_mask) if k]
    n_before = len(bodies)
    n_kept = len(kept_smiles)
    filter_stats = {
        "n_before_filter": n_before,
        "n_kept": n_kept,
        "n_removed_too_long": n_before - n_kept,
        "pct_removed": round(100.0 * (n_before - n_kept) / n_before, 3) if n_before else 0.0,
    }
    return kept_smiles, filter_stats


def load_all_reference_smiles(parquet_path, n_sample=0, seed=42):
    df = pd.read_parquet(parquet_path, columns=["canonical_smiles"]).dropna()
    if n_sample > 0 and len(df) > n_sample:
        df = df.sample(n_sample, random_state=seed)
    return df["canonical_smiles"].astype(str).tolist()


class FragSAFEDataset(Dataset):

    def __init__(self, parquet_path, tokenizer, max_len, n_rows=0, seed=42):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_len = max_len

        print(f"  [Dataset] loading {parquet_path} ...", flush=True)
        df = pd.read_parquet(parquet_path, columns=["safe"]).dropna()
        if n_rows > 0 and len(df) > n_rows:
            df = df.sample(n_rows, random_state=seed).reset_index(drop=True)

        bodies = df["safe"].astype(str).tolist()

        print(f"  [Dataset] tokenizing {len(bodies):,} sequences (no truncation) ...", flush=True)
        kept_ids, keep_mask = tokenize_and_filter_by_length(bodies, tokenizer, max_len)
        n_before = len(bodies)
        n_removed = n_before - len(kept_ids)
        self.length_filter_stats = {
            "n_before_filter": n_before,
            "n_kept": len(kept_ids),
            "n_removed_too_long": n_removed,
            "pct_removed": round(100.0 * n_removed / n_before, 3) if n_before else 0.0,
        }
        print(
            f"  [Dataset] length filter: kept {len(kept_ids):,}/{n_before:,} "
            f"(dropped {n_removed:,}, {self.length_filter_stats['pct_removed']:.2f}% "
            f"> {max_len} SAFE tokens — never truncated)",
            flush=True,
        )

        self.input_ids = kept_ids
        print(f"  [Dataset] done — {len(self.input_ids):,} samples", flush=True)

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return {"input_ids": self.input_ids[idx]}


def verify_bos_eos_wrapping(parquet_path, tokenizer, n_check=0):
    bos_id, eos_id = tokenizer.bos_token_id, tokenizer.eos_token_id
    df = pd.read_parquet(parquet_path, columns=["safe"]).dropna()
    if n_check > 0 and len(df) > n_check:
        df = df.sample(n_check, random_state=42).reset_index(drop=True)

    bodies = df["safe"].astype(str).tolist()
    enc = tokenizer(bodies, add_special_tokens=True, truncation=False, padding=False)["input_ids"]

    n_ok = 0
    first_bad = None
    for i, ids in enumerate(enc):
        if len(ids) >= 2 and ids[0] == bos_id and ids[-1] == eos_id:
            n_ok += 1
        elif first_bad is None:
            first_bad = {"row": i, "safe": bodies[i], "ids": ids}
    return len(bodies), n_ok, first_bad


# ========================================
# Shared low-level helpers
# ========================================


def _split_on_dot(ids, dot_id):
    """Split a list of token IDs on dot_id, return list of fragment id-lists."""
    fragments = []
    current = []
    for tok in ids:
        if tok == dot_id:
            fragments.append(current)
            current = []
        else:
            current.append(tok)
    if current:
        fragments.append(current)
    return fragments


def _pad_batch(sequences, pad_id):
    """Pad a list of int-lists to the same length. Returns ids and attention_mask."""
    max_len = max(len(s) for s in sequences)
    padded = []
    masks = []
    for seq in sequences:
        pad_n = max_len - len(seq)
        padded.append(seq + [pad_id] * pad_n)
        masks.append([1] * len(seq) + [0] * pad_n)
    return padded, masks


def _example_rng(base_seed, ids, extra=None):
    seed_material = [int(base_seed) & 0xFFFFFFFF]
    if extra is not None:
        seed_material.append(int(extra) & 0xFFFFFFFF)
    seed_material.extend(int(t) & 0xFFFFFFFF for t in ids)
    return np.random.default_rng(np.random.SeedSequence(seed_material))


def _select_fragments_by_budget(fragments, target_tokens, rng):
    frag_lens = [len(f) for f in fragments]
    n_frags = len(frag_lens)
    total_content_tokens = sum(frag_lens)
    if total_content_tokens == 0 or n_frags == 0:
        return []

    target = max(1, min(total_content_tokens, target_tokens))
    order = rng.permutation(n_frags)

    reachable = np.zeros(total_content_tokens + 1, dtype=bool)
    came_from = np.full(total_content_tokens + 1, -1, dtype=np.int64)
    reachable[0] = True
    for idx in order:
        idx = int(idx)
        length = frag_lens[idx]
        if length == 0 or length > total_content_tokens:
            continue
        prev = reachable[: total_content_tokens + 1 - length]
        newly = prev & ~reachable[length:]
        hit = np.nonzero(newly)[0]
        if hit.size:
            s_vals = hit + length
            reachable[s_vals] = True
            came_from[s_vals] = idx

    candidates = np.nonzero(reachable)[0]
    candidates = candidates[candidates >= 1]  # never select the empty subset if any fragment exists
    if candidates.size == 0:
        return []

    dists = np.abs(candidates.astype(np.int64) - target)
    min_dist = dists.min()
    tied = candidates[dists == min_dist]
    best_s = int(tied[int(rng.integers(len(tied)))])

    selected = []
    s = best_s
    while s > 0:
        idx = int(came_from[s])
        selected.append(idx)
        s -= frag_lens[idx]
    return selected


def print_example_corruptions(dataset, collator, tokenizer, n_examples=5, seed=42):
    """Print deterministic examples of fragment corruption before training."""
    import random as _random

    picker = _random.Random(seed)
    idx = picker.sample(range(len(dataset)), min(n_examples, len(dataset)))
    batch = collator([dataset[i] for i in idx])

    print(f"\n[Preflight] {len(idx)} example corruptions (fragment arm):", flush=True)
    for k, row_idx in enumerate(idx):
        enc_len = int(batch["attention_mask"][k].sum().item())
        enc_ids = batch["input_ids"][k, :enc_len].tolist()
        lab_ids = [t for t in batch["labels"][k].tolist() if t != -100]
        orig_ids = dataset.input_ids[row_idx]
        is_p_full = enc_len == 3
        print(f"  #{row_idx}  p_full={is_p_full}")
        print(f"    ORIGINAL : {tokenizer.decode(orig_ids)}")
        print(f"    CORRUPTED: {tokenizer.decode(enc_ids)}")
        print(f"    LABEL    : {tokenizer.decode(lab_ids)}")


# ========================================
# Fragment-level masking collator (+ p_full, + equal token budget)
# ========================================


class DataCollatorForFragmentMasking:

    def __init__(
        self, tokenizer, mask_fraction=0.30, p_full=0.35, base_seed=42, deterministic=False
    ):
        self.mask_fraction = mask_fraction
        self.p_full = p_full
        self.base_seed = base_seed
        self.deterministic = deterministic
        self._current_epoch = 0
        self.bos_id = tokenizer.bos_token_id
        self.eos_id = tokenizer.eos_token_id
        self.pad_id = tokenizer.pad_token_id
        self.mask_id = tokenizer.mask_token_id
        self.dot_id = tokenizer.convert_tokens_to_ids(".")
        assert self.dot_id != tokenizer.unk_token_id, (
            "'.' tokenizes to <unk>, this tokenizer does not guarantee a real, "
            "atomic dot token id. Fragment masking cannot work correctly with this tokenizer."
        )
        assert self.dot_id is not None
        for name, tid in [
            ("bos", self.bos_id),
            ("eos", self.eos_id),
            ("pad", self.pad_id),
            ("mask", self.mask_id),
        ]:
            assert (
                tid is not None
            ), f"tokenizer.{name}_token_id is None, tokenizer not loaded correctly"

    def set_epoch(self, epoch):
        self._current_epoch = int(epoch)

    def __call__(self, batch):
        extra = None if self.deterministic else self._current_epoch

        encoder_inputs = []
        decoder_labels = []

        for item in batch:
            ids = item["input_ids"]
            body_ids = ids[1:-1]
            rng = _example_rng(self.base_seed, ids, extra=extra)

            # Full masking uses the generation-time encoder prompt.
            if rng.random() < self.p_full:
                encoder_inputs.append([self.bos_id, self.mask_id, self.eos_id])
                decoder_labels.append(list(ids[1:]))
                continue

            fragments = _split_on_dot(body_ids, self.dot_id)
            n_frags = len(fragments)

            if n_frags == 0:
                encoder_inputs.append(list(ids))
                decoder_labels.append(list(ids[1:]))
                continue

            target_tokens = max(1, round(self.mask_fraction * len(body_ids)))
            mask_set = set(_select_fragments_by_budget(fragments, target_tokens, rng))

            corrupted = []
            for i, frag in enumerate(fragments):
                if i > 0:
                    corrupted.append(self.dot_id)
                if i in mask_set:
                    corrupted.append(self.mask_id)
                else:
                    corrupted.extend(frag)

            encoder_inputs.append([self.bos_id] + corrupted + [self.eos_id])
            decoder_labels.append(list(ids[1:]))

        enc_ids, enc_mask = _pad_batch(encoder_inputs, self.pad_id)
        lab_ids, _ = _pad_batch(decoder_labels, -100)

        return {
            "input_ids": torch.tensor(enc_ids, dtype=torch.long),
            "attention_mask": torch.tensor(enc_mask, dtype=torch.long),
            "labels": torch.tensor(lab_ids, dtype=torch.long),
        }


class EpochTrackingCallback(TrainerCallback):

    def __init__(self, collator):
        self.collator = collator

    def on_epoch_begin(self, args, state, control, **kwargs):
        self.collator.set_epoch(int(state.epoch))


# ========================================
# Deterministic-eval Trainer (train and eval use DIFFERENT collators)
# ========================================


class DeterministicEvalTrainer(Trainer):

    def __init__(self, *args, eval_data_collator=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._eval_collator = eval_data_collator

    def get_eval_dataloader(self, eval_dataset=None):
        if self._eval_collator is None:
            return super().get_eval_dataloader(eval_dataset)
        original = self.data_collator
        self.data_collator = self._eval_collator
        try:
            return super().get_eval_dataloader(eval_dataset)
        finally:
            self.data_collator = original


# ========================================
# Metrics
# ========================================


def preprocess_logits_for_metrics(logits, labels):
    """Take argmax on GPU before CPU transfer to avoid OOM on large batches."""
    if isinstance(logits, tuple):
        logits = logits[0]
    return logits.argmax(dim=-1)


def reconstruction_accuracy(eval_pred):
    """Fraction of non-padding label positions predicted correctly."""
    preds, labels = eval_pred
    mask = labels != -100
    correct = (preds[mask] == labels[mask]).sum()
    total = mask.sum()
    return {"reconstruction_accuracy": float(correct / total) if total > 0 else 0.0}


# ========================================
# Checkpoint save
# ========================================


def save_checkpoint(trainer, tokenizer, output_dir, extra_meta=None):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(out)
    # The custom pre-tokenizer is not serializable; callers rebuild it from
    # the tokenizer name and revision stored in run metadata.
    trainer.state.save_to_json(out / "trainer_state.json")
    if extra_meta:
        with open(out / "run_meta.json", "w") as f:
            json.dump(extra_meta, f, indent=2)
