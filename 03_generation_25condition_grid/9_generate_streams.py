"""Generate ordered FragBART streams for the 25-condition validation sweep.

Each stream has at least 20,000 attempts and continues on the same RNG stream
until it contains 10,000 valid largest components or reaches the safety cap.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.path = [p for p in sys.path if ".local" not in p]
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import pandas as pd
import torch
from transformers import BartForConditionalGeneration, set_seed

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ["FRAGBART_DATA_ROOT"])
SOURCE = HERE
sys.path.insert(0, str(SOURCE))
from two_window_metrics import canonicalize_attempt

TOKENIZER_REVISION = "3d5fa0988383e898d5ac5db7cd52bf715bc37061"
PROTOCOL_ID = "cascade_first10000_attempts_distribution_first10000_valid_validation_v1"


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def checkpoint_path(label, training_seed):
    return ROOT / f"FM/runs/fragment__{label}__seed{training_seed}/final-checkpoint"


@torch.inference_mode()
def generate_stream(
    model, tokenizer, seed, minimum_attempts, valid_target, batch_size, max_attempts, status_path
):
    set_seed(seed)
    bos = tokenizer.bos_token_id
    eos = tokenizer.eos_token_id
    pad = tokenizer.pad_token_id
    mask = tokenizer.mask_token_id
    prompt = [bos, mask, eos]
    records = []
    valid_count = 0
    started = time.monotonic()
    while len(records) < minimum_attempts or valid_count < valid_target:
        if len(records) >= max_attempts:
            raise RuntimeError(
                f"Reached max_attempts={max_attempts} with only {valid_count} valid molecules"
            )
        if len(records) < minimum_attempts:
            count = min(batch_size, minimum_attempts - len(records))
        else:
            count = min(batch_size, max_attempts - len(records))
        inputs = torch.tensor([prompt] * count, dtype=torch.long, device="cuda")
        tokens = model.generate(
            input_ids=inputs,
            attention_mask=torch.ones_like(inputs),
            decoder_start_token_id=eos,
            max_length=202,
            do_sample=True,
            temperature=1.0,
            top_p=1.0,
            top_k=50,
            num_beams=1,
            num_return_sequences=1,
            bad_words_ids=[[mask], [pad]],
            eos_token_id=eos,
            pad_token_id=pad,
            forced_eos_token_id=eos,
            use_cache=True,
        )
        raw_values = tokenizer.batch_decode(tokens, skip_special_tokens=True)
        token_rows = tokens.cpu().tolist()
        for raw, token_row in zip(raw_values, token_rows):
            canonical = canonicalize_attempt(raw, representation="safe")
            valid_count += canonical is not None
            records.append(
                {
                    "attempt_index": len(records) + 1,
                    "raw_safe": raw,
                    "token_ids": token_row,
                    "natural_eos": eos in token_row[1:-1],
                    "total_sequence_length": sum(token != pad for token in token_row),
                }
            )
        atomic_json(
            status_path,
            {
                "generation_seed": seed,
                "attempts": len(records),
                "valid_largest_components": valid_count,
                "minimum_attempts": minimum_attempts,
                "valid_target": valid_target,
                "elapsed_seconds": round(time.monotonic() - started, 3),
                "complete": False,
            },
        )
    return records, valid_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--minimum-attempts", type=int, default=20_000)
    parser.add_argument("--valid-target", type=int, default=10_000)
    parser.add_argument("--max-attempts", type=int, default=200_000)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    jobs = json.loads(args.jobs.read_text())
    torch.set_num_threads(2)

    from safe.tokenizer import SAFETokenizer

    tokenizer = SAFETokenizer.from_pretrained(
        "datamol-io/safe-gpt",
        revision=TOKENIZER_REVISION,
        local_files_only=True,
    ).get_pretrained()

    for job in jobs:
        label = job["condition_label"]
        training_seed = int(job["training_seed"])
        checkpoint = checkpoint_path(label, training_seed)
        weights = checkpoint / "model.safetensors"
        checkpoint_sha = sha256_file(weights)
        model = (
            BartForConditionalGeneration.from_pretrained(
                checkpoint, local_files_only=True, torch_dtype=torch.float32
            )
            .to("cuda")
            .eval()
        )
        for generation_seed in job.get("generation_seeds", [42, 43, 44]):
            target = args.output_root / "pools" / label / f"training_seed_{training_seed}"
            target.mkdir(parents=True, exist_ok=True)
            destination = target / f"generation_seed_{generation_seed}_raw_stream.parquet"
            manifest_path = destination.with_suffix(".manifest.json")
            status_path = destination.with_suffix(".status.json")
            if destination.exists() and manifest_path.exists():
                manifest = json.loads(manifest_path.read_text())
                if manifest.get("complete") and manifest.get("raw_pool_sha256") == sha256_file(
                    destination
                ):
                    print(
                        json.dumps({"event": "skip_complete", "path": str(destination)}), flush=True
                    )
                    continue
                raise FileExistsError(f"Incomplete or invalid existing pool: {destination}")
            started = time.monotonic()
            records, valid_count = generate_stream(
                model,
                tokenizer,
                generation_seed,
                args.minimum_attempts,
                args.valid_target,
                args.batch_size,
                args.max_attempts,
                status_path,
            )
            frame = pd.DataFrame(records)
            frame["condition_label"] = label
            frame["training_seed"] = training_seed
            frame["generation_seed"] = generation_seed
            frame["checkpoint_sha256"] = checkpoint_sha
            frame["temperature"] = 1.0
            frame["top_p"] = 1.0
            frame["top_k"] = 50
            frame["max_total_length"] = 202
            frame["generation_batch_size"] = args.batch_size
            temporary = destination.with_suffix(".tmp.parquet")
            frame.to_parquet(temporary, index=False, compression="zstd")
            temporary.replace(destination)
            manifest = {
                "complete": True,
                "protocol_id": PROTOCOL_ID,
                "condition_label": label,
                "training_seed": training_seed,
                "generation_seed": generation_seed,
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": checkpoint_sha,
                "raw_pool_path": str(destination),
                "raw_pool_sha256": sha256_file(destination),
                "attempts": len(records),
                "valid_largest_components_in_stream": valid_count,
                "minimum_attempts": args.minimum_attempts,
                "distribution_valid_target": args.valid_target,
                "temperature": 1.0,
                "top_p": 1.0,
                "top_k": 50,
                "max_total_length": 202,
                "generation_batch_size": args.batch_size,
                "tokenizer_revision": TOKENIZER_REVISION,
                "elapsed_seconds": round(time.monotonic() - started, 3),
                "extended_beyond_20000": len(records) > 20_000,
                "generator_source_sha256": sha256_file(Path(__file__)),
            }
            atomic_json(manifest_path, manifest)
            atomic_json(status_path, {**manifest, "event": "complete"})
            print(json.dumps({"event": "pool_complete", **manifest}), flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    raise SystemExit(main())
