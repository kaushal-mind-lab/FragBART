"""Generate five 10,000-attempt SELF-BART GuacaMol pools.

The sampler is decoder-only full-softmax ancestral sampling at temperature 1,
initialized by BOS, with no encoder input. The paper specifies BOS-only
autoregression but not temperature, truncation, or top-k/top-p; that limitation
is retained in every pool.
"""

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path = [path for path in sys.path if ".local" not in path]

import pandas as pd
import selfies as sf
import torch
from transformers import AutoTokenizer, BartForConditionalGeneration

from generate_as_released import decode_to_smiles, generate_batch


ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / "models" / "self_bart" / "run_seed42" / "final-checkpoint"
MANIFEST = ROOT / "models" / "self_bart" / "run_seed42" / "launch_manifest.json"
OUTPUT = ROOT / "results" / "self_bart_artifact_reconstruction"
SEEDS = (42, 43, 44, 45, 46)
N_ATTEMPTS = 10_000
EXPECTED_PARAMETERS = 358_055_936
EXPECTED_DATA_SHA256 = "ac5fb77f4e7d9979e2624b75c90bcbe14fea4d394eac899aa73090caa13f7cad"
PROTOCOL_ID = "self_bart_artifact_reconstruction_bos_ancestral_t1_max200_v1"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_parquet(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".parquet", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        frame.to_parquet(temporary, compression="zstd", index=False)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_new_tokens < 1:
        parser.error("batch size and maximum token count must be positive")
    if len(args.seeds) != len(set(args.seeds)):
        parser.error("generation seeds must be unique")
    return args


def validate_training(checkpoint, manifest_path):
    if not checkpoint.is_dir() or not manifest_path.is_file():
        raise FileNotFoundError("the completed SELF-BART checkpoint is absent")
    manifest = json.loads(manifest_path.read_text())
    expected_label = "SELF-BART artifact-informed reconstruction on GuacaMol v1 train"
    if manifest.get("status") != "complete":
        raise ValueError("training manifest is not complete")
    if manifest.get("completion_audit") != "PASS":
        raise ValueError("independent SELF-BART completion audit has not passed")
    if manifest.get("scientific_label") != expected_label:
        raise ValueError("training manifest has the wrong scientific label")
    if manifest.get("data", {}).get("sha256") != EXPECTED_DATA_SHA256:
        raise ValueError("training corpus hash is not the audited GuacaMol SELFIES corpus")
    model_path = checkpoint / "model.safetensors"
    model_hash = sha256(model_path)
    if manifest.get("final_model_sha256") != model_hash:
        raise ValueError("checkpoint hash does not match the completed training manifest")
    if manifest.get("optimizer_steps_completed") != 1600:
        raise ValueError("training did not complete the expected two-epoch, 1,600-step schedule")
    return manifest, model_hash


def main():
    args = parse_args()
    manifest, checkpoint_hash = validate_training(args.checkpoint, args.manifest)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    model = (
        BartForConditionalGeneration.from_pretrained(
            args.checkpoint, local_files_only=True, torch_dtype=torch.float32
        )
        .to(device)
        .eval()
    )
    if model.num_parameters() != EXPECTED_PARAMETERS:
        raise ValueError(
            f"expected {EXPECTED_PARAMETERS:,} parameters, found {model.num_parameters():,}"
        )
    bos = model.config.bos_token_id
    eos = model.config.eos_token_id
    pad = model.config.pad_token_id

    for seed in args.seeds:
        output_path = args.output_dir / f"gen_seed_{seed}_raw_pool_10k.parquet"
        if output_path.exists():
            raise FileExistsError(f"refusing to overwrite existing pool: {output_path}")
        torch.manual_seed(seed)
        raw_selfies = []
        terminated_by_eos = []
        generated_token_count = []
        while len(raw_selfies) < N_ATTEMPTS:
            this_batch = min(args.batch_size, N_ATTEMPTS - len(raw_selfies))
            tokens, finished = generate_batch(
                model, bos, eos, pad, this_batch, device, args.max_new_tokens
            )
            batch_selfies, _ = decode_to_smiles(tokenizer, tokens)
            raw_selfies.extend(batch_selfies)
            terminated_by_eos.extend(finished.cpu().tolist())
            generated_token_count.extend(((tokens != pad).sum(dim=1) - 1).cpu().tolist())

        decoded_smiles = []
        for value in raw_selfies:
            try:
                decoded_smiles.append(sf.decoder(value))
            except Exception:
                decoded_smiles.append(None)
        frame = pd.DataFrame(
            {
                "raw_selfies": raw_selfies,
                "decoded_smiles_or_none": decoded_smiles,
                "generation_seed": seed,
                "checkpoint_sha256": checkpoint_hash,
                "protocol_id": PROTOCOL_ID,
                "temperature": 1.0,
                "top_k": 0,
                "top_p": 1.0,
                "max_new_tokens": args.max_new_tokens,
                "paper_sampling_details_complete": False,
                "generation_batch_size": args.batch_size,
                "generation_device": device.type,
                "torch_version": torch.__version__,
                "training_description": manifest["scientific_label"],
                "training_data_sha256": manifest["data"]["sha256"],
                "optimizer_steps": manifest["optimizer_steps_completed"],
                "terminated_by_eos": terminated_by_eos,
                "generated_token_count": generated_token_count,
            }
        )
        atomic_parquet(frame, output_path)
        print(f"PASS seed {seed}: {output_path}", flush=True)


if __name__ == "__main__":
    main()
