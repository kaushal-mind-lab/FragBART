"""Generate ordered native raw streams without parsing, filtering, or refill.

Run GenMol in its audited environment; other baselines use the fragments
environment. Attempts are neither deduplicated nor reordered.
"""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import time

sys.path = [p for p in sys.path if ".local" not in p]
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("WANDB_MODE", "disabled")
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PROTOCOL_ID = "two_window_raw_stream_min20k_cascade10k_attempts_distribution10k_valid_v1"


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.json")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def load_module(name, path):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_generator(key, device, batch_size):
    if key in ("vae", "aae"):
        folder = "smiles_vae" if key == "vae" else "smiles_aae"
        path = ROOT / "models" / folder / "generate.py"
        m = load_module("two_window_" + key, path)
        if key == "vae":
            model, vocab, config = m.load_model(device)

            def generate(n):
                return m.generate_n(model, vocab, config, n, device, batch_size=batch_size)

        else:
            model, config = m.load_model(device)

            def generate(n):
                return m.generate_n(model, config, n, device, batch_size=batch_size)

        extra = {
            "max_sequence_length": int(getattr(config, "max_len", 100)),
            "sampling_description": "native MOSES model.sample; no validity filtering",
            "native_config_sha256": sha256(m.CKPT_DIR / "config.pt"),
            "native_vocabulary_sha256": sha256(m.CKPT_DIR / "vocab.pt"),
        }
        return generate, m.CKPT_DIR / "model.pt", path, "raw_smiles", "SMILES", extra
    if key == "molgpt_native":
        path = ROOT / "models/molgpt_style/generate_as_released.py"
        m = load_module("two_window_native_molgpt", path)
        model, stoi, itos = m.load_model_and_vocab(str(device))
        expected = "664aaae1c4a9197abfe0796e4a79488dd8280ed788a9748e57c3ae2c2a072989"
        if sha256(m.CKPT_PATH) != expected:
            raise ValueError("native MolGPT checkpoint hash changed")

        @torch.inference_mode()
        def generate(n):
            x = torch.full((n, 1), stoi["C"], dtype=torch.long, device=device)
            y = m.sample(model, x, m.BLOCK_SIZE, temperature=1.0, sample=True, top_k=None)
            return ["".join(itos[int(t)] for t in row.tolist() if itos[int(t)] != "<") for row in y]

        extra = {
            "temperature": 1.0,
            "top_k": 0,
            "top_p": 1.0,
            "maximum_generation_steps": m.BLOCK_SIZE,
            "sampling_description": "native unconditional MolGPT; carbon prompt; full-softmax sampling",
            "native_vocabulary_sha256": sha256(m.STOI_PATH),
        }
        return generate, m.CKPT_PATH, path, "raw_smiles", "SMILES", extra
    if key == "smiles_lstm_native":
        path = ROOT / "models/smiles_lstm/generate_as_released.py"
        m = load_module("two_window_native_smiles_lstm", path)
        model = m.load_model(m.SmilesRnn, str(m.JSON_PATH), str(m.PT_PATH), str(device))
        sampler = m.SmilesRnnSampler(device=str(device), batch_size=batch_size)

        def generate(n):
            return sampler.sample(model, n, max_seq_len=100)

        extra = {
            "max_sequence_length": 100,
            "sampling_description": "native GuacaMol SmilesRnnSampler; no validity filtering",
            "native_config_sha256": sha256(m.JSON_PATH),
        }
        return generate, m.PT_PATH, path, "raw_smiles", "SMILES", extra
    if key == "genmol_guacamol":
        path = ROOT / "models/genmol/generate_guacamol.py"
        m = load_module("two_window_genmol", path)
        checkpoint = m.CHECKPOINT
        manifest = m.validate_manifest(m.MANIFEST, checkpoint)
        sampler = m.Sampler(str(checkpoint))
        sampler.model.to(device)
        sampler.mdlm.to_device(sampler.model.device)

        @torch.inference_mode()
        def generate(n):
            model = sampler.model
            prompt = torch.hstack(
                [torch.full((1, 1), model.bos_index), torch.full((1, 1), model.eos_index)]
            )
            x = sampler._insert_mask(prompt, n, min_add_len=40).to(model.device)
            steps = max(sampler.mdlm.get_num_steps_confidence(x), 2)
            attention = x != sampler.pad_index
            for step in range(steps):
                logits = model(x, attention)
                x = sampler.mdlm.step_confidence(logits, x, step, steps, 0.5, 0.5)
            return model.tokenizer.batch_decode(x, skip_special_tokens=True)

        bracket = bool(sampler.model.config.training.get("use_bracket_safe"))
        extra = {
            "softmax_temp": 0.5,
            "randomness": 0.5,
            "min_add_len": 40,
            "uses_bracket_safe": bracket,
            "uses_ema_weights": True,
            "optimizer_steps": 50000,
            "training_data_sha256": manifest["data_sha256"],
            "training_manifest_sha256": sha256(m.MANIFEST),
            "official_source_commit": manifest["official_source_commit"],
            "tokenizer_revision": manifest["tokenizer_revision"],
            "sampling_description": "official GenMol confidence diffusion; raw tokenizer output; no SAFE decode",
        }
        return generate, checkpoint, path, "raw_safe", "BRACKET_SAFE" if bracket else "SAFE", extra
    raise ValueError(key)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model",
        required=True,
        choices=["genmol_guacamol", "vae", "aae", "molgpt_native", "smiles_lstm_native"],
    )
    p.add_argument("--seeds", required=True, type=int, nargs="+")
    p.add_argument("--output-root", required=True, type=Path)
    p.add_argument("--attempts", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if args.attempts < 20000 or args.batch_size < 1:
        p.error("at least 20,000 raw attempts and a positive batch size are required")
    if len(set(args.seeds)) != len(args.seeds):
        p.error("generation seeds must be distinct")
    torch.set_num_threads(2)
    device = torch.device(args.device)
    output = args.output_root.resolve() / args.model
    output.mkdir(parents=True, exist_ok=True)
    generate, checkpoint, source, column, representation, extra = load_generator(
        args.model, device, args.batch_size
    )
    checkpoint_hash = sha256(checkpoint)
    stem = "worker_" + "_".join(map(str, args.seeds))
    manifest = {
        "model_key": args.model,
        "protocol_id": PROTOCOL_ID,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_hash,
        "source_wrapper": str(source),
        "source_wrapper_sha256": sha256(source),
        "generator_script_sha256": sha256(Path(__file__)),
        "generation_seeds": args.seeds,
        "raw_attempts_per_seed": args.attempts,
        "generation_batch_size": args.batch_size,
        "representation": representation,
        "validity_filtering": False,
        "validity_refill": False,
        "decoding_in_generator": False,
        "device": str(device),
        "torch_version": str(torch.__version__),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **extra,
    }
    atomic_json(output / (stem + "_manifest.json"), manifest)
    for seed in args.seeds:
        path = output / f"gen_seed_{seed}_raw_pool_{args.attempts}.parquet"
        if path.exists():
            raise FileExistsError(f"refusing to overwrite {path}")
        seed_everything(seed)
        raw, batch_ids = [], []
        start = time.time()
        while len(raw) < args.attempts:
            count = min(args.batch_size, args.attempts - len(raw))
            batch = generate(count)
            if len(batch) != count:
                raise RuntimeError(f"raw attempt cardinality mismatch {len(batch)} != {count}")
            batch_number = len(raw) // args.batch_size
            raw.extend(batch)
            batch_ids.extend([batch_number] * count)
            status = {
                "model": args.model,
                "seed": seed,
                "completed_attempts": len(raw),
                "attempt_budget": args.attempts,
                "elapsed_seconds": round(time.time() - start, 3),
            }
            atomic_json(output / (stem + "_status.json"), status)
            print(json.dumps(status), flush=True)
        frame = pd.DataFrame(
            {
                column: raw,
                "generation_seed": seed,
                "attempt_index": np.arange(1, args.attempts + 1),
                "generation_batch_index": batch_ids,
                "checkpoint_sha256": checkpoint_hash,
                "protocol_id": PROTOCOL_ID,
                "generation_batch_size": args.batch_size,
                "representation": representation,
                **extra,
            }
        )
        temporary = path.with_suffix(".tmp.parquet")
        frame.to_parquet(temporary, index=False, compression="zstd")
        temporary.replace(path)
        print(
            json.dumps(
                {
                    "event": "pool_complete",
                    "model": args.model,
                    "seed": seed,
                    "path": str(path),
                    "sha256": sha256(path),
                    "raw_attempts": len(frame),
                }
            ),
            flush=True,
        )
    atomic_json(output / (stem + "_status.json"), {**status, "complete": True, "seeds": args.seeds})


if __name__ == "__main__":
    main()
