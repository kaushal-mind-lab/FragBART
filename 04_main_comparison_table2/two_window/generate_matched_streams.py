"""Generate ordered raw streams for both prescribed windows.

Preserve raw strings and token IDs; defer decoding and validity checks to
scoring.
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
from transformers import AutoTokenizer, BartForConditionalGeneration, set_seed
from transformers.generation.logits_process import TopKLogitsWarper, TopPLogitsWarper

HERE = Path(__file__).resolve().parent
COMP = HERE.parent
DATA_ROOT = Path(os.environ["FRAGBART_DATA_ROOT"])
REVISION = "3d5fa0988383e898d5ac5db7cd52bf715bc37061"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


@torch.inference_mode()
def self_tokens(model, tokenizer, count, temperature, top_p, top_k):
    bos, eos, pad = model.config.bos_token_id, model.config.eos_token_id, model.config.pad_token_id
    tokens = torch.full((count, 1), bos, dtype=torch.long, device=model.device)
    finished = torch.zeros(count, dtype=torch.bool, device=model.device)
    past = None
    warpers = []
    if top_k > 0:
        warpers.append(TopKLogitsWarper(top_k=top_k))
    if top_p < 1.0:
        warpers.append(TopPLogitsWarper(top_p=top_p))
    for _ in range(201):
        result = model.model.decoder(
            input_ids=tokens if past is None else tokens[:, -1:],
            encoder_hidden_states=None,
            past_key_values=past,
            use_cache=True,
            return_dict=True,
        )
        past = result.past_key_values
        logits = (
            model.lm_head(result.last_hidden_state[:, -1, :]) + model.final_logits_bias
        ) / temperature
        logits[:, pad] = float("-inf")
        if tokenizer.mask_token_id is not None:
            logits[:, tokenizer.mask_token_id] = float("-inf")
        if tokens.shape[1] == 201:
            logits.fill_(float("-inf"))
            logits[:, eos] = 0
        for warper in warpers:
            logits = warper(tokens, logits)
        next_token = torch.multinomial(torch.softmax(logits, dim=-1), 1).squeeze(1)
        next_token = torch.where(finished, torch.full_like(next_token, pad), next_token)
        tokens = torch.cat([tokens, next_token[:, None]], dim=1)
        finished |= next_token.eq(eos)
        if finished.all():
            break
    return tokens


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=[
            "fragbart_pfull060_mask075",
            "fragbart_pfull060_mask060",
            "safe_gpt_matched12",
            "self_bart_reconstructed",
        ],
        required=True,
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--top-p", type=float, required=True)
    parser.add_argument("--top-k", type=int, required=True)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--attempts", type=int, default=20000)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    if (
        args.attempts < 20000
        or not (0 < args.top_p <= 1)
        or args.top_k < 0
        or args.temperature <= 0
    ):
        parser.error("Require >=20000 attempts and valid sampling parameters")
    torch.set_num_threads(2)
    name = f"temperature_{args.temperature:.1f}_top_p_{str(args.top_p)}_top_k_{args.top_k}_max_length_202_batch_256"
    target = (args.output_root or HERE / name) / "pools" / args.model
    target.mkdir(parents=True, exist_ok=True)
    started = time.time()
    is_frag = args.model.startswith("fragbart")
    is_self = args.model == "self_bart_reconstructed"
    if is_self:
        checkpoint = COMP / "models/self_bart/run_seed42/final-checkpoint"
        sys.path.insert(0, str(COMP / "models/self_bart"))
        from generate_guacamol import validate_training

        validate_training(checkpoint, COMP / "models/self_bart/run_seed42/launch_manifest.json")
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        model = (
            BartForConditionalGeneration.from_pretrained(
                checkpoint, local_files_only=True, torch_dtype=torch.float32
            )
            .to("cuda")
            .eval()
        )
        representation = "selfies"
    else:
        from safe.tokenizer import SAFETokenizer

        tokenizer = SAFETokenizer.from_pretrained(
            "datamol-io/safe-gpt", revision=REVISION, local_files_only=True
        ).get_pretrained()
        if is_frag:
            mask = "075" if args.model.endswith("075") else "060"
            checkpoint = (
                DATA_ROOT / f"FM/runs/fragment__pfull060_mask{mask}__seed42/final-checkpoint"
            )
            model = (
                BartForConditionalGeneration.from_pretrained(
                    checkpoint, local_files_only=True, torch_dtype=torch.float32
                )
                .to("cuda")
                .eval()
            )
        else:
            from safe.trainer.model import SAFEDoubleHeadsModel

            checkpoint = COMP / "models/safegpt_faithful12/run_seed42/best-checkpoint"
            model = (
                SAFEDoubleHeadsModel.from_pretrained(
                    checkpoint, local_files_only=True, torch_dtype=torch.float32
                )
                .to("cuda")
                .eval()
            )
        representation = "safe"
    worker = "worker_" + "_".join(map(str, args.seeds))
    manifest = {
        "experiment": "two_window_cascade10000attempts_distribution10000valid_v1",
        "model_key": args.model,
        "representation": representation,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha(checkpoint / "model.safetensors"),
        "training_seed": 42,
        "generation_seeds": args.seeds,
        "minimum_raw_attempts_per_seed": args.attempts,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "max_total_length": 202,
        "batch_size": 256,
        "forbidden_token_categories": ["MASK", "PAD"],
        "forced_eos_at_cap": True,
        "torch_dtype": "float32",
        "torch_version": str(torch.__version__),
        "tokenizer_revision": REVISION if not is_self else "same checkpoint",
        "raw_representation_preserved": True,
        "decoding_deferred_until_scoring": True,
        "sampler_source_sha256": sha(Path(__file__)),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if args.model == "safe_gpt_matched12":
        manifest.update(selected_checkpoint_step=211046, completed_training_budget_steps=287790)
    atomic_json(target / (worker + "_manifest.json"), manifest)
    for seed in args.seeds:
        destination = target / f"gen_seed_{seed}_raw_stream.parquet"
        if destination.exists():
            raise FileExistsError(destination)
        set_seed(seed)
        records = []
        seed_start = time.time()
        while len(records) < args.attempts:
            n = min(256, args.attempts - len(records))
            if is_self:
                tokens = self_tokens(model, tokenizer, n, args.temperature, args.top_p, args.top_k)
                eos, pad = model.config.eos_token_id, model.config.pad_token_id
            else:
                eos, pad, bos = (
                    tokenizer.eos_token_id,
                    tokenizer.pad_token_id,
                    tokenizer.bos_token_id,
                )
                prompt = [bos, tokenizer.mask_token_id, eos] if is_frag else [bos]
                input_ids = torch.tensor([prompt] * n, dtype=torch.long, device="cuda")
                kwargs = {"decoder_start_token_id": eos} if is_frag else {}
                with torch.inference_mode():
                    tokens = model.generate(
                        input_ids=input_ids,
                        attention_mask=torch.ones_like(input_ids),
                        max_length=202,
                        do_sample=True,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        top_k=args.top_k,
                        num_beams=1,
                        num_return_sequences=1,
                        bad_words_ids=[[tokenizer.mask_token_id], [pad]],
                        eos_token_id=eos,
                        pad_token_id=pad,
                        forced_eos_token_id=eos,
                        use_cache=True,
                        **kwargs,
                    )
            assert tokens.shape[1] <= 202
            raw = tokenizer.batch_decode(tokens, skip_special_tokens=True)
            if is_self:
                raw = [s.replace("] [", "][").replace(" ", "") for s in raw]
            ids = tokens.cpu().tolist()
            span = tokens[:, 1:-1] if tokens.shape[1] == 202 else tokens[:, 1:]
            natural = span.eq(eos).any(1).cpu().tolist()
            for value, row, ended in zip(raw, ids, natural):
                records.append(
                    {
                        "attempt_index": len(records) + 1,
                        "raw_" + representation: value,
                        "token_ids": row,
                        "natural_eos": ended,
                        "total_sequence_length": sum(x != pad for x in row),
                    }
                )
            status = {
                "model": args.model,
                "seed": seed,
                "completed_attempts": len(records),
                "target_attempts": args.attempts,
                "seed_elapsed_seconds": round(time.time() - seed_start, 2),
                "worker_elapsed_seconds": round(time.time() - started, 2),
            }
            atomic_json(target / (worker + "_status.json"), status)
            print(json.dumps(status), flush=True)
        frame = pd.DataFrame(records)
        for key in (
            "checkpoint_sha256",
            "temperature",
            "top_p",
            "top_k",
            "max_total_length",
            "batch_size",
            "representation",
        ):
            frame[key] = manifest[key]
        frame["generation_seed"] = seed
        tmp = destination.with_suffix(".tmp.parquet")
        frame.to_parquet(tmp, index=False, compression="zstd")
        tmp.replace(destination)
        print(
            json.dumps(
                {
                    "event": "pool_complete",
                    "model": args.model,
                    "seed": seed,
                    "rows": len(frame),
                    "path": str(destination),
                    "sha256": sha(destination),
                }
            ),
            flush=True,
        )
    atomic_json(
        target / (worker + "_status.json"), {**status, "complete": True, "seeds": args.seeds}
    )


if __name__ == "__main__":
    main()
