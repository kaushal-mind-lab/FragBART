"""Sample IBM's released SELFIES-TED/SELF-BART checkpoint.

Provenance: IBM materials toolkit, ``materials.selfies-ted``; pretrained on
PubChem and ZINC-22 with 358,055,936 parameters. ``model.safetensors`` SHA-256:
76833148f76c743bcfedb4f3de6aab482f7a591f5a1ad181d6beeee4727f6bb3.

The native sampler is BOS-only autoregression without encoder input, unlike
FragBART's masked encoder prompt. A cached decoder loop implements that path
because BART ``generate`` requires encoder input.
"""

import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"
import argparse
import hashlib
import sys

sys.path = [
    p for p in sys.path if ".local" not in p
]  # avoid a broken rdkit(.local)/pandas(conda) shadow -- see common/generate_fixed_pool.py's note
from pathlib import Path

import pandas as pd
import selfies as sf
import torch
from transformers import AutoTokenizer, BartForConditionalGeneration

COMP_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(COMP_ROOT / "common"))
from generate_fixed_pool import _trim_to_exact_nth_valid
from metrics import parse_valid_smiles

CHECKPOINT = (
    COMP_ROOT / "external" / "ibm_materials_official" / "checkpoints" / "materials.selfies-ted"
)
MAX_NEW_TOKENS = 200
N_ATTEMPTS = 10000
GEN_SEEDS = [42, 43, 44, 45, 46]
OUT_DIR_10K = COMP_ROOT / "results_as_released" / "self_bart"
OUT_DIR_10K.mkdir(parents=True, exist_ok=True)

UNTIL_VALID = os.environ.get("BART_COMP_UNTIL_VALID", "0") == "1"
TARGET_VALID = int(os.environ.get("BART_COMP_TARGET_VALID", 25000))
MAX_ATTEMPTS = int(os.environ.get("BART_COMP_MAX_ATTEMPTS", 100000))
OUT_DIR_25KVALID = COMP_ROOT / "results_25kvalid" / "self_bart"
OUT_DIR_25KVALID.mkdir(parents=True, exist_ok=True)


PROTOCOL_ID = "self_bart_bos_ancestral_t1_max200_v2"


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Sample the released IBM SELFIES-TED/SELF-BART weights using the "
            "paper's BOS-only decoder procedure. The paper does not report a "
            "truncation rule, so this adapter deliberately uses literal "
            "temperature-1 ancestral sampling from the full softmax."
        )
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=GEN_SEEDS)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_new_tokens < 1:
        parser.error("--batch-size and --max-new-tokens must be positive")
    return args


@torch.inference_mode()
def generate_batch(model, bos, eos, pad, batch_size, device, max_new_tokens):
    """Sample one BOS-only, unconditioned decoder batch."""
    tokens = torch.full((batch_size, 1), bos, dtype=torch.long, device=device)
    finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
    past = None
    for _ in range(max_new_tokens):
        current = tokens if past is None else tokens[:, -1:]
        output = model.model.decoder(
            input_ids=current,
            encoder_hidden_states=None,
            past_key_values=past,
            use_cache=True,
            return_dict=True,
        )
        past = output.past_key_values
        logits = model.lm_head(output.last_hidden_state[:, -1, :]) + model.final_logits_bias
        logits[:, pad] = float("-inf")
        # Unspecified truncation defaults to full-softmax sampling at temperature 1.
        next_token = torch.multinomial(torch.softmax(logits, dim=-1), 1).squeeze(1)
        next_token = torch.where(finished, torch.full_like(next_token, pad), next_token)
        tokens = torch.cat([tokens, next_token[:, None]], dim=1)
        finished |= next_token.eq(eos)
        if finished.all():
            break
    return tokens, finished


def decode_to_smiles(tokenizer, tokens):
    decoded = tokenizer.batch_decode(tokens, skip_special_tokens=True)
    raw_selfies, smiles_out = [], []
    for text in decoded:
        compact = text.replace("] [", "][").replace(" ", "")
        raw_selfies.append(compact)
        try:
            smi = sf.decoder(compact)
        except Exception:
            smi = None
        smiles_out.append(smi)
    return raw_selfies, smiles_out


def _to_valid_smiles(raw_selfies_string):
    try:
        smi = sf.decoder(raw_selfies_string)
    except Exception:
        return None
    if not smi:
        return None
    canon, _ = parse_valid_smiles(smi)
    return canon


def main():
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    checkpoint_sha256 = hashlib.sha256((CHECKPOINT / "model.safetensors").read_bytes()).hexdigest()
    print(f"Loading REAL original-authors' checkpoint: {CHECKPOINT}")
    print(f"sha256 (model.safetensors): {checkpoint_sha256}")
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT, local_files_only=True)
    model = (
        BartForConditionalGeneration.from_pretrained(
            CHECKPOINT,
            local_files_only=True,
            torch_dtype=torch.float32,
        )
        .to(device)
        .eval()
    )
    print(f"params: {model.num_parameters():,} (expected 358,055,936)")
    bos, eos, pad = model.config.bos_token_id, model.config.eos_token_id, model.config.pad_token_id

    for seed in args.seeds:
        torch.manual_seed(seed)
        batch_size = args.batch_size
        terminated_by_eos = []
        generated_token_count = []
        if UNTIL_VALID:
            print(
                f"[self_bart_as_released] collecting until {TARGET_VALID} valid "
                f"(max_attempts={MAX_ATTEMPTS}), gen_seed={seed}",
                flush=True,
            )
            raw_selfies_all = []
            n_valid = 0
            while n_valid < TARGET_VALID and len(raw_selfies_all) < MAX_ATTEMPTS:
                this_batch = min(batch_size, MAX_ATTEMPTS - len(raw_selfies_all))
                tokens, finished = generate_batch(
                    model, bos, eos, pad, this_batch, device, args.max_new_tokens
                )
                raw_selfies, _ = decode_to_smiles(tokenizer, tokens)
                raw_selfies_all.extend(raw_selfies)
                terminated_by_eos.extend(finished.cpu().tolist())
                generated_token_count.extend(((tokens != pad).sum(dim=1) - 1).cpu().tolist())
                for s in raw_selfies:
                    if _to_valid_smiles(s) is not None:
                        n_valid += 1
            raw_selfies_all, n_valid = _trim_to_exact_nth_valid(
                raw_selfies_all, _to_valid_smiles, TARGET_VALID
            )
            terminated_by_eos = terminated_by_eos[: len(raw_selfies_all)]
            generated_token_count = generated_token_count[: len(raw_selfies_all)]
            if n_valid < TARGET_VALID:
                print(
                    f"  CENSORED: only {n_valid}/{TARGET_VALID} valid within {MAX_ATTEMPTS} attempts",
                    flush=True,
                )
            out_dir, out_tag = OUT_DIR_25KVALID, "25kvalid"
            raw_selfies = raw_selfies_all
        else:
            print(
                f"[self_bart_as_released] generating {N_ATTEMPTS} raw attempts, gen_seed={seed}",
                flush=True,
            )
            raw_selfies = []
            n_done = 0
            while n_done < N_ATTEMPTS:
                this_batch = min(batch_size, N_ATTEMPTS - n_done)
                tokens, finished = generate_batch(
                    model, bos, eos, pad, this_batch, device, args.max_new_tokens
                )
                batch_selfies, _ = decode_to_smiles(tokenizer, tokens)
                raw_selfies.extend(batch_selfies)
                terminated_by_eos.extend(finished.cpu().tolist())
                generated_token_count.extend(((tokens != pad).sum(dim=1) - 1).cpu().tolist())
                n_done += this_batch
            raw_selfies = raw_selfies[:N_ATTEMPTS]
            out_dir, out_tag = OUT_DIR_10K, "10k"

        raw_smiles = []
        for s in raw_selfies:
            try:
                smi = sf.decoder(s)
            except Exception:
                smi = None
            raw_smiles.append(smi)
        df = pd.DataFrame(
            {
                "raw_selfies": raw_selfies,
                "decoded_smiles_or_none": raw_smiles,
                "generation_seed": seed,
                "checkpoint_sha256": checkpoint_sha256,
                "protocol_id": PROTOCOL_ID,
                "temperature": 1.0,
                "top_k": 0,
                "top_p": 1.0,
                "max_new_tokens": args.max_new_tokens,
                "paper_sampling_details_complete": False,
                "generation_batch_size": args.batch_size,
                "generation_device": device.type,
                "torch_version": torch.__version__,
                "terminated_by_eos": terminated_by_eos,
                "generated_token_count": generated_token_count,
            }
        )
        out_path = out_dir / f"gen_seed_{seed}_raw_pool_{out_tag}.parquet"
        df.to_parquet(out_path, compression="zstd", index=False)
        print(f"  -> {out_path}")


if __name__ == "__main__":
    main()
