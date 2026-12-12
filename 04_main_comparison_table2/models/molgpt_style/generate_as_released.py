"""Sample the released unconditional MolGPT checkpoint with its native API.

The published sampler uses temperature 1.0 and no top-k truncation. It has no
top-p argument. Checkpoint provenance and hashes are documented in DATA.md.
"""

import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"
import json
import sys

sys.path = [
    p for p in sys.path if ".local" not in p
]  # avoid a broken rdkit(.local)/pandas(conda) shadow -- see generate_fixed_pool.py's note
from pathlib import Path

import pandas as pd
import torch

COMP_ROOT = Path(__file__).resolve().parent.parent.parent
MOLGPT_ROOT = COMP_ROOT / "external" / "molgpt"
sys.path.insert(0, str(COMP_ROOT / "common"))
sys.path.insert(
    0, str(MOLGPT_ROOT / "generate")
)  # inserted last so it wins over common/utils.py for model/utils (both modules named the same)

from model import GPT, GPTConfig  # noqa: E402
from utils import sample  # noqa: E402
from generate_fixed_pool import _trim_to_exact_nth_valid  # noqa: E402
from metrics import parse_valid_smiles  # noqa: E402

CKPT_PATH = Path(__file__).resolve().parent / "native_checkpoint" / "guacamol_nocond.pt"
STOI_PATH = Path(__file__).resolve().parent / "guacamol2_native_stoi.json"
VOCAB_SIZE, BLOCK_SIZE, N_LAYER, N_HEAD, N_EMBD, SCAFFOLD_MAXLEN = 94, 100, 8, 8, 256, 1

N_ATTEMPTS = 10000
GEN_SEEDS = [42, 43, 44, 45, 46]
OUT_DIR_10K = COMP_ROOT / "results_as_released" / "molgpt_style"
OUT_DIR_10K.mkdir(parents=True, exist_ok=True)

UNTIL_VALID = os.environ.get("BART_COMP_UNTIL_VALID", "0") == "1"
TARGET_VALID = int(os.environ.get("BART_COMP_TARGET_VALID", 25000))
MAX_ATTEMPTS = int(os.environ.get("BART_COMP_MAX_ATTEMPTS", 100000))
OUT_DIR_25KVALID = COMP_ROOT / "results_25kvalid" / "molgpt_native"
OUT_DIR_25KVALID.mkdir(parents=True, exist_ok=True)


def load_model_and_vocab(device):
    with open(STOI_PATH) as f:
        stoi = json.load(f)
    itos = {i: ch for ch, i in stoi.items()}
    config = GPTConfig(
        VOCAB_SIZE,
        BLOCK_SIZE,
        num_props=0,
        n_layer=N_LAYER,
        n_head=N_HEAD,
        n_embd=N_EMBD,
        scaffold=False,
        scaffold_maxlen=SCAFFOLD_MAXLEN,
        lstm=False,
        lstm_layers=0,
    )
    model = GPT(config)
    sd = torch.load(CKPT_PATH, map_location=device, weights_only=True)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert missing == [], f"missing keys loading native MolGPT checkpoint: {missing}"
    assert unexpected == [
        "prop_nn.weight",
        "prop_nn.bias",
    ], f"unexpected keys don't match the known vestigial prop_nn.* pair: {unexpected}"
    model.to(device).eval()
    return model, stoi, itos


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading REAL original-authors' checkpoint: {CKPT_PATH}")
    model, stoi, itos = load_model_and_vocab(device)

    for seed in GEN_SEEDS:
        torch.manual_seed(seed)
        batch_size = 512
        target = TARGET_VALID if UNTIL_VALID else N_ATTEMPTS
        cap = MAX_ATTEMPTS if UNTIL_VALID else N_ATTEMPTS
        if UNTIL_VALID:
            print(
                f"[molgpt_native] collecting until {TARGET_VALID} valid "
                f"(max_attempts={MAX_ATTEMPTS}), gen_seed={seed}",
                flush=True,
            )
        else:
            print(
                f"[molgpt_native] generating {N_ATTEMPTS} raw attempts, gen_seed={seed}", flush=True
            )
        raw_smiles = []
        n_valid = 0
        n_done = 0
        while n_done < cap and (not UNTIL_VALID or n_valid < target):
            this_batch = min(batch_size, cap - n_done)
            x = (
                torch.tensor([stoi["C"]], dtype=torch.long)[None, ...]
                .repeat(this_batch, 1)
                .to(device)
            )
            y = sample(model, x, BLOCK_SIZE, temperature=1.0, sample=True, top_k=None)
            for row in y:
                chars = [itos[int(i)] for i in row.tolist()]
                smi = "".join(c for c in chars if c != "<")
                raw_smiles.append(smi)
                if UNTIL_VALID and parse_valid_smiles(smi)[0] is not None:
                    n_valid += 1
            n_done += this_batch
        if not UNTIL_VALID:
            raw_smiles = raw_smiles[:N_ATTEMPTS]
            out_dir, out_tag = OUT_DIR_10K, "10k"
        else:
            raw_smiles, n_valid = _trim_to_exact_nth_valid(
                raw_smiles, lambda s: parse_valid_smiles(s)[0], target
            )
            if n_valid < target:
                print(
                    f"  CENSORED: only {n_valid}/{target} valid within {MAX_ATTEMPTS} attempts",
                    flush=True,
                )
            out_dir, out_tag = OUT_DIR_25KVALID, "25kvalid"
        df_out = pd.DataFrame({"raw_smiles": raw_smiles})
        out_path = out_dir / f"gen_seed_{seed}_raw_pool_{out_tag}.parquet"
        df_out.to_parquet(out_path, compression="zstd", index=False)
        print(f"  -> {out_path}")


if __name__ == "__main__":
    main()
