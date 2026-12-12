"""Sample the released SMILES-LSTM checkpoint with its native API.

The original sampler controls decoding internally and does not expose the
matched temperature, top-p, or top-k settings.
"""

import os
import sys

sys.path = [
    p for p in sys.path if ".local" not in p
]  # avoid a broken rdkit(.local)/pandas(conda) shadow -- see generate_fixed_pool.py's note
from pathlib import Path

import pandas as pd
import torch

COMP_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(COMP_ROOT / "external" / "guacamol_baselines"))
sys.path.insert(0, str(COMP_ROOT / "common"))

from smiles_lstm_hc.rnn_model import SmilesRnn  # noqa: E402
from smiles_lstm_hc.rnn_sampler import SmilesRnnSampler  # noqa: E402
from smiles_lstm_hc.rnn_utils import load_model  # noqa: E402
from metrics import parse_valid_smiles  # noqa: E402
from generate_fixed_pool import _trim_to_exact_nth_valid  # noqa: E402

CKPT_DIR = COMP_ROOT / "external" / "guacamol_baselines" / "smiles_lstm_hc" / "pretrained_model"
PT_PATH = CKPT_DIR / "model_final_0.473.pt"
JSON_PATH = CKPT_DIR / "model_final_0.473.json"
N_ATTEMPTS = 10000
GEN_SEEDS = [42, 43, 44, 45, 46]
OUT_DIR = COMP_ROOT / "results_as_released" / "smiles_lstm"
OUT_DIR.mkdir(parents=True, exist_ok=True)

UNTIL_VALID = os.environ.get("BART_COMP_UNTIL_VALID", "0") == "1"
TARGET_VALID = int(os.environ.get("BART_COMP_TARGET_VALID", 25000))
MAX_ATTEMPTS = int(os.environ.get("BART_COMP_MAX_ATTEMPTS", 100000))
OUT_DIR_25KVALID = COMP_ROOT / "results_25kvalid" / "smiles_lstm_native"
OUT_DIR_25KVALID.mkdir(parents=True, exist_ok=True)


def main():
    if not PT_PATH.exists():
        raise RuntimeError(f"Original checkpoint not found at {PT_PATH}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading REAL original-authors' checkpoint: {PT_PATH}")
    model = load_model(SmilesRnn, str(JSON_PATH), str(PT_PATH), device)

    sampler = SmilesRnnSampler(device=device, batch_size=512)

    for seed in GEN_SEEDS:
        torch.manual_seed(seed)
        if UNTIL_VALID:
            print(
                f"[smiles_lstm_as_released] collecting until {TARGET_VALID} valid "
                f"(max_attempts={MAX_ATTEMPTS}), gen_seed={seed}",
                flush=True,
            )
            raw_smiles = []
            n_valid = 0
            chunk = 2000
            while n_valid < TARGET_VALID and len(raw_smiles) < MAX_ATTEMPTS:
                this_chunk = min(chunk, MAX_ATTEMPTS - len(raw_smiles))
                batch = sampler.sample(model, this_chunk, max_seq_len=100)
                raw_smiles.extend(batch)
                for s in batch:
                    if parse_valid_smiles(s)[0] is not None:
                        n_valid += 1
            raw_smiles, n_valid = _trim_to_exact_nth_valid(
                raw_smiles, lambda s: parse_valid_smiles(s)[0], TARGET_VALID
            )
            if n_valid < TARGET_VALID:
                print(
                    f"  CENSORED: only {n_valid}/{TARGET_VALID} valid within {MAX_ATTEMPTS} attempts",
                    flush=True,
                )
            out_dir, out_tag = OUT_DIR_25KVALID, "25kvalid"
        else:
            print(
                f"[smiles_lstm_as_released] generating {N_ATTEMPTS} raw attempts, gen_seed={seed}",
                flush=True,
            )
            raw_smiles = sampler.sample(model, N_ATTEMPTS, max_seq_len=100)
            out_dir, out_tag = OUT_DIR, "10k"
        df = pd.DataFrame({"raw_smiles": raw_smiles})
        out_path = out_dir / f"gen_seed_{seed}_raw_pool_{out_tag}.parquet"
        df.to_parquet(out_path, compression="zstd", index=False)
        print(f"  -> {out_path}")


if __name__ == "__main__":
    main()
