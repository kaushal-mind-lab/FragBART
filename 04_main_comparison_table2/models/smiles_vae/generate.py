"""Generate fixed pools with the MOSES VAE native sampler."""

import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"
import sys

sys.path = [
    p for p in sys.path if ".local" not in p
]  # avoid a broken rdkit(.local)/pandas(conda) shadow -- see generate_fixed_pool.py's note
from pathlib import Path

import pandas as pd
import torch

COMP_ROOT = Path(__file__).resolve().parent.parent.parent
EXTERNAL_ROOT = COMP_ROOT / "external"
sys.path.insert(0, str(EXTERNAL_ROOT / "moses"))
sys.path.insert(0, str(EXTERNAL_ROOT / "guacamol_baselines"))

from moses.vae.model import VAE  # noqa: E402  (path must be set up first)

sys.path.insert(0, str(COMP_ROOT / "common"))
from generate_fixed_pool import generate_until_valid_generic  # noqa: E402
from metrics import parse_valid_smiles  # noqa: E402

CKPT_DIR = COMP_ROOT / "models" / "smiles_vae" / "run_seed42"
N_ATTEMPTS = int(os.environ.get("BART_COMP_POOL_SIZE", 10000))
_POOL_TAG = os.environ.get("BART_COMP_POOL_TAG", "10k")
GEN_SEEDS = [42, 43, 44, 45, 46]
OUT_DIR = COMP_ROOT / os.environ.get("BART_COMP_RESULTS_DIR", "results") / "smiles_vae"
OUT_DIR.mkdir(parents=True, exist_ok=True)

UNTIL_VALID = os.environ.get("BART_COMP_UNTIL_VALID", "0") == "1"
TARGET_VALID = int(os.environ.get("BART_COMP_TARGET_VALID", 25000))
MAX_ATTEMPTS = int(os.environ.get("BART_COMP_MAX_ATTEMPTS", 100000))


def load_model(device):
    model_config = torch.load(
        CKPT_DIR / "config.pt", weights_only=False
    )  # trusted, locally-produced metadata -- see PyTorch 2.6+ weights_only default change
    model_vocab = torch.load(
        CKPT_DIR / "vocab.pt", weights_only=False
    )  # trusted, locally-produced metadata
    model_state = torch.load(CKPT_DIR / "model.pt", map_location=device, weights_only=False)
    model = VAE(model_vocab, model_config)
    model.load_state_dict(model_state)
    model = model.to(device).eval()
    return model, model_vocab, model_config


def generate_n(model, vocab, config, n, device, batch_size=None):
    """Mirror ``VaeGenerator.generate`` without validity filtering.

    MOSES ``ids2string`` owns EOS handling, so this adapter records decoded
    strings but no separate termination flag.
    """
    batch_size = batch_size or getattr(config, "n_batch", 256)
    raw = []
    remaining = n
    while remaining > 0:
        this_batch = min(remaining, batch_size)
        x = model.sample(this_batch, getattr(config, "max_len", 100))[-1]
        mols = [vocab.ids2string(i_x.tolist()) for i_x in x]
        raw.extend(mols)
        remaining -= len(mols)
    return raw[:n]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, vocab, config = load_model(device)

    for seed in GEN_SEEDS:
        torch.manual_seed(seed)
        if UNTIL_VALID:
            print(
                f"[smiles_vae] collecting until {TARGET_VALID} valid "
                f"(max_attempts={MAX_ATTEMPTS}), gen_seed={seed}",
                flush=True,
            )
            sample_batch_fn = lambda n: generate_n(model, vocab, config, n, device)
            to_valid_fn = lambda s: parse_valid_smiles(s)[0]
            raw_smiles, n_valid, censored = generate_until_valid_generic(
                sample_batch_fn,
                to_valid_fn,
                target_valid=TARGET_VALID,
                max_attempts=MAX_ATTEMPTS,
            )
            if censored:
                print(
                    f"  CENSORED: only {n_valid}/{TARGET_VALID} valid within {MAX_ATTEMPTS} attempts",
                    flush=True,
                )
        else:
            print(f"[smiles_vae] generating {N_ATTEMPTS} raw attempts, gen_seed={seed}", flush=True)
            raw_smiles = generate_n(model, vocab, config, N_ATTEMPTS, device)
        df = pd.DataFrame({"raw_smiles": raw_smiles})
        out_tag = "25kvalid" if UNTIL_VALID else _POOL_TAG
        out_path = OUT_DIR / f"gen_seed_{seed}_raw_pool_{out_tag}.parquet"
        df.to_parquet(out_path, compression="zstd", index=False)
        print(f"  -> {out_path}")


if __name__ == "__main__":
    main()
