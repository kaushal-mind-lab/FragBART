"""Train the native MOSES VAE through BenevolentAI's GuacaMol wrapper.

Uses MOSES hyperparameters rather than parameter matching to FragBART.
"""

#
# Run as:
#   python export_train_smiles.py   # one-time, if not already run by smiles_vae/export earlier
#   CUDA_VISIBLE_DEVICES=0 python train.py
import os
import subprocess
import sys
from pathlib import Path

COMP_ROOT = Path(__file__).resolve().parent.parent.parent
EXTERNAL_ROOT = COMP_ROOT / "external"
GUACAMOL_BASELINES = EXTERNAL_ROOT / "guacamol_baselines"
MOSES_PKG = EXTERNAL_ROOT / "moses"

TRAIN_SMILES_TXT = COMP_ROOT / "data" / "train_smiles.smi"
OUTPUT_DIR = COMP_ROOT / "models" / "smiles_vae" / "run_seed42"
SEED = 42


def export_smiles_txt(parquet_path, out_txt_path):
    """Export TRAIN as the newline-delimited format expected by MOSES."""
    import pandas as pd

    df = pd.read_parquet(parquet_path, columns=["canonical_smiles"])
    with open(out_txt_path, "w") as f:
        f.write("\n".join(df["canonical_smiles"].astype(str).tolist()))
    print(f"Exported {len(df):,} SMILES to {out_txt_path}")


def main():
    if not TRAIN_SMILES_TXT.exists():
        export_smiles_txt(COMP_ROOT / "data" / "train.parquet", TRAIN_SMILES_TXT)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{MOSES_PKG}:{GUACAMOL_BASELINES}:{env.get('PYTHONPATH', '')}"

    cmd = [
        sys.executable,
        "-m",
        "moses_baselines.vae_train",
        "--device",
        "cuda",
        "--seed",
        str(SEED),
        "--train_load",
        str(TRAIN_SMILES_TXT),
        "--model_save",
        str(OUTPUT_DIR / "model.pt"),
        "--config_save",
        str(OUTPUT_DIR / "config.pt"),
        "--vocab_save",
        str(OUTPUT_DIR / "vocab.pt"),
        "--log_file",
        str(OUTPUT_DIR / "train.log"),
    ]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, cwd=str(GUACAMOL_BASELINES), env=env, check=True)


if __name__ == "__main__":
    main()
