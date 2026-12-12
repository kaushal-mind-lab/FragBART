"""Train the MOSES AAE through BenevolentAI's GuacaMol wrapper."""

import os
import subprocess
import sys
from pathlib import Path

COMP_ROOT = Path(__file__).resolve().parent.parent.parent
EXTERNAL_ROOT = COMP_ROOT / "external"
GUACAMOL_BASELINES = EXTERNAL_ROOT / "guacamol_baselines"
MOSES_PKG = EXTERNAL_ROOT / "moses"

TRAIN_SMILES_TXT = COMP_ROOT / "data" / "train_smiles.smi"
OUTPUT_DIR = COMP_ROOT / "models" / "smiles_aae" / "run_seed42"
SEED = 42


def main():
    if not TRAIN_SMILES_TXT.exists():
        import pandas as pd

        df = pd.read_parquet(COMP_ROOT / "data" / "train.parquet", columns=["canonical_smiles"])
        with open(TRAIN_SMILES_TXT, "w") as f:
            f.write("\n".join(df["canonical_smiles"].astype(str).tolist()))
        print(f"Exported {len(df):,} SMILES to {TRAIN_SMILES_TXT}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{MOSES_PKG}:{GUACAMOL_BASELINES}:{env.get('PYTHONPATH', '')}"

    cmd = [
        sys.executable,
        "-m",
        "moses_baselines.aae_train",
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
