"""Train GuacaMol's native SMILES-LSTM baseline.

Uses ``SmilesRnnDistributionLearner``, its native vocabulary, and its
``forbidden_symbols`` filtering.
"""

#
# Run as:
#   CUDA_VISIBLE_DEVICES=0 python train.py
import sys
from pathlib import Path

import pandas as pd

COMP_ROOT = Path(__file__).resolve().parent.parent.parent
SMILES_LSTM_HC = COMP_ROOT / "external" / "guacamol_baselines" / "smiles_lstm_hc"
sys.path.insert(0, str(COMP_ROOT / "external" / "guacamol_baselines"))

from smiles_lstm_hc.smiles_rnn_distribution_learner import (
    SmilesRnnDistributionLearner,
)  # noqa: E402

OUTPUT_DIR = COMP_ROOT / "models" / "smiles_lstm" / "run_seed42"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    train_df = pd.read_parquet(COMP_ROOT / "data" / "train.parquet", columns=["canonical_smiles"])
    valid_df = pd.read_parquet(COMP_ROOT / "data" / "valid.parquet", columns=["canonical_smiles"])
    training_set = train_df["canonical_smiles"].astype(str).tolist()
    validation_set = valid_df["canonical_smiles"].astype(str).tolist()

    learner = SmilesRnnDistributionLearner(
        output_dir=str(OUTPUT_DIR),
        n_epochs=10,  # matches GuacaMol's own published default
        hidden_size=512,
        n_layers=3,
        max_len=100,
        batch_size=512,
        rnn_dropout=0.2,
        lr=1e-3,
        valid_every=1000,
    )
    learner.train(training_set=training_set, validation_set=validation_set)
    print(f"Training complete. Checkpoints (model_final_<loss>.pt/.json) saved under {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
