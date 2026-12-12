"""Train devalab/MolGPT on exported GuacaMol data.

The native 8-layer, 8-head, 256-hidden architecture is preserved rather than
parameter-matched to FragBART.
"""

#
# Run as:
#   python export_data.py   # once
#   CUDA_VISIBLE_DEVICES=0 python train.py
import os
import subprocess
import sys
from pathlib import Path

COMP_ROOT = Path(__file__).resolve().parent.parent.parent
MOLGPT_ROOT = COMP_ROOT / "external" / "molgpt"
DATA_NAME = "fragberta_guacamol"
SEED = 42


def main():
    csv_path = MOLGPT_ROOT / "datasets" / f"{DATA_NAME}.csv"
    if not csv_path.exists():
        raise RuntimeError(f"Run export_data.py first -- {csv_path} not found.")

    cmd = [
        sys.executable,
        "train/train.py",
        "--run_name",
        "bartcomp_molgpt_seed42",
        "--data_name",
        DATA_NAME,
        "--num_props",
        "0",  # unconditional, matches their own train_guacamol.sh first line
        "--batch_size",
        "384",  # matches their own train_guacamol.sh
        "--max_epochs",
        "10",  # matches their own train_guacamol.sh
    ]
    print("Running:", " ".join(cmd), "in", MOLGPT_ROOT)
    # trainer.py hardcodes ckpt_path='../cond_gpt/weights/{run_name}.pt',
    # resolved against cwd=MOLGPT_ROOT -> lands at external/cond_gpt/weights/.
    weights_dir = MOLGPT_ROOT.parent / "cond_gpt" / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    # train.py calls wandb.init(project="lig_gpt", ...) unconditionally --
    # disable via subprocess env, not just os.environ here.
    env = dict(os.environ)
    env["WANDB_MODE"] = "disabled"
    subprocess.run(cmd, cwd=str(MOLGPT_ROOT), env=env, check=True)


if __name__ == "__main__":
    main()
