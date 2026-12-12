# FragBART: a fragment-masked encoder-decoder for de novo molecular generation with SAFE
Code to reproduce the numerical results underlying the paper. Code-only
release -- see `DATA.md` for the data each stage needs.

<img width="9785" height="7612" alt="fig_architecture" src="assets/fig_architecture_v2.png" />





## Setup

```bash
conda install -c conda-forge rdkit=2025.09.6
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130
pip install --no-deps guacamol==0.5.5
pip install -r requirements.txt
git clone https://github.com/molecularsets/moses && cd moses && git checkout 96c77d52c688dcac8e2962d78965175e7824c48c && pip install -e . && cd ..
```

`--no-deps` on guacamol avoids pulling legacy `rdkit-pypi`, which conflicts
with the real `rdkit` above (its other deps are pinned in
`requirements.txt`). `moses` is the `molecularsets/moses` GitHub repo --
`pip install moses` installs an unrelated PyPI package of the same name.

All scripts read `$FRAGBART_DATA_ROOT` (env var, defaults to this
project's original path) for data not bundled here -- see `DATA.md`. SAFE-GPT
tokenizer pinned to revision `3d5fa0988383e898d5ac5db7cd52bf715bc37061`
everywhere it's loaded. `FM` and `FMED` (seen in paths/comments throughout)
are this project's internal codenames for "FragBART" and its predecessor --
only `FMED`'s raw-data location is still read (see `DATA.md`).

## Pipeline

Run in numeric order.

| Dir | Produces |
|---|---|
| `01_data_preparation/` | GuacaMol SAFE corpus, splits audit, SAFE stats |
| `02_pretraining/` | 75-model corruption-parameter sweep (BART, 6+6 layers, d_model=768) |
| `03_generation_25condition_grid/` | Per-condition generation metrics (underlies Fig 4, Table S1), model selection |
| `04_main_comparison_table2/` | 8-model comparison metrics and statistics (underlies Table 2, Table S2, Table S3) |
| `05_fragment_reconstruction_table3/` | Fragment-reconstruction metrics (underlies Table 3) |

### `01_data_preparation/`
`0_verify_raw_data.py` -> `1_prepare_splits.py` -> `2_convert_to_safe.py`
-> `3_audit_post_safe_overlap.py` -> `4_audit_fragment_budgets.py`.

### `02_pretraining/`
`5_generate_configs.py` writes one YAML per (p_full, mask_fraction, seed)
combo (25x3=75). `6_pretrain.py` trains one; `7_run_training_queue.py` runs
all 75. `utils.py` holds the tokenizer, `FragSAFEDataset`, and
`DataCollatorForFragmentMasking` (the fragment-masking logic, Methods 2.1 /
Figure 2) -- shared by every stage below.

### `03_generation_25condition_grid/`
`8_generate.py` generates one (checkpoint, generation-seed) replicate.
`9_run_seed_replicate.py` scores one model against VALIDATION;
`10_run_generation_queue.py` runs it across all 75 models.
`11_aggregate_conditions.py` aggregates and selects the winning condition
by lowest raw FCD vs validation (p_full=0.60, mask_fraction=0.75) -- this
data feeds Figure 4 and Table S1. `20_generate_target25k.py` generates
the winning checkpoint's grow-until-25,000-valid pool (seeds 42-44),
read by Figures 5 and 6.

### `04_main_comparison_table2/`
The 8-model comparison (FragBART, SAFE-GPT, GenMol, SELF-BART, VAE, AAE,
MolGPT, SMILES-LSTM), Table 2's data source. `models/<name>/generate.py`
(or `train.py` where the model needed matched-budget retraining) runs
each model's own fixed-pool generation protocol (5 generation seeds
42-46, 10,000 raw attempts each); FragBART's own row
(`models/fragbart_seed42/generate.py`) reuses the already-trained
checkpoint from `02_pretraining/` with no retraining. `common/` holds the
shared tokenizer/metrics/generation code. `run_table1_metrics.py` scores
every model's generation pool; `assemble_table1_reduced.py` assembles
the manuscript's Table 2 rows (`results_table1/table1_reduced_final_*`).
`stats_block_b_welch_gameshowell.py` runs the Welch ANOVA (Table S2) and
Games-Howell post-hoc (Table S3) on the 8-model comparison.
`verification/` holds the provenance/checksum audit trail for the
released-baseline generations.

### `05_fragment_reconstruction_table3/`
`fragment_reconstruction.py` corrupts 500 held-out validation molecules at
5 `mask_fraction` values, decodes greedily, compares to ground truth.

### Not re-executed for this packaging pass
Data preparation (1), pretraining (2), the generation grid (3), and each
Table 2 model's train/generate scripts -- hours-to-days of GPU time each.
Confirmed self-contained by import/path inspection, not re-run.
