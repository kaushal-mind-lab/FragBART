# Data & external artifacts

Code-only release -- none of this is in git. All scripts read one root
directory:

```
export FRAGBART_DATA_ROOT=/path/to/your/data
```

## 1. GuacaMol v1 raw data

Official release, not re-hosted here. `01_data_preparation/0_verify_raw_data.py`
checks files on disk against the official MD5s. Expected at
`$FRAGBART_DATA_ROOT/guacamol/guacamol_v1_{train,valid,test}.smiles`,
copied into `$FRAGBART_DATA_ROOT/FM/data/raw/` by the script. Later stages
read and write under `FM/`.

## 2. Derived training/eval artifacts

Everything under `FM/data/`, `FM/runs/` (75 checkpoints + generation
pools), and `FM/results/` is produced by running
`01_data_preparation/` -> `02_pretraining/` -> `03_generation_25condition_grid/`
in order. `FM/data/splits/splits_audit.json` (from `1_prepare_splits.py`)
and `guacamol_v1_train__safe_brics_noprefix.stats.json` (from
`2_convert_to_safe.py`) together give the training-set length-filter counts
(GuacaMol TRAIN raw -> 1,227,883 after length filtering).

## 3. MOSES package dependency

Cloned at commit `96c77d52c688dcac8e2962d78965175e7824c48c` and
`pip install -e .`'d per the README's Setup section -- this is the
`molecularsets/moses` GitHub repo, not the unrelated PyPI package of the
same name. Used by `04_main_comparison_table2`'s AAE and VAE models
(their real reference implementations are MOSES's own), and by
`fcd`-based metrics throughout.

## 4. Main comparison

Each comparison model's training/generation code lives under
`models/<name>/`. FragBART's own row reuses the already-trained
checkpoint from `02_pretraining/`; the other 7 need external reference
implementations cloned under `04_main_comparison_table2/external/`
(not bundled here, each is a separate public repo):

| Model | `models/` dir | External dependency |
|---|---|---|
| SAFE-GPT (as-released) | `safegpt_style/` | none (official HF checkpoint, tokenizer revision `3d5fa0988383e898d5ac5db7cd52bf715bc37061`) |
| SAFE-GPT (matched-budget retrain) | `safegpt_faithful12/` | none (retrained from scratch on this project's TRAIN split) |
| GenMol | `genmol/` | `external/genmol_official/`, pinned commit `add09fc83b7255bd09c797e527c0f4b51f5fb7c1`; its own conflicting dependency set means `generate_as_released.py` must run under a separate interpreter, `external/envs/genmol/bin/python`, not this project's main env |
| SELF-BART | `self_bart/` | `external/ibm_materials_official/` (checkpoint + trainer for `materials.selfies-ted`); `selfies==2.2.0` pip package |
| VAE | `smiles_vae/` | `external/guacamol_baselines/` (`moses_baselines/` wrappers) + `external/moses/` (MOSES's own VAE) |
| AAE | `smiles_aae/` | `external/guacamol_baselines/` + `external/moses/` (MOSES's own AAE) |
| MolGPT | `molgpt_style/` | `external/molgpt/` (devalab/molgpt); as-released checkpoint from Kaggle dataset `virajbagal/ligflow-final-weights`, file `guacamol_nocond.pt`, SHA-256 `664aaae1c4a9197abfe0796e4a79488dd8280ed788a9748e57c3ae2c2a072989`; their own `trainer.py` hardcodes its output checkpoint path relative to cwd, landing at `external/cond_gpt/weights/` (a sibling of `external/molgpt/`, not a separate repo to clone) |
| SMILES-LSTM | `smiles_lstm/` | `external/guacamol_baselines/smiles_lstm_hc/` (BenevolentAI/guacamol_baselines's own reference implementation) |

`common/` contains model utilities retained for the native and released-weight
samplers. `two_window/` contains the final generation and scoring pipeline.
Set `GENMOL_SOURCE_ROOT` if GenMol is cloned outside
`04_main_comparison_table2/external/genmol_official/`.
Raw streams are written outside Git. Compact audited outputs are bundled in
`results/`.

Hashes embedded in the bundled result rows identify the archived execution
sources and raw pools. They are provenance records, not checksums of the
path-normalized and formatted release copies in this repository.

## 5. Where each reported result's numbers come from

| Result | Produced by |
|---|---|
| Figure 4 and Table S1 | `03_generation_25condition_grid/results/` |
| Figures 5 and 6 | First 10,000 valid molecules from generation streams 42–44, plus TRAIN and TEST |
| Tables 2, S2, and S3 | `04_main_comparison_table2/results/` |
| Table 3 (fragment reconstruction) | `FM/runs/fragment__pfull060_mask075__seed42/final-checkpoint/` + the VALIDATION parquet. Fragment-level columns are in `05_fragment_reconstruction_table3/results/table3_fragment_recovery.csv`. The chance re-pairing is in `table3_fragment_recovery_baseline.csv` |

The release contains code and compact result files, not raw streams,
checkpoints, or rendered manuscript assets.
