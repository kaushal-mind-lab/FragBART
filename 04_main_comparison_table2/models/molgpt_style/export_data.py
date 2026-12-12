"""Export FragBART splits in MolGPT's training schema and fixed vocabulary."""

import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import json
import re
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import QED
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

COMP_ROOT = Path(__file__).resolve().parent.parent.parent
MOLGPT_ROOT = COMP_ROOT / "external" / "molgpt"
DATASETS_DIR = MOLGPT_ROOT / "datasets"
DATASETS_DIR.mkdir(parents=True, exist_ok=True)

DATA_NAME = "fragberta_guacamol"

# Verbatim copy of train/train.py's hardcoded vocabulary; vocab_size is
# fixed to this list's length.
MOLGPT_FIXED_VOCAB = [
    "#",
    "%10",
    "%11",
    "%12",
    "(",
    ")",
    "-",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "<",
    "=",
    "B",
    "Br",
    "C",
    "Cl",
    "F",
    "I",
    "N",
    "O",
    "P",
    "S",
    "[B-]",
    "[BH-]",
    "[BH2-]",
    "[BH3-]",
    "[B]",
    "[C+]",
    "[C-]",
    "[CH+]",
    "[CH-]",
    "[CH2+]",
    "[CH2]",
    "[CH]",
    "[F+]",
    "[H]",
    "[I+]",
    "[IH2]",
    "[IH]",
    "[N+]",
    "[N-]",
    "[NH+]",
    "[NH-]",
    "[NH2+]",
    "[NH3+]",
    "[N]",
    "[O+]",
    "[O-]",
    "[OH+]",
    "[O]",
    "[P+]",
    "[PH+]",
    "[PH2+]",
    "[PH]",
    "[S+]",
    "[S-]",
    "[SH+]",
    "[SH]",
    "[Se+]",
    "[SeH+]",
    "[SeH]",
    "[Se]",
    "[Si-]",
    "[SiH-]",
    "[SiH2]",
    "[SiH]",
    "[Si]",
    "[b-]",
    "[bH-]",
    "[c+]",
    "[c-]",
    "[cH+]",
    "[cH-]",
    "[n+]",
    "[n-]",
    "[nH+]",
    "[nH]",
    "[o+]",
    "[s+]",
    "[sH+]",
    "[se+]",
    "[se]",
    "b",
    "c",
    "n",
    "o",
    "p",
    "s",
]

MOLGPT_ATOM_REGEX = re.compile(
    r"(\[[^\]]+]|<|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>|\*|\$|%[0-9]{2}|[0-9])"
)


def check_vocab_coverage(smiles_list):
    vocab_set = set(MOLGPT_FIXED_VOCAB)
    uncovered = set()
    for smi in smiles_list:
        tokens = MOLGPT_ATOM_REGEX.findall(smi)
        for t in tokens:
            if t not in vocab_set:
                uncovered.add(t)
    if uncovered:
        raise RuntimeError(
            f"{len(uncovered)} token(s) in our corpus are NOT covered by MolGPT's "
            f"fixed vocabulary: {sorted(uncovered)}. Training would KeyError on these -- "
            f"either these molecules need excluding, or the vocab needs a documented extension."
        )
    print(
        f"Vocab coverage check passed: all tokens in {len(smiles_list):,} SMILES "
        f"are covered by MolGPT's fixed {len(MOLGPT_FIXED_VOCAB)}-token vocabulary."
    )


def build_csv():
    train_df = pd.read_parquet(COMP_ROOT / "data" / "train.parquet", columns=["canonical_smiles"])
    valid_df = pd.read_parquet(COMP_ROOT / "data" / "valid.parquet", columns=["canonical_smiles"])
    train_df["source"] = "train"
    valid_df["source"] = "val"
    df = pd.concat([train_df, valid_df], ignore_index=True)
    df = df.rename(columns={"canonical_smiles": "smiles"})

    check_vocab_coverage(df["smiles"].tolist())

    # "" for an acyclic scaffold round-trips through pd.read_csv as NaN,
    # which train.py's dropna(axis=0) then drops the whole row for. Use
    # a placeholder single-carbon SMILES instead.
    PLACEHOLDER_SCAFFOLD = "C"
    scaffolds, qeds = [], []
    n_acyclic = 0
    for smi in df["smiles"]:
        mol = Chem.MolFromSmiles(smi)
        scaf = MurckoScaffold.GetScaffoldForMol(mol)
        if scaf is not None and scaf.GetNumAtoms() > 0:
            scaf_smi = Chem.MolToSmiles(scaf)
        else:
            scaf_smi = PLACEHOLDER_SCAFFOLD
            n_acyclic += 1
        scaffolds.append(scaf_smi)
        qeds.append(QED.qed(mol))
    df["scaffold_smiles"] = scaffolds
    df["qed"] = qeds
    print(
        f"{n_acyclic:,} acyclic molecules given placeholder scaffold "
        f"'{PLACEHOLDER_SCAFFOLD}' instead of an empty string (avoids the NaN-on-read/dropna bug)."
    )

    # scaffold_smiles is also read/tokenized unconditionally -- verify its
    # vocab coverage separately.
    check_vocab_coverage([s for s in scaffolds if s])

    out_path = DATASETS_DIR / f"{DATA_NAME}.csv"
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df):,} rows to {out_path}")

    # train.py always bakes the real scaffold_max_len into GPTConfig's
    # attention-mask buffer shape, even with conditioning disabled.
    # Persist it here so generate.py loads the exact matching config.
    scaffold_lens = [len(MOLGPT_ATOM_REGEX.findall(s.strip())) for s in df["scaffold_smiles"]]
    scaffold_max_len = max(scaffold_lens)
    meta_path = MOLGPT_ROOT / f"{DATA_NAME}_meta.json"
    with open(meta_path, "w") as f:
        json.dump({"scaffold_max_len": scaffold_max_len}, f)
    print(
        f"scaffold_max_len={scaffold_max_len} (saved to {meta_path} for generate.py to reuse exactly)"
    )

    stoi = {ch: i for i, ch in enumerate(MOLGPT_FIXED_VOCAB)}
    stoi_path = MOLGPT_ROOT / f"{DATA_NAME}_stoi.json"
    with open(stoi_path, "w") as f:
        json.dump(stoi, f)
    print(f"Wrote fixed vocab stoi to {stoi_path} ({len(stoi)} tokens)")


if __name__ == "__main__":
    build_csv()
