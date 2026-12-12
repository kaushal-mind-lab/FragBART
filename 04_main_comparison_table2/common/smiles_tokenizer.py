"""Build the shared atom-level SMILES fast tokenizer from TRAIN."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, Regex
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast

# Standard atom-level SMILES regex (Schwaller et al. / widely reused in
# the chemical-language-model literature).
SMILES_ATOM_REGEX = re.compile(
    r"(\[[^\]]+\]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>|\*|\$|%[0-9]{2}|[0-9])"
)

COMP_ROOT = Path(__file__).resolve().parent.parent
TOKENIZER_DIR = COMP_ROOT / "common" / "smiles_tokenizer"


def _atom_tokenize(smiles: str):
    tokens = SMILES_ATOM_REGEX.findall(smiles)
    if "".join(tokens) != smiles:
        raise ValueError(f"Atom-regex tokenization mismatch on: {smiles!r}")
    return tokens


def build_and_save_tokenizer(train_smiles_list, out_dir=TOKENIZER_DIR):
    # <mask> supports text-infilling models and is unused by causal models.
    vocab = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "<mask>": 4}
    atom_vocab = set()
    for smi in train_smiles_list:
        atom_vocab.update(_atom_tokenize(smi))
    for i, atom in enumerate(sorted(atom_vocab), start=len(vocab)):
        vocab[atom] = i

    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    # Split requires tokenizers.Regex; a string is interpreted literally.
    tok.pre_tokenizer = pre_tokenizers.Split(
        pattern=Regex(SMILES_ATOM_REGEX.pattern), behavior="isolated"
    )
    tok.decoder = decoders.Fuse()
    tok.post_processor = TemplateProcessing(
        single="<s> $A </s>",
        special_tokens=[("<s>", vocab["<s>"]), ("</s>", vocab["</s>"])],
    )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok.save(str(out_dir / "tokenizer.json"))

    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
        mask_token="<mask>" if "<mask>" in vocab else None,
    )
    fast_tok.save_pretrained(str(out_dir))
    print(f"Vocab size: {len(vocab)} -> saved to {out_dir}")
    return fast_tok


def load_tokenizer(tokenizer_dir=TOKENIZER_DIR):
    return PreTrainedTokenizerFast.from_pretrained(str(tokenizer_dir))


def audit_tokenizer(tokenizer, smiles_list):
    """Audit unknown tokens, lengths, and exact decode round trips."""
    unk_id = tokenizer.unk_token_id
    lengths = []
    n_unk_tokens = 0
    n_total_tokens = 0
    n_roundtrip_mismatch = 0
    for smi in smiles_list:
        ids = tokenizer(smi, add_special_tokens=False)["input_ids"]
        lengths.append(len(ids))
        n_total_tokens += len(ids)
        n_unk_tokens += sum(1 for i in ids if i == unk_id)
        decoded = tokenizer.decode(ids, skip_special_tokens=True)
        if decoded != smi:
            n_roundtrip_mismatch += 1

    lengths = np.array(lengths)
    print(f"Audited {len(smiles_list):,} SMILES:")
    print(
        f"  unknown-token rate: {n_unk_tokens / n_total_tokens:.6%} ({n_unk_tokens}/{n_total_tokens} tokens)"
    )
    print(
        f"  round-trip mismatches: {n_roundtrip_mismatch} ({n_roundtrip_mismatch / len(smiles_list):.4%})"
    )
    print(
        f"  tokenized length: min={lengths.min()}, median={np.median(lengths):.0f}, "
        f"mean={lengths.mean():.1f}, p99={np.percentile(lengths, 99):.0f}, max={lengths.max()}"
    )
    print(
        "  -> use the p99/max figures above to set MAX_LEN in each model's train.py, "
        "not the placeholder value currently hardcoded there."
    )
    if n_unk_tokens > 0 or n_roundtrip_mismatch > 0:
        raise RuntimeError(
            "Tokenizer audit FAILED (nonzero unknown-token rate or round-trip "
            "mismatches) -- do not proceed to training with this tokenizer."
        )


if __name__ == "__main__":
    train_df = pd.read_parquet(COMP_ROOT / "data" / "train.parquet", columns=["canonical_smiles"])
    smiles_list = train_df["canonical_smiles"].astype(str).tolist()
    tok = build_and_save_tokenizer(smiles_list)
    print("\nRunning corpus-wide audit...")
    audit_tokenizer(tok, smiles_list)
