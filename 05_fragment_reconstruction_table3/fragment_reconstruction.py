"""Evaluate greedy whole-molecule reconstruction after fragment masking."""

import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["WANDB_MODE"] = "disabled"

_DATA_ROOT = os.environ["FRAGBART_DATA_ROOT"]
_FM_ROOT = os.path.join(_DATA_ROOT, "FM")
_TMP_SCRATCH = os.path.join(_FM_ROOT, "tmp_scratch")
os.makedirs(_TMP_SCRATCH, exist_ok=True)
os.environ["TMPDIR"] = os.environ.get("TMPDIR", _TMP_SCRATCH)
import tempfile

tempfile.tempdir = None

import sys

sys.path = [p for p in sys.path if ".local" not in p]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json
import time
import warnings
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import AllChem
from transformers import BartForConditionalGeneration

import safe as sf
from guacamol.utils.chemistry import canonicalize

from utils import build_tokenizer, FragSAFEDataset, DataCollatorForFragmentMasking, _split_on_dot

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore", category=FutureWarning)

_converter = sf.SAFEConverter()


def safe_to_smiles_detailed(safe_str):
    s = safe_str.strip().replace(" ", "")
    if not s:
        return None, None
    try:
        smi = _converter.decoder(s, canonical=True)
    except Exception:
        return None, None
    if not smi:
        return None, None
    try:
        canon = canonicalize(smi, include_stereocenters=False)
    except Exception:
        return smi, None
    return smi, canon


FM_ROOT = Path(_FM_ROOT)
CKPT = str(FM_ROOT / "runs" / "fragment__pfull060_mask075__seed42" / "final-checkpoint")
VALID_PARQUET = str(FM_ROOT / "data" / "safe" / "guacamol_v1_valid__safe_brics_noprefix.parquet")
OUT_DIR = FM_ROOT / "results" / "exp2_fragment_reconstruction"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_LEN = 200
N_MOLECULES = 500
MASK_LEVELS = [0.15, 0.30, 0.45, 0.60, 0.75]
BATCH_SIZE = 64
BASE_SEED = 42
TOKENIZER_REVISION = "3d5fa0988383e898d5ac5db7cd52bf715bc37061"


def tanimoto(smi_a, smi_b):
    if smi_a is None or smi_b is None:
        return None
    ma, mb = Chem.MolFromSmiles(smi_a), Chem.MolFromSmiles(smi_b)
    if ma is None or mb is None:
        return None
    fa = AllChem.GetMorganFingerprintAsBitVect(ma, 2, nBits=2048)
    fb = AllChem.GetMorganFingerprintAsBitVect(mb, 2, nBits=2048)
    return float(DataStructs.TanimotoSimilarity(fa, fb))


def context_fragments_preserved(corrupted_safe, decoded_safe, dot_id, tokenizer):
    """Fraction of visible input fragments preserved byte-for-byte in output."""
    mask_tok = tokenizer.mask_token
    visible_frags = [f for f in corrupted_safe.split(".") if f and mask_tok not in f]
    if not visible_frags:
        return None
    decoded_frags = set(decoded_safe.split("."))
    n_preserved = sum(1 for f in visible_frags if f in decoded_frags)
    return n_preserved / len(visible_frags)


def build_level_collator(tokenizer, mask_fraction):
    return DataCollatorForFragmentMasking(
        tokenizer,
        mask_fraction=mask_fraction,
        p_full=0.0,
        base_seed=BASE_SEED,
        deterministic=True,
    )


@torch.no_grad()
def greedy_reconstruct(model, tokenizer, batch):
    eos_id = tokenizer.eos_token_id
    out = model.generate(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        decoder_start_token_id=eos_id,
        max_length=MAX_LEN + 2,
        do_sample=False,
        num_beams=1,
        bad_words_ids=[[tokenizer.mask_token_id]],
        eos_token_id=eos_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    return tokenizer.batch_decode(out, skip_special_tokens=True)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}", flush=True)

    tokenizer = build_tokenizer("datamol-io/safe-gpt", revision=TOKENIZER_REVISION)
    model = BartForConditionalGeneration.from_pretrained(CKPT)
    model.to(device)
    model.eval()
    print(f"[model] loaded from {CKPT}", flush=True)

    dataset = FragSAFEDataset(VALID_PARQUET, tokenizer, MAX_LEN, n_rows=N_MOLECULES, seed=BASE_SEED)
    print(f"[data] {len(dataset)} VALIDATION molecules sampled (seed={BASE_SEED})", flush=True)

    dot_id = tokenizer.convert_tokens_to_ids(".")
    orig_decoded = []
    orig_canon = []
    orig_frag_count = []
    orig_body_len = []
    for i in range(len(dataset)):
        ids = dataset[i]["input_ids"]
        body = ids[1:-1]
        orig_body_len.append(len(body))
        orig_frag_count.append(len(_split_on_dot(body, dot_id)))
        raw = tokenizer.decode(body)
        _, canon = safe_to_smiles_detailed(raw)
        orig_decoded.append(raw)
        orig_canon.append(canon)
    n_orig_invalid = sum(1 for c in orig_canon if c is None)
    print(
        f"[data] {n_orig_invalid}/{len(dataset)} original VALIDATION rows failed to "
        f"re-parse via SAFE decode (sanity check, should be ~0)",
        flush=True,
    )

    all_results = {}
    for mask_fraction in MASK_LEVELS:
        print(f"\n=== mask_fraction={mask_fraction} ===", flush=True)
        collator = build_level_collator(tokenizer, mask_fraction)
        t0 = time.time()
        rows = []
        for start in range(0, len(dataset), BATCH_SIZE):
            idxs = list(range(start, min(start + BATCH_SIZE, len(dataset))))
            items = [dataset[i] for i in idxs]
            batch = collator(items)
            batch = {k: v.to(device) for k, v in batch.items()}
            decoded = greedy_reconstruct(model, tokenizer, batch)
            for j, i in enumerate(idxs):
                raw_decoded, canon_decoded = safe_to_smiles_detailed(decoded[j])
                valid = canon_decoded is not None
                connected = None
                if valid:
                    mol = Chem.MolFromSmiles(canon_decoded)
                    connected = (mol is not None) and (len(Chem.GetMolFrags(mol)) == 1)
                exact_safe = decoded[j].strip().replace(" ", "") == orig_decoded[i].strip().replace(
                    " ", ""
                )
                graph_equiv = valid and orig_canon[i] is not None and canon_decoded == orig_canon[i]
                sim = tanimoto(canon_decoded, orig_canon[i]) if valid else None
                enc_len_j = int(batch["attention_mask"][j].sum().item())
                corrupted_str = tokenizer.decode(batch["input_ids"][j, :enc_len_j].tolist())
                ctx_preserved = context_fragments_preserved(
                    corrupted_str, decoded[j].strip().replace(" ", ""), dot_id, tokenizer
                )
                rows.append(
                    {
                        "idx": i,
                        "mask_fraction": mask_fraction,
                        "orig_frag_count": orig_frag_count[i],
                        "orig_body_len": orig_body_len[i],
                        "valid": valid,
                        "connected": connected,
                        "exact_safe_match": exact_safe,
                        "graph_equivalent": graph_equiv,
                        "tanimoto_to_original": sim,
                        "context_fragments_preserved": ctx_preserved,
                    }
                )
        dt = time.time() - t0
        n = len(rows)
        valid_rate = np.mean([r["valid"] for r in rows])
        connected_rate = (
            np.mean([r["connected"] for r in rows if r["connected"] is not None])
            if any(r["connected"] is not None for r in rows)
            else None
        )
        exact_rate = np.mean([r["exact_safe_match"] for r in rows])
        graph_rate = np.mean([r["graph_equivalent"] for r in rows])
        sims = [r["tanimoto_to_original"] for r in rows if r["tanimoto_to_original"] is not None]
        mean_sim = float(np.mean(sims)) if sims else None
        ctxs = [
            r["context_fragments_preserved"]
            for r in rows
            if r["context_fragments_preserved"] is not None
        ]
        mean_ctx = float(np.mean(ctxs)) if ctxs else None
        print(
            f"  n={n}  valid={valid_rate:.4f}  connected|valid={connected_rate}  "
            f"exact_safe_match={exact_rate:.4f}  graph_equivalent={graph_rate:.4f}  "
            f"mean_tanimoto={mean_sim}  context_preserved={mean_ctx}  ({dt:.0f}s)",
            flush=True,
        )

        by_fragcount = defaultdict(list)
        for r in rows:
            fc = r["orig_frag_count"]
            bin_name = "1" if fc <= 1 else ("2-3" if fc <= 3 else ("4-6" if fc <= 6 else "7+"))
            by_fragcount[bin_name].append(r["graph_equivalent"])
        fragcount_summary = {k: float(np.mean(v)) for k, v in by_fragcount.items()}

        by_size = defaultdict(list)
        for r in rows:
            L = r["orig_body_len"]
            bin_name = (
                "<=40" if L <= 40 else ("41-80" if L <= 80 else ("81-120" if L <= 120 else ">120"))
            )
            by_size[bin_name].append(r["graph_equivalent"])
        size_summary = {k: float(np.mean(v)) for k, v in by_size.items()}

        all_results[str(mask_fraction)] = {
            "n": n,
            "validity": float(valid_rate),
            "connected_given_valid": float(connected_rate) if connected_rate is not None else None,
            "exact_safe_match": float(exact_rate),
            "graph_equivalent": float(graph_rate),
            "mean_tanimoto_to_original": mean_sim,
            "mean_context_fragments_preserved": mean_ctx,
            "graph_equivalent_by_fragment_count": fragcount_summary,
            "graph_equivalent_by_molecule_size": size_summary,
            "seconds": dt,
        }

    with open(OUT_DIR / "exp2_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved to {OUT_DIR / 'exp2_results.json'}")

    print("\n" + "=" * 70)
    print("Summary across mask_fraction levels")
    print("=" * 70)
    for mf, r in all_results.items():
        print(
            f"mask_fraction={mf:5s}  validity={r['validity']:.4f}  "
            f"exact_safe_match={r['exact_safe_match']:.4f}  graph_equivalent={r['graph_equivalent']:.4f}"
        )


if __name__ == "__main__":
    main()
