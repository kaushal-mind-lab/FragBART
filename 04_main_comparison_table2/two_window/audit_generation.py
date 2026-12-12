"""CPU-only independent audit of ordered raw attempts and token boundaries."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path = [p for p in sys.path if ".local" not in p]
import numpy as np
import pandas as pd
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
COMP = HERE.parent


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--allow-incomplete", action="store_true")
    args = p.parse_args()
    from safe.tokenizer import SAFETokenizer

    safe = SAFETokenizer.from_pretrained(
        "datamol-io/safe-gpt",
        revision="3d5fa0988383e898d5ac5db7cd52bf715bc37061",
        local_files_only=True,
    ).get_pretrained()
    self_path = COMP / "models/self_bart/run_seed42/final-checkpoint"
    selfies = AutoTokenizer.from_pretrained(self_path, local_files_only=True)
    self_config = json.loads((self_path / "config.json").read_text())
    records, missing, checked, weight_hashes = [], [], set(), {}
    for manifest in HERE.glob("**/*_manifest.json"):
        m = json.loads(manifest.read_text())
        if not all(
            k in m for k in ("model_key", "generation_seeds", "checkpoint_sha256", "checkpoint")
        ):
            continue
        checkpoint = Path(m["checkpoint"])
        if checkpoint.is_dir():
            checkpoint = checkpoint / "model.safetensors"
        if checkpoint not in weight_hashes:
            weight_hashes[checkpoint] = sha(checkpoint)
        assert weight_hashes[checkpoint] == m["checkpoint_sha256"], manifest
        core = "max_total_length" in m
        for seed in m["generation_seeds"]:
            identity = (str(manifest.parent), seed)
            if identity in checked:
                continue
            checked.add(identity)
            pools = [
                v
                for v in manifest.parent.glob(f"gen_seed_{seed}_raw*.parquet")
                if ".tmp." not in v.name
            ]
            if not pools:
                missing.append(str(manifest.parent) + f"/seed{seed}")
                continue
            pool, frame = max(
                ((v, pd.read_parquet(v)) for v in pools), key=lambda pair: len(pair[1])
            )
            assert len(frame) >= 20000
            assert frame.attempt_index.tolist() == list(range(1, len(frame) + 1))
            assert (
                frame.generation_seed.eq(seed).all()
                and frame.checkpoint_sha256.eq(m["checkpoint_sha256"]).all()
            )
            columns = [k for k in ("raw_safe", "raw_selfies", "raw_smiles") if k in frame]
            assert len(columns) == 1
            raw = frame[columns[0]].tolist()
            assert all(isinstance(v, str) for v in raw)
            out = {
                "path": str(pool),
                "model_key": m["model_key"],
                "seed": int(seed),
                "rows": len(frame),
                "pool_sha256": sha(pool),
                "checkpoint_sha256_verified": True,
            }
            if core:
                assert (
                    m["temperature"] == 1
                    and m["batch_size"] == 256
                    and m["max_total_length"] == 202
                )
                assert (m["top_p"], m["top_k"]) in ((0.95, 0), (1.0, 50))
                assert m["forced_eos_at_cap"] and m["decoding_deferred_until_scoring"]
                for field in (
                    "temperature",
                    "top_p",
                    "top_k",
                    "batch_size",
                    "max_total_length",
                    "representation",
                ):
                    assert frame[field].eq(m[field]).all(), (pool, field)
                if m["model_key"] == "self_bart_reconstructed":
                    tokenizer = selfies
                    bos, eos, pad = [self_config[k + "_token_id"] for k in ("bos", "eos", "pad")]
                else:
                    tokenizer = safe
                    eos, pad = safe.eos_token_id, safe.pad_token_id
                    bos = eos if m["model_key"].startswith("fragbart") else safe.bos_token_id
                ids = frame.token_ids.tolist()
                decoded = tokenizer.batch_decode(ids, skip_special_tokens=True)
                if tokenizer is selfies:
                    decoded = [v.replace("] [", "][").replace(" ", "") for v in decoded]
                assert decoded == raw, pool
                natural, forced, observed_max = 0, 0, 0
                for tokens, flag, length in zip(
                    ids, frame.natural_eos, frame.total_sequence_length
                ):
                    tokens = list(tokens)
                    assert tokens[0] == bos and len(tokens) <= 202
                    assert tokenizer.mask_token_id not in tokens[1:] and eos in tokens[1:]
                    end = tokens.index(eos, 1)
                    assert pad not in tokens[:end] and all(t == pad for t in tokens[end + 1 :])
                    assert bool(flag) == (end < 201)
                    assert int(length) == sum(t != pad for t in tokens)
                    natural += int(end < 201)
                    forced += int(end == 201)
                    observed_max = max(observed_max, int(length))
                out.update(
                    top_p=m["top_p"],
                    top_k=m["top_k"],
                    raw_text_matches_tokens=True,
                    natural_eos=natural,
                    forced_at_cap=forced,
                    max_observed_length=observed_max,
                )
            else:
                assert (
                    m["generation_batch_size"] == 256
                    and not m["validity_filtering"]
                    and not m["validity_refill"]
                )
                assert frame.generation_batch_size.eq(256).all()
                assert np.array_equal(
                    frame.generation_batch_index.to_numpy(), np.arange(len(frame)) // 256
                )
            records.append(out)
    expected = []
    for condition in (
        "temperature_1.0_top_p_0.95_top_k_0_max_length_202_batch_256",
        "temperature_1.0_top_p_1.0_top_k_50_max_length_202_batch_256",
    ):
        for model in (
            "fragbart_pfull060_mask075",
            "fragbart_pfull060_mask060",
            "safe_gpt_matched12",
            "self_bart_reconstructed",
        ):
            expected.extend(
                ((HERE / condition / "pools" / model).resolve(), seed) for seed in range(42, 47)
            )
    for model in ("vae", "aae", "molgpt_native", "smiles_lstm_native", "genmol_guacamol"):
        expected.extend(
            ((HERE / "shared_native_streams/pools" / model).resolve(), seed)
            for seed in range(42, 47)
        )
    found = {(Path(r["path"]).parent.resolve(), r["seed"]) for r in records}
    missing = sorted(
        set(
            missing
            + [
                str(directory) + f"/seed{seed}"
                for directory, seed in expected
                if (directory, seed) not in found
            ]
        )
    )
    if not args.allow_incomplete:
        assert not missing, missing
    result = {
        "complete": not missing,
        "expected_pools": 65,
        "audited_pools": len(records),
        "raw_attempts": sum(v["rows"] for v in records),
        "all_audited_pools_passed": True,
        "missing": missing,
        "pools": records,
    }
    target = HERE / "verification"
    target.mkdir(exist_ok=True)
    tmp = target / "generation_audit.tmp.json"
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    tmp.replace(target / "generation_audit.json")
    print(json.dumps({k: v for k, v in result.items() if k != "pools"}, indent=2))


if __name__ == "__main__":
    main()
