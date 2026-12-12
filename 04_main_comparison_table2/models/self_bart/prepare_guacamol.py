"""Prepare and audit GuacaMol TRAIN for the SELF-BART reconstruction.

The released IBM tokenizer is a whitespace-tokenized SELFIES vocabulary.  This
script therefore stores both compact SELFIES (for chemistry round trips) and
the exact space-separated form consumed by the tokenizer.  Conversion is
streamed through Parquet batches so the full corpus is never duplicated in
memory, and the output is published atomically only after all fail-loud checks
pass.
"""

import argparse
import hashlib
import importlib.metadata
import json
import multiprocessing as mp
import os
import random
import tempfile
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import selfies as sf
from rdkit import Chem
from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data" / "train.parquet"
OUTPUT = ROOT / "data" / "self_bart" / "guacamol_v1_train_selfies.parquet"
AUDIT = ROOT / "verification" / "self_bart_training_data_audit.json"
TOKENIZER = ROOT / "external" / "ibm_materials_official" / "checkpoints" / "materials.selfies-ted"
EXPECTED_ROWS = 1_227_883
SAMPLE_SEED = 42


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonicalize(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True) if mol else None


def encode_one(smiles):
    try:
        compact = sf.encoder(smiles)
        symbols = list(sf.split_selfies(compact))
        return compact, " ".join(symbols), len(symbols) + 2, symbols, None
    except Exception as exc:
        return None, None, None, (), f"{type(exc).__name__}: {exc}"


def atomic_json(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        json.dump(document, stream, indent=2, allow_nan=False)
        stream.write("\n")
        temporary = Path(stream.name)
    os.replace(temporary, path)


def percentile_from_counts(counts, total, fraction):
    target = max(1, int(total * fraction + 0.999999))
    seen = 0
    for value in sorted(counts):
        seen += counts[value]
        if seen >= target:
            return value
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--audit", type=Path, default=AUDIT)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=50_000)
    parser.add_argument("--roundtrip-sample", type=int, default=10_000)
    parser.add_argument(
        "--incompatible-policy",
        required=True,
        choices=("fail", "drop"),
        help="Explicit handling for molecules SELFIES cannot represent.",
    )
    args = parser.parse_args()
    if args.workers < 1 or args.batch_size < 1 or args.roundtrip_sample < 1:
        parser.error("workers, batch-size and roundtrip-sample must be positive")
    if not args.source.is_file():
        raise FileNotFoundError(args.source)
    if not TOKENIZER.is_dir():
        raise FileNotFoundError(TOKENIZER)

    parquet = pq.ParquetFile(args.source)
    total_rows = parquet.metadata.num_rows
    if total_rows != EXPECTED_ROWS:
        raise ValueError(f"expected {EXPECTED_ROWS:,} source rows, found {total_rows:,}")

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
    vocabulary = tokenizer.get_vocab()
    if len(vocabulary) != 3160 or tokenizer.unk_token_id != 0:
        raise ValueError(
            "released SELF-BART tokenizer identity is not the expected 3,160-token vocabulary"
        )

    sample_size = min(args.roundtrip_sample, total_rows)
    sample_indices = set(random.Random(SAMPLE_SEED).sample(range(total_rows), sample_size))
    length_counts = Counter()
    unknown_counts = Counter()
    failures = []
    failure_count = 0
    roundtrip_mismatches = []
    roundtrip_checked = 0
    processed = 0
    output_rows = 0
    output_schema = pa.schema(
        [
            ("source_row_index", pa.int64()),
            ("canonical_smiles", pa.string()),
            ("selfies", pa.string()),
            ("selfies_spaced", pa.string()),
            ("token_length_with_specials", pa.int32()),
        ]
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=args.output.parent, suffix=".parquet", delete=False
    ) as stream:
        temporary = Path(stream.name)

    context = mp.get_context("fork")
    writer = pq.ParquetWriter(temporary, output_schema, compression="zstd")
    try:
        with context.Pool(args.workers) as pool:
            for record_batch in parquet.iter_batches(
                columns=["canonical_smiles"], batch_size=args.batch_size
            ):
                smiles_batch = record_batch.column(0).to_pylist()
                encoded = list(pool.imap(encode_one, smiles_batch, chunksize=256))
                index_column, smiles_column = [], []
                compact_column, spaced_column, length_column = [], [], []
                for offset, (smiles, result) in enumerate(zip(smiles_batch, encoded)):
                    compact, spaced, length, symbols, error = result
                    absolute_index = processed + offset
                    if error is not None:
                        failure_count += 1
                        if len(failures) < 20:
                            failures.append(
                                {"row": absolute_index, "smiles": smiles, "error": error}
                            )
                        continue
                    length_counts[length] += 1
                    unknown_counts.update(symbol for symbol in symbols if symbol not in vocabulary)
                    if absolute_index in sample_indices:
                        roundtrip_checked += 1
                        decoded = sf.decoder(compact)
                        if canonicalize(decoded) != smiles and len(roundtrip_mismatches) < 20:
                            roundtrip_mismatches.append(
                                {
                                    "row": absolute_index,
                                    "source": smiles,
                                    "decoded": decoded,
                                    "decoded_canonical": canonicalize(decoded),
                                }
                            )
                    index_column.append(absolute_index)
                    smiles_column.append(smiles)
                    compact_column.append(compact)
                    spaced_column.append(spaced)
                    length_column.append(length)
                writer.write_table(
                    pa.Table.from_pydict(
                        {
                            "source_row_index": index_column,
                            "canonical_smiles": smiles_column,
                            "selfies": compact_column,
                            "selfies_spaced": spaced_column,
                            "token_length_with_specials": length_column,
                        },
                        schema=output_schema,
                    )
                )
                processed += len(smiles_batch)
                output_rows += len(smiles_column)
                print(f"processed {processed:,}/{total_rows:,}", flush=True)
    finally:
        writer.close()

    max_length = max(length_counts, default=0)
    document = {
        "status": "PASS",
        "source_path": str(args.source.resolve()),
        "source_sha256": sha256(args.source),
        "source_rows": total_rows,
        "output_path": str(args.output.resolve()),
        "selfies_version": importlib.metadata.version("selfies"),
        "tokenizer_path": str(TOKENIZER.resolve()),
        "tokenizer_json_sha256": sha256(TOKENIZER / "tokenizer.json"),
        "tokenizer_vocabulary_size": len(vocabulary),
        "tokenizer_model_max_length": tokenizer.model_max_length,
        "incompatible_policy": args.incompatible_policy,
        "conversion_failures": failure_count,
        "conversion_failure_examples": failures,
        "output_rows": output_rows,
        "excluded_fraction": failure_count / total_rows,
        "unknown_symbol_count": sum(unknown_counts.values()),
        "unknown_symbol_frequencies": dict(unknown_counts.most_common()),
        "token_lengths_with_specials": {
            "p50": percentile_from_counts(length_counts, sum(length_counts.values()), 0.50),
            "p95": percentile_from_counts(length_counts, sum(length_counts.values()), 0.95),
            "p99": percentile_from_counts(length_counts, sum(length_counts.values()), 0.99),
            "max": max_length,
            "above_model_max": sum(
                count
                for length, count in length_counts.items()
                if length > tokenizer.model_max_length
            ),
        },
        "roundtrip_sample_seed": SAMPLE_SEED,
        "roundtrip_sample_size_requested": sample_size,
        "roundtrip_sample_size_checked": roundtrip_checked,
        "roundtrip_mismatch_count": len(roundtrip_mismatches),
        "roundtrip_mismatch_examples": roundtrip_mismatches,
    }
    errors = []
    if processed != total_rows:
        errors.append(f"processed {processed} rows instead of {total_rows}")
    if failure_count and args.incompatible_policy == "fail":
        errors.append("SELFIES conversion failures were observed")
    if unknown_counts:
        errors.append("released tokenizer has unknown SELFIES symbols")
    if max_length > tokenizer.model_max_length:
        errors.append("tokenized sequences exceed the released tokenizer maximum")
    if roundtrip_mismatches:
        errors.append("sampled SELFIES round trips changed molecular identity")
    if errors:
        document["status"] = "FAIL"
        document["errors"] = errors
        atomic_json(args.audit, document)
        temporary.unlink(missing_ok=True)
        raise RuntimeError("; ".join(errors))

    os.replace(temporary, args.output)
    if failure_count:
        document["status"] = "PASS_WITH_DOCUMENTED_EXCLUSIONS"
    document["output_sha256"] = sha256(args.output)
    atomic_json(args.audit, document)
    print(f"PASS: {processed:,} rows -> {args.output}")
    print(args.audit)


if __name__ == "__main__":
    main()
