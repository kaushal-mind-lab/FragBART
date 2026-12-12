"""Verify and copy the official GuacaMol v1 raw SMILES files."""

import os
import shutil
import hashlib
import json
from pathlib import Path

DATA_ROOT = Path(os.environ["FRAGBART_DATA_ROOT"])
FM_ROOT = DATA_ROOT / "FM"
RAW_DIR = FM_ROOT / "data" / "raw"

SOURCE_FILES = {
    "train": DATA_ROOT / "guacamol" / "guacamol_v1_train.smiles",
    "valid": DATA_ROOT / "guacamol" / "guacamol_v1_valid.smiles",
    "test": DATA_ROOT / "guacamol" / "guacamol_v1_test.smiles",
}

EXPECTED_MD5 = {
    "train": "05ad85d871958a05c02ab51a4fde8530",
    "valid": "e53db4bff7dc4784123ae6df72e3b1f0",
    "test": "677b757ccec4809febd83850b43e1616",
}

EXPECTED_LINE_COUNTS = {
    "train": 1_273_104,
    "valid": 79_568,
    "test": 238_706,
}


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    report = {}

    print("=" * 60)
    print("FM stage 0 -- raw GuacaMol v1 data verification")
    print("=" * 60, flush=True)

    for split_name, source_path in SOURCE_FILES.items():
        if not source_path.is_file():
            raise FileNotFoundError(f"Source raw file for {split_name!r} not found: {source_path}")

        actual_md5 = md5_of(source_path)
        expected_md5 = EXPECTED_MD5[split_name]
        if actual_md5 != expected_md5:
            raise ValueError(
                f"[{split_name}] MD5 MISMATCH: source file {source_path} has MD5 {actual_md5}, "
                f"expected {expected_md5} (official GuacaMol v1 release). Refusing to proceed -- "
                f"this is not the official GuacaMol v1 population."
            )

        dest_path = RAW_DIR / f"guacamol_v1_{split_name}.smiles"
        shutil.copy2(source_path, dest_path)

        # Detect post-copy corruption.
        dest_md5 = md5_of(dest_path)
        if dest_md5 != actual_md5:
            raise ValueError(
                f"[{split_name}] POST-COPY CORRUPTION: destination {dest_path} has MD5 {dest_md5}, "
                f"but the source file it was copied from has MD5 {actual_md5}. The copy did not "
                f"faithfully reproduce the source bytes."
            )

        with open(dest_path) as f:
            n_lines = sum(1 for line in f if line.strip())
        expected_lines = EXPECTED_LINE_COUNTS[split_name]
        if n_lines != expected_lines:
            raise ValueError(
                f"[{split_name}] line count mismatch after copy: {n_lines} != expected {expected_lines}"
            )

        dest_sha256 = sha256_of(dest_path)
        print(
            f"[{split_name}] MD5 verified ({actual_md5}), {n_lines:,} lines -- copied to {dest_path}"
        )

        report[split_name] = {
            "source_path": str(source_path),
            "dest_path": str(dest_path),
            "md5": actual_md5,
            "sha256": dest_sha256,
            "n_lines": n_lines,
            "expected_md5": expected_md5,
            "expected_n_lines": expected_lines,
            "verified": True,
        }

    report_path = RAW_DIR / "raw_data_verification.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n[Saved] verification report -> {report_path}")
    print("[Done] all three raw files verified and copied into FM/data/raw/")


if __name__ == "__main__":
    main()
