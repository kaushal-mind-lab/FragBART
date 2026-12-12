"""Runtime provenance checks shared by GenMol training and generation."""

import hashlib
import subprocess
from pathlib import Path

from huggingface_hub.constants import HF_HUB_CACHE


ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_ROOT = ROOT / "external" / "genmol_official"
OFFICIAL_COMMIT = "add09fc83b7255bd09c797e527c0f4b51f5fb7c1"
TOKENIZER_REVISION = "3d5fa0988383e898d5ac5db7cd52bf715bc37061"
EXPECTED_PATCHED_HASHES = {
    "scripts/train.py": "1b3252f1d66ca364faafd6fd37c5e97fc85788ddb85a30759b1e1198210e48ed",
    "src/genmol/utils/utils_data.py": "1d6c6bf355952abec5a90703a00428d48f14c0b0dc551bc6a59bfe481172ba60",
}
ALLOWED_UNTRACKED = {"checkpoints/model.ckpt"}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_file_sha256(path, expected, label):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"missing {label}: {path}")
    observed = sha256_file(path)
    if observed != expected:
        raise ValueError(f"{label} SHA-256 mismatch: expected {expected}, observed {observed}")
    return observed


def _git_lines(*arguments):
    output = subprocess.check_output(["git", "-C", str(OFFICIAL_ROOT), *arguments], text=True)
    return [line for line in output.splitlines() if line]


def audit_official_source_tree():
    """Require exactly the two audited tracked patches and no unknown files."""
    commit = _git_lines("rev-parse", "HEAD")
    if commit != [OFFICIAL_COMMIT]:
        raise RuntimeError(f"GenMol source commit drift: {commit}")

    changed = set(_git_lines("diff", "--name-only"))
    expected_changed = set(EXPECTED_PATCHED_HASHES)
    if changed != expected_changed:
        raise RuntimeError(
            f"GenMol tracked source drift: expected {sorted(expected_changed)}, "
            f"observed {sorted(changed)}"
        )
    staged = _git_lines("diff", "--cached", "--name-only")
    if staged:
        raise RuntimeError(f"GenMol source has unexpected staged changes: {staged}")
    untracked = set(_git_lines("ls-files", "--others", "--exclude-standard"))
    unexpected_untracked = untracked - ALLOWED_UNTRACKED
    if unexpected_untracked:
        raise RuntimeError(
            f"GenMol source has unexpected untracked files: {sorted(unexpected_untracked)}"
        )

    observed_hashes = {
        relative: verify_file_sha256(
            OFFICIAL_ROOT / relative, expected, f"patched GenMol source {relative}"
        )
        for relative, expected in EXPECTED_PATCHED_HASHES.items()
    }
    return {
        "status": "PASS",
        "official_commit": OFFICIAL_COMMIT,
        "audited_modified_files": sorted(changed),
        "patched_source_sha256": observed_hashes,
        "allowed_untracked_files_present": sorted(untracked & ALLOWED_UNTRACKED),
    }


def audit_tokenizer_revision():
    reference = Path(HF_HUB_CACHE) / "models--datamol-io--safe-gpt" / "refs" / "main"
    if not reference.is_file():
        raise FileNotFoundError(f"missing pinned SAFE tokenizer reference: {reference}")
    observed = reference.read_text().strip()
    if observed != TOKENIZER_REVISION:
        raise RuntimeError(
            f"SAFE tokenizer revision drift: expected {TOKENIZER_REVISION}, " f"observed {observed}"
        )
    return {
        "status": "PASS",
        "reference_path": str(reference.resolve()),
        "revision": observed,
    }


def audit_runtime_provenance():
    return {
        "status": "PASS",
        "source_tree": audit_official_source_tree(),
        "tokenizer": audit_tokenizer_revision(),
    }
