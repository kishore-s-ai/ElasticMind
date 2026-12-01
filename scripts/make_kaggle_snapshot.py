from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT.parent / "ElasticMind_Kaggle_Snapshot"
ARCHIVE_NAME = "elasticmind_kaggle_snapshot.zip"
MANIFEST_NAME = "elasticmind_kaggle_snapshot_manifest.csv"

REQUIRED_SOURCE_FILES = (
    "engine/evaluation/execution_labels.py",
    "engine/cloud/cloud_experiment_adapter.py",
    "engine/experiments/provenance.py",
    "engine/experiments/result_integrity.py",
    "engine/inference/baseline_engine.py",
    "engine/inference/preflight.py",
    "engine/inference/runtime_monitor.py",
    "engine/models/model_catalog.py",
    "engine/models/model_analyzer.py",
    "experiments/cloud/kaggle_cpu_validation.py",
    "scripts/make_kaggle_snapshot.py",
    "tests/test_cloud_experiment_adapter.py",
    "tests/test_kaggle_cpu_validation_runner.py",
    "tests/test_make_kaggle_snapshot.py",
    "tests/test_model_catalog.py",
    "tests/test_result_integrity.py",
)

SOURCE_DIRS = (
    "configs",
    "dashboard",
    "docs",
    "engine",
    "evidence",
    "experiments",
    "scripts",
    "tests",
)

ROOT_CONFIG_FILES = (".gitignore",)

SOURCE_SUFFIXES = frozenset({".py", ".pyi"})
DOCUMENT_SUFFIXES = frozenset({".md", ".rst", ".txt"})
CONFIG_SUFFIXES = frozenset({".json", ".jsonl", ".yaml", ".yml", ".toml", ".ini", ".cfg"})
EXPERIMENT_SUFFIXES = CONFIG_SUFFIXES | SOURCE_SUFFIXES
DASHBOARD_SUFFIXES = frozenset({".html", ".css", ".js", ".json"})

EXCLUDED_DIR_NAMES = frozenset({
    ".git",
    ".hg",
    ".svn",
    ".idea",
    ".vscode",
    ".venv",
    "venv",
    "env",
    "site-packages",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    "cache",
    "caches",
    "tmp",
    "temp",
    "benchmarks",
    "logs",
    "artifacts",
    "reports",
})

EXCLUDED_FILE_SUFFIXES = frozenset({
    ".pyc",
    ".pyo",
    ".pyd",
    ".tmp",
    ".temp",
    ".bak",
    ".swp",
    ".swo",
    ".log",
})

MODEL_ARTIFACT_SUFFIXES = frozenset({
    ".gguf",
    ".safetensors",
    ".bin",
    ".pt",
    ".pth",
    ".onnx",
})

SECRET_FILE_SUFFIXES = frozenset({".key", ".pem", ".p12", ".pfx"})
SECRET_FILE_NAMES = frozenset({
    ".env",
    "kaggle.json",
    "credentials.json",
    "secrets.json",
    "secret.json",
    "service-account.json",
    "id_rsa",
    "id_ed25519",
})

SECRET_CONTENT_PATTERNS = (
    re.compile(rb"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(rb"AKIA[0-9A-Z]{16}"),
    re.compile(
        rb"(?i)(api[_-]?key|secret[_-]?key|access[_-]?token)"
        rb"\s*[:=]\s*['\"][^'\"]{12,}"
    ),
    re.compile(rb"sk-[A-Za-z0-9]{20,}"),
)


def normalize_relative_path(path):
    text = str(path).replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    return text


def is_safe_relative_path(path):
    text = normalize_relative_path(path)
    if not text or text.startswith("/"):
        return False
    parts = PurePosixPath(text).parts
    if ".." in parts:
        return False
    if ":" in parts[0]:
        return False
    return True


def suffix_of(path):
    return PurePosixPath(normalize_relative_path(path)).suffix.lower()


def is_model_artifact_path(path):
    return suffix_of(path) in MODEL_ARTIFACT_SUFFIXES


def is_cache_path(path):
    text = normalize_relative_path(path)
    parts = [part.lower() for part in PurePosixPath(text).parts]
    if any(part in EXCLUDED_DIR_NAMES for part in parts[:-1]):
        return True
    return suffix_of(text) in EXCLUDED_FILE_SUFFIXES


def should_exclude(path):
    text = normalize_relative_path(path)
    if not is_safe_relative_path(text):
        return True

    parts = [part.lower() for part in PurePosixPath(text).parts]
    name = parts[-1]

    if any(part in EXCLUDED_DIR_NAMES for part in parts[:-1]):
        return True
    if is_model_artifact_path(text) or is_cache_path(text):
        return True
    if name in SECRET_FILE_NAMES or name.startswith(".env."):
        return True
    if suffix_of(text) in SECRET_FILE_SUFFIXES:
        return True
    if any(
        token in name
        for token in ("secret", "credential", "api_key", "apikey", "token")
    ):
        return True
    return False


def is_included_source_path(path):
    text = normalize_relative_path(path)
    if not is_safe_relative_path(text) or should_exclude(text):
        return False
    if text in ROOT_CONFIG_FILES:
        return True

    parts = PurePosixPath(text).parts
    root = parts[0]
    if root not in SOURCE_DIRS:
        return False

    suffix = suffix_of(text)
    if root in {"engine", "tests", "scripts", "evidence"}:
        return suffix in SOURCE_SUFFIXES
    if root == "docs":
        return suffix in DOCUMENT_SUFFIXES
    if root == "configs":
        return suffix in CONFIG_SUFFIXES
    if root == "dashboard":
        return suffix in DASHBOARD_SUFFIXES
    if root == "experiments":
        return suffix in EXPERIMENT_SUFFIXES
    return False


def collect_source_files(repo_root):
    repo_root = Path(repo_root).resolve()
    paths = set()

    for root_name in SOURCE_DIRS:
        base = repo_root / root_name
        if not base.is_dir():
            continue
        for path in base.rglob("*"):
            if not path.is_file():
                continue
            relative = path.relative_to(repo_root).as_posix()
            if is_included_source_path(relative):
                paths.add(relative)

    for relative in ROOT_CONFIG_FILES:
        path = repo_root / relative
        if path.is_file() and is_included_source_path(relative):
            paths.add(relative)

    return sorted(paths)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def contains_secret(data):
    return any(pattern.search(data) for pattern in SECRET_CONTENT_PATTERNS)


def read_source_entries(repo_root, relative_paths):
    repo_root = Path(repo_root).resolve()
    entries = []

    for relative in relative_paths:
        if not is_safe_relative_path(relative):
            raise RuntimeError(f"Unsafe source path: {relative}")
        data = (repo_root / relative).read_bytes()
        if contains_secret(data):
            raise RuntimeError(f"Possible secret content detected in {relative}")
        entries.append(
            {
                "path": normalize_relative_path(relative),
                "size_bytes": len(data),
                "sha256": sha256_bytes(data),
                "data": data,
            }
        )
    return entries


def write_manifest(manifest_path, entries):
    with Path(manifest_path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "size_bytes", "sha256"])
        for entry in entries:
            writer.writerow(
                [entry["path"], entry["size_bytes"], entry["sha256"]]
            )


def read_manifest(manifest_path):
    rows = []
    seen = set()

    with Path(manifest_path).open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ["path", "size_bytes", "sha256"]:
            raise RuntimeError("Manifest header must be path,size_bytes,sha256")
        for row in reader:
            relative = normalize_relative_path(row["path"])
            if not is_safe_relative_path(relative):
                raise RuntimeError(f"Unsafe manifest path: {row['path']}")
            if relative in seen:
                raise RuntimeError(f"Duplicate manifest path: {relative}")
            try:
                size_bytes = int(row["size_bytes"])
            except (TypeError, ValueError):
                raise RuntimeError(f"Invalid size in manifest: {relative}")
            digest = row["sha256"].lower()
            if not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise RuntimeError(f"Invalid SHA-256 in manifest: {relative}")
            seen.add(relative)
            rows.append(
                {
                    "path": relative,
                    "size_bytes": size_bytes,
                    "sha256": digest,
                }
            )
    return rows


def write_archive(archive_path, entries):
    with zipfile.ZipFile(
        Path(archive_path), "w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        for entry in entries:
            info = zipfile.ZipInfo(
                entry["path"], date_time=(1980, 1, 1, 0, 0, 0)
            )
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (0o100644 & 0xFFFF) << 16
            archive.writestr(info, entry["data"])


def verify_snapshot(archive_path, manifest_path):
    archive_path = Path(archive_path)
    manifest_path = Path(manifest_path)
    rows = read_manifest(manifest_path)
    expected_names = [row["path"] for row in rows]
    expected_set = set(expected_names)

    missing_required = [
        required for required in REQUIRED_SOURCE_FILES
        if required not in expected_set
    ]
    if missing_required:
        raise RuntimeError(
            f"Required source files missing from manifest: {missing_required}"
        )

    with zipfile.ZipFile(archive_path, "r") as archive:
        bad_entry = archive.testzip()
        if bad_entry is not None:
            raise RuntimeError(f"ZIP integrity failure: {bad_entry}")

        names = archive.namelist()
        if len(names) != len(set(names)):
            raise RuntimeError("Duplicate archive paths detected")
        if set(names) != expected_set:
            missing = sorted(expected_set - set(names))
            extra = sorted(set(names) - expected_set)
            raise RuntimeError(
                f"Archive/manifest path mismatch: missing={missing}, extra={extra}"
            )

        for row in rows:
            relative = row["path"]
            data = archive.read(relative)
            if is_model_artifact_path(relative) or is_cache_path(relative):
                raise RuntimeError(f"Forbidden archive entry: {relative}")
            if contains_secret(data):
                raise RuntimeError(f"Possible secret content in archive: {relative}")
            if len(data) != row["size_bytes"]:
                raise RuntimeError(f"Size mismatch for {relative}")
            if sha256_bytes(data) != row["sha256"]:
                raise RuntimeError(f"SHA-256 mismatch for {relative}")

    return {
        "status": "VERIFIED",
        "entry_count": len(rows),
        "required_source_files": list(REQUIRED_SOURCE_FILES),
        "model_artifacts_present": [],
        "cache_files_present": [],
        "duplicate_paths": [],
    }


def write_checksum(checksum_path, target_path):
    target_path = Path(target_path)
    digest = sha256_file(target_path)
    Path(checksum_path).write_text(
        f"{digest}  {target_path.name}\n",
        encoding="utf-8",
    )
    return digest


def build_snapshot(repo_root=None, output_root=None, stamp=None):
    repo_root = Path(repo_root or PROJECT_ROOT).resolve()
    output_root = Path(output_root or DEFAULT_OUTPUT_ROOT).resolve()
    stamp = stamp or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")

    snapshot_dir = output_root / f"snapshot_{stamp}"
    snapshot_dir.mkdir(parents=True, exist_ok=False)

    relative_paths = collect_source_files(repo_root)
    missing_required = [
        required for required in REQUIRED_SOURCE_FILES
        if required not in relative_paths
    ]
    if missing_required:
        raise RuntimeError(
            f"Required source files missing from repository: {missing_required}"
        )

    entries = read_source_entries(repo_root, relative_paths)
    archive_path = snapshot_dir / ARCHIVE_NAME
    manifest_path = snapshot_dir / MANIFEST_NAME

    write_manifest(manifest_path, entries)
    write_archive(archive_path, entries)
    verification = verify_snapshot(archive_path, manifest_path)

    archive_sha256 = write_checksum(
        snapshot_dir / f"{ARCHIVE_NAME}.sha256",
        archive_path,
    )
    manifest_sha256 = write_checksum(
        snapshot_dir / f"{MANIFEST_NAME}.sha256",
        manifest_path,
    )

    return {
        "status": "CREATED_AND_VERIFIED",
        "project_root": str(repo_root),
        "snapshot_dir": str(snapshot_dir),
        "archive_path": str(archive_path),
        "archive_size_bytes": archive_path.stat().st_size,
        "archive_sha256": archive_sha256,
        "manifest_path": str(manifest_path),
        "manifest_entry_count": len(entries),
        "manifest_sha256": manifest_sha256,
        "verification": verification,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Create and verify a Kaggle-ready ElasticMind source snapshot."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=PROJECT_ROOT,
        help="ElasticMind project root.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Directory containing timestamped snapshot folders.",
    )
    parser.add_argument(
        "--stamp",
        default=None,
        help="Explicit UTC timestamp token for the snapshot directory.",
    )
    args = parser.parse_args()

    summary = build_snapshot(
        repo_root=args.project_root,
        output_root=args.output_root,
        stamp=args.stamp,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
