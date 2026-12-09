"""Data acquisition and source provenance for the used car market dataset.

The acquisition process preserves original CSV files, verifies their
integrity, and records source metadata for reproducible analysis.
"""

import csv
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

from src.config import DATA_DIR, RAW_DATA_DIR


# ============================================================
# Dataset provenance
# ============================================================

DATASET_NAME = "100,000 UK Used Car Data Set"
DATASET_AUTHOR = "Aditya Desai"
DATASET_OWNER = "adityadesai13"
DATASET_SLUG = "used-car-dataset-ford-and-mercedes"
DATASET_VERSION = 3
DATASET_LICENSE = "CC0: Public Domain"

DATASET_URL = (
    f"https://www.kaggle.com/datasets/"
    f"{DATASET_OWNER}/{DATASET_SLUG}"
)

DATASET_HANDLE = (
    f"{DATASET_OWNER}/{DATASET_SLUG}"
    f"/versions/{DATASET_VERSION}"
)

SOURCE_MANIFEST_PATH = DATA_DIR / "source_manifest.json"


# ============================================================
# Source file classification
# ============================================================

MANUFACTURER_FILES = {
    "audi.csv": "Audi",
    "bmw.csv": "BMW",
    "ford.csv": "Ford",
    "hyundi.csv": "Hyundai",
    "merc.csv": "Mercedes-Benz",
    "skoda.csv": "Skoda",
    "toyota.csv": "Toyota",
    "vauxhall.csv": "Vauxhall",
    "vw.csv": "Volkswagen",
}

ALTERNATIVE_FILES = {
    "cclass.csv": "Mercedes-Benz",
    "focus.csv": "Ford",
    "unclean cclass.csv": "Mercedes-Benz",
    "unclean focus.csv": "Ford",
}


# ============================================================
# Verified source checksums
# ============================================================

# Reference SHA256 checksums for the verified version 3 source files.

EXPECTED_SHA256 = {
    "audi.csv": "f41fcda6795e500dbba178e44eefd247cfdcd31e2a564fbea2f8baa327167481",
    "bmw.csv": "7efa367e8c108a7da93490c44a35e4010b8db96c22f3bde5b609562638ea2d98",
    "cclass.csv": "472642980e032eeb7d81a0dd753303ed92b2ffba828bcd62d29b52eaec99f7ae",
    "focus.csv": "8bf935a4f0bd2dce346dc3bfc529bc59548f334bdc6ab7a933ec3f40075c5a41",
    "ford.csv": "48465d469ce740f8ec5e72196b1662145ed7472a764ccf4fde25c0ce0fc2354b",
    "hyundi.csv": "b481695ec0c926dae8f830fa3d786efec3150e0c43e543b6f9a8034e33446eb6",
    "merc.csv": "8091d8c75199db371ea61b7387bcfc245fc5ad97af9f2ea6d0570d58782a3fce",
    "skoda.csv": "cf7595b8f9bb1274cee4a56b613d8674cf9c5e6bc15141fdf5e74ffdbd1ee127",
    "toyota.csv": "078f3d68d4583c5a0b0bd8e6fc6a66195d13ccbaf7ddca831a2c249bff20aeda",
    "unclean cclass.csv": "349a3285e1273911e223a526efa03405444db188df274009fcb8c4a7e0c1f464",
    "unclean focus.csv": "6990824f19db544c37e0e00dcb7a0ccd874321d8e3567db54b4d8b3ee16a7a91",
    "vauxhall.csv": "1a09a3440ab93e2532d2e8ba65fe7e0e30d2ba5f244e9ea9c862c24ec325f69d",
    "vw.csv": "f560dc91f9ab752b53fd318e15c9e95a808b51976fbc9e6783da36d33279fbf1",
}


# ============================================================
# Source integrity
# ============================================================

def calculate_sha256(path: Path) -> str:
    """Return the SHA256 checksum of a file."""

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def validate_source_files(directory: Path) -> list[str]:
    """Return integrity issues found in the source directory."""

    if not directory.is_dir() or directory.is_symlink():
        return ["Source directory is missing or invalid."]

    issues = []

    expected_names = set(EXPECTED_SHA256)
    actual_names = {path.name for path in directory.iterdir()}

    for name in sorted(expected_names - actual_names):
        issues.append(f"Missing source file: {name}")

    for name in sorted(actual_names - expected_names):
        issues.append(f"Unexpected source entry: {name}")

    for name in sorted(expected_names & actual_names):
        path = directory / name

        if not path.is_file() or path.is_symlink():
            issues.append(f"Invalid source file: {name}")
            continue

        actual_checksum = calculate_sha256(path)

        if actual_checksum != EXPECTED_SHA256[name]:
            issues.append(f"Checksum mismatch: {name}")

    return issues


# ============================================================
# Automatic dataset acquisition
# ============================================================

def download_source_files() -> None:
    """Download and verify the pinned dataset before replacing raw data."""

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(
        prefix="dataset_download_",
        dir=DATA_DIR,
    ) as temporary_directory:

        temporary_path = Path(temporary_directory)
        previous_cache = os.environ.get("KAGGLEHUB_CACHE")

        os.environ["KAGGLEHUB_CACHE"] = str(
            temporary_path / "cache"
        )

        try:
            import kagglehub

            print(f"Downloading dataset: {DATASET_HANDLE}")

            downloaded_path = Path(
                kagglehub.dataset_download(
                    DATASET_HANDLE,
                    output_dir=str(temporary_path / "download"),
                    force_download=True,
                )
            )

        finally:
            if previous_cache is None:
                os.environ.pop("KAGGLEHUB_CACHE", None)
            else:
                os.environ["KAGGLEHUB_CACHE"] = previous_cache

        # Stage only the original CSV files, not downloader metadata.
        staged_path = temporary_path / "verified"
        staged_path.mkdir()

        downloaded_csvs = {
            path.relative_to(downloaded_path).as_posix()
            for path in downloaded_path.rglob("*")
            if path.is_file() and path.suffix.lower() == ".csv"
        }

        if downloaded_csvs != set(EXPECTED_SHA256):
            raise RuntimeError(
                "Downloaded CSV inventory differs from the "
                "verified dataset version."
            )

        for name in sorted(EXPECTED_SHA256):
            source_path = downloaded_path / name

            if source_path.is_symlink():
                raise RuntimeError(
                    f"Unexpected symbolic link: {name}"
                )

            shutil.copyfile(source_path, staged_path / name)

        issues = validate_source_files(staged_path)

        if issues:
            raise RuntimeError(
                "Downloaded dataset failed integrity checks:\n"
                + "\n".join(issues)
            )

        # Replace existing raw data only after validation succeeds.
        if RAW_DATA_DIR.is_symlink():
            raise RuntimeError(
                "Refusing to replace a symbolic source directory."
            )

        if RAW_DATA_DIR.exists():
            if not RAW_DATA_DIR.is_dir():
                raise RuntimeError(
                    "The raw data path is not a directory."
                )

            shutil.rmtree(RAW_DATA_DIR)

        staged_path.rename(RAW_DATA_DIR)

    print("Dataset downloaded and verified successfully.")


# ============================================================
# Source manifest
# ============================================================

def inspect_csv_file(path: Path) -> dict:
    """Inspect CSV headers and record counts without modifying the file."""

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        reader = csv.reader(file)
        columns = next(reader, None)

        if not columns:
            raise RuntimeError(f"Missing CSV header: {path.name}")

        row_count = sum(1 for row in reader if row)

    is_primary = path.name in MANUFACTURER_FILES

    manufacturer = (
        MANUFACTURER_FILES[path.name]
        if is_primary
        else ALTERNATIVE_FILES[path.name]
    )

    return {
        "filename": path.name,
        "manufacturer": manufacturer,
        "role": "primary" if is_primary else "alternative",
        "include_in_main_dataset": is_primary,
        "size_bytes": path.stat().st_size,
        "sha256": calculate_sha256(path),
        "row_count": row_count,
        "column_count": len(columns),
        "columns": columns,
    }


def create_source_manifest() -> dict:
    """Create a reproducible inventory of verified source files."""

    files = [
        inspect_csv_file(RAW_DATA_DIR / name)
        for name in sorted(EXPECTED_SHA256)
    ]

    primary_files = [
        item for item in files
        if item["include_in_main_dataset"]
    ]

    alternative_files = [
        item for item in files
        if not item["include_in_main_dataset"]
    ]

    manifest = {
        "dataset_name": DATASET_NAME,
        "author": DATASET_AUTHOR,
        "source_url": DATASET_URL,
        "dataset_handle": DATASET_HANDLE,
        "dataset_version": DATASET_VERSION,
        "license": DATASET_LICENSE,
        "download_method": "KaggleHub",
        "checksum_algorithm": "SHA256",
        "primary_file_count": len(primary_files),
        "alternative_file_count": len(alternative_files),
        "primary_row_count": sum(
            item["row_count"] for item in primary_files
        ),
        "alternative_row_count": sum(
            item["row_count"] for item in alternative_files
        ),
        "files": files,
    }

    content = json.dumps(
        manifest,
        indent=4,
        ensure_ascii=False,
    ) + "\n"

    # Avoid rewriting an unchanged manifest.
    if SOURCE_MANIFEST_PATH.is_file():
        existing_content = SOURCE_MANIFEST_PATH.read_text(
            encoding="utf-8"
        )

        if existing_content == content:
            return manifest

    temporary_manifest = SOURCE_MANIFEST_PATH.with_suffix(".tmp")

    temporary_manifest.write_text(
        content,
        encoding="utf-8",
    )

    temporary_manifest.replace(SOURCE_MANIFEST_PATH)

    return manifest


# ============================================================
# Public acquisition interface
# ============================================================

def ensure_source_data() -> dict:
    """Ensure verified source data and its manifest are available."""

    issues = validate_source_files(RAW_DATA_DIR)

    if issues:
        print("Source data requires acquisition or regeneration.")

        for issue in issues:
            print(f"  - {issue}")

        download_source_files()

    else:
        print("Existing source data passed all integrity checks.")
        print("Download skipped.")

    manifest = create_source_manifest()

    return manifest


def print_source_summary(manifest: dict) -> None:
    """Display source inventory and row counts for verification."""

    print("\n" + "=" * 72)
    print("SOURCE DATA SUMMARY")
    print("=" * 72)

    print(f"Dataset: {manifest['dataset_name']}")
    print(f"Version: {manifest['dataset_version']}")
    print(f"License: {manifest['license']}")

    print("\nSource files:")

    for item in manifest["files"]:
        print(
            f"\n{item['filename']} "
            f"[{item['role'].upper()}]"
        )
        print(f"  Rows: {item['row_count']:,}")
        print(f"  Columns: {item['columns']}")

    print("\n" + "-" * 72)
    print(f"Primary files: {manifest['primary_file_count']}")
    print(f"Alternative files: {manifest['alternative_file_count']}")
    print(f"Primary rows: {manifest['primary_row_count']:,}")
    print(f"Alternative rows: {manifest['alternative_row_count']:,}")
    print(
        "Source manifest:",
        SOURCE_MANIFEST_PATH.relative_to(DATA_DIR.parent),
    )
    print("=" * 72)


if __name__ == "__main__":
    source_manifest = ensure_source_data()
    print_source_summary(source_manifest)
