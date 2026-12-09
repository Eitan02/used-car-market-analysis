"""Tests for dataset acquisition, integrity and recovery.

Tests operate on temporary copies of the verified source dataset.
Network access is disabled by default through a simulated downloader.
Real Kaggle recovery can be tested explicitly using an environment
variable.
"""

import os
import shutil
import tempfile
from pathlib import Path

import kagglehub
import pytest

from src import data


@pytest.fixture
def isolated_source(monkeypatch):
    """Create an isolated copy without modifying project source data."""

    original_raw = data.RAW_DATA_DIR

    issues = data.validate_source_files(original_raw)

    assert not issues, (
        "Verified source data is required. "
        "Run python -m src.data first."
    )

    with tempfile.TemporaryDirectory(
        prefix="used_cars_acquisition_test_"
    ) as temporary_directory:

        temporary_root = Path(temporary_directory)
        temporary_data = temporary_root / "data"
        temporary_raw = temporary_data / "raw"

        temporary_data.mkdir()

        shutil.copytree(original_raw, temporary_raw)

        # Redirect all acquisition paths to the isolated directory.
        monkeypatch.setattr(
            data, "DATA_DIR", temporary_data
        )
        monkeypatch.setattr(
            data, "RAW_DATA_DIR", temporary_raw
        )
        monkeypatch.setattr(
            data,
            "SOURCE_MANIFEST_PATH",
            temporary_data / "source_manifest.json",
        )

        yield original_raw

        # Confirm that the project's original files remain intact.
        assert not data.validate_source_files(original_raw)


def forbid_download(*args, **kwargs):
    """Fail immediately if an unnecessary download is attempted."""

    pytest.fail("An unexpected dataset download was attempted.")


def test_valid_source_is_reused(isolated_source, monkeypatch):
    """Valid source files must be reused without network access."""

    monkeypatch.setattr(
        kagglehub, "dataset_download", forbid_download
    )

    first_manifest = data.ensure_source_data()

    original_timestamp = (
        data.SOURCE_MANIFEST_PATH.stat().st_mtime_ns
    )

    second_manifest = data.ensure_source_data()

    assert first_manifest == second_manifest
    assert not data.validate_source_files(data.RAW_DATA_DIR)

    assert (
        data.SOURCE_MANIFEST_PATH.stat().st_mtime_ns
        == original_timestamp
    )


def test_missing_manifest_is_recreated(
    isolated_source, monkeypatch
):
    """A missing manifest must not trigger a dataset download."""

    monkeypatch.setattr(
        kagglehub, "dataset_download", forbid_download
    )

    expected_manifest = data.create_source_manifest()

    data.SOURCE_MANIFEST_PATH.unlink()

    assert not data.SOURCE_MANIFEST_PATH.exists()

    restored_manifest = data.ensure_source_data()

    assert data.SOURCE_MANIFEST_PATH.is_file()
    assert restored_manifest == expected_manifest


@pytest.mark.parametrize("damage_type", ["missing", "corrupted"])
def test_source_recovery(
    isolated_source, monkeypatch, damage_type
):
    """Missing or corrupted files must be detected and restored."""

    original_raw = isolated_source

    expected_manifest = data.create_source_manifest()

    damaged_file = data.RAW_DATA_DIR / "audi.csv"

    if damage_type == "missing":
        damaged_file.unlink()
        expected_issue = "Missing source file: audi.csv"

    else:
        with damaged_file.open("ab") as file:
            file.write(b"\nCORRUPTED_TEST_CONTENT\n")

        expected_issue = "Checksum mismatch: audi.csv"

    issues = data.validate_source_files(data.RAW_DATA_DIR)

    assert expected_issue in issues

    real_download = kagglehub.dataset_download
    download_calls = []

    use_real_download = (
        os.environ.get("USED_CARS_REAL_DOWNLOAD") == "1"
    )

    def controlled_download(handle, **kwargs):
        """Use either the real downloader or a verified local copy."""

        download_calls.append(handle)

        assert handle == data.DATASET_HANDLE
        assert kwargs["force_download"] is True

        if use_real_download:
            return real_download(handle, **kwargs)

        destination = Path(kwargs["output_dir"])

        shutil.copytree(original_raw, destination)

        return str(destination)

    monkeypatch.setattr(
        kagglehub,
        "dataset_download",
        controlled_download,
    )

    restored_manifest = data.ensure_source_data()

    assert len(download_calls) == 1
    assert not data.validate_source_files(data.RAW_DATA_DIR)
    assert restored_manifest == expected_manifest

    print(f"Recovery verified: {damage_type}")
    print(f"Real Kaggle download: {use_real_download}")


def test_invalid_download_preserves_source(
    isolated_source, monkeypatch
):
    """Reject invalid downloaded files before replacing valid data."""

    original_raw = isolated_source

    expected_manifest = data.create_source_manifest()

    def invalid_download(handle, **kwargs):
        """Simulate a downloaded bundle containing corrupted data."""

        destination = Path(kwargs["output_dir"])

        shutil.copytree(original_raw, destination)

        damaged_file = destination / "audi.csv"

        with damaged_file.open("ab") as file:
            file.write(b"\nINVALID_DOWNLOAD_CONTENT\n")

        return str(destination)

    monkeypatch.setattr(
        kagglehub,
        "dataset_download",
        invalid_download,
    )

    with pytest.raises(
        RuntimeError,
        match="Downloaded dataset failed integrity checks",
    ):
        data.download_source_files()

    assert not data.validate_source_files(data.RAW_DATA_DIR)

    assert (
        data.create_source_manifest()
        == expected_manifest
    )
