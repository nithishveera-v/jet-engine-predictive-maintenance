"""Tests for C-MAPSS download and checksum verification script."""

from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path

import pytest
from scripts.download_data import download_and_extract, verify_extracted_files


def _build_nested_cmapss_zip(
    outer_path: Path,
    subsets: list[str],
) -> tuple[str, str]:
    inner_buf = io.BytesIO()
    with zipfile.ZipFile(inner_buf, "w") as inner_zip:
        for subset in subsets:
            inner_zip.writestr(f"train_{subset}.txt", "1 1 0.0 0.0 100.0 " + "1.0 " * 21 + "\n")
            inner_zip.writestr(f"test_{subset}.txt", "1 1 0.0 0.0 100.0 " + "1.0 " * 21 + "\n")
            inner_zip.writestr(f"RUL_{subset}.txt", "42\n")
    inner_bytes = inner_buf.getvalue()
    inner_sha = hashlib.sha256(inner_bytes).hexdigest()

    outer_buf = io.BytesIO()
    with zipfile.ZipFile(outer_buf, "w") as outer_zip:
        outer_zip.writestr("nested/CMAPSSData.zip", inner_bytes)
    outer_bytes = outer_buf.getvalue()
    outer_path.write_bytes(outer_bytes)
    outer_sha = hashlib.sha256(outer_bytes).hexdigest()
    return outer_sha, inner_sha


def test_download_and_extract_verifies_checksums(tmp_path: Path) -> None:
    archive_src = tmp_path / "remote.zip"
    subsets = ["FD001", "FD002"]
    outer_sha, inner_sha = _build_nested_cmapss_zip(archive_src, subsets)

    raw_dir = tmp_path / "raw"
    extracted = download_and_extract(
        url=archive_src.resolve().as_uri(),
        raw_dir=raw_dir,
        outer_zip_sha256=outer_sha,
        inner_zip_member="nested/CMAPSSData.zip",
        inner_zip_sha256=inner_sha,
        subsets=subsets,
        force=True,
    )
    assert len(extracted) == 6
    assert len(verify_extracted_files(raw_dir, subsets)) == 6


def test_download_fails_loudly_on_checksum_mismatch(tmp_path: Path) -> None:
    archive_src = tmp_path / "remote.zip"
    subsets = ["FD001"]
    _, inner_sha = _build_nested_cmapss_zip(archive_src, subsets)

    with pytest.raises(ValueError, match="Outer archive SHA-256 mismatch"):
        download_and_extract(
            url=archive_src.resolve().as_uri(),
            raw_dir=tmp_path / "raw",
            outer_zip_sha256="0" * 64,
            inner_zip_member="nested/CMAPSSData.zip",
            inner_zip_sha256=inner_sha,
            subsets=subsets,
            force=True,
        )


def test_verify_extracted_files_fails_when_missing_or_empty(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "train_FD001.txt").write_text("")
    with pytest.raises(FileNotFoundError, match="C-MAPSS dataset verification failed"):
        verify_extracted_files(raw_dir, ["FD001"])
