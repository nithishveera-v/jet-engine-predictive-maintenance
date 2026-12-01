"""Download and verify the NASA C-MAPSS turbofan degradation dataset (FD001-FD004)."""

from __future__ import annotations

import argparse
import hashlib
import io
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from turbofan_pdm.config import load_config

REQUIRED_EXTENSIONS = ("train", "test", "RUL")


def sha256_bytes(data: bytes) -> str:
    """Return hex SHA-256 digest for in-memory bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest for a file on disk."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def required_files_for_subsets(subsets: list[str]) -> list[str]:
    """Return expected raw filenames for all configured subsets."""
    files: list[str] = []
    for subset in subsets:
        for prefix in REQUIRED_EXTENSIONS:
            files.append(f"{prefix}_{subset}.txt")
    return files


def verify_extracted_files(raw_dir: Path, subsets: list[str]) -> list[Path]:
    """Fail loudly if any expected C-MAPSS file is missing or empty."""
    missing: list[str] = []
    empty: list[str] = []
    verified: list[Path] = []

    for filename in required_files_for_subsets(subsets):
        target = raw_dir / filename
        if not target.exists():
            missing.append(str(target))
        elif target.stat().st_size == 0:
            empty.append(str(target))
        else:
            verified.append(target)

    if missing or empty:
        parts: list[str] = []
        if missing:
            parts.append(f"missing files: {missing}")
        if empty:
            parts.append(f"empty files: {empty}")
        raise FileNotFoundError("C-MAPSS dataset verification failed: " + "; ".join(parts))

    return verified


def download_and_extract(
    url: str,
    raw_dir: Path,
    outer_zip_sha256: str,
    inner_zip_member: str,
    inner_zip_sha256: str,
    subsets: list[str],
    force: bool = False,
) -> list[Path]:
    """Download NASA C-MAPSS archive, check SHA-256 digests, and extract FD001-FD004."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    archive_path = raw_dir / "cmapss_archive.zip"

    if not force:
        try:
            existing = verify_extracted_files(raw_dir, subsets)
            print(
                f"[download_data] All {len(existing)} C-MAPSS files already present in {raw_dir}."
            )
            return existing
        except FileNotFoundError:
            pass

    print(f"[download_data] Downloading NASA C-MAPSS from {url} ...")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "turbofan-pdm/0.1.0"})
        with urllib.request.urlopen(req, timeout=60) as response:
            payload = response.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(
            f"Failed to download NASA C-MAPSS dataset from URL: {url}. Error: {exc}"
        ) from exc

    archive_path.write_bytes(payload)
    observed_outer_sha = sha256_file(archive_path)
    if observed_outer_sha != outer_zip_sha256:
        archive_path.unlink(missing_ok=True)
        raise ValueError(
            f"Outer archive SHA-256 mismatch for {url}: "
            f"expected {outer_zip_sha256}, got {observed_outer_sha}."
        )
    print(f"[download_data] Verified outer zip SHA-256: {observed_outer_sha}")

    with zipfile.ZipFile(archive_path, "r") as outer_zip:
        if inner_zip_member not in outer_zip.namelist():
            raise KeyError(
                f"Expected inner archive '{inner_zip_member}' not found in {url}. "
                f"Members: {outer_zip.namelist()}"
            )
        inner_bytes = outer_zip.read(inner_zip_member)

    observed_inner_sha = sha256_bytes(inner_bytes)
    if observed_inner_sha != inner_zip_sha256:
        raise ValueError(
            f"Inner archive SHA-256 mismatch for {inner_zip_member}: "
            f"expected {inner_zip_sha256}, got {observed_inner_sha}."
        )
    print(f"[download_data] Verified inner zip SHA-256: {observed_inner_sha}")

    with zipfile.ZipFile(io.BytesIO(inner_bytes), "r") as inner_zip:
        for member in inner_zip.infolist():
            if member.is_dir():
                continue
            target_name = Path(member.filename).name
            if not target_name:
                continue
            target_path = raw_dir / target_name
            target_path.write_bytes(inner_zip.read(member.filename))

    archive_path.unlink(missing_ok=True)
    verified = verify_extracted_files(raw_dir, subsets)
    print(f"[download_data] Verified {len(verified)} extracted dataset files in {raw_dir}.")
    return verified


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Download and verify NASA C-MAPSS dataset.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and re-extract even if raw files already exist.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)
    cfg = load_config(args.config)
    download_and_extract(
        url=cfg.data.url,
        raw_dir=cfg.data.raw_dir,
        outer_zip_sha256=cfg.data.outer_zip_sha256,
        inner_zip_member=cfg.data.inner_zip_member,
        inner_zip_sha256=cfg.data.inner_zip_sha256,
        subsets=cfg.data.subsets,
        force=args.force,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
