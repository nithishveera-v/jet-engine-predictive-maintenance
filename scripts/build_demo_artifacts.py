"""Build the small committed ``demo_artifacts/`` folder used by the hosted dashboard.

Copies, per subset, only what inference needs (best RUL model, feature pipeline, failure
classifier and their metadata) from ``models/``, plus the official test trajectories (gzipped)
and end-of-sequence RUL labels from ``data/raw/``. Random forests and train data stay out.
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
from pathlib import Path

import joblib

from turbofan_pdm.dashboard.data import parse_policy_table

SUBSETS = ("FD001", "FD002", "FD003", "FD004")
MODEL_FILES = ("feature_pipeline.joblib", "failure_classifier.json")


def build(models_dir: Path, raw_dir: Path, out_dir: Path) -> list[Path]:
    written: list[Path] = []
    for subset in SUBSETS:
        src = models_dir / subset
        dst = out_dir / "models" / subset
        dst.mkdir(parents=True, exist_ok=True)
        meta_path = src / "best_model_cv.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        names = [meta_path.name, meta["artifact_file"], *MODEL_FILES]
        for name in names:
            shutil.copy2(src / name, dst / name)
            written.append(dst / name)
        # The classifier bundle is the only large file: recompress it (loads transparently).
        clf = dst / "failure_classifier.joblib"
        joblib.dump(joblib.load(src / clf.name), clf, compress=("xz", 6))
        written.append(clf)

        data = out_dir / "data"
        data.mkdir(parents=True, exist_ok=True)
        with (
            (raw_dir / f"test_{subset}.txt").open("rb") as fh,
            gzip.open(data / f"test_{subset}.txt.gz", "wb", compresslevel=9) as gz,
        ):
            shutil.copyfileobj(fh, gz)
        shutil.copy2(raw_dir / f"RUL_{subset}.txt", data / f"RUL_{subset}.txt")
        written += [data / f"test_{subset}.txt.gz", data / f"RUL_{subset}.txt"]
    return written


def build_policy_json(p3_md: Path, out_dir: Path) -> Path:
    """Bundle the P3 per-engine policy costs so the demo does not need reports/."""
    payload = parse_policy_table(p3_md.read_text(encoding="utf-8"))
    out = out_dir / "p3_policy.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("demo_artifacts"))
    parser.add_argument("--p3-md", type=Path, default=Path("reports/results_p3.md"))
    parser.add_argument("--policy-only", action="store_true", help="only (re)write p3_policy.json")
    args = parser.parse_args()
    if args.policy_only:
        print(f"Wrote {build_policy_json(args.p3_md, args.out_dir)}")
        return
    files = build(args.models_dir, args.raw_dir, args.out_dir)
    files.append(build_policy_json(args.p3_md, args.out_dir))
    total = sum(p.stat().st_size for p in files)
    print(f"Wrote {len(files)} files, {total / 1e6:.1f} MB to {args.out_dir}")


if __name__ == "__main__":
    main()
