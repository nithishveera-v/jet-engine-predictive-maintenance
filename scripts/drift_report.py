#!/usr/bin/env python
"""Train-vs-test sensor drift report (KS test) -> reports/drift.md and reports/drift.html."""

from __future__ import annotations

import argparse
from pathlib import Path

from turbofan_pdm.config import load_config
from turbofan_pdm.data.loader import OP_SETTING_COLS, SENSOR_COLS, load_subset
from turbofan_pdm.monitoring.drift import ALPHA, MIN_KS_STAT, ks_drift, render_html, render_markdown


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--out-dir", default="reports")
    args = parser.parse_args()

    cfg = load_config(args.config)
    features = [*OP_SETTING_COLS, *SENSOR_COLS]
    results = {}
    for subset in cfg.data.subsets:
        train, test, _ = load_subset(cfg.data.raw_dir, subset, rul_cap=cfg.data.rul_cap)
        results[subset] = ks_drift(train, test, features)
        n = sum(r.drifted for r in results[subset])
        print(f"{subset}: {n}/{len(features)} features drifted")

    context = (
        "Two-sample Kolmogorov-Smirnov test per operating setting and sensor, official C-MAPSS "
        f"train vs. test rows. Drifted = p < {ALPHA}/{len(features)} (Bonferroni) and KS "
        f"statistic >= {MIN_KS_STAT} (effect-size floor chosen here, not a standard). "
        "Caveat: test engines are truncated before failure, so they cover earlier life stages "
        "than the run-to-failure train engines. Some shift is expected by construction "
        "and is not by itself evidence of a sensor or model problem. "
        "Constant (flat) sensors have zero variance and show KS = 0."
    )
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "drift.md").write_text(render_markdown(results, context) + "\n", encoding="utf-8")
    (out / "drift.html").write_text(render_html(results, context), encoding="utf-8")
    print(f"Wrote {out / 'drift.md'} and {out / 'drift.html'}")


if __name__ == "__main__":
    main()
