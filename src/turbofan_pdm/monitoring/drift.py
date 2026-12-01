"""Two-sample Kolmogorov–Smirnov data-drift check on sensor distributions.

A plain KS test (scipy) per feature, with a Bonferroni-corrected p-value threshold and an
effect-size floor on the KS statistic: with tens of thousands of rows even trivial shifts
give p≈0, so p alone would flag everything.
"""

from __future__ import annotations

from dataclasses import dataclass
from html import escape

import pandas as pd
from scipy.stats import ks_2samp

ALPHA = 0.05
MIN_KS_STAT = 0.10  # effect-size floor (our choice, not a standard)


@dataclass(frozen=True)
class DriftRow:
    feature: str
    ks_stat: float
    p_value: float
    mean_ref: float
    mean_cur: float
    std_ref: float
    drifted: bool


def ks_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    features: list[str],
    alpha: float = ALPHA,
    min_stat: float = MIN_KS_STAT,
) -> list[DriftRow]:
    """KS-test each feature; drifted = Bonferroni-significant AND KS statistic >= min_stat."""
    if not features:
        raise ValueError("features must be non-empty.")
    corrected = alpha / len(features)
    rows: list[DriftRow] = []
    for feat in features:
        ref = reference[feat].dropna().to_numpy()
        cur = current[feat].dropna().to_numpy()
        if len(ref) == 0 or len(cur) == 0:
            raise ValueError(f"Feature '{feat}' has no data in one of the samples.")
        res = ks_2samp(ref, cur, method="asymp")
        rows.append(
            DriftRow(
                feature=feat,
                ks_stat=float(res.statistic),
                p_value=float(res.pvalue),
                mean_ref=float(ref.mean()),
                mean_cur=float(cur.mean()),
                std_ref=float(ref.std()),
                drifted=bool(res.pvalue < corrected and res.statistic >= min_stat),
            )
        )
    return rows


def to_frame(rows: list[DriftRow]) -> pd.DataFrame:
    return pd.DataFrame([r.__dict__ for r in rows])


def render_markdown(results: dict[str, list[DriftRow]], context: str) -> str:
    lines = ["# Data drift report: train vs. test sensor distributions", "", context, ""]
    for subset, rows in results.items():
        n_drift = sum(r.drifted for r in rows)
        lines += [
            f"## {subset}: {n_drift} of {len(rows)} features drifted",
            "",
            "| feature | KS stat | p-value | mean train | mean test | drifted |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for r in sorted(rows, key=lambda r: -r.ks_stat):
            lines.append(
                f"| {r.feature} | {r.ks_stat:.3f} | {r.p_value:.2e} | {r.mean_ref:.3f} | "
                f"{r.mean_cur:.3f} | {'YES' if r.drifted else 'no'} |"
            )
        lines.append("")
    return "\n".join(lines)


def render_html(results: dict[str, list[DriftRow]], context: str) -> str:
    parts = [
        "<!doctype html><html><head><meta charset='utf-8'><title>Drift report</title>",
        "<style>body{font-family:sans-serif;margin:2rem}table{border-collapse:collapse}"
        "td,th{border:1px solid #ccc;padding:2px 8px;text-align:right}"
        "tr.d{background:#fde2e2}</style></head><body>",
        "<h1>Data drift report: train vs. test sensor distributions</h1>",
        f"<p>{escape(context)}</p>",
    ]
    for subset, rows in results.items():
        n_drift = sum(r.drifted for r in rows)
        parts.append(f"<h2>{escape(subset)}: {n_drift} of {len(rows)} features drifted</h2>")
        parts.append(
            "<table><tr><th>feature</th><th>KS stat</th><th>p-value</th>"
            "<th>mean train</th><th>mean test</th><th>drifted</th></tr>"
        )
        for r in sorted(rows, key=lambda r: -r.ks_stat):
            cls = " class='d'" if r.drifted else ""
            parts.append(
                f"<tr{cls}><td>{escape(r.feature)}</td><td>{r.ks_stat:.3f}</td>"
                f"<td>{r.p_value:.2e}</td><td>{r.mean_ref:.3f}</td><td>{r.mean_cur:.3f}</td>"
                f"<td>{'YES' if r.drifted else 'no'}</td></tr>"
            )
        parts.append("</table>")
    parts.append("</body></html>")
    return "".join(parts)
