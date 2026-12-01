"""Cox proportional hazards on engine-level covariates, with a proportional-hazards check."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test


@dataclass
class CoxResult:
    """Fitted Cox model plus the standardisation needed to score new engines."""

    model: CoxPHFitter
    feature_cols: list[str]
    mean_: pd.Series
    std_: pd.Series
    train_concordance: float

    def standardise(self, table: pd.DataFrame) -> pd.DataFrame:
        return (table[self.feature_cols] - self.mean_) / self.std_

    def partial_hazard(self, table: pd.DataFrame) -> pd.Series:
        """Relative risk exp(beta . x); larger = shorter expected life."""
        return self.model.predict_partial_hazard(self.standardise(table))

    def concordance(self, table: pd.DataFrame, duration_col: str, event_col: str) -> float:
        """Harrell's C of this model's risk score on ``table`` (0.5 = chance)."""
        from lifelines.utils import concordance_index

        risk = self.model.predict_partial_hazard(self.standardise(table)).to_numpy()
        return float(concordance_index(table[duration_col], -risk, event_observed=table[event_col]))


def fit_cox(
    table: pd.DataFrame,
    feature_cols: list[str],
    penalizer: float = 0.1,
    duration_col: str = "duration",
    event_col: str = "event",
) -> CoxResult:
    """Fit a ridge-penalised Cox model on standardised covariates."""
    if not feature_cols:
        raise ValueError("feature_cols must not be empty.")
    mean = table[feature_cols].mean()
    std = table[feature_cols].std(ddof=0).replace(0.0, 1.0)
    data = (table[feature_cols] - mean) / std
    data[duration_col] = table[duration_col].to_numpy()
    data[event_col] = table[event_col].to_numpy()
    model = CoxPHFitter(penalizer=penalizer, l1_ratio=0.0)
    model.fit(data, duration_col=duration_col, event_col=event_col)
    return CoxResult(
        model=model,
        feature_cols=list(feature_cols),
        mean_=mean,
        std_=std,
        train_concordance=float(model.concordance_index_),
    )


def check_proportional_hazards(
    result: CoxResult,
    table: pd.DataFrame,
    alpha: float = 0.05,
    duration_col: str = "duration",
    event_col: str = "event",
) -> pd.DataFrame:
    """Schoenfeld-residual test of the proportional-hazards assumption, per covariate.

    Uses rank-transformed time. Returns one row per covariate with the test statistic, p-value
    and a ``violated`` flag. A global verdict needs a multiple-testing view: with ``m``
    covariates, about ``alpha * m`` rejections are expected by chance, so the flag is reported
    both raw (``p < alpha``) and Bonferroni-adjusted (``p < alpha / m``).
    """
    data = result.standardise(table).copy()
    data[duration_col] = table[duration_col].to_numpy()
    data[event_col] = table[event_col].to_numpy()
    res = proportional_hazard_test(result.model, data, time_transform="rank")
    out = res.summary.reset_index()
    out = out.rename(columns={out.columns[0]: "covariate"})
    out = out[["covariate", "test_statistic", "p"]].rename(columns={"p": "p_value"})
    m = len(out)
    out["violated"] = out["p_value"] < alpha
    out["violated_bonferroni"] = out["p_value"] < alpha / max(m, 1)
    return out.reset_index(drop=True)
