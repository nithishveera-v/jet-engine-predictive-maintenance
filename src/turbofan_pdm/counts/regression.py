"""Poisson vs negative binomial count regression with overdispersion diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.discrete.discrete_model import NegativeBinomial, Poisson


@dataclass
class CountComparison:
    """Side-by-side Poisson / NB2 fit and the overdispersion evidence."""

    n: int
    mean_count: float
    var_count: float
    pearson_dispersion: float
    cameron_trivedi_t: float
    cameron_trivedi_p: float
    lr_stat: float
    lr_p: float
    alpha_nb: float
    aic_poisson: float
    aic_nb: float
    bic_poisson: float
    bic_nb: float
    llf_poisson: float
    llf_nb: float
    chosen: str
    reason: str
    pred_poisson: np.ndarray
    pred_nb: np.ndarray


def cameron_trivedi_test(y: np.ndarray, mu: np.ndarray) -> tuple[float, float]:
    """Cameron-Trivedi (1990) test of Var(y) = mu against Var(y) = mu + alpha * mu^2.

    Regresses ``((y - mu)^2 - y) / mu`` on ``mu`` without intercept; the t-statistic of the slope
    tests alpha = 0. One-sided (alpha > 0) p-value returned.
    """
    y = np.asarray(y, dtype="float64")
    mu = np.asarray(mu, dtype="float64")
    aux = ((y - mu) ** 2 - y) / mu
    fit = sm.OLS(aux, mu).fit()
    t = float(fit.tvalues[0])
    return t, float(stats.t.sf(t, df=fit.df_resid))


def lr_overdispersion_test(llf_poisson: float, llf_nb: float) -> tuple[float, float]:
    """Likelihood-ratio test of alpha = 0 (Poisson nested in NB2).

    alpha sits on the boundary of its parameter space under the null, so the statistic follows
    a 50:50 mixture of chi2(0) and chi2(1); the p-value is half the chi2(1) tail.
    """
    stat = max(0.0, 2.0 * (llf_nb - llf_poisson))
    return stat, float(0.5 * stats.chi2.sf(stat, df=1))


def compare_count_models(
    counts: np.ndarray,
    exposure: np.ndarray,
    design: pd.DataFrame | None = None,
    alpha_level: float = 0.05,
) -> CountComparison:
    """Fit Poisson and NB2 with a log-exposure offset, test overdispersion, pick one.

    ``design`` holds covariates (an intercept is added). Decision rule, stated up front: choose
    negative binomial when the LR test rejects alpha = 0 at ``alpha_level`` *and* NB has the
    lower AIC; otherwise keep Poisson (the simpler model).
    """
    y = np.asarray(counts, dtype="float64")
    exposure = np.asarray(exposure, dtype="float64")
    if y.shape != exposure.shape or y.size < 5:
        raise ValueError("counts and exposure must have equal length >= 5.")
    if (exposure <= 0).any() or (y < 0).any():
        raise ValueError("exposure must be positive and counts non-negative.")
    X = sm.add_constant(design, has_constant="add") if design is not None else None
    if X is None:
        X = np.ones((len(y), 1))
    offset = np.log(exposure)

    pois = Poisson(y, X, offset=offset).fit(disp=0, maxiter=200)
    mu = np.asarray(pois.predict(X, offset=offset))
    nb = NegativeBinomial(y, X, offset=offset, loglike_method="nb2").fit(
        disp=0, maxiter=500, method="bfgs"
    )
    mu_nb = np.asarray(nb.predict(X, offset=offset))
    alpha_nb = float(np.asarray(nb.params)[-1])

    n_params = X.shape[1]
    pearson = float(np.sum((y - mu) ** 2 / mu) / max(len(y) - n_params, 1))
    ct_t, ct_p = cameron_trivedi_test(y, mu)
    lr_stat, lr_p = lr_overdispersion_test(float(pois.llf), float(nb.llf))
    nb_better = lr_p < alpha_level and float(nb.aic) < float(pois.aic)
    if nb_better:
        chosen = "negative_binomial"
        reason = (
            f"LR test rejects alpha=0 (p={lr_p:.3g}) and NB has lower AIC "
            f"({nb.aic:.1f} vs {pois.aic:.1f})."
        )
    else:
        chosen = "poisson"
        reason = (
            f"No significant overdispersion by LR test (p={lr_p:.3g}) or NB not preferred by AIC "
            f"({nb.aic:.1f} vs {pois.aic:.1f}); keep the simpler Poisson model."
        )
    return CountComparison(
        n=len(y),
        mean_count=float(y.mean()),
        var_count=float(y.var(ddof=1)),
        pearson_dispersion=pearson,
        cameron_trivedi_t=ct_t,
        cameron_trivedi_p=ct_p,
        lr_stat=lr_stat,
        lr_p=lr_p,
        alpha_nb=alpha_nb,
        aic_poisson=float(pois.aic),
        aic_nb=float(nb.aic),
        bic_poisson=float(pois.bic),
        bic_nb=float(nb.bic),
        llf_poisson=float(pois.llf),
        llf_nb=float(nb.llf),
        chosen=chosen,
        reason=reason,
        pred_poisson=mu,
        pred_nb=mu_nb,
    )
