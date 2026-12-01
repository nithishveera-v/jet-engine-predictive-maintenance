"""Feature engineering: flat-sensor removal, PCA, and operating-regime clustering."""

from turbofan_pdm.features.regimes import (
    DBSCANComparisonResult,
    KMeansSweepRow,
    RegimeKMeansResult,
    RegimeNormalizer,
    compare_dbscan_regimes,
    fit_kmeans_regimes,
    verify_regime_normalization,
)
from turbofan_pdm.features.selection import (
    CorrelationSummary,
    FlatSensorReport,
    PCAResult,
    compute_correlation_summary,
    detect_flat_sensors,
    drop_flat_sensors,
    fit_sensor_pca,
)

__all__ = [
    "CorrelationSummary",
    "DBSCANComparisonResult",
    "FlatSensorReport",
    "KMeansSweepRow",
    "PCAResult",
    "RegimeKMeansResult",
    "RegimeNormalizer",
    "compare_dbscan_regimes",
    "compute_correlation_summary",
    "detect_flat_sensors",
    "drop_flat_sensors",
    "fit_kmeans_regimes",
    "fit_sensor_pca",
    "verify_regime_normalization",
]
