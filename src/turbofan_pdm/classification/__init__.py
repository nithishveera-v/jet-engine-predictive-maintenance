"""'Fails within N cycles' classifier: models, GroupKFold OOF scores, cost-based threshold."""

from turbofan_pdm.classification.bundle import (
    ClassifierBundle,
    best_model_by_pr_auc,
    fit_deployable_classifier,
    load_classifier_bundle,
    save_classifier_bundle,
)
from turbofan_pdm.classification.costs import classifier_costs
from turbofan_pdm.classification.models import CLASSIFIER_NAMES, build_classifier, score_model
from turbofan_pdm.classification.pipeline import (
    ClassifierRun,
    FoldData,
    label_failure_within,
    prepare_folds,
    run_classifiers,
)
from turbofan_pdm.classification.threshold import (
    binary_metrics,
    cost_curve,
    cost_optimal_threshold,
)

__all__ = [
    "CLASSIFIER_NAMES",
    "ClassifierBundle",
    "ClassifierRun",
    "FoldData",
    "best_model_by_pr_auc",
    "binary_metrics",
    "build_classifier",
    "classifier_costs",
    "cost_curve",
    "cost_optimal_threshold",
    "fit_deployable_classifier",
    "label_failure_within",
    "load_classifier_bundle",
    "prepare_folds",
    "run_classifiers",
    "save_classifier_bundle",
    "score_model",
]
