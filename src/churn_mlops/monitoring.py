"""Data drift detection.

Compares the feature distribution the model was trained on (the "reference"
set) against a more recent batch of data (e.g. real production requests) to
flag features whose distribution has shifted meaningfully.

This uses a two-sample Kolmogorov-Smirnov (KS) test per numeric feature: it
checks whether two samples plausibly come from the same underlying
distribution, without assuming any particular shape (normal, etc). A low
p-value means "these two samples probably don't come from the same
distribution" — i.e. the feature has drifted.

This is a starting point, not a complete monitoring system. It only looks at
feature (input) drift, one column at a time. It does NOT look at:
  - prediction/label drift (has the churn rate itself shifted?)
  - multivariate drift (features could each look fine individually while
    their *joint* distribution has shifted)
  - actual model performance decay (requires real outcome labels, which
    usually arrive late for a churn model)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd
from scipy.stats import ks_2samp

logger = logging.getLogger(__name__)


@dataclass
class FeatureDriftResult:
    """KS-test drift result for a single feature."""

    feature: str
    ks_statistic: float
    p_value: float
    drifted: bool


def compute_feature_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    feature_columns: list[str],
    p_value_threshold: float = 0.05,
) -> list[FeatureDriftResult]:
    """Run a two-sample KS test per feature, reference vs current.

    Both DataFrames must contain all of `feature_columns`. Rows with missing
    values in a given feature are dropped for that feature's test.
    """

    missing_ref = set(feature_columns) - set(reference.columns)
    missing_cur = set(feature_columns) - set(current.columns)

    if missing_ref or missing_cur:
        raise ValueError(
            f"Missing feature columns — reference: {sorted(missing_ref)}, "
            f"current: {sorted(missing_cur)}"
        )

    results = []

    for feature in feature_columns:
        ref_values = reference[feature].dropna()
        cur_values = current[feature].dropna()

        if len(ref_values) < 2 or len(cur_values) < 2:
            logger.warning(
                "Skipping drift check for '%s': not enough non-null values "
                "(reference=%d, current=%d)",
                feature,
                len(ref_values),
                len(cur_values),
            )
            continue

        ks_result = ks_2samp(ref_values, cur_values)

        results.append(
            FeatureDriftResult(
                feature=feature,
                ks_statistic=float(ks_result.statistic),
                p_value=float(ks_result.pvalue),
                drifted=bool(ks_result.pvalue < p_value_threshold),
            )
        )

    return results


def summarize_drift(results: list[FeatureDriftResult]) -> dict:
    """Roll a list of per-feature results up into a single summary dict."""

    drifted_features = [r.feature for r in results if r.drifted]

    return {
        "n_features_checked": len(results),
        "n_features_drifted": len(drifted_features),
        "drifted_features": drifted_features,
        "drift_detected": len(drifted_features) > 0,
    }


def drift_report_to_dataframe(results: list[FeatureDriftResult]) -> pd.DataFrame:
    """Convert per-feature results into a DataFrame for printing/logging."""

    return pd.DataFrame(
        [
            {
                "feature": r.feature,
                "ks_statistic": r.ks_statistic,
                "p_value": r.p_value,
                "drifted": r.drifted,
            }
            for r in results
        ]
    ).sort_values("p_value")
