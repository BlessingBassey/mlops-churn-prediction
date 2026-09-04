import numpy as np
import pandas as pd

from my_ml_project.monitoring import (
    compute_feature_drift,
    drift_report_to_dataframe,
    summarize_drift,
)


def _make_reference(n=500, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "tenure": rng.normal(loc=24, scale=8, size=n),
            "support_calls": rng.poisson(lam=2, size=n),
        }
    )


def test_no_drift_when_same_distribution():
    reference = _make_reference(seed=1)
    current = _make_reference(seed=2)  # same distribution, different sample

    results = compute_feature_drift(
        reference=reference,
        current=current,
        feature_columns=["tenure", "support_calls"],
    )

    summary = summarize_drift(results)

    assert summary["n_features_checked"] == 2
    assert summary["drift_detected"] is False
    assert summary["drifted_features"] == []


def test_drift_detected_on_shifted_feature():
    reference = _make_reference(seed=1)

    current = reference.copy()
    # Shift tenure way up — this should be caught. support_calls is untouched.
    current["tenure"] = current["tenure"] + 50

    results = compute_feature_drift(
        reference=reference,
        current=current,
        feature_columns=["tenure", "support_calls"],
    )

    summary = summarize_drift(results)

    assert summary["drift_detected"] is True
    assert "tenure" in summary["drifted_features"]
    assert "support_calls" not in summary["drifted_features"]


def test_missing_columns_raise():
    reference = _make_reference()
    current = reference.drop(columns=["support_calls"])

    try:
        compute_feature_drift(
            reference=reference,
            current=current,
            feature_columns=["tenure", "support_calls"],
        )
        assert False, "expected a ValueError for missing columns"
    except ValueError:
        pass


def test_report_dataframe_shape():
    reference = _make_reference(seed=1)
    current = _make_reference(seed=2)

    results = compute_feature_drift(
        reference=reference,
        current=current,
        feature_columns=["tenure", "support_calls"],
    )

    report = drift_report_to_dataframe(results)

    assert list(report.columns) == [
        "feature",
        "ks_statistic",
        "p_value",
        "drifted",
    ]
    assert len(report) == 2
