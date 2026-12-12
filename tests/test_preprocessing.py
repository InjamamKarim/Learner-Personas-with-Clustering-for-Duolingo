"""Unit tests for physical consistency audit, log1p, winsorization, and scaler isolation."""

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (
    CLUSTERING_FEATURES,
    DEMOGRAPHIC_COLS,
    LOG_TRANSFORM_FEATURES,
    ClusteringPreprocessor,
    audit_physical_consistency,
    get_clean_subset,
    safe_log1p,
)


def _make_sample_df(n: int = 30) -> pd.DataFrame:
    rng = np.random.RandomState(42)
    return pd.DataFrame(
        {
            "learner_id": [f"L{i:05d}" for i in range(n)],
            "signup_date": ["2024-05-01"] * n,
            "country": rng.choice(["United States", "Brazil", "India"], size=n),
            "platform": rng.choice(["ios", "android", "web"], size=n),
            "courses_active": rng.choice([1, 2], size=n),
            "subscription": rng.choice(["free", "super"], size=n),
            "days_active_last_30": rng.randint(1, 29, size=n),
            "sessions_per_week": rng.uniform(1.0, 15.0, size=n).round(1),
            "avg_session_minutes": rng.uniform(4.0, 45.0, size=n).round(1),
            "longest_streak_days": rng.randint(1, 120, size=n),
            "lessons_completed_90d": rng.randint(10, 500, size=n),
            "xp_earned_90d": rng.randint(200, 8000, size=n),
            "share_sessions_weekend": rng.uniform(0.1, 0.9, size=n).round(2),
            "share_sessions_morning": rng.uniform(0.1, 0.9, size=n).round(2),
            "leaderboard_weeks_joined": rng.randint(0, 13, size=n),
            "share_lessons_new_content": rng.uniform(0.2, 0.95, size=n).round(2),
            "days_since_last_active": rng.randint(0, 30, size=n),
            "notifications_enabled": rng.choice(["yes", "no"], size=n),
        }
    )


def test_impossible_accounts_flagged():
    """A learner with days_active_last_30 = 45 or extreme bot metrics must be flagged."""
    df = _make_sample_df(10)
    df.loc[0, "days_active_last_30"] = 45
    df.loc[1, "sessions_per_week"] = 160.0
    df.loc[2, "avg_session_minutes"] = 350.0
    df.loc[3, "share_sessions_morning"] = 1.25

    is_imp, audit_df = audit_physical_consistency(df)
    assert bool(is_imp.iloc[0]) is True
    assert bool(is_imp.iloc[1]) is True
    assert bool(is_imp.iloc[2]) is True
    assert bool(is_imp.iloc[3]) is True
    assert int(is_imp.iloc[4:].sum()) == 0
    assert int(audit_df.loc[audit_df["check"] == "TOTAL_EXTREME_CLUSTER_-1", "violated_count"].iloc[0]) == 4


def test_log_transform_handles_zero():
    """log1p(0) must be 0, not NaN or -inf, and negative inputs must raise."""
    out = safe_log1p(np.array([0.0, 1.0, 99.0]))
    assert out[0] == 0.0
    assert np.all(np.isfinite(out))
    with pytest.raises(ValueError):
        safe_log1p(np.array([-1.0, 2.0]))


def test_scaler_fit_on_clean_data_only():
    """The scaler mean must not be influenced by extreme accounts."""
    df = _make_sample_df(40)
    df_with_extreme = df.copy()
    df_with_extreme.loc[0, "sessions_per_week"] = 220.0
    df_with_extreme.loc[0, "lessons_completed_90d"] = 9500

    df_clean, _, _ = get_clean_subset(df_with_extreme)
    prep_clean = ClusteringPreprocessor(winsorize=False).fit(df_clean)
    prep_dirty = ClusteringPreprocessor(winsorize=False).fit(df_with_extreme)

    diff = abs(
        prep_clean.feature_means_["sessions_per_week"]
        - prep_dirty.feature_means_["sessions_per_week"]
    )
    assert diff > 0.01


def test_winsorization_bounds():
    """After winsorization, no value exceeds log1p(99th percentile) of clean data."""
    df = _make_sample_df(100)
    df.loc[0, "sessions_per_week"] = 70.0  # extreme but <= 84 physical limit
    prep = ClusteringPreprocessor(winsorize=True, winsor_quantiles=(0.01, 0.99)).fit(df)
    unscaled = prep.transform_to_unscaled_frame(df)

    for col in LOG_TRANSFORM_FEATURES:
        lo, hi = prep.winsor_bounds_[col]
        assert unscaled[col].max() <= np.log1p(hi) + 1e-9
        assert unscaled[col].min() >= np.log1p(lo) - 1e-9


def test_demographic_cols_excluded_from_clustering():
    """Demographic, platform, and subscription columns must never enter clustering."""
    overlap = set(CLUSTERING_FEATURES).intersection(set(DEMOGRAPHIC_COLS))
    assert overlap == set()


def test_inverse_transform_centroids_roundtrip():
    """Back-transforming scaled rows should recover clipped/imputed original values."""
    df = _make_sample_df(30)
    prep = ClusteringPreprocessor(winsorize=False).fit(df)
    X_scaled = prep.transform(df)
    recovered = prep.inverse_transform_centroids(X_scaled[:5])
    assert np.allclose(
        recovered["sessions_per_week"].to_numpy(),
        df["sessions_per_week"].iloc[:5].to_numpy(),
        atol=1e-6,
    )
