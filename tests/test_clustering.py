"""Unit tests for K-means determinism, cluster counts, and bootstrap ARI."""

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from src.clustering import bootstrap_stability, fit_kmeans, select_optimal_k
from src.preprocessing import CLUSTERING_FEATURES, LOG_TRANSFORM_FEATURES


def _make_clustered_df(n_per_cluster: int = 40) -> pd.DataFrame:
    rng = np.random.RandomState(42)
    frames = []
    # Three clearly separated behavioral clusters
    configs = [
        {"spw": 10.0, "asm": 6.0, "days": 26, "streak": 180, "morn": 0.8, "wknd": 0.2, "lb": 2, "new": 0.5, "rec": 0},
        {"spw": 2.0, "asm": 45.0, "days": 6, "streak": 4, "morn": 0.2, "wknd": 0.85, "lb": 1, "new": 0.7, "rec": 3},
        {"spw": 1.0, "asm": 4.0, "days": 3, "streak": 2, "morn": 0.4, "wknd": 0.4, "lb": 0, "new": 0.8, "rec": 25},
    ]
    idx = 0
    for cfg in configs:
        for _ in range(n_per_cluster):
            idx += 1
            frames.append(
                {
                    "learner_id": f"L{idx:05d}",
                    "signup_date": "2024-01-01",
                    "country": "United States",
                    "platform": "ios",
                    "courses_active": 1,
                    "subscription": "free",
                    "days_active_last_30": int(np.clip(cfg["days"] + rng.randint(-2, 3), 1, 30)),
                    "sessions_per_week": float(max(0.2, cfg["spw"] + rng.normal(0, 0.3))),
                    "avg_session_minutes": float(max(1.5, cfg["asm"] + rng.normal(0, 1.0))),
                    "longest_streak_days": int(max(1, cfg["streak"] + rng.randint(-2, 5))),
                    "lessons_completed_90d": int(max(5, cfg["spw"] * 25 + rng.randint(-10, 15))),
                    "xp_earned_90d": int(max(50, cfg["spw"] * 400)),
                    "share_sessions_weekend": float(np.clip(cfg["wknd"] + rng.normal(0, 0.05), 0, 1)),
                    "share_sessions_morning": float(np.clip(cfg["morn"] + rng.normal(0, 0.05), 0, 1)),
                    "leaderboard_weeks_joined": int(np.clip(cfg["lb"], 0, 13)),
                    "share_lessons_new_content": float(np.clip(cfg["new"] + rng.normal(0, 0.05), 0, 1)),
                    "days_since_last_active": int(max(0, cfg["rec"] + rng.randint(0, 3))),
                    "notifications_enabled": "yes",
                }
            )
    return pd.DataFrame(frames)


def test_kmeans_deterministic_with_random_state():
    """Two KMeans fits with random_state=42 must produce identical labels."""
    rng = np.random.RandomState(42)
    X = rng.normal(size=(150, 6))
    km1 = fit_kmeans(X, n_clusters=4, n_init=20, random_state=42)
    km2 = fit_kmeans(X, n_clusters=4, n_init=20, random_state=42)
    assert np.array_equal(km1.labels_, km2.labels_)


def test_n_clusters_matches_labels():
    """The number of unique labels (excluding -1) must equal n_clusters."""
    rng = np.random.RandomState(7)
    X = rng.normal(size=(180, 5))
    for k in [3, 5]:
        km = fit_kmeans(X, n_clusters=k, n_init=20, random_state=42)
        unique = set(int(lbl) for lbl in km.labels_ if lbl != -1)
        assert len(unique) == k


def test_bootstrap_ari_range():
    """ARI must be in [-1, 1]; self-ARI must be 1.0; separated clusters yield high ARI."""
    df_synth = _make_clustered_df(35)
    stab = bootstrap_stability(
        df_clean=df_synth,
        features=CLUSTERING_FEATURES,
        log_cols=LOG_TRANSFORM_FEATURES,
        k=3,
        n_boot=10,
        n_init=10,
        random_state=42,
    )
    assert -1.0 <= stab["mean_ari"] <= 1.0
    assert stab["mean_ari"] > 0.80
    sample_labels = np.array([0, 0, 1, 1, 2, 2])
    assert adjusted_rand_score(sample_labels, sample_labels) == 1.0


def test_select_optimal_k_respects_min_cluster_size():
    """select_optimal_k must reject candidate k values with tiny (<5%) clusters."""
    metrics_df = pd.DataFrame(
        {
            "k": [2, 3, 4, 5, 6],
            "inertia": [1000.0, 600.0, 500.0, 480.0, 200.0],
            "silhouette": [0.35, 0.42, 0.30, 0.28, 0.48],
            "davies_bouldin": [1.2, 0.9, 1.4, 1.5, 0.8],
            "min_cluster_pct": [45.0, 30.0, 20.0, 15.0, 1.2],
        }
    )
    chosen = select_optimal_k(metrics_df, min_cluster_pct=5.0, min_k=3)
    assert chosen != 6
    assert chosen == 3
