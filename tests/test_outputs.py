"""Output schema, coverage, and statistical persona validation tests."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing import audit_physical_consistency, load_learners
from src.profiling import assign_personas, compute_cluster_profiles, run_hypothesis_tests


def test_clusters_csv_schema():
    """clusters.csv must have exactly learner_id and cluster."""
    path = Path("clusters.csv")
    assert path.exists(), "clusters.csv must exist; run `python -m src.clustering` first."
    df = pd.read_csv(path)
    assert list(df.columns) == ["learner_id", "cluster"]


def test_all_learners_assigned():
    """Every learner_id in data/learners.csv must appear exactly once in clusters.csv."""
    learners = load_learners("data/learners.csv")
    clusters = pd.read_csv("clusters.csv")
    assert len(clusters) == len(learners)
    assert clusters["learner_id"].nunique() == len(learners)
    assert set(clusters["learner_id"]) == set(learners["learner_id"])


def test_cluster_labels_are_integers():
    """Cluster labels must be integers (>= -1)."""
    clusters = pd.read_csv("clusters.csv")
    assert pd.api.types.is_integer_dtype(clusters["cluster"])
    assert clusters["cluster"].min() >= -1


def test_no_nan_in_output():
    """clusters.csv must contain no NaN values."""
    clusters = pd.read_csv("clusters.csv")
    assert not clusters.isna().any().any()


def test_extreme_accounts_assigned_minus_one():
    """Every physically impossible account must map to cluster == -1."""
    learners = load_learners("data/learners.csv")
    clusters = pd.read_csv("clusters.csv")
    merged = learners[["learner_id"]].merge(clusters, on="learner_id", how="left")
    is_imp, _ = audit_physical_consistency(learners)
    assert (merged.loc[is_imp, "cluster"] == -1).all()
    assert (merged.loc[~is_imp, "cluster"] >= 0).all()


def test_personas_are_statistically_distinguishable():
    """Every non-extreme cluster must have FDR-significant defining features."""
    learners = load_learners("data/learners.csv")
    clusters = pd.read_csv("clusters.csv")
    merged = learners.merge(clusters, on="learner_id", how="inner")
    clean = merged[merged["cluster"] >= 0].copy()
    labels = clean["cluster"].to_numpy(dtype=int)

    profiles = compute_cluster_profiles(clean, labels)
    persona_map, summary = assign_personas(profiles)
    omni, _ = run_hypothesis_tests(clean, labels, q=0.10)

    assert len(persona_map) == len(np.unique(labels))
    assert len(set(persona_map.values())) == len(persona_map)
    assert (omni["reject_fdr_q10"]).sum() >= 5
    for cid in persona_map:
        sub = profiles[profiles["cluster"] == cid]
        assert (sub["is_distinguishing"]).sum() >= 1
        assert len(summary.loc[summary["cluster"] == cid, "experiment_metric"].iloc[0]) > 5
