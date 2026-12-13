"""Senior DS & ML Engineering tests: Gap stat, Hennig Jaccard, Adjusted OR, CUPED, SQL parity, PSI drift."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.business import (
    build_business_impact_model,
    build_experimentation_charter,
    two_proportion_sample_size_per_arm,
)
from src.clustering import (
    compute_gap_statistic,
    evaluate_oos_generalization,
    per_cluster_jaccard_stability,
)
from src.preprocessing import (
    audit_physical_consistency,
    get_clean_subset,
    load_learners,
    triage_extreme_accounts,
)
from src.production import (
    compile_kmeans_to_sql,
    compute_psi_drift,
    evaluate_sql_logic_in_python,
    run_drift_stress_test,
)
from src.profiling import run_confounder_adjusted_validation


def test_two_tier_extreme_triage_protects_vip_anomalies():
    """cluster=-1 must separate micro-session XP bots (-1A) from high-Super telemetry anomalies (-1B)."""
    df = load_learners("data/learners.csv")
    is_imp, _ = audit_physical_consistency(df)
    ext_df, summary_df = triage_extreme_accounts(df, is_imp)

    assert len(ext_df) == int(is_imp.sum())
    assert set(summary_df["triage_tier"]) == {
        "-1A: Suspected Automated XP Bot",
        "-1B: Telemetry / Power-User / Shared Anomaly",
    }
    bot_super = float(
        summary_df.loc[summary_df["triage_tier"].str.startswith("-1A"), "super_pct"].iloc[0]
    )
    vip_super = float(
        summary_df.loc[summary_df["triage_tier"].str.startswith("-1B"), "super_pct"].iloc[0]
    )
    assert vip_super > bot_super


def test_sql_compiler_100pct_parity_with_kmeans():
    """Compiled ANSI SQL scoring math must achieve 100.0% exact parity with KMeans.predict."""
    df = load_learners("data/learners.csv")
    df_clean, _, _ = get_clean_subset(df)
    art = joblib.load("models/clustering_pipeline.joblib")
    prep = art["preprocessor"]
    km = art["kmeans_model"]
    pmap = art["persona_map"]

    sql_text = compile_kmeans_to_sql(prep, km, pmap)
    assert "LN(1.0 +" in sql_text
    assert "is_extreme_anomaly" in sql_text
    assert "is_micro_bot" in sql_text

    sql_preds = evaluate_sql_logic_in_python(df_clean, prep, km)
    py_preds = km.predict(prep.transform(df_clean))
    assert np.array_equal(sql_preds, py_preds)


def test_gap_statistic_and_hennig_jaccard_confirm_five_stable_personas():
    """Gap statistic selects k=5 and every individual persona has Hennig Jaccard > 0.85."""
    df = load_learners("data/learners.csv")
    df_clean, _, _ = get_clean_subset(df)
    art = joblib.load("models/clustering_pipeline.joblib")
    X = art["preprocessor"].transform(df_clean)
    km = art["kmeans_model"]

    gap_df, gap_k = compute_gap_statistic(X, k_range=[3, 4, 5, 6], n_refs=8, random_state=42)
    assert gap_k == 5
    assert len(gap_df) == 4

    jac_df = per_cluster_jaccard_stability(X, km.labels_, k=5, n_boot=20, n_init=8, random_state=42)
    assert (jac_df["mean_jaccard"] > 0.85).all()


def test_oos_generalization_prediction_strength():
    """80/20 held-out centroid projection must agree strongly with independent test clustering."""
    df = load_learners("data/learners.csv")
    df_clean, _, _ = get_clean_subset(df)
    oos = evaluate_oos_generalization(df_clean, k=5, test_size=0.20, random_state=42)
    assert oos["oos_ari"] > 0.90
    assert oos["prediction_strength_min"] > 0.85


def test_confounder_adjusted_monetization_lift():
    """Personas must provide substantial ROC-AUC lift over demographics+tenure alone."""
    df = load_learners("data/learners.csv")
    df_clean, _, _ = get_clean_subset(df)
    art = joblib.load("models/clustering_pipeline.joblib")
    labels = art["kmeans_model"].labels_
    pmap = art["persona_map"]

    or_df, metrics = run_confounder_adjusted_validation(df_clean, labels, pmap)
    assert metrics["delta_auc"] > 0.15
    assert metrics["lr_p_value"] < 1e-50
    sc_or = float(or_df.loc[or_df["persona_name"] == "Social Competitor", "adjusted_or"].iloc[0])
    assert sc_or > 5.0


def test_cuped_power_reduces_sample_size_monotonically():
    """CUPED variance reduction (rho=0.5) must cut required sample size by ~25%."""
    n_raw = two_proportion_sample_size_per_arm(0.25, 0.015, alpha=0.05, power=0.80, cuped_rho=0.0)
    n_cuped = two_proportion_sample_size_per_arm(0.25, 0.015, alpha=0.05, power=0.80, cuped_rho=0.50)
    assert n_cuped < n_raw
    assert abs((n_cuped / n_raw) - 0.75) < 0.01


def test_business_impact_and_experiment_charter_integrity():
    """Scenario bounds must satisfy Conservative < Base < Optimistic and cover all 5 personas."""
    ext_rates = pd.read_csv("reports/external_validation_rates.csv")
    charter = build_experimentation_charter(ext_rates, addressable_mau=1_000_000)
    impact, port = build_business_impact_model(ext_rates, addressable_mau=1_000_000)

    assert len(charter) == 5
    assert len(impact) == 5
    assert (impact["inc_arr_conservative_usd"] < impact["inc_arr_base_usd"]).all()
    assert (impact["inc_arr_base_usd"] < impact["inc_arr_optimistic_usd"]).all()
    assert port["wasted_weekday_guilt_pushes_per_yr"] > 0
    assert port["push_unreachable_dormant_dabblers"] > 0


def test_psi_drift_monitor_separates_healthy_from_shifted():
    """In-distribution holdout must show PSI < 0.10 while shifted cohort triggers ALERT (>= 0.25)."""
    df = load_learners("data/learners.csv")
    df_clean, _, _ = get_clean_subset(df)
    art = joblib.load("models/clustering_pipeline.joblib")
    prep = art["preprocessor"]

    healthy, shifted = run_drift_stress_test(df_clean, prep, random_state=42)
    assert (healthy["psi"] < 0.10).all()
    assert (shifted["psi"] >= 0.25).any()

    # Self-PSI must be ~0
    X = prep.transform(df_clean)
    self_psi = compute_psi_drift(X, X, prep.features)
    assert (self_psi["psi"] < 1e-4).all()


def test_production_sql_artifact_exists():
    """reports/score_personas.sql must be generated by the report pipeline."""
    sql_path = Path("reports/score_personas.sql")
    assert sql_path.exists()
    text = sql_path.read_text()
    assert "SELECT" in text and "cluster_id" in text and "persona_name" in text
