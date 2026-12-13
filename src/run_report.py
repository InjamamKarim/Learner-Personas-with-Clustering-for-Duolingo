"""End-to-end orchestration for profiling, statistical validation, business ROI, MLOps, and figures."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.business import (
    build_business_impact_model,
    build_experimentation_charter,
)
from src.clustering import (
    compute_gap_statistic,
    compute_soft_membership_and_transitions,
    fit_alternative_models,
    fit_surrogate_explainer,
    per_cluster_jaccard_stability,
    run_full_pipeline,
)
from src.preprocessing import (
    CLUSTERING_FEATURES,
    LOG_TRANSFORM_FEATURES,
    ClusteringPreprocessor,
    get_clean_subset,
    load_learners,
)
from src.production import (
    benchmark_inference_performance,
    compile_kmeans_to_sql,
    evaluate_cost_effective_tiers,
    run_drift_stress_test,
)
from src.profiling import (
    assign_personas,
    compute_cluster_profiles,
    run_confounder_adjusted_validation,
    run_external_validation,
    run_hypothesis_tests,
)
from src.visualize import (
    plot_ablation_results,
    plot_bootstrap_stability,
    plot_confounder_adjusted_monetization,
    plot_correlation_heatmaps,
    plot_executive_roi_and_lifecycle,
    plot_external_validation,
    plot_gap_and_jaccard,
    plot_gmm_comparison,
    plot_k_selection_panel,
    plot_linear_vs_log_distributions,
    plot_pca_scree,
    plot_persona_effects_and_radar,
    plot_shap_summary,
)


def _load_cached_results(
    reports_dir: Path,
    model_path: Path,
    data_path: Path,
    clusters_path: Path,
) -> dict[str, Any]:
    """Rehydrate full pipeline results from saved joblib + report artifacts."""
    df_raw = load_learners(data_path)
    df_clean, is_impossible, _ = get_clean_subset(df_raw)
    artifact = joblib.load(model_path)
    prep: ClusteringPreprocessor = artifact["preprocessor"]
    X_clean = prep.transform(df_clean)
    optimal_k = int(artifact["optimal_k"])
    km_final = artifact["kmeans_model"]

    with open(reports_dir / "clustering_summary.json") as f:
        summary = json.load(f)

    k_metrics = pd.read_csv(reports_dir / "k_selection_metrics.csv")
    ablation_df = pd.read_csv(reports_dir / "ablation_results.csv")
    alt_models = fit_alternative_models(X_clean, k=optimal_k, random_state=42)
    surrogate = fit_surrogate_explainer(
        df_clean=df_clean,
        preprocessor=prep,
        labels_clean=km_final.labels_,
        random_state=42,
    )

    imp_path = reports_dir / "surrogate_importance.csv"
    if imp_path.exists() and surrogate["shap_data"] is None:
        surrogate["importance_df"] = pd.read_csv(imp_path)

    gap_path = reports_dir / "gap_statistic.csv"
    if gap_path.exists():
        gap_df = pd.read_csv(gap_path)
        gap_opt = int(summary.get("gap_statistic_optimal_k", optimal_k))
    else:
        gap_df, gap_opt = compute_gap_statistic(X_clean, k_range=range(2, 10), n_refs=15, random_state=42)

    jac_path = reports_dir / "per_cluster_jaccard.csv"
    if jac_path.exists():
        jaccard_df = pd.read_csv(jac_path)
    else:
        jaccard_df = per_cluster_jaccard_stability(X_clean, km_final.labels_, k=optimal_k, n_boot=100, random_state=42)

    corr_path = reports_dir / "transition_corridors.csv"
    if corr_path.exists():
        corridors_df = pd.read_csv(corr_path)
    else:
        _, _, corridors_df = compute_soft_membership_and_transitions(X_clean, km_final, alt_models["gmm_diag"])

    aris_path = reports_dir / "bootstrap_pairwise_aris.npy"
    pairwise_aris = (
        np.load(aris_path)
        if aris_path.exists()
        else np.array([summary["bootstrap_ari_mean"]])
    )
    stability = {
        "pairwise_aris": pairwise_aris,
        "mean_ari": summary["bootstrap_ari_mean"],
        "ci_low_95": summary["bootstrap_ari_ci_low"],
        "ci_high_95": summary["bootstrap_ari_ci_high"],
        "random_baseline_mean_ari": summary["random_baseline_ari_mean"],
    }
    return {
        "df_raw": df_raw,
        "df_clean": df_clean,
        "is_impossible": is_impossible,
        "preprocessor": prep,
        "X_clean": X_clean,
        "k_metrics": k_metrics,
        "gap_df": gap_df,
        "gap_optimal_k": gap_opt,
        "optimal_k": optimal_k,
        "kmeans_model": km_final,
        "alt_models": alt_models,
        "stability": stability,
        "jaccard_df": jaccard_df,
        "corridors_df": corridors_df,
        "ablation_df": ablation_df,
        "surrogate": surrogate,
        "clusters_df": pd.read_csv(clusters_path),
        "summary": summary,
    }


def run_profiling_and_figures(
    results: dict[str, Any] | None = None,
    reports_dir: str | Path = "reports",
    figures_dir: str | Path = "reports/figures",
    use_cached: bool = False,
) -> dict[str, Any]:
    """Run statistical profiling, confounder-adjusted tests, business ROI, MLOps, and all 13 figures."""
    rep_path = Path(reports_dir)
    fig_path = Path(figures_dir)
    rep_path.mkdir(parents=True, exist_ok=True)
    fig_path.mkdir(parents=True, exist_ok=True)

    model_path = Path("models/clustering_pipeline.joblib")
    clusters_path = Path("clusters.csv")
    data_path = Path("data/learners.csv")

    if results is None:
        if (
            use_cached
            and model_path.exists()
            and clusters_path.exists()
            and (rep_path / "clustering_summary.json").exists()
        ):
            results = _load_cached_results(rep_path, model_path, data_path, clusters_path)
        else:
            results = run_full_pipeline(reports_dir=rep_path)

    df_clean = results["df_clean"]
    prep: ClusteringPreprocessor = results["preprocessor"]
    k_metrics = results["k_metrics"]
    gap_df = results["gap_df"]
    gap_optimal_k = int(results["gap_optimal_k"])
    optimal_k = int(results["optimal_k"])
    km_final = results["kmeans_model"]
    alt_models = results["alt_models"]
    stability = results["stability"]
    jaccard_df = results["jaccard_df"]
    corridors_df = results["corridors_df"]
    ablation_df = results["ablation_df"]
    surrogate = results["surrogate"]

    labels_clean = km_final.labels_

    # Phase 6: Consistent IterativeImputer profiling, effect sizes (d + rank-biserial), global BH-FDR
    profiles_df = compute_cluster_profiles(df_clean, labels_clean, preprocessor=prep)
    persona_map, persona_cards_df = assign_personas(profiles_df)

    centroids_orig = prep.inverse_transform_centroids(km_final.cluster_centers_)
    centroids_orig.insert(0, "cluster", range(optimal_k))
    centroids_orig.insert(1, "persona_name", centroids_orig["cluster"].map(persona_map))

    # Attach human-readable persona names to Jaccard and corridor tables
    jaccard_named = jaccard_df.copy()
    if "persona_name" not in jaccard_named.columns:
        jaccard_named.insert(1, "persona_name", jaccard_named["cluster"].map(persona_map))

    corridors_named = corridors_df.copy()
    if len(corridors_named) > 0 and "pair_name" not in corridors_named.columns:
        corridors_named.insert(
            0,
            "pair_name",
            corridors_named.apply(
                lambda r: f"{persona_map.get(int(r['pair_lo']), r['pair_lo'])} <-> {persona_map.get(int(r['pair_hi']), r['pair_hi'])}",
                axis=1,
            ),
        )

    # Phase 7: Omnibus tests, Dunn/Tukey post-hoc, external validation (incl. tenure), & confounder-adjusted ORs
    omnibus_df, posthoc_df = run_hypothesis_tests(df_clean, labels_clean, q=0.10, preprocessor=prep)
    ext_tests_df, ext_rates_df = run_external_validation(
        df_clean, labels_clean, persona_map=persona_map, q=0.10
    )
    or_df, or_metrics = run_confounder_adjusted_validation(
        df_clean, labels_clean, persona_map=persona_map
    )

    # Phase 8: Powered A/B Experimentation Charter (CUPED + FWER) & Executive Business Impact Model
    charter_df = build_experimentation_charter(ext_rates_df, addressable_mau=1_000_000)
    impact_df, portfolio_summary = build_business_impact_model(
        ext_rates_df, addressable_mau=1_000_000, super_annual_net_arpu_usd=60.0
    )

    # Phase 9: Cost-Effective Production MLOps — SQL Compiler, Tier Comparison, Latency & PSI Drift
    tiers_df = evaluate_cost_effective_tiers(df_clean, prep, km_final, model_path=model_path)
    median_asm = float(df_clean["avg_session_minutes"].median())
    sql_script = compile_kmeans_to_sql(
        prep, km_final, persona_map=persona_map, median_session_minutes_fallback=median_asm
    )
    bench_metrics = benchmark_inference_performance(df_clean, prep, km_final, model_path=model_path)
    drift_healthy_df, drift_shifted_df = run_drift_stress_test(df_clean, prep)

    # Save all reports
    profiles_df.to_csv(rep_path / "cluster_profiles_detailed.csv", index=False)
    persona_cards_df.to_csv(rep_path / "persona_cards.csv", index=False)
    omnibus_df.to_csv(rep_path / "omnibus_hypothesis_tests.csv", index=False)
    posthoc_df.to_csv(rep_path / "posthoc_pairwise_tests.csv", index=False)
    ext_tests_df.to_csv(rep_path / "external_validation_tests.csv", index=False)
    ext_rates_df.to_csv(rep_path / "external_validation_rates.csv", index=False)
    or_df.to_csv(rep_path / "confounder_adjusted_odds_ratios.csv", index=False)
    centroids_orig.to_csv(rep_path / "cluster_centroids_original.csv", index=False)
    jaccard_named.to_csv(rep_path / "per_cluster_jaccard.csv", index=False)
    corridors_named.to_csv(rep_path / "transition_corridors.csv", index=False)
    charter_df.to_csv(rep_path / "experimentation_charter.csv", index=False)
    impact_df.to_csv(rep_path / "business_impact_scenarios.csv", index=False)
    tiers_df.to_csv(rep_path / "production_tier_comparison.csv", index=False)
    drift_healthy_df.to_csv(rep_path / "drift_healthy_check.csv", index=False)
    drift_shifted_df.to_csv(rep_path / "drift_stress_test.csv", index=False)

    with open(rep_path / "score_personas.sql", "w") as f:
        f.write(sql_script)

    with open(rep_path / "confounder_validation_metrics.json", "w") as f:
        json.dump(or_metrics, f, indent=2)

    with open(rep_path / "business_portfolio_summary.json", "w") as f:
        json.dump(portfolio_summary, f, indent=2)

    with open(rep_path / "production_benchmark.json", "w") as f:
        json.dump(bench_metrics, f, indent=2)

    if model_path.exists():
        art = joblib.load(model_path)
        art["persona_map"] = persona_map
        art["persona_cards"] = persona_cards_df
        art["centroids_original"] = centroids_orig
        art["gmm_diag_model"] = alt_models["gmm_diag"]
        joblib.dump(art, model_path)

    with open(rep_path / "persona_map.json", "w") as f:
        json.dump({str(k): v for k, v in persona_map.items()}, f, indent=2)

    # Generate all 13 publication-grade figures
    eng_clean = prep._prepare_imputed_engineered(df_clean, fit_imputer=False)
    X_unscaled_df = prep.transform_to_unscaled_frame(df_clean)
    plot_linear_vs_log_distributions(
        eng_clean,
        cols=LOG_TRANSFORM_FEATURES,
        out_path=fig_path / "01_linear_vs_log_distributions.png",
    )
    plot_correlation_heatmaps(
        X_unscaled_df,
        out_path=fig_path / "02_correlation_heatmaps.png",
    )
    plot_pca_scree(
        alt_models["pca_info"]["explained_variance_ratio"],
        alt_models["pca_info"]["n_components_threshold"],
        out_path=fig_path / "03_pca_scree_variance.png",
    )
    plot_k_selection_panel(
        k_metrics,
        chosen_k=optimal_k,
        out_path=fig_path / "04_k_selection_metrics.png",
    )
    plot_gmm_comparison(
        k_metrics,
        alt_models["gmm_diag_max_proba"],
        chosen_k=optimal_k,
        out_path=fig_path / "05_gmm_comparison.png",
    )
    if len(stability["pairwise_aris"]) > 10:
        plot_bootstrap_stability(
            stability["pairwise_aris"],
            stability["random_baseline_mean_ari"],
            stability["ci_low_95"],
            stability["ci_high_95"],
            out_path=fig_path / "06_bootstrap_stability.png",
        )
    plot_ablation_results(
        ablation_df,
        out_path=fig_path / "07_ablation_study.png",
    )
    plot_shap_summary(
        surrogate,
        out_path=fig_path / "08_surrogate_shap_importance.png",
    )

    top6_radar = [
        f
        for f in profiles_df[profiles_df["feature"].isin(CLUSTERING_FEATURES)]
        .groupby("feature")["abs_effect_size_d"]
        .max()
        .sort_values(ascending=False)
        .head(6)
        .index.tolist()
    ]
    plot_persona_effects_and_radar(
        profiles_df,
        persona_map=persona_map,
        centroids_orig=centroids_orig,
        top_features=top6_radar,
        out_path=fig_path / "09_persona_effects_and_radar.png",
    )
    plot_external_validation(
        ext_rates_df,
        out_path=fig_path / "10_external_validation.png",
    )
    plot_gap_and_jaccard(
        gap_df,
        gap_optimal_k=gap_optimal_k,
        jaccard_df=jaccard_named,
        persona_map=persona_map,
        out_path=fig_path / "11_gap_and_jaccard_validation.png",
    )
    plot_confounder_adjusted_monetization(
        or_df,
        or_metrics=or_metrics,
        ext_rates_df=ext_rates_df,
        out_path=fig_path / "12_confounder_adjusted_monetization.png",
    )
    plot_executive_roi_and_lifecycle(
        impact_df,
        corridors_df=corridors_named,
        persona_map=persona_map,
        out_path=fig_path / "13_executive_roi_and_lifecycle.png",
    )

    return {
        "persona_map": persona_map,
        "persona_cards": persona_cards_df,
        "profiles": profiles_df,
        "omnibus_tests": omnibus_df,
        "posthoc_tests": posthoc_df,
        "external_tests": ext_tests_df,
        "external_rates": ext_rates_df,
        "odds_ratios": or_df,
        "odds_ratio_metrics": or_metrics,
        "experimentation_charter": charter_df,
        "business_impact": impact_df,
        "portfolio_summary": portfolio_summary,
        "production_tiers": tiers_df,
        "production_benchmark": bench_metrics,
        "top6_radar": top6_radar,
    }


if __name__ == "__main__":
    use_cached = os.environ.get("USE_CACHED_CLUSTERING", "0") == "1"
    out = run_profiling_and_figures(use_cached=use_cached)
    print("\n=== PERSONA CARDS ===")
    print(out["persona_cards"][["cluster", "persona_name", "n", "pct", "product_lever"]].to_string(index=False))
    print("\n=== EXECUTIVE BUSINESS SCENARIOS (PER 1M MAU) ===")
    print(
        out["business_impact"][
            ["priority_rank", "persona_name", "wave", "inc_arr_base_usd", "base_roi_multiple"]
        ].to_string(index=False)
    )
    print("\n=== PRODUCTION DEPLOYMENT TIERS ===")
    print(
        out["production_tiers"][
            ["tier", "fidelity_ari", "infra_cost", "serving_latency_1k_ms"]
        ].to_string(index=False)
    )
