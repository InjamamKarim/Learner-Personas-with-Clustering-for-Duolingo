"""End-to-end orchestration for profiling, statistical validation, and report figures."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.clustering import (
    fit_alternative_models,
    fit_surrogate_explainer,
    run_full_pipeline,
)
from src.preprocessing import (
    CLUSTERING_FEATURES,
    LOG_TRANSFORM_FEATURES,
    ClusteringPreprocessor,
    get_clean_subset,
    load_learners,
)
from src.profiling import (
    assign_personas,
    compute_cluster_profiles,
    run_external_validation,
    run_hypothesis_tests,
)
from src.visualize import (
    plot_ablation_results,
    plot_bootstrap_stability,
    plot_correlation_heatmaps,
    plot_external_validation,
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
        "optimal_k": optimal_k,
        "kmeans_model": km_final,
        "alt_models": alt_models,
        "stability": stability,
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
    """Run Phase 6–7 statistical profiling, hypothesis testing, and save all figures."""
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
    optimal_k = int(results["optimal_k"])
    km_final = results["kmeans_model"]
    alt_models = results["alt_models"]
    stability = results["stability"]
    ablation_df = results["ablation_df"]
    surrogate = results["surrogate"]

    labels_clean = km_final.labels_

    # Phase 6: Profiles, effect sizes, one-vs-rest FDR, persona names & actions
    profiles_df = compute_cluster_profiles(df_clean, labels_clean)
    persona_map, persona_cards_df = assign_personas(profiles_df)

    centroids_orig = prep.inverse_transform_centroids(km_final.cluster_centers_)
    centroids_orig.insert(0, "cluster", range(optimal_k))
    centroids_orig.insert(1, "persona_name", centroids_orig["cluster"].map(persona_map))

    # Phase 7: Omnibus hypothesis tests, post-hoc Dunn/Tukey, BH FDR (q=0.10), external validation
    omnibus_df, posthoc_df = run_hypothesis_tests(df_clean, labels_clean, q=0.10)
    ext_tests_df, ext_rates_df = run_external_validation(
        df_clean, labels_clean, persona_map=persona_map, q=0.10
    )

    profiles_df.to_csv(rep_path / "cluster_profiles_detailed.csv", index=False)
    persona_cards_df.to_csv(rep_path / "persona_cards.csv", index=False)
    omnibus_df.to_csv(rep_path / "omnibus_hypothesis_tests.csv", index=False)
    posthoc_df.to_csv(rep_path / "posthoc_pairwise_tests.csv", index=False)
    ext_tests_df.to_csv(rep_path / "external_validation_tests.csv", index=False)
    ext_rates_df.to_csv(rep_path / "external_validation_rates.csv", index=False)
    centroids_orig.to_csv(rep_path / "cluster_centroids_original.csv", index=False)

    if model_path.exists():
        art = joblib.load(model_path)
        art["persona_map"] = persona_map
        art["persona_cards"] = persona_cards_df
        art["centroids_original"] = centroids_orig
        joblib.dump(art, model_path)

    with open(rep_path / "persona_map.json", "w") as f:
        json.dump({str(k): v for k, v in persona_map.items()}, f, indent=2)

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

    return {
        "persona_map": persona_map,
        "persona_cards": persona_cards_df,
        "profiles": profiles_df,
        "omnibus_tests": omnibus_df,
        "posthoc_tests": posthoc_df,
        "external_tests": ext_tests_df,
        "external_rates": ext_rates_df,
        "top6_radar": top6_radar,
    }


if __name__ == "__main__":
    use_cached = os.environ.get("USE_CACHED_CLUSTERING", "0") == "1"
    out = run_profiling_and_figures(use_cached=use_cached)
    print("\n=== PERSONA CARDS ===")
    print(out["persona_cards"][["cluster", "persona_name", "n", "pct", "product_lever"]].to_string(index=False))
