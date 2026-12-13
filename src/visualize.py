"""Static report figures (Matplotlib/Seaborn) and interactive Plotly charts."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

try:
    import plotly.express as px
    import plotly.graph_objects as go
except ImportError:  # Optional when generating static Matplotlib figures only
    px = None  # type: ignore[assignment]
    go = None  # type: ignore[assignment]

# Colorblind-safe palette (Okabe-Ito inspired)
PERSONA_COLORS: dict[str, str] = {
    "Morning Streaker": "#0072B2",
    "Weekend Binger": "#E69F00",
    "Social Competitor": "#009E73",
    "Burst Crammer": "#D55E00",
    "Dormant Dabbler": "#CC79A7",
    "Extreme / Bot-Like Account": "#5A626A",
}

FALLBACK_PALETTE: list[str] = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9"]


def _color_for_persona(name: str, idx: int = 0) -> str:
    return PERSONA_COLORS.get(name, FALLBACK_PALETTE[idx % len(FALLBACK_PALETTE)])


def _apply_clean_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["figure.dpi"] = 150


def plot_linear_vs_log_distributions(
    df: pd.DataFrame,
    cols: Sequence[str],
    out_path: str | Path,
) -> Path:
    """Plot linear-scale vs log1p-scale histograms for right-skewed behavioral counts."""
    _apply_clean_style()
    n_cols = len(cols)
    fig, axes = plt.subplots(n_cols, 2, figsize=(11, 2.7 * n_cols))
    if n_cols == 1:
        axes = np.array([axes])

    for i, col in enumerate(cols):
        s = df[col].dropna().astype(float)
        ax_lin = axes[i, 0]
        ax_log = axes[i, 1]

        ax_lin.hist(s, bins=40, color="#4C78A8", alpha=0.85, edgecolor="white")
        ax_lin.set_title(f"{col} (Linear scale)", fontsize=10, fontweight="bold")
        ax_lin.set_ylabel("Learners")

        ax_log.hist(np.log1p(s), bins=40, color="#009E73", alpha=0.85, edgecolor="white")
        ax_log.set_title(f"log1p({col})", fontsize=10, fontweight="bold")
        ax_log.set_ylabel("Learners")

    fig.suptitle(
        "Behavioral Count Distributions: Raw Right-Skew vs. log1p Transformation",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_correlation_heatmaps(
    df_log: pd.DataFrame,
    out_path: str | Path,
) -> Path:
    """Plot Pearson and Spearman correlation matrices side-by-side."""
    _apply_clean_style()
    pearson = df_log.corr(method="pearson")
    spearman = df_log.corr(method="spearman")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.5))
    mask = np.triu(np.ones_like(pearson, dtype=bool), k=1)

    sns.heatmap(
        pearson,
        mask=mask,
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7.5},
        ax=ax1,
        cbar_kws={"shrink": 0.8},
    )
    ax1.set_title("Pearson Correlation (Cleaned, log1p)", fontsize=11, fontweight="bold")

    sns.heatmap(
        spearman,
        mask=mask,
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7.5},
        ax=ax2,
        cbar_kws={"shrink": 0.8},
    )
    ax2.set_title("Spearman Rank Correlation (Cleaned)", fontsize=11, fontweight="bold")

    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_pca_scree(
    explained_variance_ratio: np.ndarray,
    n_components_threshold: int,
    out_path: str | Path,
) -> Path:
    """Plot PCA scree and cumulative explained variance with 80% threshold marker."""
    _apply_clean_style()
    cum_var = np.cumsum(explained_variance_ratio)
    pcs = np.arange(1, len(explained_variance_ratio) + 1)

    fig, ax1 = plt.subplots(figsize=(9, 4.8))
    ax1.bar(pcs, 100 * explained_variance_ratio, color="#4C78A8", alpha=0.8, label="Individual PC %")
    ax1.set_xlabel("Principal Component")
    ax1.set_ylabel("Individual Variance Explained (%)", color="#4C78A8")
    ax1.set_xticks(pcs)

    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(pcs, 100 * cum_var, color="#D55E00", marker="o", linewidth=2.2, label="Cumulative %")
    ax2.axhline(80, color="#555555", linestyle="--", linewidth=1.2, label="80% Threshold")
    ax2.axvline(
        n_components_threshold,
        color="#009E73",
        linestyle=":",
        linewidth=1.8,
        label=f"{n_components_threshold} PCs ({100 * cum_var[n_components_threshold - 1]:.1f}%)",
    )
    ax2.set_ylabel("Cumulative Variance Explained (%)", color="#D55E00")
    ax2.set_ylim(0, 105)
    ax2.legend(loc="lower right", frameon=True)

    plt.title("PCA Scree & Cumulative Explained Variance", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_k_selection_panel(
    metrics_df: pd.DataFrame,
    chosen_k: int,
    out_path: str | Path,
) -> Path:
    """Plot Inertia, Silhouette, Davies-Bouldin, and Calinski-Harabasz on a 2x2 grid."""
    _apply_clean_style()
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.8), sharex=True)
    panels = [
        ("inertia", "Inertia (WCSS Elbow)", "#0072B2", "Lower = tighter"),
        ("silhouette", "Silhouette Score", "#009E73", "Higher = better separation"),
        ("davies_bouldin", "Davies–Bouldin Index", "#D55E00", "Lower = better"),
        ("calinski_harabasz", "Calinski–Harabasz Index", "#CC79A7", "Higher = better"),
    ]

    for ax, (col, title, color, subtitle) in zip(axes.flat, panels):
        ax.plot(metrics_df["k"], metrics_df[col], marker="o", color=color, linewidth=2.2)
        chosen_val = float(metrics_df.loc[metrics_df["k"] == chosen_k, col].iloc[0])
        ax.axvline(chosen_k, color="#222222", linestyle="--", linewidth=1.4, alpha=0.8)
        ax.scatter([chosen_k], [chosen_val], color="#222222", s=70, zorder=5)
        ax.annotate(
            f"k={chosen_k}",
            xy=(chosen_k, chosen_val),
            xytext=(8, 6),
            textcoords="offset points",
            fontsize=9,
            fontweight="bold",
        )
        ax.set_title(f"{title}\n({subtitle})", fontsize=10.5, fontweight="bold")
        ax.set_xticks(metrics_df["k"])

    axes[1, 0].set_xlabel("Number of Clusters (k)")
    axes[1, 1].set_xlabel("Number of Clusters (k)")
    fig.suptitle(
        f"Internal Validation & Multi-Metric K-Selection (Chosen k = {chosen_k})",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_gmm_comparison(
    metrics_df: pd.DataFrame,
    max_proba_diag: np.ndarray,
    chosen_k: int,
    out_path: str | Path,
) -> Path:
    """Plot GMM BIC curve & K-means ARI agreement + posterior certainty distribution."""
    _apply_clean_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))

    ax1.plot(
        metrics_df["k"],
        metrics_df["gmm_diag_bic"] / 1000.0,
        marker="o",
        color="#0072B2",
        linewidth=2.0,
        label="GMM (Diagonal cov)",
    )
    ax1.plot(
        metrics_df["k"],
        metrics_df["gmm_full_bic"] / 1000.0,
        marker="s",
        color="#E69F00",
        linewidth=2.0,
        linestyle="--",
        label="GMM (Full cov)",
    )
    ax1.axvline(chosen_k, color="#222222", linestyle=":", linewidth=1.5, label=f"Selected k={chosen_k}")
    ax1.set_title("GMM BIC Curve Across k", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Components (k)")
    ax1.set_ylabel("BIC (thousands, lower is better)")
    ax1.set_xticks(metrics_df["k"])
    ax1.legend(frameon=True)

    pct_uncertain = 100.0 * float(np.mean(max_proba_diag < 0.70))
    ax2.hist(max_proba_diag, bins=30, color="#009E73", alpha=0.85, edgecolor="white")
    ax2.axvline(0.70, color="#D55E00", linestyle="--", linewidth=1.8, label=f"Threshold 0.70 ({pct_uncertain:.1f}% below)")
    ax2.set_title(f"GMM (Diag, k={chosen_k}) Max Posterior Certainty", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Max Posterior Probability per Learner")
    ax2.set_ylabel("Learners")
    ax2.legend(frameon=True)

    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_bootstrap_stability(
    pairwise_aris: np.ndarray,
    random_baseline_mean: float,
    ci_low: float,
    ci_high: float,
    out_path: str | Path,
) -> Path:
    """Plot distribution of bootstrap pairwise ARIs vs random-assignment baseline."""
    _apply_clean_style()
    mean_ari = float(np.mean(pairwise_aris))
    fig, ax = plt.subplots(figsize=(9, 4.6))

    ax.hist(pairwise_aris, bins=35, color="#0072B2", alpha=0.82, edgecolor="white", label="Bootstrap pairs")
    ax.axvline(mean_ari, color="#111111", linewidth=2.2, label=f"Mean ARI = {mean_ari:.3f}")
    ax.axvspan(ci_low, ci_high, color="#0072B2", alpha=0.15, label=f"95% CI [{ci_low:.3f}, {ci_high:.3f}]")
    ax.axvline(0.75, color="#009E73", linestyle="--", linewidth=1.6, label="High stability threshold (0.75)")
    ax.axvline(random_baseline_mean, color="#D55E00", linestyle=":", linewidth=2.0, label=f"Random baseline ({random_baseline_mean:.3f})")

    ax.set_title("Bootstrap Resampling Stability (Pairwise Overlapping ARI)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Adjusted Rand Index (ARI)")
    ax.set_ylabel("Bootstrap Pair Count")
    ax.set_xlim(-0.05, 1.03)
    ax.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_ablation_results(ablation_df: pd.DataFrame, out_path: str | Path) -> Path:
    """Plot Silhouette and ARI-vs-Full across feature-group ablations."""
    _apply_clean_style()
    df_p = ablation_df.sort_values("ari_vs_full", ascending=True).reset_index(drop=True)
    y = np.arange(len(df_p))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)

    colors_ari = ["#009E73" if v >= 0.70 else "#D55E00" for v in df_p["ari_vs_full"]]
    ax1.barh(y, df_p["ari_vs_full"], color=colors_ari, alpha=0.88)
    ax1.axvline(0.70, color="#222222", linestyle="--", linewidth=1.3, label="Load-bearing (<0.70)")
    ax1.axvline(0.90, color="#555555", linestyle=":", linewidth=1.3, label="Redundant (>0.90)")
    ax1.set_yticks(y)
    ax1.set_yticklabels(df_p["stage"], fontsize=9.5)
    ax1.set_xlabel("ARI vs. Full Model")
    ax1.set_title("Partition Preservation vs. Full Model", fontsize=11, fontweight="bold")
    ax1.set_xlim(0, 1.08)
    ax1.legend(loc="lower right", frameon=True, fontsize=8.5)
    for idx, val in enumerate(df_p["ari_vs_full"]):
        ax1.text(val + 0.015, idx, f"{val:.3f}", va="center", fontsize=8.5)

    ax2.barh(y, df_p["silhouette"], color="#4C78A8", alpha=0.88)
    ax2.set_xlabel("Silhouette Score")
    ax2.set_title("Cluster Compactness (Silhouette)", fontsize=11, fontweight="bold")
    ax2.set_xlim(0, max(df_p["silhouette"].max() * 1.18, 0.35))
    for idx, val in enumerate(df_p["silhouette"]):
        ax2.text(val + 0.005, idx, f"{val:.3f}", va="center", fontsize=8.5)

    fig.suptitle("Feature-Group Ablation Study", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_shap_summary(surrogate: dict[str, Any], out_path: str | Path) -> Path:
    """Plot surrogate Random Forest SHAP summary (or fallback importance if shap unavailable)."""
    _apply_clean_style()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    acc = surrogate["rf_cv_accuracy"]

    shap_data = surrogate.get("shap_data")
    if shap_data is not None:
        try:
            import shap

            sv = shap_data["values"]
            X_sub = shap_data["X_sample"]
            plt.figure(figsize=(10, 5.4))
            shap.summary_plot(sv, X_sub, plot_type="bar", show=False)
            plt.title(
                f"Surrogate Random Forest Mean |SHAP| Across Personas (CV Acc = {100 * acc:.1f}%)",
                fontsize=11.5,
                fontweight="bold",
            )
            plt.tight_layout()
            plt.savefig(out, bbox_inches="tight", dpi=150)
            plt.close("all")
            return out
        except Exception:
            pass

    imp_df = surrogate["importance_df"].sort_values("mean_abs_shap", ascending=True)
    fig, ax = plt.subplots(figsize=(9.5, 5.2))

    y = np.arange(len(imp_df))
    ax.barh(y, imp_df["mean_abs_shap"], color="#0072B2", alpha=0.88)
    ax.set_yticks(y)
    ax.set_yticklabels(imp_df["feature"], fontsize=9.5)
    ax.set_xlabel("Mean |SHAP Value| Across Personas (Surrogate RF)")
    ax.set_title(
        f"Surrogate Classifier Feature Importance (5-Fold CV Accuracy = {100 * acc:.1f}%)",
        fontsize=11.5,
        fontweight="bold",
    )
    for idx, val in enumerate(imp_df["mean_abs_shap"]):
        ax.text(val + imp_df["mean_abs_shap"].max() * 0.015, idx, f"{val:.3f}", va="center", fontsize=8.5)
    ax.set_xlim(0, imp_df["mean_abs_shap"].max() * 1.15)

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_persona_effects_and_radar(
    profiles_df: pd.DataFrame,
    persona_map: dict[int, str],
    centroids_orig: pd.DataFrame,
    top_features: Sequence[str],
    out_path: str | Path,
) -> Path:
    """Plot effect-size (Cohen's d vs overall) heatmap and normalized persona radar."""
    _apply_clean_style()
    prof = profiles_df.copy()
    prof["persona"] = prof["cluster"].map(persona_map)
    piv = prof.pivot(index="feature", columns="persona", values="effect_size_d")
    order = piv.abs().max(axis=1).sort_values(ascending=False).index
    piv = piv.loc[order]

    fig = plt.figure(figsize=(15.5, 6.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.2, 1.05], wspace=0.38)

    ax1 = fig.add_subplot(gs[0, 0])
    sns.heatmap(
        piv,
        cmap="RdBu_r",
        center=0,
        vmin=-1.6,
        vmax=1.6,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 8.5},
        ax=ax1,
        cbar_kws={"label": "Effect Size d vs. Overall Mean"},
    )
    ax1.set_title("Distinguishing Effect Sizes (d) per Persona", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("")
    ax1.set_ylabel("")

    ax2 = fig.add_subplot(gs[0, 1], polar=True)
    feats = [f for f in top_features if f in centroids_orig.columns]
    cent = centroids_orig.set_index("cluster")[feats].copy()
    # Min-max normalize across centroids for radar comparability
    denom = (cent.max(axis=0) - cent.min(axis=0)).replace(0, 1.0)
    cent_norm = (cent - cent.min(axis=0)) / denom

    angles = np.linspace(0, 2 * np.pi, len(feats), endpoint=False).tolist()
    angles += angles[:1]

    for idx, (cid, row) in enumerate(cent_norm.iterrows()):
        pname = persona_map.get(int(cid), f"Cluster {cid}")
        vals = row.tolist() + row.tolist()[:1]
        color = _color_for_persona(pname, idx)
        ax2.plot(angles, vals, linewidth=2.0, color=color, label=pname)
        ax2.fill(angles, vals, color=color, alpha=0.08)

    ax2.set_xticks(angles[:-1])
    ax2.set_xticklabels(feats, fontsize=8.5)
    ax2.tick_params(axis="x", pad=16)
    ax2.set_ylim(0, 1.05)
    ax2.set_title("Normalized Centroid Radar (Top Distinguishing Behaviors)", fontsize=11, fontweight="bold", pad=22)
    ax2.legend(loc="upper right", bbox_to_anchor=(1.42, 1.15), fontsize=8.5, frameon=True)

    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_external_validation(summary_rates: pd.DataFrame, out_path: str | Path) -> Path:
    """Plot held-out subscription (Super %), dormancy %, and notification opt-in % by persona."""
    _apply_clean_style()
    df_s = summary_rates.sort_values("super_pct", ascending=False).reset_index(drop=True)
    x = np.arange(len(df_s))

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    metrics = [
        ("super_pct", "Super Subscription Rate (%)\n(Held-out outcome)", "#0072B2"),
        ("dormant_pct", "Dormancy Rate (>14d inactive, %)\n(Churn proxy)", "#D55E00"),
        ("notifications_yes_pct", "Notifications Opt-In (%)\n(Channel reachability)", "#009E73"),
    ]
    for ax, (col, title, color) in zip(axes, metrics):
        ax.bar(x, df_s[col], color=color, alpha=0.86)
        ax.set_xticks(x)
        ax.set_xticklabels(df_s["persona_name"], rotation=24, ha="right", fontsize=8.8)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_ylim(0, max(df_s[col].max() * 1.22, 10))
        for xi, val in enumerate(df_s[col]):
            ax.text(xi, val + 1.0, f"{val:.1f}%", ha="center", fontsize=8.5)

    fig.suptitle(
        "External Outcome Validation Across Personas (Variables Excluded from Clustering)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_gap_and_jaccard(
    gap_df: pd.DataFrame,
    gap_optimal_k: int,
    jaccard_df: pd.DataFrame,
    persona_map: dict[int, str],
    out_path: str | Path,
) -> Path:
    """Plot Tibshirani Gap Statistic (with 1-SE error bars) and Hennig Per-Cluster Jaccard Stability."""
    _apply_clean_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))

    # Left: Gap Statistic with 1-SE bars
    ax1.errorbar(
        gap_df["k"],
        gap_df["gap"],
        yerr=gap_df["s_k"],
        fmt="-o",
        color="#0072B2",
        ecolor="#4C78A8",
        elinewidth=1.8,
        capsize=4,
        linewidth=2.2,
        label="Gap(k) ± s_k (SVD-aligned null)",
    )
    opt_gap = float(gap_df.loc[gap_df["k"] == gap_optimal_k, "gap"].iloc[0])
    ax1.axvline(gap_optimal_k, color="#D55E00", linestyle="--", linewidth=1.6, label=f"1-SE Optimal k = {gap_optimal_k}")
    ax1.scatter([gap_optimal_k], [opt_gap], color="#D55E00", s=90, zorder=5)
    ax1.annotate(
        f"k={gap_optimal_k}\nGap={opt_gap:.3f}",
        xy=(gap_optimal_k, opt_gap),
        xytext=(10, -24),
        textcoords="offset points",
        fontsize=9,
        fontweight="bold",
        color="#D55E00",
    )
    ax1.set_title("Formal Gap Statistic (Tibshirani et al., 2001)", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Number of Clusters (k)")
    ax1.set_ylabel("Gap Statistic (higher = stronger structure)")
    ax1.set_xticks(gap_df["k"])
    ax1.legend(loc="lower right", frameon=True, fontsize=8.5)

    # Right: Hennig Per-Cluster Bootstrap Jaccard Stability
    jdf = jaccard_df.copy()
    jdf["persona"] = jdf["cluster"].map(persona_map)
    jdf = jdf.sort_values("mean_jaccard", ascending=True).reset_index(drop=True)
    y = np.arange(len(jdf))
    colors = [_color_for_persona(p, i) for i, p in enumerate(jdf["persona"])]

    ax2.barh(y, jdf["mean_jaccard"], color=colors, alpha=0.88, height=0.58)
    xerr_low = np.maximum(0, jdf["mean_jaccard"] - jdf["ci_low_95"])
    xerr_hi = np.maximum(0, jdf["ci_high_95"] - jdf["mean_jaccard"])
    ax2.errorbar(
        jdf["mean_jaccard"],
        y,
        xerr=[xerr_low, xerr_hi],
        fmt="none",
        ecolor="#222222",
        elinewidth=1.6,
        capsize=4,
    )
    ax2.axvline(0.85, color="#009E73", linestyle="--", linewidth=1.6, label="Hennig 'Highly Stable' (0.85)")
    ax2.set_yticks(y)
    ax2.set_yticklabels(jdf["persona"], fontsize=9.5)
    ax2.set_xlim(0.75, 1.035)
    ax2.set_xlabel("Bootstrap Mean Jaccard Similarity [95% CI]")
    ax2.set_title("Per-Persona Cluster Stability (Hennig, 2007)", fontsize=11.5, fontweight="bold")
    for idx, row in jdf.iterrows():
        ax2.text(
            min(row["ci_high_95"] + 0.005, 1.005),
            idx,
            f"{row['mean_jaccard']:.3f}",
            va="center",
            fontsize=8.5,
            fontweight="bold",
        )
    ax2.legend(loc="lower left", frameon=True, fontsize=8.5)

    fig.suptitle(
        "Mathematical Confidence: Formal k-Selection & Individual Persona Stability",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_confounder_adjusted_monetization(
    or_df: pd.DataFrame,
    or_metrics: dict[str, float],
    ext_rates_df: pd.DataFrame,
    out_path: str | Path,
) -> Path:
    """Plot tenure/demographic-adjusted Odds Ratios for Super subscription + ROC-AUC lift."""
    _apply_clean_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left: Forest plot of Adjusted Odds Ratios
    odf = or_df.sort_values("adjusted_or", ascending=True).reset_index(drop=True)
    y = np.arange(len(odf))
    colors = [_color_for_persona(p, i) for i, p in enumerate(odf["persona_name"])]

    ax1.axvline(1.0, color="#444444", linestyle="--", linewidth=1.3, label="Reference (Dormant Dabbler = 1.0x)")
    for idx, row in odf.iterrows():
        c = colors[idx]
        ax1.plot([row["ci_low_95"], row["ci_high_95"]], [idx, idx], color=c, linewidth=2.6)
        ax1.scatter([row["adjusted_or"]], [idx], color=c, s=85, zorder=5)
        lbl = "1.00x (ref)" if row["is_reference"] else f"{row['adjusted_or']:.2f}x [{row['ci_low_95']:.2f}, {row['ci_high_95']:.2f}]"
        ax1.text(row["ci_high_95"] * 1.08, idx, lbl, va="center", fontsize=8.8, fontweight="bold")

    ax1.set_xscale("log")
    ax1.set_yticks(y)
    ax1.set_yticklabels(odf["persona_name"], fontsize=9.8)
    ax1.set_xlim(0.65, max(odf["ci_high_95"].max() * 3.2, 18.0))
    ax1.set_xlabel("Adjusted Odds Ratio for Super Subscription (log scale, 95% CI)")
    ax1.set_title("Monetization Odds Controlled for Tenure, Country, Platform & Push", fontsize=10.8, fontweight="bold")
    ax1.legend(loc="lower right", frameon=True, fontsize=8.5)

    # Right: ROC-AUC comparison & Monetization Paradox annotation
    auc_base = or_metrics["baseline_auc_demographics_tenure"]
    auc_full = or_metrics["full_auc_with_personas"]
    delta_auc = or_metrics["delta_auc"]
    bars = ax2.bar(
        ["Demographics +\nTenure + Push Only", "+ Behavioral\nLearner Personas"],
        [auc_base, auc_full],
        color=["#9AA5B1", "#0072B2"],
        width=0.52,
        alpha=0.92,
    )
    ax2.axhline(0.50, color="#888888", linestyle=":", linewidth=1.2, label="Random Guessing (0.50)")
    ax2.set_ylim(0.45, 0.85)
    ax2.set_ylabel("ROC-AUC Predicting Held-Out Super Subscription")
    ax2.set_title(f"Independent Predictive Lift (+{delta_auc:.3f} ROC-AUC)", fontsize=10.8, fontweight="bold")
    for b, val in zip(bars, [auc_base, auc_full]):
        ax2.text(
            b.get_x() + b.get_width() / 2.0,
            val + 0.012,
            f"{val:.3f}",
            ha="center",
            fontsize=11,
            fontweight="bold",
        )
    ax2.annotate(
        "The Monetization Paradox:\nWeekend Bingers (44m/sess) &\nBurst Crammers (233 lessons)\nconvert at ~1.1x (same as Dormant).\nHabit & social stakes drive Super.",
        xy=(0.04, 0.72),
        xycoords="axes fraction",
        ha="left",
        va="center",
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#F4F7FA", edgecolor="#CBD5E1"),
    )

    fig.suptitle(
        "Confounder-Adjusted External Validation: Why Habits Outpredict Demographics",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_executive_roi_and_lifecycle(
    impact_df: pd.DataFrame,
    corridors_df: pd.DataFrame,
    persona_map: dict[int, str],
    out_path: str | Path,
) -> Path:
    """Plot Executive Scenario ARR Range (per 1M MAU) and Top Lifecycle Transition Corridors."""
    _apply_clean_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left: Range chart of Conservative / Base / Optimistic Incremental ARR per 1M MAU
    idf = impact_df.sort_values("inc_arr_base_usd", ascending=True).reset_index(drop=True)
    y = np.arange(len(idf))
    colors = [_color_for_persona(p, i) for i, p in enumerate(idf["persona_name"])]

    for idx, row in idf.iterrows():
        c = colors[idx]
        cons_k = row["inc_arr_conservative_usd"] / 1000.0
        base_k = row["inc_arr_base_usd"] / 1000.0
        opt_k = row["inc_arr_optimistic_usd"] / 1000.0
        ax1.plot([cons_k, opt_k], [idx, idx], color=c, linewidth=5.5, alpha=0.35, solid_capstyle="round")
        ax1.scatter([cons_k, opt_k], [idx, idx], color=c, s=45, alpha=0.85)
        ax1.scatter([base_k], [idx], color=c, s=110, edgecolor="#111111", linewidth=1.2, zorder=5)
        ax1.text(
            opt_k + 8,
            idx,
            f"${base_k:,.0f}k base\n({row['base_roi_multiple']:.0f}x Yr-1 ROI)",
            va="center",
            fontsize=8.3,
            fontweight="bold",
        )

    ax1.set_yticks(y)
    ax1.set_yticklabels(
        [f"#{int(r['priority_rank'])} {r['persona_name']}\n({r['wave'].split(':')[0]})" for _, r in idf.iterrows()],
        fontsize=8.8,
    )
    ax1.set_xlim(0, max(idf["inc_arr_optimistic_usd"].max() / 1000.0 * 1.48, 400))
    ax1.set_xlabel("Hypothesized Incremental ARR per 1M MAU ($ Thousands, Cons / Base / Opt)")
    ax1.set_title("Scenario-Bounded Annual Value & 90-Day Priority Rank", fontsize=11, fontweight="bold")

    # Right: Top Lifecycle Transition Corridors (borderline learners between personas)
    cdf = corridors_df.head(5).copy()
    if len(cdf) > 0:
        cdf["pair_label"] = cdf.apply(
            lambda r: f"{persona_map.get(int(r['pair_lo']), r['pair_lo'])}\n↔ {persona_map.get(int(r['pair_hi']), r['pair_hi'])}",
            axis=1,
        )
        cdf = cdf.sort_values("borderline_learners", ascending=True).reset_index(drop=True)
        y2 = np.arange(len(cdf))
        bar_cols = ["#009E73" if "Social" in lbl and "Morning" in lbl else "#4C78A8" for lbl in cdf["pair_label"]]
        ax2.barh(y2, cdf["borderline_learners"], color=bar_cols, alpha=0.88, height=0.58)
        ax2.set_yticks(y2)
        ax2.set_yticklabels(cdf["pair_label"], fontsize=8.6)
        ax2.set_xlabel("Borderline Learners in Transition Zone (margin < 0.10)")
        ax2.set_title("Learner Lifecycle Transition Corridors (Soft Boundaries)", fontsize=11, fontweight="bold")
        ax2.set_xlim(0, cdf["borderline_learners"].max() * 1.28)
        for idx, row in cdf.iterrows():
            ax2.text(
                row["borderline_learners"] + 3,
                idx,
                f"n={int(row['borderline_learners'])} ({row['pct_of_borderline']:.1f}%)",
                va="center",
                fontsize=8.5,
                fontweight="bold",
            )

    fig.suptitle(
        "Executive Decision View: Prioritized Experimentation Value & Lifecycle Bridge Opportunities",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Interactive Plotly builders (shared between notebooks and Streamlit app)
# ---------------------------------------------------------------------------


def build_plotly_3d_scatter(
    df_plot: pd.DataFrame,
    selected_persona: str = "All Personas",
) -> go.Figure:
    """Build interactive 3D PCA scatter colored by persona."""
    work = df_plot.copy()
    if selected_persona != "All Personas":
        work = work[work["persona"] == selected_persona]

    color_map = {p: _color_for_persona(p, i) for i, p in enumerate(work["persona"].unique())}
    fig = px.scatter_3d(
        work,
        x="PC1",
        y="PC2",
        z="PC3",
        color="persona",
        color_discrete_map=color_map,
        hover_data={
            "learner_id": True,
            "persona": True,
            "sessions_per_week": ":.1f",
            "avg_session_minutes": ":.1f",
            "longest_streak_days": True,
            "lessons_completed_90d": True,
            "share_sessions_morning": ":.2f",
            "share_sessions_weekend": ":.2f",
            "days_since_last_active": True,
            "PC1": ":.2f",
            "PC2": ":.2f",
            "PC3": ":.2f",
        },
        opacity=0.72,
        height=600,
    )
    fig.update_traces(marker=dict(size=3.2))
    fig.update_layout(
        margin=dict(l=0, r=0, b=0, t=35),
        legend_title_text="Learner Persona",
    )
    return fig


def build_plotly_radar(
    centroids_orig: pd.DataFrame,
    persona_map: dict[int, str],
    features: Sequence[str],
) -> go.Figure:
    """Build normalized [0, 1] Plotly radar chart of persona centroids."""
    feats = [f for f in features if f in centroids_orig.columns]
    cent = centroids_orig.set_index("cluster")[feats].copy()
    denom = (cent.max(axis=0) - cent.min(axis=0)).replace(0, 1.0)
    cent_norm = (cent - cent.min(axis=0)) / denom

    fig = go.Figure()
    theta = feats + [feats[0]]
    for idx, (cid, row) in enumerate(cent_norm.iterrows()):
        pname = persona_map.get(int(cid), f"Cluster {cid}")
        vals = row.tolist() + [row.tolist()[0]]
        raw_vals = cent.loc[cid].tolist() + [cent.loc[cid].tolist()[0]]
        fig.add_trace(
            go.Scatterpolar(
                r=vals,
                theta=theta,
                fill="toself",
                opacity=0.75,
                name=pname,
                line=dict(color=_color_for_persona(pname, idx), width=2.5),
                customdata=np.round(raw_vals, 2),
                hovertemplate="%{theta}<br>Normalized: %{r:.2f}<br>Centroid value: %{customdata}<extra>%{fullData.name}</extra>",
            )
        )
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1.05])),
        height=490,
        margin=dict(l=50, r=50, t=40, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5),
    )
    return fig


def build_plotly_parallel_coords(
    centroids_orig: pd.DataFrame,
    persona_map: dict[int, str],
    features: Sequence[str],
) -> go.Figure:
    """Build Plotly parallel coordinates chart comparing persona centroids."""
    feats = [f for f in features if f in centroids_orig.columns]
    df_c = centroids_orig.copy()
    df_c["persona_id"] = df_c["cluster"].astype(int)
    dimensions = [dict(label=f, values=df_c[f]) for f in feats]
    colorscale = [
        [0.0, "#0072B2"],
        [0.25, "#E69F00"],
        [0.5, "#009E73"],
        [0.75, "#D55E00"],
        [1.0, "#CC79A7"],
    ]
    fig = go.Figure(
        data=go.Parcoords(
            line=dict(
                color=df_c["persona_id"],
                colorscale=colorscale,
                showscale=False,
            ),
            dimensions=dimensions,
        )
    )
    subtitle = " | ".join(
        f"{cid}: {persona_map.get(int(cid), cid)}" for cid in sorted(df_c["persona_id"])
    )
    fig.update_layout(
        title=dict(text=f"Persona Centroids Across Behavioral Dimensions ({subtitle})", font=dict(size=12)),
        height=420,
        margin=dict(l=60, r=60, t=55, b=30),
    )
    return fig


def build_plotly_feature_violin(
    df_clean_with_persona: pd.DataFrame,
    feature: str,
    p_fdr: float | None = None,
    effect_size: float | None = None,
) -> go.Figure:
    """Build Plotly violin + box plot per persona with FDR & effect-size annotation."""
    color_map = {
        p: _color_for_persona(p, i)
        for i, p in enumerate(df_clean_with_persona["persona"].unique())
    }
    fig = px.violin(
        df_clean_with_persona,
        x="persona",
        y=feature,
        color="persona",
        color_discrete_map=color_map,
        box=True,
        points=False,
        height=470,
    )
    annot = ""
    if p_fdr is not None and effect_size is not None:
        p_txt = "< 1e-16" if p_fdr < 1e-16 else f"= {p_fdr:.2e}"
        annot = f" | Kruskal–Wallis FDR q {p_txt}, ε² = {effect_size:.3f}"
    fig.update_layout(
        title=f"{feature} by Learner Persona{annot}",
        xaxis_title="",
        showlegend=False,
        margin=dict(l=40, r=20, t=50, b=40),
    )
    return fig
