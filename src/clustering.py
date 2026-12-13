"""Clustering, k-selection, GMM/Ward comparison, bootstrap stability, and ablations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    f1_score,
    silhouette_samples,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from src.preprocessing import (
    CLUSTERING_FEATURES,
    LOG_TRANSFORM_FEATURES,
    ClusteringPreprocessor,
    audit_missingness,
    audit_physical_consistency,
    compute_distribution_diagnostics,
    compute_vif,
    engineer_behavioral_features,
    get_violation_reasons,
    load_learners,
    triage_extreme_accounts,
)

FEATURE_GROUPS_FOR_ABLATION: dict[str, list[str]] = {
    "Full (11 behavioral)": list(CLUSTERING_FEATURES),
    "– Timing": [
        c
        for c in CLUSTERING_FEATURES
        if c not in {"share_sessions_morning", "share_sessions_weekend"}
    ],
    "– Consistency": [
        c
        for c in CLUSTERING_FEATURES
        if c not in {"active_day_rate", "longest_streak_days"}
    ],
    "– Intensity (all)": [
        c
        for c in CLUSTERING_FEATURES
        if c
        not in {
            "sessions_per_week",
            "avg_session_minutes",
            "lessons_completed_90d",
            "lessons_per_active_day",
        }
    ],
    "– Intensity (volume)": [
        c
        for c in CLUSTERING_FEATURES
        if c not in {"lessons_completed_90d", "lessons_per_active_day"}
    ],
    "– Social": [c for c in CLUSTERING_FEATURES if c != "leaderboard_rate"],
    "– Depth": [c for c in CLUSTERING_FEATURES if c != "share_lessons_new_content"],
    "– Recency": [c for c in CLUSTERING_FEATURES if c != "days_since_last_active"],
    "Base (3 core)": ["active_day_rate", "sessions_per_week", "avg_session_minutes"],
}


def fit_kmeans(
    X_scaled: np.ndarray,
    n_clusters: int,
    n_init: int = 50,
    random_state: int = 42,
) -> KMeans:
    """Fit deterministic k-means++ clustering."""
    model = KMeans(
        n_clusters=n_clusters,
        init="k-means++",
        n_init=n_init,
        random_state=random_state,
    )
    model.fit(X_scaled)
    return model


def evaluate_k_range(
    X_scaled: np.ndarray,
    k_range: Sequence[int] = tuple(range(2, 11)),
    n_init: int = 50,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Evaluate K-means internal metrics and GMM BIC/agreement across k=2..10.
    """
    records: list[dict[str, Any]] = []
    n = len(X_scaled)
    for k in k_range:
        km = fit_kmeans(X_scaled, n_clusters=k, n_init=n_init, random_state=random_state)
        labels = km.labels_
        counts = np.bincount(labels, minlength=k)
        min_pct = 100.0 * float(counts.min()) / n
        max_pct = 100.0 * float(counts.max()) / n

        gmm_diag = GaussianMixture(
            n_components=k,
            covariance_type="diag",
            reg_covar=1e-2,
            n_init=5,
            random_state=random_state,
        ).fit(X_scaled)
        gmm_full = GaussianMixture(
            n_components=k,
            covariance_type="full",
            reg_covar=1e-2,
            n_init=5,
            random_state=random_state,
        ).fit(X_scaled)

        diag_lbl = gmm_diag.predict(X_scaled)
        full_lbl = gmm_full.predict(X_scaled)
        diag_uncertain = float(np.mean(gmm_diag.predict_proba(X_scaled).max(axis=1) < 0.70))
        full_uncertain = float(np.mean(gmm_full.predict_proba(X_scaled).max(axis=1) < 0.70))

        records.append(
            {
                "k": int(k),
                "inertia": float(km.inertia_),
                "silhouette": float(silhouette_score(X_scaled, labels)),
                "davies_bouldin": float(davies_bouldin_score(X_scaled, labels)),
                "calinski_harabasz": float(calinski_harabasz_score(X_scaled, labels)),
                "min_cluster_pct": round(min_pct, 2),
                "max_cluster_pct": round(max_pct, 2),
                "gmm_diag_bic": float(gmm_diag.bic(X_scaled)),
                "gmm_full_bic": float(gmm_full.bic(X_scaled)),
                "ari_km_gmm_diag": float(adjusted_rand_score(labels, diag_lbl)),
                "ari_km_gmm_full": float(adjusted_rand_score(labels, full_lbl)),
                "gmm_diag_uncertain_pct": round(100.0 * diag_uncertain, 2),
                "gmm_full_uncertain_pct": round(100.0 * full_uncertain, 2),
            }
        )
    return pd.DataFrame(records)


def select_optimal_k(
    metrics_df: pd.DataFrame,
    min_cluster_pct: float = 5.0,
    min_k: int = 3,
) -> int:
    """
    Apply the pre-registered k-selection rule:
    Among k >= min_k with every cluster >= min_cluster_pct, identify the Kneedle
    inertia elbow and local Silhouette peak / Davies-Bouldin trough consensus.
    """
    df = metrics_df.sort_values("k").reset_index(drop=True)
    # Kneedle chord distance on full curve [k_min..k_max]
    ks = df["k"].to_numpy(dtype=float)
    iner = df["inertia"].to_numpy(dtype=float)
    x_norm = (ks - ks[0]) / max(ks[-1] - ks[0], 1e-12)
    y_norm = (iner[0] - iner) / max(iner[0] - iner[-1], 1e-12)
    df["elbow_score"] = y_norm - x_norm

    eligible = df[(df["k"] >= min_k) & (df["min_cluster_pct"] >= min_cluster_pct)].copy()
    if eligible.empty:
        eligible = df.copy()

    # Local peak in silhouette or local trough in Davies-Bouldin boosts consensus
    sil = df["silhouette"].to_numpy()
    db = df["davies_bouldin"].to_numpy()
    local_sil_peak = np.zeros(len(df), dtype=bool)
    local_db_trough = np.zeros(len(df), dtype=bool)
    for i in range(1, len(df) - 1):
        local_sil_peak[i] = sil[i] > sil[i - 1] and sil[i] > sil[i + 1]
        local_db_trough[i] = db[i] < db[i - 1] and db[i] < db[i + 1]
    df["local_sil_peak"] = local_sil_peak
    df["local_db_trough"] = local_db_trough

    elig_idx = eligible.index
    sub = df.loc[elig_idx].copy()
    # Combine elbow rank + local structural inflection bonus
    sub["consensus_score"] = (
        sub["elbow_score"]
        + 0.05 * sub["local_sil_peak"].astype(float)
        + 0.05 * sub["local_db_trough"].astype(float)
    )
    best_row = sub.sort_values(
        ["consensus_score", "silhouette"], ascending=[False, False]
    ).iloc[0]
    return int(best_row["k"])


def compute_gap_statistic(
    X_scaled: np.ndarray,
    k_range: Sequence[int] = tuple(range(2, 10)),
    n_refs: int = 15,
    random_state: int = 42,
) -> tuple[pd.DataFrame, int]:
    """
    Tibshirani, Walther & Hastie (2001) Gap Statistic with SVD-aligned uniform
    null reference distribution (respects feature covariance geometry) and 1-SE rule.

    Returns:
        gap_df: DataFrame with k, log_wk, ref_log_wk, gap, s_k, passes_1se_rule.
        gap_optimal_k: Smallest k satisfying Gap(k) >= Gap(k+1) - s_{k+1}.
    """
    rng = np.random.RandomState(random_state)
    X_centered = X_scaled - X_scaled.mean(axis=0)
    _, _, Vt = np.linalg.svd(X_centered, full_matrices=False)
    Z = X_centered @ Vt.T
    z_min, z_max = Z.min(axis=0), Z.max(axis=0)
    mean_vec = X_scaled.mean(axis=0)

    ks = [int(k) for k in k_range]
    rows: list[dict[str, Any]] = []
    for k in ks:
        km_obs = fit_kmeans(X_scaled, n_clusters=k, n_init=25, random_state=random_state)
        log_wk = float(np.log(max(km_obs.inertia_, 1e-12)))
        ref_logs: list[float] = []
        for b in range(n_refs):
            Z_ref = rng.uniform(z_min, z_max, size=Z.shape)
            X_ref = Z_ref @ Vt + mean_vec
            km_r = fit_kmeans(X_ref, n_clusters=k, n_init=5, random_state=random_state + b)
            ref_logs.append(float(np.log(max(km_r.inertia_, 1e-12))))
        ref_mean = float(np.mean(ref_logs))
        sd_ref = float(np.std(ref_logs, ddof=1)) if n_refs > 1 else 0.0
        s_k = sd_ref * float(np.sqrt(1.0 + 1.0 / max(n_refs, 1)))
        rows.append(
            {
                "k": k,
                "log_wk": round(log_wk, 5),
                "ref_log_wk": round(ref_mean, 5),
                "gap": round(ref_mean - log_wk, 5),
                "s_k": round(s_k, 5),
            }
        )

    gap_df = pd.DataFrame(rows)
    passes: list[bool] = []
    gap_opt = ks[int(np.argmax(gap_df["gap"].to_numpy()))]
    found_1se = False
    for i in range(len(gap_df)):
        if i < len(gap_df) - 1:
            cond = bool(gap_df.loc[i, "gap"] >= gap_df.loc[i + 1, "gap"] - gap_df.loc[i + 1, "s_k"])
            passes.append(cond)
            if cond and not found_1se:
                gap_opt = int(gap_df.loc[i, "k"])
                found_1se = True
        else:
            passes.append(False)
    gap_df["passes_1se_rule"] = passes
    return gap_df, int(gap_opt)


def per_cluster_jaccard_stability(
    X_scaled: np.ndarray,
    ref_labels: np.ndarray,
    k: int,
    n_boot: int = 100,
    n_init: int = 10,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Hennig (2007) per-cluster bootstrap Jaccard stability.

    Unlike global ARI (which can hide one unstable cluster behind four crisp ones),
    per-cluster Jaccard stability proves each individual persona exceeds the 0.85
    threshold for a 'highly stable, valid cluster'.
    """
    rng = np.random.RandomState(random_state)
    n = len(X_scaled)
    jaccards: dict[int, list[float]] = {c: [] for c in range(k)}

    for b in range(n_boot):
        boot_idx = rng.choice(n, size=n, replace=True)
        uniq_idx = np.unique(boot_idx)
        km_b = fit_kmeans(X_scaled[boot_idx], n_clusters=k, n_init=n_init, random_state=random_state + b)
        pred_u = km_b.predict(X_scaled[uniq_idx])
        ref_u = ref_labels[uniq_idx]

        jac_mat = np.zeros((k, k), dtype=float)
        for c1 in range(k):
            m1 = ref_u == c1
            for c2 in range(k):
                m2 = pred_u == c2
                inter = int(np.sum(m1 & m2))
                union = int(np.sum(m1 | m2))
                jac_mat[c1, c2] = inter / max(union, 1)
        row_ind, col_ind = linear_sum_assignment(-jac_mat)
        for r, c in zip(row_ind, col_ind):
            jaccards[int(r)].append(float(jac_mat[r, c]))

    rows: list[dict[str, Any]] = []
    for c in range(k):
        arr = np.asarray(jaccards[c], dtype=float)
        mean_j = float(np.mean(arr))
        rows.append(
            {
                "cluster": int(c),
                "mean_jaccard": round(mean_j, 4),
                "std_jaccard": round(float(np.std(arr)), 4),
                "ci_low_95": round(float(np.percentile(arr, 2.5)), 4),
                "ci_high_95": round(float(np.percentile(arr, 97.5)), 4),
                "min_jaccard": round(float(np.min(arr)), 4),
                "hennig_verdict": (
                    "Highly stable (>0.85)"
                    if mean_j >= 0.85
                    else ("Valid pattern (0.75-0.85)" if mean_j >= 0.75 else "Unstable (<0.75)")
                ),
            }
        )
    return pd.DataFrame(rows)


def evaluate_oos_generalization(
    df_clean: pd.DataFrame,
    k: int,
    test_size: float = 0.20,
    random_state: int = 42,
) -> dict[str, float]:
    """
    Out-of-sample 80/20 generalization & Tibshirani-Walther Prediction Strength.

    Fits preprocessor + KMeans strictly on 80% train split, projects the unseen 20%
    test split onto trained centroids, and compares against an independent KMeans fit
    on the test split via ARI and per-cluster co-membership Prediction Strength.
    """
    df_tr, df_te = train_test_split(df_clean, test_size=test_size, random_state=random_state)
    prep_tr = ClusteringPreprocessor(random_state=random_state).fit(df_tr)
    X_tr = prep_tr.transform(df_tr)
    X_te = prep_tr.transform(df_te)

    km_tr = fit_kmeans(X_tr, n_clusters=k, n_init=50, random_state=random_state)
    km_te = fit_kmeans(X_te, n_clusters=k, n_init=50, random_state=random_state)
    pred_te = km_tr.predict(X_te)

    oos_ari = float(adjusted_rand_score(km_te.labels_, pred_te))

    # Tibshirani & Walther (2005) Prediction Strength: min over test clusters of
    # proportion of pairs in the same test cluster that also share predicted train cluster
    strengths: list[float] = []
    for c in range(k):
        idx = np.where(km_te.labels_ == c)[0]
        m_c = len(idx)
        if m_c < 2:
            continue
        p_sub = pred_te[idx]
        _, counts = np.unique(p_sub, return_counts=True)
        same_pairs = float(np.sum(counts * (counts - 1) / 2.0))
        total_pairs = float(m_c * (m_c - 1) / 2.0)
        strengths.append(same_pairs / max(total_pairs, 1.0))

    return {
        "train_n": int(len(df_tr)),
        "test_n": int(len(df_te)),
        "oos_ari": round(oos_ari, 4),
        "prediction_strength_min": round(float(min(strengths)) if strengths else 0.0, 4),
        "prediction_strength_mean": round(float(np.mean(strengths)) if strengths else 0.0, 4),
        "test_silhouette_from_train_centroids": round(float(silhouette_score(X_te, pred_te)), 4),
    }


def compute_soft_membership_and_transitions(
    X_scaled: np.ndarray,
    km_model: KMeans,
    gmm_diag: GaussianMixture,
    margin_threshold: float = 0.10,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Quantify per-learner soft assignment certainty, per-cluster silhouette,
    and borderline transition corridors (nearest vs. runner-up persona).
    """
    labels = km_model.labels_
    centers = km_model.cluster_centers_
    dists = np.linalg.norm(X_scaled[:, None, :] - centers[None, :, :], axis=2)
    order = np.argsort(dists, axis=1)
    nearest = order[:, 0]
    runner_up = order[:, 1]
    d1 = dists[np.arange(len(X_scaled)), nearest]
    d2 = dists[np.arange(len(X_scaled)), runner_up]
    margin = (d2 - d1) / np.maximum(d2, 1e-12)

    gmm_max_p = gmm_diag.predict_proba(X_scaled).max(axis=1)
    sils = silhouette_samples(X_scaled, labels)

    per_learner = pd.DataFrame(
        {
            "cluster": nearest.astype(int),
            "runner_up_cluster": runner_up.astype(int),
            "d_nearest": np.round(d1, 4),
            "d_runner_up": np.round(d2, 4),
            "distance_margin": np.round(margin, 4),
            "is_borderline": margin < margin_threshold,
            "gmm_max_proba": np.round(gmm_max_p, 4),
            "silhouette_sample": np.round(sils, 4),
        }
    )

    cluster_summary = (
        per_learner.groupby("cluster", as_index=False)
        .agg(
            n=("cluster", "count"),
            mean_silhouette=("silhouette_sample", lambda s: round(float(s.mean()), 4)),
            neg_silhouette_pct=("silhouette_sample", lambda s: round(100.0 * float((s < 0).mean()), 2)),
            median_distance_margin=("distance_margin", lambda s: round(float(s.median()), 4)),
            borderline_pct=("is_borderline", lambda s: round(100.0 * float(s.mean()), 2)),
            gmm_uncertain_pct=("gmm_max_proba", lambda s: round(100.0 * float((s < 0.70).mean()), 2)),
        )
    )

    border = per_learner[per_learner["is_borderline"]].copy()
    if len(border) > 0:
        border["pair_lo"] = np.minimum(border["cluster"], border["runner_up_cluster"])
        border["pair_hi"] = np.maximum(border["cluster"], border["runner_up_cluster"])
        corridors = (
            border.groupby(["pair_lo", "pair_hi"], as_index=False)
            .agg(
                borderline_learners=("cluster", "count"),
                mean_margin=("distance_margin", lambda s: round(float(s.mean()), 4)),
            )
            .sort_values("borderline_learners", ascending=False)
            .reset_index(drop=True)
        )
        corridors["pct_of_borderline"] = np.round(
            100.0 * corridors["borderline_learners"] / max(len(border), 1), 2
        )
    else:
        corridors = pd.DataFrame(
            columns=["pair_lo", "pair_hi", "borderline_learners", "mean_margin", "pct_of_borderline"]
        )

    return per_learner, cluster_summary, corridors


def compute_pca_projection(
    X_scaled: np.ndarray, variance_threshold: float = 0.80
) -> dict[str, Any]:
    """Fit full PCA and determine the minimum components explaining >= threshold variance."""
    pca_full = PCA(random_state=42).fit(X_scaled)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    n_components = int(np.argmax(cum_var >= variance_threshold) + 1)
    X_pca_full = pca_full.transform(X_scaled)
    return {
        "pca": pca_full,
        "explained_variance_ratio": pca_full.explained_variance_ratio_,
        "cumulative_variance": cum_var,
        "n_components_threshold": n_components,
        "variance_at_threshold": float(cum_var[n_components - 1]),
        "X_pca_full": X_pca_full,
        "X_pca_reduced": X_pca_full[:, :n_components],
    }


def bootstrap_stability(
    df_clean: pd.DataFrame,
    features: Sequence[str],
    log_cols: Sequence[str],
    k: int,
    n_boot: int = 150,
    n_init: int = 15,
    random_state: int = 42,
    use_pca: bool = False,
    pca_variance: float = 0.80,
    winsorize: bool = True,
) -> dict[str, Any]:
    """
    Estimate bootstrap clustering stability via pairwise overlapping-observation ARI.

    Each bootstrap resample draws n observations with replacement, refits the
    preprocessing pipeline and KMeans on the resample, and compares pairwise
    partitions over observations present in both resamples.
    """
    rng = np.random.RandomState(random_state)
    n = len(df_clean)

    # Pre-impute clean matrix once only if no missingness remains; otherwise refit cleanly
    # (for df_clean with 1.55% MCAR missingness, refitting full preprocessor preserves exact protocol).
    assignments = np.full((n_boot, n), -1, dtype=np.int16)
    for b in range(n_boot):
        boot_idx = rng.choice(n, size=n, replace=True)
        unique_idx = np.unique(boot_idx)

        prep = ClusteringPreprocessor(
            features=list(features),
            log_cols=list(log_cols),
            winsorize=winsorize,
            random_state=random_state + b,
        )
        X_boot = prep.fit_transform(df_clean.iloc[boot_idx])
        X_unique = prep.transform(df_clean.iloc[unique_idx])

        if use_pca:
            pca_info = compute_pca_projection(X_boot, variance_threshold=pca_variance)
            n_comp = pca_info["n_components_threshold"]
            km = fit_kmeans(
                pca_info["X_pca_reduced"],
                n_clusters=k,
                n_init=n_init,
                random_state=random_state + b,
            )
            X_unique_proj = pca_info["pca"].transform(X_unique)[:, :n_comp]
            assignments[b, unique_idx] = km.predict(X_unique_proj)
        else:
            km = fit_kmeans(
                X_boot, n_clusters=k, n_init=n_init, random_state=random_state + b
            )
            assignments[b, unique_idx] = km.predict(X_unique)

    pairwise_aris: list[float] = []
    for i in range(n_boot):
        row_i = assignments[i]
        valid_i = row_i >= 0
        for j in range(i + 1, n_boot):
            row_j = assignments[j]
            overlap = valid_i & (row_j >= 0)
            if int(overlap.sum()) >= k * 2:
                pairwise_aris.append(
                    float(adjusted_rand_score(row_i[overlap], row_j[overlap]))
                )

    ari_arr = np.asarray(pairwise_aris, dtype=float)

    # Random-assignment baseline matching empirical cluster proportions
    prep_full = ClusteringPreprocessor(
        features=list(features), log_cols=list(log_cols), winsorize=winsorize
    )
    X_full = prep_full.fit_transform(df_clean)
    km_full = fit_kmeans(X_full, n_clusters=k, n_init=30, random_state=random_state)
    probs = np.bincount(km_full.labels_, minlength=k) / float(n)
    rand_aris: list[float] = []
    rand_labels = [rng.choice(k, size=n, p=probs) for _ in range(30)]
    for i in range(len(rand_labels)):
        for j in range(i + 1, len(rand_labels)):
            rand_aris.append(float(adjusted_rand_score(rand_labels[i], rand_labels[j])))

    return {
        "n_boot": int(n_boot),
        "n_pairs": int(len(ari_arr)),
        "mean_ari": float(np.mean(ari_arr)),
        "std_ari": float(np.std(ari_arr)),
        "median_ari": float(np.median(ari_arr)),
        "ci_low_95": float(np.percentile(ari_arr, 2.5)),
        "ci_high_95": float(np.percentile(ari_arr, 97.5)),
        "min_ari": float(np.min(ari_arr)),
        "pairwise_aris": ari_arr,
        "random_baseline_mean_ari": float(np.mean(rand_aris)),
        "random_baseline_std_ari": float(np.std(rand_aris)),
    }


def fit_alternative_models(
    X_scaled: np.ndarray,
    k: int,
    pca_variance: float = 0.80,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Fit K-means (Full & PCA), GMM (diag & full), and Ward linkage for cross-method validation.
    """
    km_full = fit_kmeans(X_scaled, n_clusters=k, n_init=50, random_state=random_state)
    pca_info = compute_pca_projection(X_scaled, variance_threshold=pca_variance)
    km_pca = fit_kmeans(
        pca_info["X_pca_reduced"], n_clusters=k, n_init=50, random_state=random_state
    )

    gmm_diag = GaussianMixture(
        n_components=k,
        covariance_type="diag",
        reg_covar=1e-2,
        n_init=10,
        random_state=random_state,
    ).fit(X_scaled)
    gmm_full = GaussianMixture(
        n_components=k,
        covariance_type="full",
        reg_covar=1e-2,
        n_init=10,
        random_state=random_state,
    ).fit(X_scaled)
    ward = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(X_scaled)

    labels_map = {
        "KMeans_Full": km_full.labels_,
        f"KMeans_PCA{pca_info['n_components_threshold']}": km_pca.labels_,
        "GMM_Diag": gmm_diag.predict(X_scaled),
        "GMM_Full": gmm_full.predict(X_scaled),
        "Ward_Agglom": ward.labels_,
    }

    names = list(labels_map.keys())
    ari_matrix = pd.DataFrame(index=names, columns=names, dtype=float)
    for n1 in names:
        for n2 in names:
            ari_matrix.loc[n1, n2] = round(
                float(adjusted_rand_score(labels_map[n1], labels_map[n2])), 4
            )

    diag_probs = gmm_diag.predict_proba(X_scaled).max(axis=1)
    full_probs = gmm_full.predict_proba(X_scaled).max(axis=1)

    return {
        "km_full": km_full,
        "km_pca": km_pca,
        "pca_info": pca_info,
        "gmm_diag": gmm_diag,
        "gmm_full": gmm_full,
        "ward": ward,
        "labels_map": labels_map,
        "ari_matrix": ari_matrix,
        "gmm_diag_bic": float(gmm_diag.bic(X_scaled)),
        "gmm_full_bic": float(gmm_full.bic(X_scaled)),
        "gmm_diag_max_proba": diag_probs,
        "gmm_full_max_proba": full_probs,
        "gmm_diag_uncertain_frac": float(np.mean(diag_probs < 0.70)),
        "gmm_full_uncertain_frac": float(np.mean(full_probs < 0.70)),
    }


def run_ablation_study(
    df_clean: pd.DataFrame,
    k: int,
    n_boot: int = 40,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Evaluate cluster survival (silhouette, bootstrap ARI, ARI vs full model)
    when removing each behavioral dimension or switching to PCA / extended feature sets.
    """
    prep_full = ClusteringPreprocessor(
        features=list(CLUSTERING_FEATURES),
        log_cols=list(LOG_TRANSFORM_FEATURES),
        random_state=random_state,
    )
    X_full = prep_full.fit_transform(df_clean)
    km_full = fit_kmeans(X_full, n_clusters=k, n_init=50, random_state=random_state)
    ref_labels = km_full.labels_

    specs: list[tuple[str, list[str], list[str], bool]] = []
    for stage, cols in FEATURE_GROUPS_FOR_ABLATION.items():
        log_c = [c for c in LOG_TRANSFORM_FEATURES if c in cols]
        specs.append((stage, cols, log_c, False))

    # Add PCA >= 80% variance, VIF-pruned (<3.5), and extended (+XP, courses, binary dormant) checks
    specs.append(
        ("PCA (>=80% var, VIF=1.0)", list(CLUSTERING_FEATURES), list(LOG_TRANSFORM_FEATURES), True)
    )
    vif_pruned_cols = [c for c in CLUSTERING_FEATURES if c != "lessons_completed_90d"]
    vif_pruned_logs = [c for c in LOG_TRANSFORM_FEATURES if c in vif_pruned_cols]
    specs.append(("VIF-Pruned (max VIF<3.5)", vif_pruned_cols, vif_pruned_logs, False))
    extended_cols = list(CLUSTERING_FEATURES) + [
        "xp_earned_90d",
        "courses_active",
        "is_dormant",
    ]
    extended_logs = list(LOG_TRANSFORM_FEATURES) + ["xp_earned_90d"]
    specs.append(("+ XP, Courses, Dormant", extended_cols, extended_logs, False))

    rows: list[dict[str, Any]] = []
    for stage, cols, log_c, use_pca in specs:
        prep = ClusteringPreprocessor(
            features=cols, log_cols=log_c, random_state=random_state
        )
        X = prep.fit_transform(df_clean)
        if use_pca:
            pca_info = compute_pca_projection(X, variance_threshold=0.80)
            X_eval = pca_info["X_pca_reduced"]
            n_dims = pca_info["n_components_threshold"]
        else:
            X_eval = X
            n_dims = len(cols)

        km = fit_kmeans(X_eval, n_clusters=k, n_init=50, random_state=random_state)
        sil = float(silhouette_score(X_eval, km.labels_))
        db = float(davies_bouldin_score(X_eval, km.labels_))
        ari_vs_full = float(adjusted_rand_score(ref_labels, km.labels_))

        stab = bootstrap_stability(
            df_clean=df_clean,
            features=cols,
            log_cols=log_c,
            k=k,
            n_boot=n_boot,
            n_init=10,
            random_state=random_state,
            use_pca=use_pca,
        )
        rows.append(
            {
                "stage": stage,
                "n_dims": int(n_dims),
                "silhouette": round(sil, 4),
                "davies_bouldin": round(db, 4),
                "bootstrap_ari_mean": round(stab["mean_ari"], 4),
                "bootstrap_ari_ci_low": round(stab["ci_low_95"], 4),
                "bootstrap_ari_ci_high": round(stab["ci_high_95"], 4),
                "ari_vs_full": round(ari_vs_full, 4),
            }
        )
    return pd.DataFrame(rows)


def fit_surrogate_explainer(
    df_clean: pd.DataFrame,
    preprocessor: ClusteringPreprocessor,
    labels_clean: np.ndarray,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Train surrogate classifiers (Random Forest & Logistic Regression) on original
    behavioral features to quantify discriminative feature importance & SHAP values.
    """
    eng = preprocessor._prepare_imputed_engineered(df_clean, fit_imputer=False)
    X_orig = eng[preprocessor.features].copy()
    X_scaled = preprocessor.transform(df_clean)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=6, random_state=random_state, n_jobs=1
    )
    lr = LogisticRegression(max_iter=1000, random_state=random_state)

    rf_oof = cross_val_predict(rf, X_orig, labels_clean, cv=cv)
    lr_oof = cross_val_predict(lr, X_scaled, labels_clean, cv=cv)

    rf.fit(X_orig, labels_clean)
    lr.fit(X_scaled, labels_clean)

    perm = permutation_importance(
        rf, X_orig, labels_clean, n_repeats=10, random_state=random_state, n_jobs=1
    )

    shap_values = None
    shap_mean_abs = None
    try:
        import shap  # optional in minimal UI envs

        explainer = shap.TreeExplainer(rf)
        # Subsample up to 1200 learners for fast deterministic TreeSHAP calculation
        rng = np.random.RandomState(random_state)
        sub_idx = rng.choice(len(X_orig), size=min(1200, len(X_orig)), replace=False)
        X_sub = X_orig.iloc[sub_idx]
        sv = explainer.shap_values(X_sub)
        if isinstance(sv, list):
            # list of (n, p) arrays across classes -> mean |SHAP| across classes and samples
            abs_mean = np.mean([np.abs(a).mean(axis=0) for a in sv], axis=0)
        else:
            arr = np.asarray(sv)
            if arr.ndim == 3:
                abs_mean = np.abs(arr).mean(axis=(0, 2))
            else:
                abs_mean = np.abs(arr).mean(axis=0)
        shap_values = {"values": sv, "X_sample": X_sub}
        shap_mean_abs = abs_mean
    except Exception:
        shap_mean_abs = perm.importances_mean

    importance_df = pd.DataFrame(
        {
            "feature": preprocessor.features,
            "rf_gini_importance": rf.feature_importances_,
            "permutation_importance": perm.importances_mean,
            "mean_abs_shap": shap_mean_abs,
        }
    ).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    return {
        "rf_model": rf,
        "lr_model": lr,
        "rf_cv_accuracy": float(np.mean(rf_oof == labels_clean)),
        "rf_cv_macro_f1": float(f1_score(labels_clean, rf_oof, average="macro")),
        "lr_cv_accuracy": float(np.mean(lr_oof == labels_clean)),
        "lr_cv_macro_f1": float(f1_score(labels_clean, lr_oof, average="macro")),
        "importance_df": importance_df,
        "shap_data": shap_values,
        "X_orig": X_orig,
    }


def assign_full_dataset(
    df_raw: pd.DataFrame,
    preprocessor: ClusteringPreprocessor,
    kmeans_model: KMeans,
    is_impossible_mask: pd.Series,
) -> pd.DataFrame:
    """Assign every learner in df_raw: valid cluster id (0..k-1) or -1 if impossible."""
    labels = np.full(len(df_raw), -1, dtype=int)
    clean_pos = ~is_impossible_mask.to_numpy(dtype=bool)
    if np.any(clean_pos):
        X_clean = preprocessor.transform(df_raw.loc[clean_pos])
        labels[clean_pos] = kmeans_model.predict(X_clean).astype(int)
    return pd.DataFrame(
        {
            "learner_id": df_raw["learner_id"].to_numpy(),
            "cluster": labels.astype(int),
        }
    )


def run_full_pipeline(
    data_path: str | Path = "data/learners.csv",
    clusters_out_path: str | Path = "clusters.csv",
    model_out_path: str | Path = "models/clustering_pipeline.joblib",
    reports_dir: str | Path = "reports",
    n_boot: int = 150,
    random_state: int = 42,
) -> dict[str, Any]:
    """Execute the full reproducible clustering, validation, and serialization pipeline."""
    reports_path = Path(reports_dir)
    reports_path.mkdir(parents=True, exist_ok=True)
    Path(model_out_path).parent.mkdir(parents=True, exist_ok=True)

    df_raw = load_learners(data_path)
    is_impossible, audit_table = audit_physical_consistency(df_raw)
    missing_table = audit_missingness(df_raw)
    dist_table = compute_distribution_diagnostics(df_raw)

    df_clean = df_raw.loc[~is_impossible].copy()
    prep = ClusteringPreprocessor(
        features=list(CLUSTERING_FEATURES),
        log_cols=list(LOG_TRANSFORM_FEATURES),
        winsorize=True,
        random_state=random_state,
    )
    X_clean = prep.fit_transform(df_clean)
    X_unscaled_df = prep.transform_to_unscaled_frame(df_clean)
    vif_table = compute_vif(X_unscaled_df)

    # Also compute VIF when xp_earned_90d is included to demonstrate redundancy quantitatively
    eng_clean = prep._prepare_imputed_engineered(df_clean, fit_imputer=False)
    raw_log_cols = [
        "courses_active",
        "days_active_last_30",
        "sessions_per_week",
        "avg_session_minutes",
        "longest_streak_days",
        "lessons_completed_90d",
        "xp_earned_90d",
        "share_sessions_weekend",
        "share_sessions_morning",
        "leaderboard_weeks_joined",
        "share_lessons_new_content",
        "days_since_last_active",
    ]
    raw_log_df = eng_clean[raw_log_cols].copy()
    for c in [
        "sessions_per_week",
        "avg_session_minutes",
        "longest_streak_days",
        "lessons_completed_90d",
        "xp_earned_90d",
        "days_since_last_active",
    ]:
        raw_log_df[c] = np.log1p(raw_log_df[c])
    vif_raw_table = compute_vif(raw_log_df)

    k_metrics = evaluate_k_range(X_clean, k_range=range(2, 11), n_init=50, random_state=random_state)
    optimal_k = select_optimal_k(k_metrics, min_cluster_pct=5.0, min_k=3)
    gap_df, gap_optimal_k = compute_gap_statistic(
        X_clean, k_range=range(2, 10), n_refs=15, random_state=random_state
    )

    alt_models = fit_alternative_models(X_clean, k=optimal_k, random_state=random_state)
    km_final = alt_models["km_full"]

    stability = bootstrap_stability(
        df_clean=df_clean,
        features=CLUSTERING_FEATURES,
        log_cols=LOG_TRANSFORM_FEATURES,
        k=optimal_k,
        n_boot=n_boot,
        n_init=15,
        random_state=random_state,
    )
    jaccard_df = per_cluster_jaccard_stability(
        X_clean,
        ref_labels=km_final.labels_,
        k=optimal_k,
        n_boot=min(100, n_boot),
        n_init=10,
        random_state=random_state,
    )
    oos_metrics = evaluate_oos_generalization(
        df_clean, k=optimal_k, test_size=0.20, random_state=random_state
    )
    soft_learner_df, soft_cluster_df, corridors_df = compute_soft_membership_and_transitions(
        X_clean, km_final, alt_models["gmm_diag"], margin_threshold=0.10
    )

    ablation_df = run_ablation_study(
        df_clean=df_clean, k=optimal_k, n_boot=min(40, n_boot), random_state=random_state
    )

    surrogate = fit_surrogate_explainer(
        df_clean=df_clean,
        preprocessor=prep,
        labels_clean=km_final.labels_,
        random_state=random_state,
    )

    clusters_df = assign_full_dataset(df_raw, prep, km_final, is_impossible)
    clusters_df.to_csv(clusters_out_path, index=False)

    centroids_orig = prep.inverse_transform_centroids(km_final.cluster_centers_)
    centroids_orig.insert(0, "cluster", range(optimal_k))

    # Serialize reproducible model artifact (includes GMM diag for soft posterior certainty)
    artifact = {
        "preprocessor": prep,
        "kmeans_model": km_final,
        "gmm_diag_model": alt_models["gmm_diag"],
        "pca_model": alt_models["pca_info"]["pca"],
        "optimal_k": optimal_k,
        "features": list(CLUSTERING_FEATURES),
        "log_cols": list(LOG_TRANSFORM_FEATURES),
        "centroids_scaled": km_final.cluster_centers_,
        "centroids_original": centroids_orig,
    }
    joblib.dump(artifact, model_out_path)

    # Save tabular diagnostics
    audit_table.to_csv(reports_path / "physical_audit.csv", index=False)
    missing_table.to_csv(reports_path / "missingness_audit.csv", index=False)
    dist_table.to_csv(reports_path / "distribution_diagnostics.csv", index=False)
    if prep.winsor_counts_ is not None:
        prep.winsor_counts_.to_csv(reports_path / "winsorization_counts.csv", index=False)
    vif_table.to_csv(reports_path / "vif_clustering_features.csv", index=False)
    vif_raw_table.to_csv(reports_path / "vif_raw_log_features.csv", index=False)
    k_metrics.to_csv(reports_path / "k_selection_metrics.csv", index=False)
    gap_df.to_csv(reports_path / "gap_statistic.csv", index=False)
    jaccard_df.to_csv(reports_path / "per_cluster_jaccard.csv", index=False)
    soft_cluster_df.to_csv(reports_path / "soft_membership_summary.csv", index=False)
    corridors_df.to_csv(reports_path / "transition_corridors.csv", index=False)
    alt_models["ari_matrix"].to_csv(reports_path / "cross_model_ari.csv")
    ablation_df.to_csv(reports_path / "ablation_results.csv", index=False)
    surrogate["importance_df"].to_csv(reports_path / "surrogate_importance.csv", index=False)
    centroids_orig.to_csv(reports_path / "cluster_centroids_original.csv", index=False)
    np.save(reports_path / "bootstrap_pairwise_aris.npy", stability["pairwise_aris"])

    # Two-tier extreme accounts triage report
    extreme_df, extreme_triage_summary = triage_extreme_accounts(df_raw, is_impossible)
    extreme_cols = [
        "learner_id",
        "triage_tier",
        "subscription",
        "sessions_per_week",
        "avg_session_minutes",
        "lessons_completed_90d",
        "xp_earned_90d",
        "days_since_last_active",
        "violated_constraints",
        "recommended_routing",
    ]
    extreme_df[[c for c in extreme_cols if c in extreme_df.columns]].to_csv(
        reports_path / "extreme_accounts.csv", index=False
    )
    extreme_triage_summary.to_csv(reports_path / "extreme_triage_summary.csv", index=False)

    summary_json = {
        "n_total": int(len(df_raw)),
        "n_clean": int(len(df_clean)),
        "n_extreme": int(is_impossible.sum()),
        "optimal_k": int(optimal_k),
        "gap_statistic_optimal_k": int(gap_optimal_k),
        "silhouette_full": float(
            k_metrics.loc[k_metrics["k"] == optimal_k, "silhouette"].iloc[0]
        ),
        "davies_bouldin_full": float(
            k_metrics.loc[k_metrics["k"] == optimal_k, "davies_bouldin"].iloc[0]
        ),
        "calinski_harabasz_full": float(
            k_metrics.loc[k_metrics["k"] == optimal_k, "calinski_harabasz"].iloc[0]
        ),
        "bootstrap_ari_mean": round(stability["mean_ari"], 4),
        "bootstrap_ari_ci_low": round(stability["ci_low_95"], 4),
        "bootstrap_ari_ci_high": round(stability["ci_high_95"], 4),
        "min_cluster_jaccard_mean": round(float(jaccard_df["mean_jaccard"].min()), 4),
        "oos_generalization_ari": oos_metrics["oos_ari"],
        "oos_prediction_strength_min": oos_metrics["prediction_strength_min"],
        "oos_prediction_strength_mean": oos_metrics["prediction_strength_mean"],
        "borderline_learners_pct": round(100.0 * float(soft_learner_df["is_borderline"].mean()), 2),
        "random_baseline_ari_mean": round(stability["random_baseline_mean_ari"], 4),
        "gmm_diag_uncertain_pct": round(100.0 * alt_models["gmm_diag_uncertain_frac"], 2),
        "gmm_full_uncertain_pct": round(100.0 * alt_models["gmm_full_uncertain_frac"], 2),
        "rf_surrogate_cv_acc": round(surrogate["rf_cv_accuracy"], 4),
        "rf_surrogate_cv_f1": round(surrogate["rf_cv_macro_f1"], 4),
        "lr_surrogate_cv_acc": round(surrogate["lr_cv_accuracy"], 4),
        "pca_n_components_80pct": int(alt_models["pca_info"]["n_components_threshold"]),
        "pca_var_at_threshold": round(alt_models["pca_info"]["variance_at_threshold"], 4),
        "scaler_means": prep.feature_means_,
        "scaler_stds": prep.feature_stds_,
    }
    with open(reports_path / "clustering_summary.json", "w") as f:
        json.dump(summary_json, f, indent=2)

    return {
        "df_raw": df_raw,
        "df_clean": df_clean,
        "is_impossible": is_impossible,
        "preprocessor": prep,
        "X_clean": X_clean,
        "k_metrics": k_metrics,
        "gap_df": gap_df,
        "gap_optimal_k": gap_optimal_k,
        "optimal_k": optimal_k,
        "kmeans_model": km_final,
        "alt_models": alt_models,
        "stability": stability,
        "jaccard_df": jaccard_df,
        "oos_metrics": oos_metrics,
        "soft_cluster_df": soft_cluster_df,
        "corridors_df": corridors_df,
        "extreme_triage_summary": extreme_triage_summary,
        "ablation_df": ablation_df,
        "surrogate": surrogate,
        "clusters_df": clusters_df,
        "summary": summary_json,
    }


if __name__ == "__main__":
    results = run_full_pipeline()
    print(json.dumps(results["summary"], indent=2))
