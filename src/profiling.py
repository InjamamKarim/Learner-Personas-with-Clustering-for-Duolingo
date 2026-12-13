"""Statistical profiling, persona construction, hypothesis tests, and external validation."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import roc_auc_score
import statsmodels.formula.api as smf
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.multitest import multipletests

from src.preprocessing import ClusteringPreprocessor, engineer_behavioral_features

DEFAULT_PROFILE_FEATURES: list[str] = [
    "sessions_per_week",
    "avg_session_minutes",
    "days_active_last_30",
    "active_day_rate",
    "longest_streak_days",
    "lessons_completed_90d",
    "lessons_per_active_day",
    "xp_earned_90d",
    "share_sessions_morning",
    "share_sessions_weekend",
    "share_lessons_new_content",
    "days_since_last_active",
    "leaderboard_weeks_joined",
    "leaderboard_rate",
    "courses_active",
]

PERSONA_CATALOG: dict[str, dict[str, str]] = {
    "Morning Streaker": {
        "lever": "Notification Timing & Streak Protection",
        "action": (
            "Send a personalized 8:00 AM local-time streak reminder highlighting "
            "consecutive days completed; avoid evening or guilt-driven nudges."
        ),
        "metric": "7-day streak retention rate (measured over 14 days post-notification).",
        "short_desc": "Daily high-consistency morning practitioners with long cumulative streaks.",
    },
    "Weekend Binger": {
        "lever": "Cadence Alignment & Weekend Quests",
        "action": (
            "Suppress weekday streak-guilt reminders and trigger a Friday-evening "
            "'Weekend Challenge' prompt tailored to longer 40+ min deep sessions."
        ),
        "metric": "Weekend sessions per user (Sat–Sun) over the 14 days post-trigger.",
        "short_desc": "Low-frequency learners concentrating long sessions heavily on weekends.",
    },
    "Social Competitor": {
        "lever": "Social Mechanics & League Incentives",
        "action": (
            "Promote weekly leaderboard league standings, Friend Quests, and "
            "targeted Super XP-boost offers during Sunday promotion windows."
        ),
        "metric": "Leaderboard weeks joined per user across the next 4 league cycles.",
        "short_desc": "High-volume, competitive learners driving league and XP activity.",
    },
    "Burst Crammer": {
        "lever": "Content Pacing & Habit Conversion",
        "action": (
            "Present a 5-minute 'Speed Review' mini-session prompt on weekdays after "
            "high-new-content bursts to convert sporadic cramming into steady recall."
        ),
        "metric": "Weekday active-day rate (Mon–Fri) over the 21 days following burst.",
        "short_desc": "Episodic high-new-content explorers with sharp bursts and long gaps.",
    },
    "Dormant Dabbler": {
        "lever": "Friction Reduction & Reactivation",
        "action": (
            "Deliver a low-friction re-engagement offer ('2-minute comeback lesson' "
            "with a streak-repair grace token) after 10–14 days of inactivity."
        ),
        "metric": "14-day reactivation rate (% completing >= 1 lesson within 14 days).",
        "short_desc": "Low-intensity, low-streak learners at elevated churn/dormancy risk.",
    },
    "Extreme / Bot-Like Account": {
        "lever": "Telemetry Integrity & Abuse Filtering",
        "action": (
            "Isolate into fraud/bot review queue and suppress from CRM campaigns "
            "and A/B experiment eligibility."
        ),
        "metric": "Bot verification precision and wasted notification suppression rate.",
        "short_desc": "Accounts violating physical human usage bounds (cluster = -1).",
    },
}


def benjamini_hochberg(p_values: Sequence[float], q: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Apply Benjamini-Hochberg FDR correction."""
    p_arr = np.asarray(p_values, dtype=float)
    reject, p_adj, _, _ = multipletests(p_arr, alpha=q, method="fdr_bh")
    return np.asarray(p_adj, dtype=float), np.asarray(reject, dtype=bool)


def holm_bonferroni(p_values: Sequence[float], alpha: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Apply Holm-Bonferroni step-down family-wise error correction."""
    p_arr = np.asarray(p_values, dtype=float)
    reject, p_adj, _, _ = multipletests(p_arr, alpha=alpha, method="holm")
    return np.asarray(p_adj, dtype=float), np.asarray(reject, dtype=bool)


def _prepare_profile_frame(
    df_clean: pd.DataFrame,
    preprocessor: ClusteringPreprocessor | None = None,
) -> pd.DataFrame:
    """Use fitted IterativeImputer when supplied so profiling matches clustering exactly."""
    if preprocessor is not None and preprocessor.imputer_ is not None:
        return preprocessor._prepare_imputed_engineered(df_clean, fit_imputer=False)
    eng = engineer_behavioral_features(df_clean)
    if "avg_session_minutes" in eng.columns and eng["avg_session_minutes"].isna().any():
        eng["avg_session_minutes"] = eng["avg_session_minutes"].fillna(
            eng["avg_session_minutes"].median()
        )
    return eng


def compute_cluster_profiles(
    df_clean: pd.DataFrame,
    labels_clean: np.ndarray,
    features: Sequence[str] = DEFAULT_PROFILE_FEATURES,
    preprocessor: ClusteringPreprocessor | None = None,
) -> pd.DataFrame:
    """
    Compute descriptive statistics, standardized effect sizes (d vs overall),
    non-parametric Rank-Biserial Correlation (matching Mann-Whitney U on skewed counts),
    and both per-cluster and global BH-FDR-adjusted one-vs-rest hypothesis tests.
    """
    eng = _prepare_profile_frame(df_clean, preprocessor=preprocessor)
    eng["_cluster"] = np.asarray(labels_clean, dtype=int)

    n_total = len(eng)
    clusters = sorted(eng["_cluster"].unique().tolist())
    avail_features = [f for f in features if f in eng.columns]

    overall_stats = {
        f: (float(eng[f].mean()), float(eng[f].std(ddof=1))) for f in avail_features
    }

    rows: list[dict[str, Any]] = []
    for c in clusters:
        in_c = eng[eng["_cluster"] == c]
        out_c = eng[eng["_cluster"] != c]
        n_c = len(in_c)
        pct_c = 100.0 * n_c / max(n_total, 1)

        cluster_rows: list[dict[str, Any]] = []
        raw_mwu_ps: list[float] = []
        for f in avail_features:
            vals_in = in_c[f].dropna().to_numpy(dtype=float)
            vals_out = out_c[f].dropna().to_numpy(dtype=float)
            mean_c = float(np.mean(vals_in))
            med_c = float(np.median(vals_in))
            q25_c = float(np.percentile(vals_in, 25))
            q75_c = float(np.percentile(vals_in, 75))
            iqr_c = q75_c - q25_c

            ov_mean, ov_sd = overall_stats[f]
            eff_d = (mean_c - ov_mean) / ov_sd if ov_sd > 1e-12 else 0.0

            u_stat, p_mwu = stats.mannwhitneyu(vals_in, vals_out, alternative="two-sided")
            # Rank-biserial correlation r_rb in [-1, 1]: exact non-parametric effect size for MWU
            rank_biserial = (2.0 * float(u_stat)) / max(len(vals_in) * len(vals_out), 1) - 1.0
            _, p_welch = stats.ttest_ind(vals_in, vals_out, equal_var=False)

            raw_mwu_ps.append(float(p_mwu))
            cluster_rows.append(
                {
                    "cluster": int(c),
                    "n": int(n_c),
                    "pct": round(pct_c, 2),
                    "feature": f,
                    "mean": round(mean_c, 4),
                    "median": round(med_c, 4),
                    "q25": round(q25_c, 4),
                    "q75": round(q75_c, 4),
                    "iqr": round(iqr_c, 4),
                    "overall_mean": round(ov_mean, 4),
                    "overall_sd": round(ov_sd, 4),
                    "effect_size_d": round(eff_d, 4),
                    "abs_effect_size_d": round(abs(eff_d), 4),
                    "rank_biserial_r": round(rank_biserial, 4),
                    "rest_mean": round(float(np.mean(vals_out)), 4),
                    "mwu_p_raw": float(p_mwu),
                    "welch_p_raw": float(p_welch),
                }
            )

        p_fdr, _ = benjamini_hochberg(raw_mwu_ps, q=0.05)
        for row, p_adj in zip(cluster_rows, p_fdr):
            row["fdr_p"] = float(p_adj)
        rows.extend(cluster_rows)

    df_prof = pd.DataFrame(rows)
    # Also apply global BH-FDR across all k * p one-vs-rest tests
    p_fdr_global, _ = benjamini_hochberg(df_prof["mwu_p_raw"].to_numpy(dtype=float), q=0.05)
    df_prof["fdr_p_global"] = p_fdr_global
    df_prof["is_distinguishing"] = (df_prof["fdr_p_global"] < 0.05) & (
        df_prof["abs_effect_size_d"] > 0.5
    )
    return df_prof.sort_values(
        ["cluster", "abs_effect_size_d"], ascending=[True, False]
    ).reset_index(drop=True)


def assign_personas(
    profiles_df: pd.DataFrame,
) -> tuple[dict[int, str], pd.DataFrame]:
    """
    Map numeric cluster IDs uniquely 1-to-1 to behavioral persona names via
    Hungarian assignment on standardized archetype signature scores.
    """
    clusters = sorted(profiles_df["cluster"].unique().tolist())
    pivot_d = profiles_df.pivot(index="cluster", columns="feature", values="effect_size_d").fillna(0.0)

    def _col(name: str) -> pd.Series:
        return pivot_d[name] if name in pivot_d.columns else pd.Series(0.0, index=pivot_d.index)

    archetype_scores = pd.DataFrame(index=pivot_d.index)
    archetype_scores["Morning Streaker"] = (
        1.5 * _col("share_sessions_morning")
        + 1.2 * _col("longest_streak_days")
        + 1.0 * _col("active_day_rate")
        - 0.5 * _col("days_since_last_active")
    )
    archetype_scores["Weekend Binger"] = (
        1.8 * _col("share_sessions_weekend")
        + 1.0 * _col("avg_session_minutes")
        - 0.6 * _col("active_day_rate")
    )
    archetype_scores["Social Competitor"] = (
        1.8 * _col("leaderboard_rate")
        + 1.0 * _col("lessons_completed_90d")
        + 0.8 * _col("sessions_per_week")
    )
    archetype_scores["Burst Crammer"] = (
        1.4 * _col("share_lessons_new_content")
        + 1.2 * _col("lessons_per_active_day")
        + 0.8 * _col("days_since_last_active")
        - 0.8 * _col("active_day_rate")
    )
    archetype_scores["Dormant Dabbler"] = (
        -1.2 * _col("sessions_per_week")
        - 1.2 * _col("lessons_completed_90d")
        - 1.0 * _col("active_day_rate")
        - 0.8 * _col("longest_streak_days")
        + 0.5 * _col("days_since_last_active")
    )

    archetype_names = list(archetype_scores.columns)
    persona_map: dict[int, str] = {}
    if len(clusters) == len(archetype_names):
        cost_matrix = -archetype_scores.loc[clusters, archetype_names].to_numpy(dtype=float)
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        for r, c in zip(row_ind, col_ind):
            persona_map[int(clusters[r])] = archetype_names[c]
    else:
        for c in clusters:
            best_name = str(archetype_scores.loc[c].idxmax())
            persona_map[int(c)] = best_name

    # Build summary persona card table
    summary_rows: list[dict[str, Any]] = []
    for c in clusters:
        pname = persona_map[int(c)]
        sub = profiles_df[profiles_df["cluster"] == c].sort_values(
            "abs_effect_size_d", ascending=False
        )
        n_c = int(sub["n"].iloc[0])
        pct_c = float(sub["pct"].iloc[0])
        dist_feats = sub[sub["is_distinguishing"]].head(5)
        if dist_feats.empty:
            dist_feats = sub.head(4)
        top_traits = "; ".join(
            f"{r['feature']} (d={r['effect_size_d']:+.2f})" for _, r in dist_feats.iterrows()
        )
        meta = PERSONA_CATALOG.get(pname, {})
        summary_rows.append(
            {
                "cluster": int(c),
                "persona_name": pname,
                "n": n_c,
                "pct": round(pct_c, 2),
                "defining_behaviors": top_traits,
                "product_lever": meta.get("lever", ""),
                "product_action": meta.get("action", ""),
                "experiment_metric": meta.get("metric", ""),
            }
        )

    return persona_map, pd.DataFrame(summary_rows)


def dunns_test_holm(values: np.ndarray, groups: np.ndarray) -> pd.DataFrame:
    """
    Exact Dunn's non-parametric post-hoc test with tie correction and Holm adjustment.
    """
    valid = ~np.isnan(values)
    vals = values[valid]
    grps = groups[valid]
    n_total = len(vals)

    ranks = stats.rankdata(vals, method="average")
    _, counts = np.unique(vals, return_counts=True)
    tie_counts = counts[counts > 1]
    tie_correction = float(np.sum(tie_counts**3 - tie_counts)) / (12.0 * max(n_total - 1, 1))
    base_var = n_total * (n_total + 1) / 12.0 - tie_correction

    unique_groups = sorted(np.unique(grps).tolist())
    mean_ranks = {g: float(np.mean(ranks[grps == g])) for g in unique_groups}
    group_sizes = {g: int(np.sum(grps == g)) for g in unique_groups}

    pairs: list[tuple[int, int, float, float]] = []
    for i in range(len(unique_groups)):
        for j in range(i + 1, len(unique_groups)):
            g1, g2 = unique_groups[i], unique_groups[j]
            se = np.sqrt(base_var * (1.0 / group_sizes[g1] + 1.0 / group_sizes[g2]))
            z = abs(mean_ranks[g1] - mean_ranks[g2]) / max(se, 1e-12)
            p_raw = float(2.0 * stats.norm.sf(z))
            pairs.append((int(g1), int(g2), float(z), p_raw))

    raw_ps = [p[3] for p in pairs]
    p_adj, rej = holm_bonferroni(raw_ps, alpha=0.05)

    out_rows = []
    for (g1, g2, z, p_raw), pa, rj in zip(pairs, p_adj, rej):
        out_rows.append(
            {
                "group_1": g1,
                "group_2": g2,
                "z_stat": round(z, 3),
                "p_raw": p_raw,
                "p_holm": float(pa),
                "reject_005": bool(rj),
            }
        )
    return pd.DataFrame(out_rows)


def run_hypothesis_tests(
    df_clean: pd.DataFrame,
    labels_clean: np.ndarray,
    features: Sequence[str] = DEFAULT_PROFILE_FEATURES,
    q: float = 0.10,
    random_state: int = 42,
    preprocessor: ClusteringPreprocessor | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run assumption checks (Shapiro-Wilk, Levene), omnibus ANOVA or Kruskal-Wallis
    with effect sizes (Cohen's f or epsilon^2), BH FDR at q=0.10, and post-hoc tests.
    """
    eng = _prepare_profile_frame(df_clean, preprocessor=preprocessor)

    grps = np.asarray(labels_clean, dtype=int)
    unique_grps = sorted(np.unique(grps).tolist())
    k = len(unique_grps)
    avail_features = [f for f in features if f in eng.columns]

    rng = np.random.RandomState(random_state)
    omnibus_rows: list[dict[str, Any]] = []
    posthoc_rows: list[dict[str, Any]] = []

    for feat in avail_features:
        vals = eng[feat].to_numpy(dtype=float)
        group_arrays = [vals[grps == g] for g in unique_grps]
        n_total = len(vals)

        # Shapiro-Wilk per cluster (cap at 5000 per scipy recommendation)
        shapiro_ps = []
        for arr in group_arrays:
            sub_arr = arr if len(arr) <= 5000 else rng.choice(arr, size=5000, replace=False)
            if np.std(sub_arr) < 1e-12:
                shapiro_ps.append(0.0)
            else:
                _, p_sw = stats.shapiro(sub_arr)
                shapiro_ps.append(float(p_sw))

        normal_ok = all(p > 0.05 for p in shapiro_ps)
        _, levene_p = stats.levene(*group_arrays)
        homo_ok = float(levene_p) > 0.05

        if normal_ok and homo_ok:
            stat_val, p_raw = stats.f_oneway(*group_arrays)
            grand_mean = float(np.mean(vals))
            ss_between = sum(len(a) * (float(np.mean(a)) - grand_mean) ** 2 for a in group_arrays)
            ss_total = float(np.sum((vals - grand_mean) ** 2))
            eta_sq = ss_between / max(ss_total, 1e-12)
            cohen_f = float(np.sqrt(eta_sq / max(1.0 - eta_sq, 1e-12)))
            test_name = "One-way ANOVA"
            eff_type = "Cohen_f"
            eff_val = cohen_f

            tuk = pairwise_tukeyhsd(vals, grps, alpha=0.05)
            tuk_df = pd.DataFrame(
                data=tuk._results_table.data[1:],
                columns=tuk._results_table.data[0],
            )
            n_sig_pairs = int(tuk_df["reject"].sum())
            for _, tr in tuk_df.iterrows():
                posthoc_rows.append(
                    {
                        "feature": feat,
                        "method": "Tukey HSD",
                        "group_1": int(tr["group1"]),
                        "group_2": int(tr["group2"]),
                        "p_adj": float(tr["p-adj"]),
                        "reject_005": bool(tr["reject"]),
                    }
                )
        else:
            stat_val, p_raw = stats.kruskal(*group_arrays)
            eps_sq = max(0.0, min(1.0, (float(stat_val) - k + 1.0) / max(n_total - k, 1)))
            test_name = "Kruskal-Wallis H"
            eff_type = "epsilon_sq"
            eff_val = eps_sq

            dunn_df = dunns_test_holm(vals, grps)
            n_sig_pairs = int(dunn_df["reject_005"].sum())
            for _, dr in dunn_df.iterrows():
                posthoc_rows.append(
                    {
                        "feature": feat,
                        "method": "Dunn-Holm",
                        "group_1": int(dr["group_1"]),
                        "group_2": int(dr["group_2"]),
                        "p_adj": float(dr["p_holm"]),
                        "reject_005": bool(dr["reject_005"]),
                    }
                )

        omnibus_rows.append(
            {
                "feature": feat,
                "test": test_name,
                "min_shapiro_p": round(float(min(shapiro_ps)), 4),
                "levene_p": round(float(levene_p), 4),
                "statistic": round(float(stat_val), 3),
                "p_raw": float(p_raw),
                "effect_size_type": eff_type,
                "effect_size": round(float(eff_val), 4),
                "significant_pairs_of_{}".format(k * (k - 1) // 2): n_sig_pairs,
            }
        )

    omni_df = pd.DataFrame(omnibus_rows)
    p_adj, rej = benjamini_hochberg(omni_df["p_raw"].to_numpy(), q=q)
    omni_df["p_fdr"] = p_adj
    omni_df["reject_fdr_q10"] = rej
    omni_df = omni_df.sort_values("effect_size", ascending=False).reset_index(drop=True)

    return omni_df, pd.DataFrame(posthoc_rows)


def run_external_validation(
    df_clean: pd.DataFrame,
    labels_clean: np.ndarray,
    persona_map: dict[int, str] | None = None,
    q: float = 0.10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Validate clusters against held-out external outcomes and demographics
    (never used in clustering): subscription, notifications, is_dormant,
    platform, country, and held-out xp_earned_90d / courses_active.
    """
    eng = engineer_behavioral_features(df_clean)
    eng["cluster"] = np.asarray(labels_clean, dtype=int)
    if persona_map is not None:
        eng["persona"] = eng["cluster"].map(persona_map)

    n = len(eng)
    test_rows: list[dict[str, Any]] = []

    for cat_col in ["subscription", "notifications_enabled", "is_dormant", "platform", "country"]:
        if cat_col not in eng.columns:
            continue
        ct = pd.crosstab(eng["cluster"], eng[cat_col])
        chi2, p_raw, dof, _ = stats.chi2_contingency(ct)
        min_dim = max(min(ct.shape) - 1, 1)
        cramers_v = float(np.sqrt(chi2 / (n * min_dim)))
        test_rows.append(
            {
                "external_variable": cat_col,
                "test": f"Chi-square (dof={dof})",
                "statistic": round(float(chi2), 3),
                "p_raw": float(p_raw),
                "effect_size_type": "Cramers_V",
                "effect_size": round(cramers_v, 4),
            }
        )

    if "signup_date" in eng.columns:
        signup_dt = pd.to_datetime(eng["signup_date"], errors="coerce")
        if signup_dt.notna().all():
            eng["tenure_days"] = (signup_dt.max() - signup_dt).dt.days.astype(float)

    for num_col in ["xp_earned_90d", "courses_active", "tenure_days"]:
        if num_col not in eng.columns:
            continue
        grps = [g[num_col].to_numpy(dtype=float) for _, g in eng.groupby("cluster")]
        k = len(grps)
        h_stat, p_raw = stats.kruskal(*grps)
        eps_sq = max(0.0, min(1.0, (float(h_stat) - k + 1.0) / max(n - k, 1)))
        test_rows.append(
            {
                "external_variable": num_col,
                "test": "Kruskal-Wallis H",
                "statistic": round(float(h_stat), 3),
                "p_raw": float(p_raw),
                "effect_size_type": "epsilon_sq",
                "effect_size": round(eps_sq, 4),
            }
        )

    ext_df = pd.DataFrame(test_rows)
    p_adj, rej = benjamini_hochberg(ext_df["p_raw"].to_numpy(), q=q)
    ext_df["p_fdr"] = p_adj
    ext_df["reject_fdr_q10"] = rej

    # Per-cluster external rate summary table
    agg_dict: dict[str, Any] = {
        "n": ("learner_id", "count"),
        "super_pct": ("subscription", lambda s: round(100.0 * (s == "super").mean(), 2)),
        "notifications_yes_pct": (
            "notifications_enabled",
            lambda s: round(100.0 * (s == "yes").mean(), 2),
        ),
        "dormant_pct": ("is_dormant", lambda s: round(100.0 * s.mean(), 2)),
        "median_xp_90d": ("xp_earned_90d", "median"),
        "ios_pct": ("platform", lambda s: round(100.0 * (s == "ios").mean(), 2)),
        "android_pct": ("platform", lambda s: round(100.0 * (s == "android").mean(), 2)),
        "web_pct": ("platform", lambda s: round(100.0 * (s == "web").mean(), 2)),
    }
    if "tenure_days" in eng.columns:
        agg_dict["median_tenure_days"] = ("tenure_days", "median")
    summary_rates = eng.groupby("cluster").agg(**agg_dict).reset_index()
    if persona_map is not None:
        summary_rates.insert(1, "persona_name", summary_rates["cluster"].map(persona_map))

    return ext_df, summary_rates


def run_confounder_adjusted_validation(
    df_clean: pd.DataFrame,
    labels_clean: np.ndarray,
    persona_map: dict[int, str],
    reference_persona: str = "Dormant Dabbler",
) -> tuple[pd.DataFrame, dict[str, float]]:
    """
    Multivariable Logistic Regression proving behavioral personas predict Super
    subscription independently of account tenure, country, platform, and push opt-in.

    Returns:
        or_df: Adjusted Odds Ratios, 95% CIs, and Wald p-values per persona vs reference.
        model_metrics: Baseline vs Full ROC-AUC, delta AUC, and Likelihood-Ratio p-value.
    """
    work = df_clean.copy()
    work["cluster"] = np.asarray(labels_clean, dtype=int)
    work["persona"] = work["cluster"].map(persona_map)
    work["is_super"] = (work["subscription"] == "super").astype(int)
    work["notif_yes"] = (work["notifications_enabled"] == "yes").astype(int)
    signup_dt = pd.to_datetime(work["signup_date"], errors="coerce")
    work["tenure_days"] = (signup_dt.max() - signup_dt).dt.days.astype(float)

    if reference_persona not in set(work["persona"]):
        reference_persona = sorted(work["persona"].unique())[0]

    base_formula = "is_super ~ tenure_days + notif_yes + C(platform) + C(country)"
    full_formula = (
        f'is_super ~ C(persona, Treatment(reference="{reference_persona}")) '
        "+ tenure_days + notif_yes + C(platform) + C(country)"
    )
    m_base = smf.logit(base_formula, data=work).fit(disp=False)
    m_full = smf.logit(full_formula, data=work).fit(disp=False)

    auc_base = float(roc_auc_score(work["is_super"], m_base.predict(work)))
    auc_full = float(roc_auc_score(work["is_super"], m_full.predict(work)))
    lr_stat = float(2.0 * (m_full.llf - m_base.llf))
    lr_df = int(m_full.df_model - m_base.df_model)
    lr_p = float(stats.chi2.sf(lr_stat, df=max(lr_df, 1)))

    ci_df = m_full.conf_int()
    or_rows: list[dict[str, Any]] = [
        {
            "persona_name": reference_persona,
            "adjusted_or": 1.0,
            "ci_low_95": 1.0,
            "ci_high_95": 1.0,
            "p_value": 1.0,
            "is_reference": True,
        }
    ]
    for param in m_full.params.index:
        if param.startswith("C(persona"):
            pname = param.split("[T.")[-1].rstrip("]")
            or_rows.append(
                {
                    "persona_name": pname,
                    "adjusted_or": round(float(np.exp(m_full.params[param])), 3),
                    "ci_low_95": round(float(np.exp(ci_df.loc[param, 0])), 3),
                    "ci_high_95": round(float(np.exp(ci_df.loc[param, 1])), 3),
                    "p_value": float(m_full.pvalues[param]),
                    "is_reference": False,
                }
            )

    or_df = pd.DataFrame(or_rows).sort_values("adjusted_or", ascending=False).reset_index(drop=True)
    metrics = {
        "baseline_auc_demographics_tenure": round(auc_base, 4),
        "full_auc_with_personas": round(auc_full, 4),
        "delta_auc": round(auc_full - auc_base, 4),
        "lr_chi2_stat": round(lr_stat, 2),
        "lr_df": lr_df,
        "lr_p_value": lr_p,
        "pseudo_r2_mcfadden_base": round(float(m_base.prsquared), 4),
        "pseudo_r2_mcfadden_full": round(float(m_full.prsquared), 4),
    }
    return or_df, metrics
