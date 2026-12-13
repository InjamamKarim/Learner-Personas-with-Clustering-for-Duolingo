"""Preprocessing, physical consistency auditing, and feature engineering."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

# Columns intentionally excluded from clustering and held out for profiling / external tests
DEMOGRAPHIC_COLS: list[str] = [
    "learner_id",
    "signup_date",
    "country",
    "platform",
    "subscription",
    "notifications_enabled",
]

RAW_NUMERIC_COLS: list[str] = [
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

# Imputation base columns (excludes xp_earned_90d only? Keep all raw behavioral numerics for accurate imputation)
IMPUTE_BASE_COLS: list[str] = [
    "courses_active",
    "days_active_last_30",
    "sessions_per_week",
    "avg_session_minutes",
    "longest_streak_days",
    "lessons_completed_90d",
    "share_sessions_weekend",
    "share_sessions_morning",
    "leaderboard_weeks_joined",
    "share_lessons_new_content",
    "days_since_last_active",
]

# Primary continuous behavioral clustering space (xp_earned_90d pruned for r>0.94 redundancy;
# algebraic log-ratio coupling between lessons_completed_90d & lessons_per_active_day is verified
# via VIF-pruned (<3.5) and PCA-6D orthogonalization sensitivity checks in src/clustering.py)
CLUSTERING_FEATURES: list[str] = [
    "sessions_per_week",
    "avg_session_minutes",
    "lessons_completed_90d",
    "lessons_per_active_day",
    "active_day_rate",
    "longest_streak_days",
    "share_sessions_morning",
    "share_sessions_weekend",
    "share_lessons_new_content",
    "days_since_last_active",
    "leaderboard_rate",
]

LOG_TRANSFORM_FEATURES: list[str] = [
    "sessions_per_week",
    "avg_session_minutes",
    "lessons_completed_90d",
    "lessons_per_active_day",
    "longest_streak_days",
    "days_since_last_active",
]

# Physical consistency thresholds (defended in pre-analysis-plan.md)
PHYSICAL_LIMITS: dict[str, float] = {
    "max_days_active_last_30": 30.0,
    "max_sessions_per_week": 84.0,       # > 12 sessions/day every single day
    "max_avg_session_minutes": 240.0,    # > 4 hours average per session
    "max_weekly_hours": 56.0,            # > 8 hours/day every single day
    "max_lessons_completed_90d": 3600.0, # > 40 lessons/day sustained over 90 days
    "max_days_since_last_active": 365.0, # > 1 year dormancy in 90d snapshot
    "max_leaderboard_weeks": 13.0,
}


def load_learners(path: str | Path = "data/learners.csv") -> pd.DataFrame:
    """Load the raw learner telemetry CSV and preserve row order."""
    df = pd.read_csv(path)
    return df


def _check_domain_and_physical_rules(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Evaluate individual physical and schema consistency predicates."""
    weekly_hours = (
        df["sessions_per_week"].fillna(0) * df["avg_session_minutes"].fillna(0) / 60.0
    )
    rules: dict[str, pd.Series] = {
        "days_active_out_of_bounds": (df["days_active_last_30"] < 0)
        | (df["days_active_last_30"] > PHYSICAL_LIMITS["max_days_active_last_30"]),
        "share_weekend_out_of_bounds": (df["share_sessions_weekend"] < 0)
        | (df["share_sessions_weekend"] > 1),
        "share_morning_out_of_bounds": (df["share_sessions_morning"] < 0)
        | (df["share_sessions_morning"] > 1),
        "share_new_content_out_of_bounds": (df["share_lessons_new_content"] < 0)
        | (df["share_lessons_new_content"] > 1),
        "leaderboard_out_of_bounds": (df["leaderboard_weeks_joined"] < 0)
        | (df["leaderboard_weeks_joined"] > PHYSICAL_LIMITS["max_leaderboard_weeks"]),
        "negative_activity": (df["sessions_per_week"] < 0)
        | (df["avg_session_minutes"].fillna(1.0) < 0)
        | (df["lessons_completed_90d"] < 0)
        | (df["xp_earned_90d"] < 0),
        "extreme_sessions_per_week (>84)": df["sessions_per_week"]
        > PHYSICAL_LIMITS["max_sessions_per_week"],
        "extreme_session_duration (>240m)": df["avg_session_minutes"].fillna(0)
        > PHYSICAL_LIMITS["max_avg_session_minutes"],
        "extreme_weekly_hours (>56h/wk)": weekly_hours
        > PHYSICAL_LIMITS["max_weekly_hours"],
        "extreme_lessons_90d (>3600)": df["lessons_completed_90d"]
        > PHYSICAL_LIMITS["max_lessons_completed_90d"],
        "extreme_dormancy (>365d)": df["days_since_last_active"]
        > PHYSICAL_LIMITS["max_days_since_last_active"],
    }
    return rules


def audit_physical_consistency(df: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """
    Audit accounts for physical impossibilities and schema nuances.

    Returns:
        is_impossible: Boolean mask (True = assign to cluster = -1).
        audit_table: DataFrame summarizing every rule, violation count, and action taken.
    """
    rules = _check_domain_and_physical_rules(df)
    is_impossible = pd.Series(False, index=df.index)
    rows: list[dict[str, object]] = []

    rule_descriptions = {
        "days_active_out_of_bounds": "days_active_last_30 < 0 or > 30",
        "share_weekend_out_of_bounds": "share_sessions_weekend not in [0, 1]",
        "share_morning_out_of_bounds": "share_sessions_morning not in [0, 1]",
        "share_new_content_out_of_bounds": "share_lessons_new_content not in [0, 1]",
        "leaderboard_out_of_bounds": "leaderboard_weeks_joined < 0 or > 13",
        "negative_activity": "Negative sessions, duration, lessons, or XP",
        "extreme_sessions_per_week (>84)": "sessions_per_week > 84 (>12 sessions/day)",
        "extreme_session_duration (>240m)": "avg_session_minutes > 240 (>4h/session)",
        "extreme_weekly_hours (>56h/wk)": "sessions_per_week * avg_session_minutes / 60 > 56",
        "extreme_lessons_90d (>3600)": "lessons_completed_90d > 3600 (>40/day for 90d)",
        "extreme_dormancy (>365d)": "days_since_last_active > 365",
    }

    for key, mask in rules.items():
        is_impossible = is_impossible | mask
        rows.append(
            {
                "check": key,
                "condition": rule_descriptions[key],
                "violated_count": int(mask.sum()),
                "pct_of_total": round(100.0 * float(mask.mean()), 2),
                "handling": "Assign cluster = -1 (excluded from fit)",
            }
        )

    # Documented schema nuances (audited explicitly, retained in clean cohort)
    xp_per_lesson = df["xp_earned_90d"] / df["lessons_completed_90d"].replace(0, np.nan)
    nuances = [
        (
            "longest_streak_gt_90",
            "longest_streak_days > 90 (lifetime cumulative streak, not 90d-capped)",
            int((df["longest_streak_days"] > 90).sum()),
        ),
        (
            "window_overlap_recency",
            "days_since_last_active > 30 with days_active_last_30 > 0",
            int(((df["days_since_last_active"] > 30) & (df["days_active_last_30"] > 0)).sum()),
        ),
        (
            "high_xp_per_lesson",
            "xp_earned_90d / lessons_completed_90d > 100 (low lesson count + XP boosts)",
            int((xp_per_lesson > 100).sum()),
        ),
    ]
    if "signup_date" in df.columns:
        signup_dt = pd.to_datetime(df["signup_date"], errors="coerce")
        if signup_dt.notna().any():
            tenure_days = (signup_dt.max() - signup_dt).dt.days
            streak_gt_tenure = int((df["longest_streak_days"] > tenure_days).sum())
            nuances.append(
                (
                    "streak_exceeds_tenure",
                    "longest_streak_days > (max_signup_date - signup_date) (snapshot anchor / synthetic lag)",
                    streak_gt_tenure,
                )
            )
    for name, cond, cnt in nuances:
        rows.append(
            {
                "check": name,
                "condition": cond,
                "violated_count": cnt,
                "pct_of_total": round(100.0 * cnt / max(len(df), 1), 2),
                "handling": "Retained (documented schema nuance)",
            }
        )

    rows.append(
        {
            "check": "TOTAL_EXTREME_CLUSTER_-1",
            "condition": "Union of physical / bot impossibility rules",
            "violated_count": int(is_impossible.sum()),
            "pct_of_total": round(100.0 * float(is_impossible.mean()), 2),
            "handling": "Assigned cluster = -1",
        }
    )

    return is_impossible, pd.DataFrame(rows)


def get_violation_reasons(df: pd.DataFrame) -> pd.Series:
    """Return a semicolon-separated string of violated physical rules per row."""
    rules = _check_domain_and_physical_rules(df)
    reasons = pd.Series("", index=df.index, dtype=object)
    for key, mask in rules.items():
        reasons = np.where(
            mask,
            np.where(reasons == "", key, reasons + "; " + key),
            reasons,
        )
    return pd.Series(reasons, index=df.index, dtype=object).replace("", "clean")


def audit_missingness(df: pd.DataFrame) -> pd.DataFrame:
    """Compute column missing rates and test MCAR against recency & categoricals."""
    records: list[dict[str, object]] = []
    for col in df.columns:
        n_miss = int(df[col].isna().sum())
        pct = 100.0 * n_miss / max(len(df), 1)
        rec: dict[str, object] = {
            "column": col,
            "missing_count": n_miss,
            "missing_pct": round(pct, 3),
            "r_vs_days_since_active": np.nan,
            "p_vs_days_since_active": np.nan,
            "chi2_p_vs_subscription": np.nan,
            "chi2_p_vs_platform": np.nan,
        }
        if n_miss > 0 and n_miss < len(df):
            indicator = df[col].isna().astype(int)
            r, p_pb = stats.pointbiserialr(indicator, df["days_since_last_active"])
            rec["r_vs_days_since_active"] = round(float(r), 4)
            rec["p_vs_days_since_active"] = round(float(p_pb), 4)
            for cat_col, key in [
                ("subscription", "chi2_p_vs_subscription"),
                ("platform", "chi2_p_vs_platform"),
            ]:
                if cat_col in df.columns:
                    ct = pd.crosstab(indicator, df[cat_col])
                    _, p_chi, _, _ = stats.chi2_contingency(ct)
                    rec[key] = round(float(p_chi), 4)
        records.append(rec)
    return pd.DataFrame(records)


def compute_distribution_diagnostics(
    df: pd.DataFrame, cols: Sequence[str] | None = None
) -> pd.DataFrame:
    """
    Compute skewness, excess kurtosis, log1p skewness, and MLE Log-Normal vs Gamma AIC.
    """
    if cols is None:
        cols = RAW_NUMERIC_COLS
    rows: list[dict[str, object]] = []
    for col in cols:
        s = df[col].dropna().astype(float)
        sk_raw = float(stats.skew(s))
        kurt_raw = float(stats.kurtosis(s))
        sk_log = float(stats.skew(np.log1p(np.clip(s, a_min=0, a_max=None))))

        aic_ln = np.nan
        aic_gamma = np.nan
        better_dist = "N/A (bounded/discrete)"
        if sk_raw > 2.0:
            s_pos = s[s > 0]
            if len(s_pos) >= 20:
                shape_ln, loc_ln, scale_ln = stats.lognorm.fit(s_pos, floc=0)
                ll_ln = float(np.sum(stats.lognorm.logpdf(s_pos, shape_ln, loc=loc_ln, scale=scale_ln)))
                aic_ln = 4.0 - 2.0 * ll_ln

                a_g, loc_g, scale_g = stats.gamma.fit(s_pos, floc=0)
                ll_g = float(np.sum(stats.gamma.logpdf(s_pos, a_g, loc=loc_g, scale=scale_g)))
                aic_gamma = 4.0 - 2.0 * ll_g
                better_dist = "Log-Normal" if aic_ln < aic_gamma else "Gamma"

        transform = "log1p" if sk_raw > 2.0 else "none (keep scale)"
        rows.append(
            {
                "feature": col,
                "skew_raw": round(sk_raw, 3),
                "excess_kurtosis_raw": round(kurt_raw, 3),
                "skew_log1p": round(sk_log, 3),
                "aic_lognormal": round(aic_ln, 1) if not np.isnan(aic_ln) else np.nan,
                "aic_gamma": round(aic_gamma, 1) if not np.isnan(aic_gamma) else np.nan,
                "delta_aic_gamma_minus_ln": (
                    round(aic_gamma - aic_ln, 1)
                    if not (np.isnan(aic_ln) or np.isnan(aic_gamma))
                    else np.nan
                ),
                "mle_preferred": better_dist,
                "transformation": transform,
            }
        )
    return pd.DataFrame(rows)


def compute_vif(df_features: pd.DataFrame) -> pd.DataFrame:
    """Compute Variance Inflation Factor for each numeric column."""
    X = df_features.dropna().to_numpy(dtype=float)
    cols = list(df_features.columns)
    vifs: list[dict[str, object]] = []
    for i, col in enumerate(cols):
        y = X[:, i]
        X_other = np.delete(X, i, axis=1)
        if X_other.shape[1] == 0:
            vif_val = 1.0
        else:
            reg = LinearRegression().fit(X_other, y)
            r2 = float(reg.score(X_other, y))
            vif_val = 1.0 / max(1.0 - r2, 1e-12)
        vifs.append({"feature": col, "vif": round(vif_val, 2)})
    return pd.DataFrame(vifs).sort_values("vif", ascending=False).reset_index(drop=True)


def engineer_behavioral_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-grounded behavioral features from cleaned raw learner metrics."""
    out = df.copy()
    if "days_active_last_30" in out.columns and "lessons_completed_90d" in out.columns:
        active_days_denom = np.maximum(out["days_active_last_30"].astype(float), 1.0)
        out["lessons_per_active_day"] = out["lessons_completed_90d"] / active_days_denom
    if "days_active_last_30" in out.columns:
        out["active_day_rate"] = out["days_active_last_30"] / 30.0
    if "share_lessons_new_content" in out.columns:
        out["new_content_rate"] = out["share_lessons_new_content"]
    if "days_since_last_active" in out.columns:
        out["is_dormant"] = (out["days_since_last_active"] > 14).astype(int)
    if "leaderboard_weeks_joined" in out.columns:
        out["leaderboard_rate"] = out["leaderboard_weeks_joined"] / 13.0
    if "sessions_per_week" in out.columns and "avg_session_minutes" in out.columns:
        out["weekly_hours"] = (
            out["sessions_per_week"] * out["avg_session_minutes"] / 60.0
        )
    if "xp_earned_90d" in out.columns and "lessons_completed_90d" in out.columns:
        out["xp_per_lesson"] = out["xp_earned_90d"] / np.maximum(
            out["lessons_completed_90d"].astype(float), 1.0
        )
    return out


def safe_log1p(values: pd.Series | np.ndarray) -> np.ndarray:
    """Apply np.log1p safely after validating non-negativity."""
    arr = np.asarray(values, dtype=float)
    if np.any(arr < 0):
        raise ValueError("log1p requires non-negative values.")
    return np.log1p(arr)


@dataclass
class ClusteringPreprocessor:
    """
    Reproducible preprocessing pipeline fitted strictly on physically valid learners.

    Sequence:
    1. Fit IterativeImputer on clean raw columns (to impute MCAR missing avg_session_minutes).
    2. Engineer behavioral features.
    3. Compute [q_low, q_high] winsorization bounds on clean data for right-skewed cols.
    4. Winsorize -> log1p -> StandardScaler.
    """

    features: list[str] = field(default_factory=lambda: list(CLUSTERING_FEATURES))
    log_cols: list[str] = field(default_factory=lambda: list(LOG_TRANSFORM_FEATURES))
    winsorize: bool = True
    winsor_quantiles: tuple[float, float] = (0.01, 0.99)
    random_state: int = 42

    imputer_: IterativeImputer | None = field(init=False, default=None)
    impute_cols_: list[str] = field(init=False, default_factory=lambda: list(IMPUTE_BASE_COLS))
    winsor_bounds_: dict[str, tuple[float, float]] = field(init=False, default_factory=dict)
    winsor_counts_: pd.DataFrame | None = field(init=False, default=None)
    scaler_: StandardScaler = field(init=False, default_factory=StandardScaler)
    feature_means_: dict[str, float] = field(init=False, default_factory=dict)
    feature_stds_: dict[str, float] = field(init=False, default_factory=dict)

    def _prepare_imputed_engineered(self, df: pd.DataFrame, fit_imputer: bool) -> pd.DataFrame:
        work = df.copy()
        avail_impute_cols = [c for c in self.impute_cols_ if c in work.columns]
        if fit_imputer:
            self.impute_cols_ = avail_impute_cols
            self.imputer_ = IterativeImputer(
                random_state=self.random_state, max_iter=25
            )
            imputed = self.imputer_.fit_transform(work[self.impute_cols_])
        else:
            if self.imputer_ is None:
                raise RuntimeError("Preprocessor must be fitted before transform().")
            imputed = self.imputer_.transform(work[self.impute_cols_])

        imputed_df = pd.DataFrame(imputed, columns=self.impute_cols_, index=work.index)
        if "avg_session_minutes" in imputed_df.columns:
            imputed_df["avg_session_minutes"] = imputed_df["avg_session_minutes"].clip(
                lower=1.0
            )
        for col in self.impute_cols_:
            work[col] = imputed_df[col]
        return engineer_behavioral_features(work)

    def fit(self, df_clean: pd.DataFrame) -> "ClusteringPreprocessor":
        """Fit imputer, winsorization bounds, and StandardScaler on clean data only."""
        eng = self._prepare_imputed_engineered(df_clean, fit_imputer=True)

        self.winsor_bounds_ = {}
        winsor_rows: list[dict[str, object]] = []
        active_log_cols = [c for c in self.log_cols if c in self.features]

        if self.winsorize:
            q_lo, q_hi = self.winsor_quantiles
            for col in active_log_cols:
                s_col = eng[col].astype(float)
                lo = float(s_col.quantile(q_lo))
                hi = float(s_col.quantile(q_hi))
                self.winsor_bounds_[col] = (lo, hi)
                n_lo = int((s_col < lo).sum())
                n_hi = int((s_col > hi).sum())
                winsor_rows.append(
                    {
                        "feature": col,
                        "p01_bound": round(lo, 4),
                        "p99_bound": round(hi, 4),
                        "clipped_low": n_lo,
                        "clipped_high": n_hi,
                        "total_clipped": n_lo + n_hi,
                    }
                )
                eng[col] = s_col.clip(lower=lo, upper=hi)

        self.winsor_counts_ = pd.DataFrame(winsor_rows)

        X_mat = eng[self.features].copy()
        for col in active_log_cols:
            X_mat[col] = safe_log1p(X_mat[col])

        self.scaler_ = StandardScaler()
        self.scaler_.fit(X_mat.to_numpy(dtype=float))
        self.feature_means_ = {
            f: float(m) for f, m in zip(self.features, self.scaler_.mean_)
        }
        self.feature_stds_ = {
            f: float(s) for f, s in zip(self.features, self.scaler_.scale_)
        }
        return self

    def transform_to_unscaled_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply imputation, engineering, winsorization, and log1p (before z-scoring)."""
        eng = self._prepare_imputed_engineered(df, fit_imputer=False)
        X_mat = eng[self.features].copy()
        active_log_cols = [c for c in self.log_cols if c in self.features]
        for col in active_log_cols:
            s_col = X_mat[col].astype(float)
            if self.winsorize and col in self.winsor_bounds_:
                lo, hi = self.winsor_bounds_[col]
                s_col = s_col.clip(lower=lo, upper=hi)
            X_mat[col] = safe_log1p(s_col)
        return X_mat

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform learner records into the standardized clustering feature space."""
        X_mat = self.transform_to_unscaled_frame(df)
        return self.scaler_.transform(X_mat.to_numpy(dtype=float))

    def fit_transform(self, df_clean: pd.DataFrame) -> np.ndarray:
        """Fit on clean records and return standardized matrix."""
        self.fit(df_clean)
        return self.transform(df_clean)

    def inverse_transform_centroids(self, centroids_scaled: np.ndarray) -> pd.DataFrame:
        """Back-transform z-scored centroids into original behavioral units."""
        unscaled = self.scaler_.inverse_transform(centroids_scaled)
        df_c = pd.DataFrame(unscaled, columns=self.features)
        for col in self.log_cols:
            if col in df_c.columns:
                df_c[col] = np.expm1(df_c[col])
        return df_c


def get_clean_subset(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Convenience helper returning (df_clean, is_impossible_mask, audit_table)."""
    is_impossible, audit_table = audit_physical_consistency(df)
    df_clean = df.loc[~is_impossible].copy()
    return df_clean, is_impossible, audit_table


def triage_extreme_accounts(df_raw: pd.DataFrame, is_impossible: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Separate isolated cluster = -1 accounts into two actionable operational tiers:
      - Tier -1A (Suspected Automated XP Bot): >84 sessions/wk with micro-sessions (<3 min).
      - Tier -1B (Telemetry / Power-User / Shared Anomaly): long idle-tab durations (>240m),
        shared family/classroom accounts, or extreme volume with high paying Super share.

    Prevents false-positive bans on high-LTV paying Super subscribers.
    """
    ext = df_raw.loc[is_impossible].copy()
    ext["violated_constraints"] = get_violation_reasons(ext)
    is_micro_bot = (ext["sessions_per_week"] > PHYSICAL_LIMITS["max_sessions_per_week"]) & (
        ext["avg_session_minutes"].fillna(99.0) < 3.0
    )
    ext["triage_tier"] = np.where(
        is_micro_bot,
        "-1A: Suspected Automated XP Bot",
        "-1B: Telemetry / Power-User / Shared Anomaly",
    )
    ext["recommended_routing"] = np.where(
        is_micro_bot,
        "Trust & Safety abuse review + suppress from leaderboards, CRM, and A/B tests",
        "Telemetry QA (cap idle-tab session timers) + protect VIP Super accounts from auto-ban",
    )

    summary = (
        ext.groupby(["triage_tier", "recommended_routing"], as_index=False)
        .agg(
            n=("learner_id", "count"),
            super_pct=("subscription", lambda s: round(100.0 * (s == "super").mean(), 2)),
            median_sessions_wk=("sessions_per_week", "median"),
            median_session_min=("avg_session_minutes", "median"),
            median_lessons_90d=("lessons_completed_90d", "median"),
        )
    )
    return ext, summary
