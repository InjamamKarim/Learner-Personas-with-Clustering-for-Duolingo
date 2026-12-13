"""Executive unit economics, CUPED-adjusted A/B power analysis, and ROI prioritization."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def two_proportion_sample_size_per_arm(
    p_baseline: float,
    mde_abs: float,
    alpha: float = 0.05,
    power: float = 0.80,
    cuped_rho: float = 0.0,
) -> int:
    """
    Two-sided two-proportion z-test sample size per arm, with optional CUPED
    pre-experiment covariate variance reduction factor (1 - rho^2).
    """
    p1 = float(np.clip(p_baseline, 1e-4, 1.0 - 1e-4))
    p2 = float(np.clip(p1 + mde_abs, 1e-4, 1.0 - 1e-4))
    if abs(p2 - p1) < 1e-9:
        return 0
    z_alpha = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z_beta = float(stats.norm.ppf(power))
    p_bar = 0.5 * (p1 + p2)
    num = (
        z_alpha * math.sqrt(2.0 * p_bar * (1.0 - p_bar))
        + z_beta * math.sqrt(p1 * (1.0 - p1) + p2 * (1.0 - p2))
    ) ** 2
    n_raw = num / ((p2 - p1) ** 2)
    variance_factor = max(1.0 - float(cuped_rho) ** 2, 0.25)
    return int(math.ceil(n_raw * variance_factor))


# Experiment specs grounded in empirical cohort behavior & realistic consumer-edtech lifts
EXPERIMENT_SPECS: dict[str, dict[str, Any]] = {
    "Social Competitor": {
        "wave": "Wave 1 (Days 1–30: Quick Win)",
        "initiative": "Sunday League Promotion & Super XP-Boost Bundle",
        "channel": "In-App League Modal + Push (72% opted-in)",
        "primary_kpi": "4-week Super upgrade / renewal retention rate",
        "baseline_source": "super_pct",
        "mde_abs": 0.020,  # +2.0pp on ~42.2% baseline
        "lift_conservative_pp": 0.010,
        "lift_base_pp": 0.020,
        "lift_optimistic_pp": 0.035,
        "value_mechanism": "Incremental Super upgrades & retained renewals",
        "eng_effort_weeks": 2.0,
        "eng_cost_usd": 18000.0,
        "guardrails": "League opt-out rate, XP-boost refund rate, D14 session frequency",
    },
    "Morning Streaker": {
        "wave": "Wave 1 (Days 1–30: Quick Win)",
        "initiative": "8:00 AM Local-Time Streak Shield + Super Freeze Upsell",
        "channel": "Push Notification (76.5% opted-in) + Morning Widget",
        "primary_kpi": "14-day Super trial-to-paid & streak retention rate",
        "baseline_source": "super_pct",
        "mde_abs": 0.015,  # +1.5pp on ~24.5% baseline
        "lift_conservative_pp": 0.008,
        "lift_base_pp": 0.015,
        "lift_optimistic_pp": 0.025,
        "value_mechanism": "Incremental Super conversions via streak-protection value",
        "eng_effort_weeks": 1.5,
        "eng_cost_usd": 14000.0,
        "guardrails": "Push notification disable rate (< +0.3pp), D7 streak break rate",
    },
    "Weekend Binger": {
        "wave": "Wave 2 (Days 31–60: Habit Conversion)",
        "initiative": "Suppress Weekday Guilt Nudges + Friday-Eve Weekend Quest",
        "channel": "Push Schedule Overhaul (75.8% opted-in)",
        "primary_kpi": "14-day Super conversion via deep-session unlimited hearts",
        "baseline_source": "super_pct",
        "mde_abs": 0.012,  # +1.2pp on ~8.4% baseline (high-effort 44m sessions!)
        "lift_conservative_pp": 0.006,
        "lift_base_pp": 0.012,
        "lift_optimistic_pp": 0.022,
        "value_mechanism": "Monetize high-effort 44m/session users via Unlimited Hearts",
        "eng_effort_weeks": 2.5,
        "eng_cost_usd": 22000.0,
        "guardrails": "Push opt-out rate (target: decrease), weekday DAU cannibalization",
    },
    "Burst Crammer": {
        "wave": "Wave 2 (Days 31–60: Habit Conversion)",
        "initiative": "Post-Burst 5-Min Weekday 'Speed Review' Habit Bridge",
        "channel": "In-App Post-Lesson Prompt + Push (72.2% opted-in)",
        "primary_kpi": "21-day non-dormancy (active <=14d) & Super conversion",
        "baseline_source": "non_dormant_pct",
        "mde_abs": 0.025,  # +2.5pp on ~20.4% non-dormant rate -> converts to Super at baseline rate
        "lift_conservative_pp": 0.004,  # Net Super conversion lift via retained habit
        "lift_base_pp": 0.009,
        "lift_optimistic_pp": 0.016,
        "value_mechanism": "Prevent 79.6% dormancy drop-off & graduate high-lesson bursts into habits",
        "eng_effort_weeks": 3.5,
        "eng_cost_usd": 32000.0,
        "guardrails": "Lesson completion rate, new-content progression velocity",
    },
    "Dormant Dabbler": {
        "wave": "Wave 3 (Days 61–90: Channel-Smart Win-Back)",
        "initiative": "2-Min Comeback Lesson via Email/In-App (Bypass Push-Off 65%)",
        "channel": "Email + In-App Banner (65.3% push disabled!)",
        "primary_kpi": "14-day reactivation rate (>=1 lesson completed)",
        "baseline_source": "non_dormant_pct",
        "mde_abs": 0.020,  # +2.0pp reactivation
        "lift_conservative_pp": 0.002,  # Conservative downstream Super lift
        "lift_base_pp": 0.005,
        "lift_optimistic_pp": 0.010,
        "value_mechanism": "Low-cost email reactivation & stop wasted push sends to opted-out cohort",
        "eng_effort_weeks": 3.0,
        "eng_cost_usd": 26000.0,
        "guardrails": "Email unsubscribe rate (< 0.5%), spam complaint rate, app uninstalls",
    },
}


def build_experimentation_charter(
    ext_rates_df: pd.DataFrame,
    addressable_mau: int = 1_000_000,
    alpha: float = 0.05,
    power: float = 0.80,
    cuped_rho: float = 0.50,
    weekly_traffic_exposure_frac: float = 0.35,
) -> pd.DataFrame:
    """
    Build a statistically powered A/B Experimentation Charter per persona.

    Reports nominal (alpha=0.05) and Bonferroni FWER-corrected (alpha=0.01 for 5 concurrent
    experiments) sample sizes per arm, CUPED-reduced sample sizes, and estimated runtime weeks.
    """
    total_n = float(ext_rates_df["n"].sum())
    n_experiments = len(ext_rates_df)
    alpha_fwer = alpha / max(n_experiments, 1)

    rows: list[dict[str, Any]] = []
    for _, r in ext_rates_df.iterrows():
        pname = str(r["persona_name"])
        spec = EXPERIMENT_SPECS.get(pname)
        if spec is None:
            continue

        share = float(r["n"]) / max(total_n, 1.0)
        cohort_mau = int(round(addressable_mau * share))
        notif_reach = float(r["notifications_yes_pct"]) / 100.0

        if spec["baseline_source"] == "super_pct":
            p_base = float(r["super_pct"]) / 100.0
        else:
            p_base = 1.0 - float(r["dormant_pct"]) / 100.0

        mde = float(spec["mde_abs"])
        n_arm_raw = two_proportion_sample_size_per_arm(p_base, mde, alpha=alpha, power=power, cuped_rho=0.0)
        n_arm_cuped = two_proportion_sample_size_per_arm(
            p_base, mde, alpha=alpha, power=power, cuped_rho=cuped_rho
        )
        n_arm_fwer_cuped = two_proportion_sample_size_per_arm(
            p_base, mde, alpha=alpha_fwer, power=power, cuped_rho=cuped_rho
        )

        # Effective weekly reachable traffic for 50/50 split (2 arms)
        effective_reach = 0.85 if "Email" in spec["channel"] else max(notif_reach, 0.50)
        weekly_exposed = max(cohort_mau * effective_reach * weekly_traffic_exposure_frac, 1.0)
        runtime_weeks_cuped = max(2.0, round((2.0 * n_arm_fwer_cuped) / weekly_exposed, 1))

        rows.append(
            {
                "persona_name": pname,
                "wave": spec["wave"],
                "cohort_share_pct": round(100.0 * share, 2),
                "cohort_size_per_1m": cohort_mau,
                "push_opt_in_pct": round(100.0 * notif_reach, 1),
                "channel": spec["channel"],
                "primary_kpi": spec["primary_kpi"],
                "baseline_rate_pct": round(100.0 * p_base, 2),
                "mde_pp": round(100.0 * mde, 2),
                "n_per_arm_raw_a05": n_arm_raw,
                "n_per_arm_cuped_a05": n_arm_cuped,
                "n_per_arm_cuped_fwer": n_arm_fwer_cuped,
                "est_runtime_weeks_1m_mau": runtime_weeks_cuped,
                "guardrails": spec["guardrails"],
            }
        )

    return pd.DataFrame(rows).sort_values(["wave", "cohort_share_pct"], ascending=[True, False]).reset_index(drop=True)


def build_business_impact_model(
    ext_rates_df: pd.DataFrame,
    addressable_mau: int = 1_000_000,
    super_annual_net_arpu_usd: float = 60.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Compute transparent, scenario-bounded unit economics and ROI prioritization
    per persona, scaled to `addressable_mau` active learners.

    All lift numbers are explicitly framed as pre-experiment sensitivity scenarios
    (Conservative / Base / Optimistic) to guide prioritization—NOT causal promises.
    """
    total_n = float(ext_rates_df["n"].sum())
    rows: list[dict[str, Any]] = []

    for _, r in ext_rates_df.iterrows():
        pname = str(r["persona_name"])
        spec = EXPERIMENT_SPECS.get(pname)
        if spec is None:
            continue

        share = float(r["n"]) / max(total_n, 1.0)
        cohort_mau = int(round(addressable_mau * share))
        super_rate = float(r["super_pct"]) / 100.0
        notif_rate = float(r["notifications_yes_pct"]) / 100.0
        dormant_rate = float(r["dormant_pct"]) / 100.0

        # Reachable fraction that receives the tailored intervention
        reachable_frac = 0.80 if "Email" in spec["channel"] else notif_rate
        reachable_users = cohort_mau * reachable_frac

        inc_subs_cons = reachable_users * float(spec["lift_conservative_pp"])
        inc_subs_base = reachable_users * float(spec["lift_base_pp"])
        inc_subs_opt = reachable_users * float(spec["lift_optimistic_pp"])

        arr_cons = inc_subs_cons * super_annual_net_arpu_usd
        arr_base = inc_subs_base * super_annual_net_arpu_usd
        arr_opt = inc_subs_opt * super_annual_net_arpu_usd

        eng_cost = float(spec["eng_cost_usd"])
        roi_base = (arr_base - eng_cost) / max(eng_cost, 1.0)
        arr_per_eng_week = arr_base / max(float(spec["eng_effort_weeks"]), 0.5)

        rows.append(
            {
                "persona_name": pname,
                "wave": spec["wave"],
                "initiative": spec["initiative"],
                "cohort_share_pct": round(100.0 * share, 2),
                "cohort_mau": cohort_mau,
                "current_super_pct": round(100.0 * super_rate, 2),
                "dormancy_pct": round(100.0 * dormant_rate, 2),
                "push_opt_in_pct": round(100.0 * notif_rate, 2),
                "reachable_users": int(round(reachable_users)),
                "inc_arr_conservative_usd": round(arr_cons, 0),
                "inc_arr_base_usd": round(arr_base, 0),
                "inc_arr_optimistic_usd": round(arr_opt, 0),
                "eng_effort_weeks": float(spec["eng_effort_weeks"]),
                "eng_cost_usd": eng_cost,
                "base_roi_multiple": round(roi_base, 1),
                "base_arr_per_eng_week_usd": round(arr_per_eng_week, 0),
                "value_mechanism": spec["value_mechanism"],
            }
        )

    impact_df = pd.DataFrame(rows).sort_values("base_arr_per_eng_week_usd", ascending=False).reset_index(drop=True)
    impact_df.insert(0, "priority_rank", range(1, len(impact_df) + 1))

    # Channel & CRM waste audit (scaled to addressable_mau)
    wknd_share = float(ext_rates_df.loc[ext_rates_df["persona_name"] == "Weekend Binger", "n"].sum()) / max(total_n, 1.0)
    dorm_row = ext_rates_df.loc[ext_rates_df["persona_name"] == "Dormant Dabbler"]
    dorm_share = float(dorm_row["n"].sum()) / max(total_n, 1.0)
    dorm_push_off = (1.0 - float(dorm_row["notifications_yes_pct"].iloc[0]) / 100.0) if len(dorm_row) else 0.65

    # Uniform daily push sends ~5 weekday pushes/wk * 52 = 260 weekday guilt pushes/yr to Weekend Bingers
    wasted_weekday_pushes_yr = int(round(addressable_mau * wknd_share * 0.75 * 5 * 52))
    unreachable_dormant_users = int(round(addressable_mau * dorm_share * dorm_push_off))

    portfolio_summary = {
        "addressable_mau": int(addressable_mau),
        "super_annual_net_arpu_usd": float(super_annual_net_arpu_usd),
        "total_inc_arr_conservative_usd": float(impact_df["inc_arr_conservative_usd"].sum()),
        "total_inc_arr_base_usd": float(impact_df["inc_arr_base_usd"].sum()),
        "total_inc_arr_optimistic_usd": float(impact_df["inc_arr_optimistic_usd"].sum()),
        "total_eng_cost_usd": float(impact_df["eng_cost_usd"].sum()),
        "total_eng_effort_weeks": float(impact_df["eng_effort_weeks"].sum()),
        "portfolio_base_roi_multiple": round(
            (float(impact_df["inc_arr_base_usd"].sum()) - float(impact_df["eng_cost_usd"].sum()))
            / max(float(impact_df["eng_cost_usd"].sum()), 1.0),
            1,
        ),
        "wasted_weekday_guilt_pushes_per_yr": wasted_weekday_pushes_yr,
        "push_unreachable_dormant_dabblers": unreachable_dormant_users,
        "epistemic_caveat": (
            "All incremental ARR figures are pre-experiment hypothesis scenarios scaled to "
            f"{addressable_mau:,} MAU at ${super_annual_net_arpu_usd:.0f} net Super ARPU; "
            "actual lift must be verified via the powered A/B Experimentation Charter."
        ),
    }
    return impact_df, portfolio_summary
