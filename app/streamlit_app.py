"""Interactive Executive & ML Engineer Studio for Duolingo Learner Personas."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Ensure repo root is importable when launched via `streamlit run app/streamlit_app.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.business import build_business_impact_model, build_experimentation_charter
from src.preprocessing import (
    audit_physical_consistency,
    get_violation_reasons,
    load_learners,
    triage_extreme_accounts,
)
from src.profiling import PERSONA_CATALOG
from src.visualize import (
    _color_for_persona,
    build_plotly_3d_scatter,
    build_plotly_feature_violin,
    build_plotly_parallel_coords,
    build_plotly_radar,
)

st.set_page_config(
    page_title="Duolingo Learner Personas — Executive & ML Studio",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_data
def load_app_assets():
    df_raw = load_learners(ROOT_DIR / "data" / "learners.csv")
    clusters_df = pd.read_csv(ROOT_DIR / "clusters.csv")
    artifact = joblib.load(ROOT_DIR / "models" / "clustering_pipeline.joblib")
    rep = ROOT_DIR / "reports"

    with open(rep / "clustering_summary.json") as f:
        summary = json.load(f)
    with open(rep / "confounder_validation_metrics.json") as f:
        or_metrics = json.load(f)
    with open(rep / "production_benchmark.json") as f:
        prod_bench = json.load(f)

    sql_preview = (rep / "score_personas.sql").read_text() if (rep / "score_personas.sql").exists() else ""

    persona_cards = pd.read_csv(rep / "persona_cards.csv")
    omnibus_df = pd.read_csv(rep / "omnibus_hypothesis_tests.csv")
    ext_rates_df = pd.read_csv(rep / "external_validation_rates.csv")
    ext_tests_df = pd.read_csv(rep / "external_validation_tests.csv")
    profiles_df = pd.read_csv(rep / "cluster_profiles_detailed.csv")
    or_df = pd.read_csv(rep / "confounder_adjusted_odds_ratios.csv")
    jaccard_df = pd.read_csv(rep / "per_cluster_jaccard.csv")
    corridors_df = pd.read_csv(rep / "transition_corridors.csv")
    tiers_df = pd.read_csv(rep / "production_tier_comparison.csv")
    drift_healthy = pd.read_csv(rep / "drift_healthy_check.csv")
    drift_stress = pd.read_csv(rep / "drift_stress_test.csv")
    triage_summary = pd.read_csv(rep / "extreme_triage_summary.csv")

    merged = df_raw.merge(clusters_df, on="learner_id", how="inner")
    prep = artifact["preprocessor"]
    pca = artifact["pca_model"]
    persona_map = artifact.get("persona_map")
    if persona_map is None:
        with open(rep / "persona_map.json") as f:
            persona_map = {int(k): v for k, v in json.load(f).items()}

    eng_all = prep._prepare_imputed_engineered(merged, fit_imputer=False)
    X_all_scaled = prep.transform(merged)
    X_pca = pca.transform(X_all_scaled)
    eng_all["PC1"] = X_pca[:, 0]
    eng_all["PC2"] = X_pca[:, 1]
    eng_all["PC3"] = X_pca[:, 2]
    eng_all["cluster"] = merged["cluster"].to_numpy()
    eng_all["persona"] = eng_all["cluster"].map(
        lambda c: "Extreme / Bot-Like Account" if int(c) == -1 else persona_map[int(c)]
    )
    return {
        "merged": eng_all,
        "artifact": artifact,
        "summary": summary,
        "or_metrics": or_metrics,
        "prod_bench": prod_bench,
        "sql_preview": sql_preview,
        "persona_cards": persona_cards,
        "omnibus_df": omnibus_df,
        "ext_rates_df": ext_rates_df,
        "ext_tests_df": ext_tests_df,
        "profiles_df": profiles_df,
        "or_df": or_df,
        "jaccard_df": jaccard_df,
        "corridors_df": corridors_df,
        "tiers_df": tiers_df,
        "drift_healthy": drift_healthy,
        "drift_stress": drift_stress,
        "triage_summary": triage_summary,
        "persona_map": persona_map,
    }


assets = load_app_assets()
df_all = assets["merged"]
artifact = assets["artifact"]
summary = assets["summary"]
or_metrics = assets["or_metrics"]
prod_bench = assets["prod_bench"]
persona_cards = assets["persona_cards"]
omnibus_df = assets["omnibus_df"]
ext_rates_df = assets["ext_rates_df"]
ext_tests_df = assets["ext_tests_df"]
profiles_df = assets["profiles_df"]
or_df = assets["or_df"]
jaccard_df = assets["jaccard_df"]
corridors_df = assets["corridors_df"]
tiers_df = assets["tiers_df"]
persona_map = assets["persona_map"]
centroids_orig = artifact["centroids_original"]
features = artifact["features"]

# Header
st.title("Duolingo Learner Personas — Executive Decision & ML Engineering Studio")
st.caption(
    "Stability-validated behavioral segmentation across 6,000 learners | Gap Stat k=5, Hennig Jaccard >= 0.985, "
    "OOS Generalization ARI = 0.982, $0-Serving-Infra ANSI SQL Deployment. "
    "All product lifts are pre-experiment hypotheses requiring A/B verification."
)

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Valid Learners Clustered", f"{summary['n_clean']:,}", f"k = {summary['optimal_k']} (Gap Stat confirmed)")
m2.metric(
    "Bootstrap Stability (ARI)",
    f"{summary['bootstrap_ari_mean']:.3f}",
    f"Min Jaccard = {summary.get('min_cluster_jaccard_mean', 0.985):.3f}",
)
m3.metric(
    "OOS Generalization ARI",
    f"{summary.get('oos_generalization_ari', 0.982):.3f}",
    f"Pred. Strength = {summary.get('oos_prediction_strength_min', 0.949):.3f}",
)
m4.metric(
    "Super Lift (+ROC-AUC)",
    f"+{or_metrics['delta_auc']:.3f}",
    f"{or_metrics['baseline_auc_demographics_tenure']:.3f} -> {or_metrics['full_auc_with_personas']:.3f}",
)
m5.metric(
    "Production Latency",
    f"{prod_bench['ms_per_1k_learners']:.2f} ms / 1k",
    f"{prod_bench['artifact_size_kb']:.0f} KB | $0 SQL MVP",
)

st.divider()

tab_exec, tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Executive ROI & Experiment Roadmap",
        "2. Persona Overview (3D & Lifecycle)",
        "3. Persona Profiles & Playbook",
        "4. Statistical Rigor & MLOps Production",
        "5. What-If Learner Simulator",
    ]
)

# ---------------------------------------------------------------------------
# Tab 1 (Executive): Live Unit Economics, Monetization Paradox & A/B Charter
# ---------------------------------------------------------------------------
with tab_exec:
    st.subheader("Executive Scenario Simulator — Prioritizing the 90-Day Experiment Roadmap")
    st.info(
        "**Key Finding (The Monetization Paradox):** Controlling for tenure, country, platform, and push opt-in, "
        "**Social Competitors** convert to Super at **9.32x** higher odds and **Morning Streakers** at **4.14x**, "
        "whereas high-effort **Weekend Bingers** (44 min/session) and **Burst Crammers** (233 lessons/90d) convert at **~1.15x** "
        "(indistinguishable from Dormant Dabblers). **Habit regularity and social stakes drive monetization—not raw session minutes.**"
    )

    sc1, sc2, sc3 = st.columns(3)
    with sc1:
        mau_millions = st.slider("Addressable Active Learners (Millions MAU)", 1, 100, 10, 1)
    with sc2:
        net_arpu = st.slider("Annual Net Super ARPU ($ USD, post app-store fee)", 40, 90, 60, 5)
    with sc3:
        cuped_rho = st.slider("CUPED Pre-Experiment Correlation (ρ)", 0.0, 0.75, 0.50, 0.05)

    mau = int(mau_millions * 1_000_000)
    live_impact, live_port = build_business_impact_model(
        ext_rates_df, addressable_mau=mau, super_annual_net_arpu_usd=float(net_arpu)
    )
    live_charter = build_experimentation_charter(
        ext_rates_df, addressable_mau=mau, cuped_rho=float(cuped_rho)
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Hypothesized Base Incremental ARR",
        f"${live_port['total_inc_arr_base_usd'] / 1e6:.2f}M / yr",
        f"Range: ${live_port['total_inc_arr_conservative_usd'] / 1e6:.2f}M–${live_port['total_inc_arr_optimistic_usd'] / 1e6:.2f}M",
    )
    k2.metric(
        "Year-1 Portfolio ROI (Base)",
        f"{live_port['portfolio_base_roi_multiple']:.1f}x",
        f"${live_port['total_eng_cost_usd'] / 1e3:.0f}k eng cost ({live_port['total_eng_effort_weeks']:.1f} wks)",
    )
    k3.metric(
        "Wasted Weekday Pushes Eliminated",
        f"{live_port['wasted_weekday_guilt_pushes_per_yr'] / 1e6:.1f}M / yr",
        "Weekday guilt nudges to Weekend Bingers",
    )
    k4.metric(
        "Push-Off Dormant Dabblers Rescued",
        f"{live_port['push_unreachable_dormant_dabblers'] / 1e6:.2f}M users",
        "65.3% push disabled -> route to Email/In-App",
    )

    ec1, ec2 = st.columns([1.2, 1.0])
    with ec1:
        st.markdown("#### Scenario-Bounded Incremental ARR by Persona & Priority Wave")
        fig_roi = go.Figure()
        idf_plot = live_impact.sort_values("inc_arr_base_usd", ascending=True)
        for _, row in idf_plot.iterrows():
            col = _color_for_persona(row["persona_name"])
            fig_roi.add_trace(
                go.Scatter(
                    x=[
                        row["inc_arr_conservative_usd"] / 1e6,
                        row["inc_arr_base_usd"] / 1e6,
                        row["inc_arr_optimistic_usd"] / 1e6,
                    ],
                    y=[row["persona_name"]] * 3,
                    mode="lines+markers",
                    line=dict(color=col, width=5),
                    marker=dict(size=[9, 14, 9], color=col),
                    name=row["persona_name"],
                    showlegend=False,
                    hovertemplate=(
                        f"<b>{row['persona_name']}</b> ({row['wave']})<br>"
                        "Scenario ARR: $%{x:.2f}M<extra></extra>"
                    ),
                )
            )
        fig_roi.update_layout(
            xaxis_title="Hypothesized Incremental ARR ($ Millions USD — Cons / Base / Opt)",
            height=380,
            margin=dict(l=20, r=20, t=25, b=40),
        )
        st.plotly_chart(fig_roi, width="stretch")

    with ec2:
        st.markdown("#### Confounder-Adjusted Super Odds Ratios (95% CI)")
        odf_p = or_df.sort_values("adjusted_or", ascending=True)
        fig_or = px.scatter(
            odf_p,
            x="adjusted_or",
            y="persona_name",
            error_x=odf_p["ci_high_95"] - odf_p["adjusted_or"],
            error_x_minus=odf_p["adjusted_or"] - odf_p["ci_low_95"],
            color="persona_name",
            color_discrete_map={p: _color_for_persona(p) for p in odf_p["persona_name"]},
            log_x=True,
            height=380,
        )
        fig_or.add_vline(x=1.0, line_dash="dash", line_color="#555")
        fig_or.update_traces(marker=dict(size=11))
        fig_or.update_layout(
            showlegend=False,
            xaxis_title="Adjusted Odds Ratio vs Dormant Dabbler (log scale)",
            yaxis_title="",
            margin=dict(l=20, r=20, t=25, b=40),
        )
        st.plotly_chart(fig_or, width="stretch")

    st.markdown("#### Powered A/B Experimentation Charter (FWER-Controlled + CUPED Variance Reduction)")
    st.dataframe(
        live_charter[
            [
                "wave",
                "persona_name",
                "channel",
                "primary_kpi",
                "baseline_rate_pct",
                "mde_pp",
                "n_per_arm_raw_a05",
                "n_per_arm_cuped_fwer",
                "est_runtime_weeks_1m_mau",
                "guardrails",
            ]
        ],
        width="stretch",
        hide_index=True,
    )
    st.caption(live_port["epistemic_caveat"])

# ---------------------------------------------------------------------------
# Tab 2: 3D PCA Overview & Lifecycle Transition Corridors
# ---------------------------------------------------------------------------
with tab1:
    c_ctrl1, c_ctrl2 = st.columns([2, 1])
    persona_choices = ["All Personas"] + [persona_map[i] for i in sorted(persona_map)]
    with c_ctrl1:
        selected_persona = st.selectbox("Isolate a Persona", persona_choices, index=0)
    with c_ctrl2:
        show_extreme = st.checkbox("Include Extreme Accounts (cluster = -1)", value=False)

    df_scatter = df_all if show_extreme else df_all[df_all["cluster"] >= 0]
    df_scatter_view = (
        df_scatter[df_scatter["persona"] == selected_persona]
        if selected_persona != "All Personas"
        else df_scatter
    )

    if len(df_scatter_view) > 3500:
        df_scatter_plot = df_scatter_view.sample(n=3500, random_state=42)
        st.caption(f"Displaying a 3,500-learner sample out of {len(df_scatter_view):,} learners.")
    else:
        df_scatter_plot = df_scatter_view

    fig_3d = build_plotly_3d_scatter(df_scatter_plot, selected_persona="All Personas")
    st.plotly_chart(fig_3d, width="stretch")

    col_ov1, col_ov2 = st.columns([1.25, 1.0])
    with col_ov1:
        st.subheader("Persona Cohort Sizes & Product Levers")
        st.dataframe(
            persona_cards[["cluster", "persona_name", "n", "pct", "product_lever", "experiment_metric"]],
            width="stretch",
            hide_index=True,
        )
    with col_ov2:
        st.subheader("Lifecycle Transition Corridors (7.5% Borderline Users)")
        st.dataframe(
            corridors_df[["pair_name", "borderline_learners", "pct_of_borderline", "mean_margin"]],
            width="stretch",
            hide_index=True,
        )
        st.caption(
            "41% of borderline learners sit on the Morning Streaker <-> Social Competitor boundary—our highest-leverage monetization bridge."
        )

# ---------------------------------------------------------------------------
# Tab 3: Persona Profile (Radar & Parallel Coordinates)
# ---------------------------------------------------------------------------
with tab2:
    top6_feats = (
        profiles_df[profiles_df["feature"].isin(features)]
        .groupby("feature")["abs_effect_size_d"]
        .max()
        .sort_values(ascending=False)
        .head(6)
        .index.tolist()
    )

    col_rad, col_tbl = st.columns([1.15, 1.0])
    with col_rad:
        st.subheader("Top 6 Distinguishing Behaviors (Normalized [0, 1])")
        fig_rad = build_plotly_radar(centroids_orig, persona_map, top6_feats)
        st.plotly_chart(fig_rad, width="stretch")

    with col_tbl:
        st.subheader("Centroids in Original Behavioral Units")
        disp_cols = ["cluster", "persona_name"] + top6_feats
        cent_show = centroids_orig[disp_cols].copy()
        for c in top6_feats:
            cent_show[c] = cent_show[c].round(2)
        st.dataframe(cent_show, width="stretch", hide_index=True)

        st.subheader("Recommended Product Actions (Hypotheses for A/B Testing)")
        for _, row in persona_cards.iterrows():
            with st.expander(f"{row['persona_name']} — {row['n']:,} learners ({row['pct']:.1f}%)"):
                st.markdown(f"**Defining behaviors:** {row['defining_behaviors']}")
                st.markdown(f"**Product action:** {row['product_action']}")
                st.markdown(f"**Primary experiment metric:** {row['experiment_metric']}")

    st.subheader("Parallel Coordinates Across Behavioral Dimensions")
    fig_par = build_plotly_parallel_coords(centroids_orig, persona_map, features)
    st.plotly_chart(fig_par, width="stretch")

# ---------------------------------------------------------------------------
# Tab 4: Statistical Rigor & MLOps Production Readiness
# ---------------------------------------------------------------------------
with tab3:
    df_clean_view = df_all[df_all["cluster"] >= 0].copy()
    feat_options = omnibus_df["feature"].tolist()
    selected_feat = st.selectbox("Select Behavioral Feature", feat_options, index=0)

    row_stat = omnibus_df[omnibus_df["feature"] == selected_feat].iloc[0]
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Omnibus Test", row_stat["test"])
    s2.metric("FDR-Adjusted q-value", "< 1e-16" if row_stat["p_fdr"] < 1e-16 else f"{row_stat['p_fdr']:.2e}")
    s3.metric(f"Effect Size ({row_stat['effect_size_type']})", f"{row_stat['effect_size']:.3f}")
    pair_col = [c for c in omnibus_df.columns if c.startswith("significant_pairs")][0]
    s4.metric("Significant Post-Hoc Pairs", f"{int(row_stat[pair_col])} / 10")

    fig_vio = build_plotly_feature_violin(
        df_clean_view,
        feature=selected_feat,
        p_fdr=float(row_stat["p_fdr"]),
        effect_size=float(row_stat["effect_size"]),
    )
    st.plotly_chart(fig_vio, width="stretch")

    col_st1, col_st2 = st.columns(2)
    with col_st1:
        st.subheader("Per-Persona Hennig Jaccard Stability")
        st.dataframe(jaccard_df, width="stretch", hide_index=True)
    with col_st2:
        st.subheader("Two-Tier Extreme Account Triage (cluster = -1)")
        st.dataframe(assets["triage_summary"], width="stretch", hide_index=True)

    st.divider()
    st.subheader("Cost-Effective Production Deployment Architecture ($0 ML Infra Batch MVP)")
    st.dataframe(tiers_df, width="stretch", hide_index=True)

    ml1, ml2 = st.columns(2)
    with ml1:
        st.subheader("Production Drift Monitor (PSI Stress-Test)")
        st.dataframe(assets["drift_stress"].head(6), width="stretch", hide_index=True)
    with ml2:
        st.subheader("External Validation (Held-Out Outcomes & Tenure)")
        st.dataframe(ext_tests_df, width="stretch", hide_index=True)

    with st.expander("View Auto-Compiled ANSI Warehouse SQL (100% Exact K-Means Parity, $0 Serving Infra)"):
        st.code(assets["sql_preview"], language="sql")

# ---------------------------------------------------------------------------
# Tab 5: What-If Learner Simulator (Soft Confidence + Two-Tier Triage)
# ---------------------------------------------------------------------------
with tab4:
    st.subheader("Simulate a Learner Profile — Soft Certainty & Boundary Guardrails")
    st.caption(
        "Inputs pass through physical rules (with Two-Tier Bot vs. VIP Anomaly triage), "
        "exact log1p + StandardScaler transformation, K-Means distance margin, and GMM posterior certainty."
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        spw = st.slider("Sessions per week", 0.1, 160.0, 7.0, 0.1)
        asm = st.slider("Avg session minutes", 1.0, 260.0, 8.0, 0.5)
        days_30 = st.slider("Days active (last 30d)", 0, 30, 24, 1)
        streak = st.slider("Longest streak (days)", 1, 1000, 120, 1)
    with c2:
        lessons_90 = st.slider("Lessons completed (90d)", 1, 4500, 240, 5)
        recency = st.slider("Days since last active", 0, 400, 1, 1)
        lb_weeks = st.slider("Leaderboard weeks joined (0–13)", 0, 13, 3, 1)
    with c3:
        share_morn = st.slider("Share sessions morning", 0.0, 1.0, 0.65, 0.01)
        share_wknd = st.slider("Share sessions weekend", 0.0, 1.0, 0.25, 0.01)
        share_new = st.slider("Share lessons new content", 0.0, 1.0, 0.55, 0.01)

    sim_row = pd.DataFrame(
        [
            {
                "learner_id": "SIM_001",
                "signup_date": "2024-06-01",
                "country": "United States",
                "platform": "ios",
                "courses_active": 1,
                "subscription": "free",
                "days_active_last_30": days_30,
                "sessions_per_week": spw,
                "avg_session_minutes": asm,
                "longest_streak_days": streak,
                "lessons_completed_90d": lessons_90,
                "xp_earned_90d": lessons_90 * 18,
                "share_sessions_weekend": share_wknd,
                "share_sessions_morning": share_morn,
                "leaderboard_weeks_joined": lb_weeks,
                "share_lessons_new_content": share_new,
                "days_since_last_active": recency,
                "notifications_enabled": "yes",
            }
        ]
    )

    is_imp_sim, _ = audit_physical_consistency(sim_row)
    if bool(is_imp_sim.iloc[0]):
        ext_sim, _ = triage_extreme_accounts(sim_row, is_imp_sim)
        tier = ext_sim["triage_tier"].iloc[0]
        routing = ext_sim["recommended_routing"].iloc[0]
        reason = get_violation_reasons(sim_row).iloc[0]
        st.error(f"**Predicted Assignment: Cluster -1 — {tier}**")
        st.warning(f"Physical constraint(s) violated: `{reason}`")
        st.info(f"**Operational Routing:** {routing}")
    else:
        prep = artifact["preprocessor"]
        km = artifact["kmeans_model"]
        gmm = artifact.get("gmm_diag_model")
        X_sim = prep.transform(sim_row)
        dists = np.linalg.norm(km.cluster_centers_ - X_sim[0], axis=1)
        order = np.argsort(dists)
        pred_cid = int(order[0])
        runner_cid = int(order[1])
        margin = float((dists[runner_cid] - dists[pred_cid]) / max(dists[runner_cid], 1e-12))
        pred_name = persona_map[pred_cid]
        runner_name = persona_map[runner_cid]

        sim_weights = np.exp(-(dists - dists.min()))
        sim_probs = sim_weights / sim_weights.sum()
        gmm_conf = float(gmm.predict_proba(X_sim).max()) if gmm is not None else float(sim_probs.max())

        if margin < 0.10:
            st.warning(
                f"**Borderline Learner Detected:** Primary = **{pred_name}** | Runner-Up = **{runner_name}** "
                f"(Distance Margin = `{margin:.3f} < 0.10`, GMM Certainty = `{gmm_conf:.2%}`). "
                f"Recommend gentler treatment or lifecycle bridge nudge toward **{runner_name}**."
            )
        else:
            st.success(
                f"**High-Confidence Persona: {pred_name} (Cluster {pred_cid})** | "
                f"Distance Margin = `{margin:.3f}` | GMM Posterior Certainty = `{gmm_conf:.2%}`"
            )

        meta = PERSONA_CATALOG.get(pred_name, {})
        p_col1, p_col2 = st.columns([1.1, 1.0])
        with p_col1:
            st.markdown(f"**Profile summary:** {meta.get('short_desc', '')}")
            st.markdown(f"**Product lever:** {meta.get('lever', '')}")
            st.markdown(f"**Recommended action:** {meta.get('action', '')}")
            st.markdown(f"**Experiment metric:** {meta.get('metric', '')}")
            st.markdown(f"**Next-best persona (transition target):** {runner_name}")
        with p_col2:
            dist_df = pd.DataFrame(
                {
                    "Persona": [persona_map[i] for i in range(len(dists))],
                    "Distance (z-space)": np.round(dists, 3),
                    "Proximity Score": np.round(sim_probs, 3),
                }
            ).sort_values("Distance (z-space)")
            fig_dist = px.bar(
                dist_df,
                x="Proximity Score",
                y="Persona",
                orientation="h",
                color="Persona",
                color_discrete_map={
                    p: _color_for_persona(p, i) for i, p in enumerate(dist_df["Persona"])
                },
                title="Centroid Proximity Across Personas",
                height=310,
            )
            fig_dist.update_layout(showlegend=False, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_dist, width="stretch")
