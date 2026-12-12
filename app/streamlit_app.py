"""Interactive Streamlit Explorer for Duolingo Behavioral Learner Personas."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# Ensure repo root is importable when launched via `streamlit run app/streamlit_app.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.preprocessing import (
    audit_physical_consistency,
    engineer_behavioral_features,
    get_violation_reasons,
    load_learners,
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
    page_title="Duolingo Learner Personas",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_data
def load_app_assets():
    df_raw = load_learners(ROOT_DIR / "data" / "learners.csv")
    clusters_df = pd.read_csv(ROOT_DIR / "clusters.csv")
    artifact = joblib.load(ROOT_DIR / "models" / "clustering_pipeline.joblib")

    with open(ROOT_DIR / "reports" / "clustering_summary.json") as f:
        summary = json.load(f)
    persona_cards = pd.read_csv(ROOT_DIR / "reports" / "persona_cards.csv")
    omnibus_df = pd.read_csv(ROOT_DIR / "reports" / "omnibus_hypothesis_tests.csv")
    ext_rates_df = pd.read_csv(ROOT_DIR / "reports" / "external_validation_rates.csv")
    ext_tests_df = pd.read_csv(ROOT_DIR / "reports" / "external_validation_tests.csv")
    profiles_df = pd.read_csv(ROOT_DIR / "reports" / "cluster_profiles_detailed.csv")

    merged = df_raw.merge(clusters_df, on="learner_id", how="inner")
    prep = artifact["preprocessor"]
    pca = artifact["pca_model"]
    persona_map = artifact.get("persona_map")
    if persona_map is None:
        with open(ROOT_DIR / "reports" / "persona_map.json") as f:
            persona_map = {int(k): v for k, v in json.load(f).items()}

    # Compute PCA coordinates on all learners (for overview scatter)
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
        "persona_cards": persona_cards,
        "omnibus_df": omnibus_df,
        "ext_rates_df": ext_rates_df,
        "ext_tests_df": ext_tests_df,
        "profiles_df": profiles_df,
        "persona_map": persona_map,
    }


assets = load_app_assets()
df_all = assets["merged"]
artifact = assets["artifact"]
summary = assets["summary"]
persona_cards = assets["persona_cards"]
omnibus_df = assets["omnibus_df"]
ext_rates_df = assets["ext_rates_df"]
ext_tests_df = assets["ext_tests_df"]
profiles_df = assets["profiles_df"]
persona_map = assets["persona_map"]
centroids_orig = artifact["centroids_original"]
features = artifact["features"]

# Header
st.title("Duolingo Learner Personas — Behavioral Segmentation Explorer")
st.caption(
    "Descriptive behavioral segmentation across 6,000 learners. "
    "Personas reflect behavioral co-occurrence and generate hypotheses for randomized A/B testing—not causal claims."
)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Total Learners", f"{summary['n_total']:,}")
m2.metric("Valid Clustered Learners", f"{summary['n_clean']:,}", f"k = {summary['optimal_k']} personas")
m3.metric("Extreme / Bot Accounts (cluster = -1)", f"{summary['n_extreme']:,}", f"{100 * summary['n_extreme'] / summary['n_total']:.1f}% isolated")
m4.metric(
    "Bootstrap Stability (ARI)",
    f"{summary['bootstrap_ari_mean']:.3f}",
    f"95% CI [{summary['bootstrap_ari_ci_low']:.3f}, {summary['bootstrap_ari_ci_high']:.3f}]",
)

st.divider()

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Persona Overview (3D PCA)",
        "2. Persona Profiles & Actions",
        "3. Feature Distributions & Tests",
        "4. What-If Learner Simulator",
    ]
)

# ---------------------------------------------------------------------------
# Tab 1: 3D PCA Overview
# ---------------------------------------------------------------------------
with tab1:
    c_ctrl1, c_ctrl2 = st.columns([2, 1])
    persona_choices = ["All Personas"] + [persona_map[i] for i in sorted(persona_map)]
    with c_ctrl1:
        selected_persona = st.selectbox("Isolate a Persona", persona_choices, index=0)
    with c_ctrl2:
        show_extreme = st.checkbox("Include Extreme Accounts (cluster = -1)", value=False)

    df_scatter = df_all if show_extreme else df_all[df_all["cluster"] >= 0]
    if selected_persona != "All Personas":
        df_scatter_view = df_scatter[df_scatter["persona"] == selected_persona]
    else:
        df_scatter_view = df_scatter

    # Sample up to 3,500 points cleanly when showing all for smooth browser rendering
    if len(df_scatter_view) > 3500:
        df_scatter_plot = df_scatter_view.sample(n=3500, random_state=42)
        st.caption(f"Displaying a 3,500-learner stratified view out of {len(df_scatter_view):,} learners.")
    else:
        df_scatter_plot = df_scatter_view

    fig_3d = build_plotly_3d_scatter(df_scatter_plot, selected_persona="All Personas")
    st.plotly_chart(fig_3d, width="stretch")

    st.subheader("Persona Cohort Sizes & Product Levers")
    st.dataframe(
        persona_cards[["cluster", "persona_name", "n", "pct", "product_lever", "experiment_metric"]],
        width="stretch",
        hide_index=True,
    )

# ---------------------------------------------------------------------------
# Tab 2: Persona Profile (Radar & Parallel Coordinates)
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
# Tab 3: Feature Distributions & Statistical Validation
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

    col_ext1, col_ext2 = st.columns(2)
    with col_ext1:
        st.subheader("External Validation (Held-Out Outcomes)")
        st.dataframe(ext_rates_df, width="stretch", hide_index=True)
    with col_ext2:
        st.subheader("External Independence Tests (FDR q = 0.10)")
        st.dataframe(ext_tests_df, width="stretch", hide_index=True)

    with st.expander("Full Omnibus Hypothesis Testing Table (Kruskal–Wallis + BH FDR q=0.10)"):
        st.dataframe(omnibus_df, width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# Tab 4: What-If Learner Simulator
# ---------------------------------------------------------------------------
with tab4:
    st.subheader("Simulate a Learner Profile")
    st.caption(
        "Adjust behavioral sliders below. Inputs are checked against the physical consistency rules, "
        "transformed via the exact serialized log1p + StandardScaler pipeline, and assigned to the nearest centroid."
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        spw = st.slider("Sessions per week", 0.1, 100.0, 7.0, 0.1)
        asm = st.slider("Avg session minutes", 1.0, 260.0, 8.0, 0.5)
        days_30 = st.slider("Days active (last 30d)", 0, 30, 24, 1)
        streak = st.slider("Longest streak (days)", 1, 1000, 120, 1)
    with c2:
        lessons_90 = st.slider("Lessons completed (90d)", 1, 4000, 240, 5)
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
        reason = get_violation_reasons(sim_row).iloc[0]
        st.error(f"**Predicted Assignment: Cluster -1 — Extreme / Bot-Like Account**")
        st.warning(f"Physical constraint(s) violated: `{reason}`")
        meta = PERSONA_CATALOG["Extreme / Bot-Like Account"]
        st.info(f"**Recommended Action:** {meta['action']}\n\n**Metric:** {meta['metric']}")
    else:
        prep = artifact["preprocessor"]
        km = artifact["kmeans_model"]
        X_sim = prep.transform(sim_row)
        dists = np.linalg.norm(km.cluster_centers_ - X_sim[0], axis=1)
        pred_cid = int(np.argmin(dists))
        pred_name = persona_map[pred_cid]
        # Inverse-distance similarity score (softmax on negative Euclidean distance)
        sim_weights = np.exp(-(dists - dists.min()))
        sim_probs = sim_weights / sim_weights.sum()

        st.success(f"**Predicted Persona: {pred_name} (Cluster {pred_cid})**")
        meta = PERSONA_CATALOG.get(pred_name, {})
        p_col1, p_col2 = st.columns([1.1, 1.0])
        with p_col1:
            st.markdown(f"**Profile summary:** {meta.get('short_desc', '')}")
            st.markdown(f"**Product lever:** {meta.get('lever', '')}")
            st.markdown(f"**Recommended action:** {meta.get('action', '')}")
            st.markdown(f"**Experiment metric:** {meta.get('metric', '')}")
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
                height=300,
            )
            fig_dist.update_layout(showlegend=False, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_dist, width="stretch")
