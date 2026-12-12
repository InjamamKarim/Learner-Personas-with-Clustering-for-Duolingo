# Duolingo Learner Personas — Behavioral Segmentation & Experiment Roadmap

[![CI](https://img.shields.io/badge/tests-16%20passed-brightgreen)](#phase-8-reproducibility--unit-tests)
[![Python](https://img.shields.io/badge/python-3.11-blue)](#phase-8-reproducibility--unit-tests)

An end-to-end, stability-validated unsupervised learner segmentation pipeline built for product intervention design on 6,000 Duolingo learner records (`data/learners.csv`). Every preprocessing choice is defended physically and statistically, the segmentation is stress-tested via 150-resample bootstrap stability and cross-algorithm checks (K-means, GMM, Ward hierarchical clustering), and every persona recommendation is framed as a **testable A/B experiment hypothesis**, not a causal claim.

---

## Phase 0: Decision Memo & Epistemic Framing

### Decision Problem
Duolingo currently sends uniform reminders and promotional offers to every learner. The product team needs a **small, stable set of actionable learner archetypes** so that reminder timing, offer types (e.g., Super trials, speed reviews, league prompts), and content pacing can be targeted effectively.

- **What "actionable" means:** A cluster separated by `country`, `platform`, or `signup_date` is a demographic split—product teams cannot change a learner's country. Demographic and platform columns are **strictly excluded** from clustering and held out solely for post-hoc profiling and external validation.
- **Success criterion:** Personas must exhibit statistically distinguishable behavioral profiles (FDR-corrected omnibus and one-vs-rest tests with meaningful effect sizes), high resampling stability ($\text{ARI} > 0.75$), and clear product levers with measurable A/B test metrics—not merely an optimized silhouette score.

### Epistemic Status
> **The clusters describe behavioral co-occurrence, not causal mechanisms. The recommendation that morning reminders improve retention is a hypothesis derived from the co-occurrence, and must be tested experimentally.**

- **Descriptive, not causal:** Co-occurring behaviors (e.g., high `share_sessions_morning` and long `longest_streak_days`) may reflect a latent trait such as conscientiousness rather than morning practice *causing* streaks.
- **No observed ground truth:** In real segmentation, true cluster labels do not exist. Adjusted Rand Index (ARI) is used strictly to quantify **bootstrap resampling stability** and **cross-method agreement**, never supervised accuracy.
- **Pre-analysis commitment:** [pre-analysis-plan.md](pre-analysis-plan.md) was committed to git before running clustering or notebooks to prevent post-hoc metric shopping.

---

## Phase 1: Statistical & Physical EDA

### 1.1 Distributions, Skewness, and the Log-Normal Assumption
Right-skewed behavioral counts spanning 3–4 orders of magnitude will let heavy whales dominate Euclidean distances unless transformed. Fitting **Log-Normal vs. Gamma** via maximum likelihood on strictly positive values shows Log-Normal beats Gamma across every skewed metric ($\Delta \text{AIC} = 639\text{–}1{,}434$), verifying a multiplicative noise structure and justifying `log1p` prior to standardization.

| Feature | Skew (raw) | Excess Kurtosis | Skew (`log1p`) | AIC (Log-Normal) | AIC (Gamma) | $\Delta\text{AIC}$ (Gamma − LN) | Transformation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `sessions_per_week` | 6.676 | 60.444 | 0.675 | 35,465.0 | 36,880.2 | 1,415.2 | `log1p` |
| `xp_earned_90d` | 6.365 | 55.632 | -0.415 | 115,739.7 | 116,379.0 | 639.3 | `log1p` (held out; VIF > 10) |
| `lessons_completed_90d` | 6.227 | 54.989 | -0.197 | 80,070.9 | 80,850.7 | 779.9 | `log1p` |
| `days_since_last_active` | 5.943 | 83.806 | 0.340 | 31,759.1 | 32,688.3 | 929.2 | `log1p` |
| `avg_session_minutes` | 4.466 | 33.636 | 0.366 | 48,271.3 | 49,460.9 | 1,189.5 | `log1p` |
| `longest_streak_days` | 4.109 | 27.469 | 0.352 | 61,742.5 | 63,176.7 | 1,434.2 | `log1p` |
| `courses_active` | 1.450 | 0.972 | 1.223 | — | — | — | None (excluded from clustering) |
| `leaderboard_weeks_joined` | 1.038 | 0.031 | 0.118 | — | — | — | Normalized `/ 13` |
| `share_sessions_weekend` | 0.448 | -0.473 | 0.091 | — | — | — | None (bounded `[0, 1]`) |
| `days_active_last_30` | 0.170 | -1.406 | -0.863 | — | — | — | Normalized `/ 30` |
| `share_sessions_morning` | 0.165 | -0.617 | -0.181 | — | — | — | None (bounded `[0, 1]`) |
| `share_lessons_new_content` | -0.160 | -0.564 | -0.481 | — | — | — | None (bounded `[0, 1]`) |

![Linear vs log1p behavioral distributions](reports/figures/01_linear_vs_log_distributions.png)

### 1.2 Physical Consistency & Impossible-Account Audit (`cluster = -1`)
Rather than dropping anomalous records (which would break the 6,000-row `clusters.csv` schema and hide telemetry issues) or letting bot accounts skew scaling and centroids, physically impossible accounts are **isolated into `cluster = -1` by rule**, and the imputer, winsorization bounds, and `StandardScaler` are fitted **strictly on the 5,896 clean accounts**.

| Audit Check | Condition | Count | % of 6,000 | Handling Decision |
| --- | --- | ---: | ---: | --- |
| Domain bounds (`days_active_last_30`, `share_*`, `leaderboard_weeks_joined`, negatives) | Outside valid range | 0 | 0.00% | Passed schema checks |
| `extreme_sessions_per_week` | `sessions_per_week > 84` (> 12/day every day; includes 31 micro-session XP bots at 120–192/wk & `avg_session_minutes` 1.0–1.9m) | 48 | 0.80% | Assign `cluster = -1` |
| `extreme_session_duration` | `avg_session_minutes > 240` (> 4h/session) | 23 | 0.38% | Assign `cluster = -1` |
| `extreme_weekly_hours` | `sessions_per_week * avg_session_minutes / 60 > 56` (> 8h/day every day) | 17 | 0.28% | Assign `cluster = -1` |
| `extreme_lessons_90d` | `lessons_completed_90d > 3600` (> 40 lessons/day for 90d) | 54 | 0.90% | Assign `cluster = -1` |
| `extreme_dormancy` | `days_since_last_active > 365` | 1 | 0.02% | Assign `cluster = -1` |
| **Total Isolated (`cluster = -1`)** | **Union of physical / bot impossibility rules** | **104** | **1.73%** | **Excluded from fit; labeled `-1`** |
| *Retained schema nuance:* `longest_streak_days > 90` | Historical all-time streak (smoothly up to 3,169d) | 1,836 | 30.60% | Retained (not a 90d-capped counter) |
| *Retained schema nuance:* `window_overlap_recency` | `days_since_last_active > 30` with `days_active_last_30 > 0` | 385 | 6.42% | Retained (snapshot boundary overlap) |
| *Retained schema nuance:* `high_xp_per_lesson` | `xp_earned_90d / lessons_completed_90d > 100` | 226 | 3.77% | Retained (low-lesson + bonus XP) |

On the 5,896 physically plausible learners, continuous skewed features are **winsorized at the 1st and 99th percentiles** before `log1p`: `sessions_per_week` (72 clipped: 13 low, 59 high at `[0.20, 47.01]`), `avg_session_minutes` (59 clipped high at `154.61`), `lessons_completed_90d` (98 clipped: 39 low, 59 high at `[3.0, 2199.3]`), `lessons_per_active_day` (117 clipped at `[0.42, 519.0]`), `longest_streak_days` (58 clipped high at `991.0`), and `days_since_last_active` (57 clipped high at `99.0`).

### 1.3 Missingness, Correlation & Collinearity (VIF)
- **Missingness (`avg_session_minutes`):** 93 of 6,000 rows (`1.55% < 5%`) are missing. Missingness is consistent with MCAR (point-biserial vs. `days_since_last_active`: $r = -0.0077, p = 0.550$; $\chi^2$ vs. `subscription`: $p = 1.000$; $\chi^2$ vs. `platform`: $p = 0.506$) and imputed via `IterativeImputer(random_state=42)` fitted on clean records.
- **Collinearity:** On raw log-transformed numerics, `xp_earned_90d` and `lessons_completed_90d` are near-collinear ($r > 0.94$; `xp_earned_90d` $\text{VIF} = 10.12$). We drop `xp_earned_90d` from clustering and retain it for external validation and profiling. Within the 11 continuous engineered features, `lessons_completed_90d` ($\text{VIF} = 12.88$) and `lessons_per_active_day` ($\text{VIF} = 10.01$) reflect the algebraic definition $\log(\text{lessons} / \text{active\_days})$, which PCA compression handles cleanly below (`ARI = 0.972` vs. full 11D space).

![Correlation heatmaps](reports/figures/02_correlation_heatmaps.png)

### 1.4 PCA Dimensionality
On the 11 standardized behavioral features, **6 principal components explain 84.87% of variance** (`PC1: 34.2%`, `PC2: 18.9%`, `PC3: 10.9%`, `PC4: 8.2%`, `PC5: 6.8%`, `PC6: 5.9%`), and K-means in 6D PCA space achieves `ARI = 0.9719` against the full 11D space.

![PCA Scree and Cumulative Explained Variance](reports/figures/03_pca_scree_variance.png)

---

## Phase 3 & 4: Model Selection, Stability & Cross-Algorithm Agreement

### $k$-Selection ($k = 2\dots10$)
Applying the pre-registered consensus rule ($k \ge 3$, every cluster $\ge 5\%$ of sample, agreement across Inertia elbow, local Silhouette peak, and local Davies–Bouldin trough) selects **`k = 5`**:
- Inertia drop slows sharply after `k = 5` (`45,208 -> 38,069 -> 34,086 -> 30,407`, then flattens to `29,305` at `k = 6`).
- Silhouette exhibits a clear local peak at **`k = 5`** (`0.2329`, rising from `0.2245` at `k = 4` and falling to `0.1924` at `k = 6`; in 6D PCA space it rises to `0.2941`).
- Davies–Bouldin reaches a local trough at **`k = 5`** (`1.5659` vs. `1.6703` at `k = 4` and `1.8711` at `k = 6`).
- Minimum cluster share is `14.28%` (`842` learners), well above the `5%` floor.

![K-Selection 4-panel](reports/figures/04_k_selection_metrics.png)

### Bootstrap Stability & Cross-Algorithm Geometry
- **Bootstrap Stability ($B = 150$ resamples with full pipeline refit, pairwise overlapping ARI):** Mean ARI = **`0.9848`** (**95% CI: `[0.9732, 0.9937]`**), vastly outperforming a size-matched random assignment baseline (`ARI = 0.0000`).
- **K-means vs. GMM & Ward:**
  - K-means (`11D`) vs. K-means (`PCA 6D`): **ARI = `0.9719`**
  - K-means vs. Regularized Diagonal GMM (`reg_covar=1e-2`): **ARI = `0.8643`**; only **`4.36%`** of learners have max posterior probability `< 0.70`, showing crisp cluster boundaries.
  - K-means vs. Ward Agglomerative Clustering: **ARI = `0.8440`**
  - *Honest geometry note:* Unrestricted full-covariance GMM (`reg_covar=1e-2`) yields lower agreement with K-means (`ARI = 0.5638`) because bounded features clamped at zero (`days_since_last_active == 0` in Morning Streakers, `leaderboard_rate == 0` in Dormant Dabblers) allow full-covariance Gaussians to fit narrow density slices along boundary planes rather than capturing the 5 behavioral modes.

| GMM Comparison | Bootstrap Stability |
| --- | --- |
| ![GMM Comparison](reports/figures/05_gmm_comparison.png) | ![Bootstrap Stability](reports/figures/06_bootstrap_stability.png) |

---

## Phase 5: Feature-Group Ablation & Surrogate Explainability

| Ablation Stage | Dims | Silhouette | Davies–Bouldin | Bootstrap ARI [95% CI] | ARI vs. Full Model | Interpretation |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| Full (11 behavioral) | 11 | 0.2329 | 1.5659 | 0.9846 [0.9729, 0.9931] | 1.0000 | Reference model |
| PCA ($\ge 80\%$ var) | 6 | 0.2941 | 1.2829 | 0.9829 [0.9715, 0.9926] | 0.9719 | Equivalent partition, higher compactness |
| – Depth (`share_lessons_new_content`) | 10 | 0.2520 | 1.4761 | 0.9851 [0.9746, 0.9942] | 0.9556 | Mild refinement (helps separate Burst Crammer) |
| – Recency (`days_since_last_active`) | 10 | 0.2301 | 1.5914 | 0.9779 [0.9615, 0.9906] | 0.9402 | Partially captured by `active_day_rate` |
| – Consistency (`active_day_rate`, `longest_streak_days`) | 9 | 0.2230 | 1.4945 | 0.9802 [0.9680, 0.9907] | 0.9226 | Partially compensated by `sessions_per_week` |
| + XP, Courses, Binary Dormant | 14 | 0.2113 | 1.6454 | 0.9804 [0.9681, 0.9911] | 0.9138 | Redundant/noisy additions lower silhouette |
| – Social (`leaderboard_rate`) | 10 | 0.2176 | 1.6538 | 0.9758 [0.9576, 0.9904] | 0.8672 | Shifts Social Competitor boundary |
| – Timing (`morning`, `weekend`) | 9 | 0.2428 | 1.5569 | 0.9788 [0.9627, 0.9923] | 0.8643 | Needed for Weekend Binger vs. Morning Streaker |
| – Intensity (volume only) | 9 | 0.2133 | 1.6401 | 0.9763 [0.9600, 0.9890] | 0.8433 | Refines Burst Crammer & Social Competitor |
| **– Intensity (all 4 features)** | 7 | 0.2058 | 1.6911 | 0.9372 [0.8677, 0.9755] | **0.6188** | **Load-bearing (`< 0.70` ARI)** |
| **Base (3 core features only)** | 3 | 0.3255 | 1.0865 | 0.9028 [0.7960, 0.9705] | **0.4620** | **Collapses timing/social/burst personas** |

A surrogate `RandomForestClassifier(max_depth=6)` trained on original behavioral features predicts cluster labels with **95.3% 5-fold CV accuracy** (Macro-F1 = `0.948`; Logistic Regression CV accuracy = `99.2%`). TreeSHAP confirms `longest_streak_days`, `lessons_completed_90d`, `avg_session_minutes`, `days_since_last_active`, `active_day_rate`, `leaderboard_rate`, and `share_sessions_weekend` drive persona separation, whereas `sessions_per_week` carries lower marginal SHAP (`0.0136`) due to correlation with `lessons_completed_90d` and `active_day_rate`.

| Ablation Study | Surrogate SHAP |
| --- | --- |
| ![Ablation Study](reports/figures/07_ablation_study.png) | ![Surrogate SHAP](reports/figures/08_surrogate_shap_importance.png) |

---

## Phase 6 & 7: Validated Learner Personas, Hypothesis Tests & Product Actions

All 14 continuous behavioral features differ significantly across the 5 personas via Kruskal–Wallis $H$-tests (Shapiro–Wilk $p < 0.001$ and Levene $p < 0.001$ ruled out parametric ANOVA) after Benjamini–Hochberg FDR correction at $q = 0.10$ ($q < 10^{-16}$, $\epsilon^2 \in [0.26, 0.77]$; 9–10/10 Dunn–Holm pairwise comparisons significant per feature). Held-out `courses_active` does **not** differ ($H = 3.25, p = 0.517$).

| Cluster | Persona | Size (`n`, `%`) | Key Medians (Original Units) | Top Distinguishing Effects (`FDR q < 0.05`, `|d| > 0.5`) | Product Action (Hypothesis) | Measurable A/B Experiment Metric |
| ---: | --- | --- | --- | --- | --- | --- |
| `3` | **Morning Streaker** | 1,648 (27.95%) | `26` active days/30d, `200d` streak, `6.6` min/sess, `63%` morning, `0d` recency | `active_day_rate` ($d=+1.00$), `longest_streak_days` ($d=+0.84$), `share_sessions_morning` ($d=+0.78$) | Send a personalized **8:00 AM local-time streak reminder** highlighting consecutive days without evening guilt nudges | **7-day streak retention rate** over 14 days post-notification |
| `2` | **Dormant Dabbler** | 1,612 (27.34%) | `1.2` sess/wk, `5.1` min/sess, `5` active days, `18` lessons/90d, `3d` streak, `10d` recency | `active_day_rate` ($d=-0.73$), `lessons_completed_90d` ($d=-0.62$), `sessions_per_week` ($d=-0.58$), `avg_session_minutes` ($d=-0.53$) | Trigger a **low-friction 2-minute comeback lesson** with a streak-grace token via in-app/email (since 65% disabled push) | **14-day reactivation rate** (% completing $\ge 1$ lesson within 14 days) |
| `0` | **Weekend Binger** | 920 (15.60%) | `82%` weekend, `44.2` min/sess, `2.5` sess/wk, `8` active days/30d | `share_sessions_weekend` ($d=+1.49$), `avg_session_minutes` ($d=+1.11$), `share_sessions_morning` ($d=-0.71$) | Suppress weekday guilt alerts and send a **Friday-evening "Weekend Challenge"** aligned to Sat–Sun deep sessions | **Weekend sessions per user (Sat–Sun)** over 14 days post-trigger |
| `4` | **Burst Crammer** | 874 (14.82%) | `87` lessons/active day, `29d` recency, `2` active days/30d, `87%` new content | `days_since_last_active` ($d=+1.39$), `lessons_per_active_day` ($d=+1.18$), `share_lessons_new_content` ($d=+0.99$), `active_day_rate` ($d=-0.91$) | Offer a **5-minute "Speed Review" weekday mini-session** right after high-volume new-content bursts | **Weekday active-day rate (Mon–Fri)** over 21 days post-burst |
| `1` | **Social Competitor** | 842 (14.28%) | `10` leaderboard wks/13, `698` lessons/90d, `13.1` sess/wk, `105.5d` streak, `13,097` XP | `leaderboard_rate` ($d=+1.71$), `lessons_completed_90d` ($d=+1.41$), `sessions_per_week` ($d=+1.11$), `share_lessons_new_content` ($d=-0.75$) | Promote **league rankings, Friend Quests, and Super XP-boost offers** during Sunday promotion windows | **Leaderboard weeks joined** across the next 4 league cycles |
| `-1` | **Extreme / Bot-Like** | 104 (1.73%) | `>84` sess/wk, `>240m` sess, `>56h`/wk, or `>3,600` lessons/90d | Excluded from clustering by physical audit rule | Route to **anti-abuse / telemetry QA queue** and suppress from CRM & A/B eligibility | Bot confirmation precision & wasted CRM suppression rate |

![Persona effects and radar](reports/figures/09_persona_effects_and_radar.png)

### External Validation on Held-Out Outcomes & Demographics
Variables **never used during clustering** confirm the personas capture real product outcomes while remaining independent of demographics:
- **Super Subscription Rate:** $\chi^2 = 627.0, p = 2.2 \times 10^{-134}$, Cramér's $V = 0.326$ (**42.16%** in Social Competitors and **24.51%** in Morning Streakers vs. **7.51%–8.37%** in the other three personas).
- **Notifications Opt-In:** $\chi^2 = 814.6, p = 5.3 \times 10^{-175}$, Cramér's $V = 0.372$ (only **34.68%** opted in among Dormant Dabblers vs. **72.2%–76.5%** across the other four personas—critical channel insight for win-back campaigns).
- **Dormancy Rate (`> 14d` inactive):** $\chi^2 = 2690.8, p < 10^{-300}$, Cramér's $V = 0.676$ (**79.63%** among Burst Crammers, **35.73%** among Dormant Dabblers, **5.00%** Weekend Bingers, **0.12%** Social Competitors, **0.00%** Morning Streakers).
- **Demographics (`country`, `platform`):** Not statistically different across clusters (`country`: $\chi^2 = 28.2, p = 0.455$; `platform`: $\chi^2 = 5.39, p = 0.716$), verifying the segmentation reflects behavioral habits rather than geography or device mix.

![External validation](reports/figures/10_external_validation.png)

---

## Limitations & Interview-Ready Claims
1. **Stability claim:** Bootstrap resampling ($B=150$) achieves mean overlapping $\text{ARI} = 0.9848$ ($[0.9732, 0.9937]$ vs. $0.0000$ random), and K-means agrees strongly with PCA-6D (`ARI = 0.9719`), regularized diagonal GMM (`ARI = 0.8643`), and Ward linkage (`ARI = 0.8440`).
2. **Distinguishability & actionability claim:** Every persona has multiple FDR-significant defining behaviors ($q < 0.05, |d| > 0.5$) and predicts held-out subscription and dormancy rates without using demographic features.
3. **Hypothesis boundary & limitations:** All persona recommendations are correlational A/B test hypotheses, not causal proofs; `104` extreme/bot accounts are isolated (`cluster = -1`); and telemetry covers a single 90-day snapshot window (with `longest_streak_days` reflecting lifetime streaks and `6.4%` snapshot-window overlap between `days_since_last_active > 30` and `days_active_last_30 > 0`).

---

## Repository Structure

```text
├── README.md                              # Decision memo, full methodology, personas, limitations
├── pre-analysis-plan.md                   # Committed prior to clustering to prevent p-hacking
├── requirements.txt
├── Makefile
├── clusters.csv                           # Complete assignments for all 6,000 learners (incl. -1)
├── data/
│   └── learners.csv                       # Raw learner telemetry (6,000 rows x 18 columns)
├── models/
│   └── clustering_pipeline.joblib         # Serialized imputer, winsorizer, StandardScaler, PCA, KMeans
├── src/
│   ├── preprocessing.py                   # Physical audit, log1p, winsorization, IterativeImputer, VIF
│   ├── clustering.py                      # k-sweep, GMM/Ward comparison, bootstrap ARI, ablations, SHAP
│   ├── profiling.py                       # Effect sizes, one-vs-rest FDR, Kruskal-Wallis, Dunn-Holm
│   ├── visualize.py                       # Static report figures & shared Plotly builders
│   └── run_report.py                      # End-to-end profiling & figure runner
├── tests/
│   ├── test_preprocessing.py
│   ├── test_clustering.py
│   └── test_outputs.py
├── notebooks/
│   ├── 01_eda_physics.ipynb               # Executed Phase 1–2 EDA & feature physics
│   ├── 02_clustering_ablation.ipynb       # Executed Phase 3–5 validation & ablations
│   └── 03_persona_profiling.ipynb         # Executed Phase 6–7 persona profiling & tests
├── app/
│   └── streamlit_app.py                   # 4-tab Plotly interactive persona explorer & simulator
├── reports/
│   ├── *.csv / *.json                     # Audit tables, metrics, statistical test summaries
│   └── figures/                           # 10 publication-grade diagnostic & persona PNG figures
└── .github/workflows/ci.yml               # Automated reproduction + pytest CI
```

---

## Phase 8: Reproducibility & Unit Tests

Run the full clustering pipeline, profiling reports, unit tests, notebooks, or interactive Streamlit dashboard:

```bash
# Reproduce clusters.csv, serialized joblib model, and summary diagnostics
make cluster
# or directly:
python -m src.clustering

# Generate all statistical profiling CSVs and report figures
make report

# Run the 16-test pytest integrity, determinism, and schema suite
make test

# Launch the 4-tab interactive Plotly & Streamlit dashboard
make app
```
