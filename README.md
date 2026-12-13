# Duolingo Learner Personas — Behavioral Segmentation, Monetization Strategy & Production ML System

[![CI](https://img.shields.io/badge/tests-25%20passed-brightgreen)](#reproducibility--engineering-verification)
[![Python](https://img.shields.io/badge/python-3.11-blue)](#reproducibility--engineering-verification)
[![Deployment](https://img.shields.io/badge/Batch%20MVP-%240%20ML%20Serving%20Infra%20(ANSI%20SQL)-009E73)](#cost-effective-production-architecture--mlops)

> **Executive Bottom Line:** Uniform reminders and one-size-fits-all Super offers leave significant retention and subscription upside on the table while actively alienating specific learner cohorts. Using 6,000 learner telemetry records, we uncover **5 mathematically verified behavioral personas** (`Gap Statistic k = 5`, `Bootstrap ARI = 0.985`, `Hennig Per-Persona Jaccard >= 0.985`, `Out-of-Sample Generalization ARI = 0.982`) that predict Super subscription **+0.185 ROC-AUC above demographics and account tenure**. Rather than requiring expensive real-time ML infrastructure, the entire scoring model auto-compiles to **pure warehouse ANSI SQL (`reports/score_personas.sql`) at $0 dedicated serving cost with 100.0% mathematical parity**.

---

## Executive Brief (For Product Leadership, Finance & Shareholders)

### 1. The Business Problem & Why Uniform CRM Fails
Sending identical daily streak nudges and generic Super paywalls to every learner creates three measurable leaks discovered directly in our telemetry:
1. **Channel Blindness (`Dormant Dabblers`, 27.3% of base):** **65.3%** of Dormant Dabblers have push notifications **turned OFF** (`34.7%` opted in vs. `72–76%` across other personas). Push-only win-back campaigns never reach nearly two-thirds of our churn-risk cohort (~179k unreachable learners per 1M MAU).
2. **Notification Fatigue (`Weekend Bingers`, 15.6% of base):** Weekend Bingers average **44-minute deep study sessions** concentrated `82%` on Saturday–Sunday. Blasting them with 5 weekday "you're losing your streak!" pushes wastes **~30.4 million notifications per year per 1M MAU** and drives notification opt-outs.
3. **Naive Anti-Abuse Risk (`cluster = -1`, 1.7% of base):** Isolating physically impossible telemetry (`104` accounts) reveals **two completely different populations** — `31` automated micro-session XP bots (`9.7%` Super, `1.5 min/session`, `156 sessions/wk`) vs. `73` telemetry/idle-tab/shared-account anomalies where **`27.4%` are paying Super subscribers**. Treating all anomalies as bots would accidentally ban high-LTV VIP customers.

### 2. The Monetization Paradox (Strategic Insight)
Controlling for **account tenure, country, platform, and push opt-in** in a multivariable logistic regression (`reports/confounder_adjusted_odds_ratios.csv`):
- Demographics + tenure alone predict Super subscription barely better than a coin flip (**ROC-AUC = `0.539`**).
- Adding the 5 behavioral personas lifts predictive power to **ROC-AUC = `0.724` (`+0.185`, Likelihood Ratio $\chi^2 = 626.8, p < 10^{-130}$)**.
- **The Paradox:** **Weekend Bingers** (44 min/session) and **Burst Crammers** (233 lessons/90d — matching Morning Streakers!) convert to Super at **`1.15x` and `1.16x`** the odds of Dormant Dabblers ($p > 0.35$, statistically indistinguishable from the lowest-engagement cohort!). Meanwhile, **Morning Streakers** convert at **`4.14x`** (`[3.30, 5.20]`) and **Social Competitors** at **`9.32x`** (`[7.34, 11.84]`).
- **Strategic Takeaway:** **Monetization follows habit regularity and social stakes, NOT raw session minutes or episodic cramming.** Weekend Bingers and Burst Crammers are *high-effort, unconverted learners* — our cleanest growth opportunity once we align product cadence to how they actually learn.

![Confounder-Adjusted Monetization Odds & Predictive Lift](reports/figures/12_confounder_adjusted_monetization.png)

### 3. The 5 Learner Personas as a Lifecycle Funnel & 90-Day Experiment Roadmap
Personas are not static buckets—analyzing the `7.5%` borderline learners reveals natural **Lifecycle Transition Corridors**, led by **`Morning Streaker ↔ Social Competitor` (`n = 182`, 41.2% of all borderline users)** — habit-established learners poised to graduate into our highest-monetizing tier (`24.5% -> 42.2%` Super).

All revenue numbers below are **explicitly scenario-bounded pre-experiment hypotheses** scaled transparently to a **1,000,000 MAU reference cohort** at `$60` annual net Super ARPU (multiply linearly by `10x` for 10M MAU or `100x` for 100M MAU). Every initiative is gated behind a powered A/B test before full rollout.

| Priority | Wave | Persona (`Share`) | Current Super % | Dormancy % | Push Opt-In | Targeted Product Action (Hypothesis) | Base Inc. ARR / 1M MAU *(Cons – Opt)* | Eng Cost *(Weeks)* | Yr-1 ROI *(Base)* |
| :---: | --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| **#1** | **Wave 1** *(Days 1–30)* | **Morning Streaker** (`28.0%`) | 24.5% | 0.0% | 76.5% | 8:00 AM local-time Streak Shield + Super Streak Freeze upsell; invite borderline users (`n=182`) to Friend Quests | **$192k** *($103k–$321k)* | $14k *(1.5w)* | **12.7x** |
| **#2** | **Wave 1** *(Days 1–30)* | **Social Competitor** (`14.3%`) | **42.2%** | 0.1% | 72.2% | Sunday league promotion alerts, Friend Quests & Super XP-boost bundle | **$124k** *($62k–$217k)* | $18k *(2.0w)* | **5.9x** |
| **#3** | **Wave 2** *(Days 31–60)* | **Weekend Binger** (`15.6%`) | 8.4% | 5.0% | 75.8% | Suppress weekday guilt pushes (-30.4M wasted/yr per 1M MAU); Friday-eve "Weekend Challenge" + Unlimited Hearts offer | **$85k** *($43k–$156k)* | $22k *(2.5w)* | **2.9x** |
| **#4** | **Wave 3** *(Days 61–90)* | **Dormant Dabbler** (`27.3%`) | 7.5% | 35.7% | **34.7%** | Bypass disabled push via **Email + In-App** 2-min comeback lesson with streak-grace token | **$66k** *($26k–$131k)* | $26k *(3.0w)* | **1.5x** |
| **#5** | **Wave 2** *(Days 31–60)* | **Burst Crammer** (`14.8%`) | 8.4% | **79.6%** | 72.2% | Post-burst 5-min weekday "Speed Review" mini-session to bridge episodic cramming into daily recall | **$58k** *($26k–$103k)* | $32k *(3.5w)* | **0.8x** |
| — | **Total Portfolio** | **1,000,000 MAU Benchmark** | **17.6%** | **22.6%** | **63.6%** | **Phased 90-Day Experimentation Portfolio** | **$525k** *($259k–$927k)* | **$112k** *(12.5w)* | **3.7x** |

> *At Duolingo's ~100M+ MAU scale, even validating the Conservative lift scenario across a 10M-MAU target tier represents **$2.6M–$5.2M incremental ARR** against **$112k** engineering effort (~23–47x Year-1 ROI) with **$0 incremental ML serving infrastructure**.*

![Executive ROI Sensitivity & Lifecycle Transition Corridors](reports/figures/13_executive_roi_and_lifecycle.png)

---

## Powered A/B Experimentation Charter (CUPED + FWER Guardrails)

> **Epistemic Discipline:** Clustering captures behavioral co-occurrence, **not causal mechanisms**. Every product recommendation is a testable hypothesis gated by a pre-powered randomized controlled experiment (`src/business.py`, `reports/experimentation_charter.csv`).

To run all 5 persona experiments concurrently without inflating false positives, we compute sample sizes under both nominal $\alpha = 0.05$ and **Bonferroni family-wise error control ($\alpha_{\text{FWER}} = 0.01$)** at $80\%$ power, incorporating **CUPED pre-experiment covariate variance reduction** (conservative $\rho = 0.50 \Rightarrow 25\%$ sample-size reduction):

| Wave | Persona | Channel Strategy | Primary Metric | Baseline | MDE | Raw $n$/arm ($\alpha=0.05$) | CUPED + FWER $n$/arm ($\alpha=0.01$) | Est. Runtime *(1M MAU)* | Mandatory Guardrail Metrics |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Wave 1 | **Morning Streaker** | Push (76.5%) + Morning Widget | 14d Super trial-to-paid & streak retention | 24.51% | +1.5 pp | 13,171 | **14,699** | 2.0 wks | Push disable rate (`< +0.3pp`), D7 streak break rate |
| Wave 1 | **Social Competitor** | In-App League Modal + Push (72%) | 4-wk Super upgrade / renewal rate | 42.16% | +2.0 pp | 9,627 | **10,744** | 2.0 wks | League opt-out rate, XP-boost refund rate, D14 sessions |
| Wave 2 | **Weekend Binger** | Push Schedule Overhaul (75.8%) | 14d Super conversion (Unlimited Hearts) | 8.37% | +1.2 pp | 8,901 | **9,933** | 2.0 wks | Push opt-out rate *(target: decrease)*, weekday DAU |
| Wave 2 | **Burst Crammer** | In-App Post-Lesson + Push (72.2%) | 21d non-dormancy (`<=14d` recency) | 20.37% | +2.5 pp | 4,255 | **4,749** | 2.0 wks | Lesson completion rate, new-content velocity |
| Wave 3 | **Dormant Dabbler** | **Email + In-App** *(65% push OFF)* | 14d reactivation ($\ge 1$ lesson) | 64.27% | +2.0 pp | 8,895 | **9,927** | 2.0 wks | Email unsubscribe (`< 0.5%`), spam rate, uninstalls |

---

## Cost-Effective Production Architecture & MLOps

A Senior ML Engineer chooses the **simplest architecture that delivers 100% statistical fidelity at minimal operational cost** (`src/production.py`, `reports/production_tier_comparison.csv`):

| Deployment Tier | Fidelity vs. K-Means (ARI) | Infrastructure Cost | Serving Latency (1k learners) | Soft Confidence / Guardrails | Recommended Role |
| --- | ---: | --- | ---: | --- | --- |
| **Tier 0:** Depth-5 SQL Rule Tree | `0.7768` (89.3% acc) | $0 (warehouse SQL) | `< 1 ms` | No | Day-1 ad-hoc SQL analyst exploration |
| **Tier 1:** **Compiled ANSI SQL K-Means** *(Recommended Batch MVP)* | **`1.0000` (100.0% exact)** | **$0 dedicated ML infra** *(Snowflake / BigQuery dbt model)* | `< 2 ms` (vectorized SQL) | Distance margin $(d_2 - d_1)/d_2$ in SQL | **Daily batch CRM, push & email targeting at 100M+ MAU** |
| **Tier 2:** Python API (`joblib` + GMM) | **`1.0000`** | Low (`73.3 KB` RAM, CPU-only) | **`1.47 ms`** (`678k` learners/sec) | Exact GMM posterior $P_{\max}$ + distance margin | Real-time in-app paywall & post-lesson personalization |

### Key Production Engineering Guarantees
1. **100% SQL-to-Python Mathematical Parity:** `src/production.py::compile_kmeans_to_sql` auto-compiles the fitted physical rules, two-tier bot triage, winsorization bounds, `LN(1 + x)`, `StandardScaler`, and K-Means centroid distances directly into **`reports/score_personas.sql`**, verified by unit test (`test_sql_compiler_100pct_parity_with_kmeans`) to match `KMeans.predict()` on **100.0% of learners**.
2. **Soft Assignment Guardrails:** `7.5%` of learners sit in the ambiguous boundary zone (distance margin `< 0.10`, paralleling `4.36%` with diagonal-GMM posterior `< 0.70`). Production routing suppresses aggressive paywalls for low-margin users and routes borderline `Morning Streaker ↔ Social Competitor` users into gentle Friend Quest bridges.
3. **Automated PSI Drift & Retraining Monitor (`src/production.py::compute_psi_drift`):** Every feature is monitored weekly via Population Stability Index (PSI) + two-sample KS tests (`< 0.10` Healthy, `0.10–0.25` Watch, `>= 0.25` Trigger Refit). On an in-distribution holdout split, all 11 features register `PSI < 0.02` (`HEALTHY`); on a simulated Q1 New Year surge (`+65%` sessions/wk & `+18pp` new content), the monitor immediately triggers `ALERT: Retrain` on `share_lessons_new_content` (`PSI = 0.552`) and `days_since_last_active` (`PSI = 0.546`).

---

## Technical Deep-Dive: Mathematical & Statistical Confidence

### 1. Pre-Analysis Commitment & Data Physics
- **Pre-analysis registration:** [pre-analysis-plan.md](pre-analysis-plan.md) was committed before clustering to prevent post-hoc metric shopping. Demographic/platform/tenure variables (`country`, `platform`, `signup_date`, `subscription`, `notifications_enabled`) are **strictly excluded** from clustering.
- **Distributional justification (`log1p`):** Right-skewed behavioral counts (`skew = 4.11–6.68`, excess kurtosis `27.5–83.8`) are tested via MLE **Log-Normal vs. Gamma** on strictly positive values. Log-Normal outperforms Gamma on every single skewed feature ($\Delta\text{AIC} = 639\text{–}1{,}434$), proving multiplicative noise structure and defending `log1p` before z-scoring.
- **Missingness (`1.55%` on `avg_session_minutes`):** Verified consistent with MCAR (point-biserial vs. recency $r = -0.0077, p = 0.550$; $\chi^2$ vs. `subscription` $p = 1.000$; vs. `platform` $p = 0.506$) and imputed via `IterativeImputer(random_state=42)` fitted strictly on clean records — reused identically across both clustering and statistical profiling.
- **Physical & Temporal Integrity Audit (`cluster = -1`, $n = 104$):** Rather than deleting outliers or contaminating `StandardScaler`, accounts violating hard human limits (`>84` sessions/wk, `>240m`/session, `>56h`/wk, `>3,600` lessons/90d, `>365d` dormancy) are isolated into `cluster = -1` and triaged operationally:
  - **Tier `-1A` (`n = 31`):** Suspected Automated XP Bots (`median 155.6 sess/wk`, `1.5 min/sess`, `9.7% Super`) $\rightarrow$ Trust & Safety queue + leaderboard/CRM suppression.
  - **Tier `-1B` (`n = 73`):** Telemetry / Idle-Tab / Shared-Account Anomalies (`median 61 min/sess`, **`27.4% Super`**) $\rightarrow$ Telemetry QA (session idle-timeout cap) while **protecting VIP paying customers from auto-bans**.
  - *Audited temporal & schema nuances (retained transparently):* `longest_streak_days > 90` (`30.6%`, lifetime streak), `longest_streak_days > tenure_days` (`11.9%`, snapshot anchor offset), and `days_since_last_active > 30` with `days_active_last_30 > 0` (`6.4%`, snapshot boundary overlap).
- **Collinearity (VIF) Verification:** `xp_earned_90d` (`r > 0.94`, `VIF = 10.12`) is excluded from clustering and held out for external validation. The algebraic log-ratio coupling between `lessons_completed_90d` (`VIF = 12.88`) and `lessons_per_active_day` (`VIF = 10.01`) is stress-tested via both **VIF-pruned clustering (`max VIF = 3.48`, `ARI = 0.9409`)** and **PCA-6D orthogonalization (`VIF = 1.00`, 84.9% variance, `ARI = 0.9719`, Silhouette `0.2941`)**, proving cluster boundaries are invariant to collinearity.

| Distributions (`linear` vs. `log1p`) | Correlation Structure |
| --- | --- |
| ![Distributions](reports/figures/01_linear_vs_log_distributions.png) | ![Correlations](reports/figures/02_correlation_heatmaps.png) |

### 2. Formal $k$-Selection, Per-Persona Stability & Out-of-Sample Generalization
Multiple independent mathematical criteria converge strictly on **`k = 5`**:
1. **Tibshirani–Walther–Hastie (2001) Gap Statistic (SVD-aligned null reference):** Peaks globally and satisfies the formal 1-SE selection rule at **`k = 5`** ($\text{Gap}(5) = 1.4548 \ge \text{Gap}(6) - s_6 = 1.4454$).
2. **Internal Geometry Consensus:** Inertia elbow (`k = 5`), local Silhouette peak (`0.2329` in 11D; `0.2941` in PCA-6D), and local Davies–Bouldin trough (`1.5659`), with every cluster $\ge 14.3\%$ of clean users.
3. **Global Bootstrap Stability ($B = 150$, full pipeline refit):** Pairwise overlapping **Mean ARI = `0.9848`** (**95% CI `[0.9732, 0.9937]`** vs. `0.0000` random baseline).
4. **Hennig (2007) Per-Persona Bootstrap Jaccard Stability:** Proves *every single persona individually* exceeds Hennig's `0.85` "highly stable cluster" bar — Weekend Binger (`0.9854`), Social Competitor (`0.9854`), Burst Crammer (`0.9883`), Morning Streaker (`0.9924`), Dormant Dabbler (`0.9947`).
5. **Out-of-Sample Generalization (80/20 Train-to-Test Split):** Projecting unseen test learners onto train centroids achieves **`OOS ARI = 0.9817`** against independent test clustering, with **Tibshirani–Walther Prediction Strength = `0.9494` (min cluster) / `0.9826` (mean)**.
6. **Cross-Algorithm Agreement:** K-Means (`11D`) agrees strongly with K-Means (`PCA-6D`, `ARI = 0.9719`), Regularized Diagonal GMM (`ARI = 0.8643`, only `4.36%` posterior `< 0.70`), and Ward Agglomerative Clustering (`ARI = 0.8440`). *(Full-covariance GMM drops to `ARI = 0.5638` because zero-clamped boundary planes like `days_since_last_active == 0` let unrestricted Gaussians fit narrow density slices.)*

![Gap Statistic & Hennig Per-Persona Jaccard Stability](reports/figures/11_gap_and_jaccard_validation.png)

| Multi-Metric $k$-Selection | Bootstrap Stability ($B=150$) |
| --- | --- |
| ![K-Selection](reports/figures/04_k_selection_metrics.png) | ![Bootstrap Stability](reports/figures/06_bootstrap_stability.png) |

### 3. Feature-Group Ablations, Surrogate SHAP & Non-Parametric Hypothesis Tests
- **Ablation & Collinearity Proof:** Removing all 4 Intensity features collapses the partition (`ARI = 0.6188`); stripping down to 3 base features destroys timing/social/burst personas (`ARI = 0.4620`); whereas PCA-6D (`ARI = 0.9719`) and VIF-pruned (`max VIF < 3.5`, `ARI = 0.9409`) preserve the exact 5-persona structure.
- **Surrogate Explainability:** A shallow `RandomForestClassifier(max_depth=6)` predicts personas with **95.3% 5-fold CV accuracy** (Macro-F1 = `0.948`; Logistic Regression = `99.2%`), and TreeSHAP identifies `longest_streak_days`, `lessons_completed_90d`, `avg_session_minutes`, `days_since_last_active`, `active_day_rate`, `leaderboard_rate`, and `share_sessions_weekend` as the core separators.
- **Statistical Distinguishability (Global BH-FDR + Non-Parametric Effect Sizes):** All 14 continuous behavioral features differ across personas via Kruskal–Wallis $H$-tests (Shapiro–Wilk & Levene $p < 0.001$ ruled out ANOVA) after BH-FDR at $q = 0.10$ ($q < 10^{-16}$, $\epsilon^2 \in [0.26, 0.77]$; 9–10/10 Dunn–Holm pairwise tests significant). One-vs-rest Mann–Whitney U tests use **global BH-FDR across all $k \times p = 75$ tests** and report both standardized $d$ and **non-parametric Rank-Biserial Correlation ($r_{rb}$)** matching the skewed distributions.
- **Confounder Independence Confirmed:** Personas are statistically independent of **account tenure** (`Kruskal-Wallis H = 3.39, p = 0.495`), **country** ($\chi^2 = 28.2, p = 0.455$), **platform** ($\chi^2 = 5.39, p = 0.716$), and **courses active** ($H = 3.25, p = 0.517$), while strongly predicting held-out **Super subscription** ($\chi^2 = 627.0, p = 2.2 \times 10^{-134}, V = 0.326$), **notification opt-in** ($V = 0.372$), and **dormancy** ($V = 0.676$).

| Feature-Group Ablation | Surrogate TreeSHAP |
| --- | --- |
| ![Ablation Study](reports/figures/07_ablation_study.png) | ![Surrogate SHAP](reports/figures/08_surrogate_shap_importance.png) |

| Persona Effect Sizes & Radar | External Outcome Validation |
| --- | --- |
| ![Persona Effects & Radar](reports/figures/09_persona_effects_and_radar.png) | ![External Validation](reports/figures/10_external_validation.png) |

---

## Limitations & Honest Caveats
1. **Cross-Sectional Snapshot:** Telemetry reflects a single 90-day snapshot; longitudinal transition probabilities (e.g., whether Burst Crammers actually graduate to Morning Streakers over time) require panel tracking over multiple quarters.
2. **Pre-Experiment Financial Scenarios:** Incremental ARR figures are sensitivity-bounded planning estimates to rank engineering waves, not causal forecasts—all rollouts remain strictly gated by the CUPED-powered A/B Experimentation Charter.
3. **Synthetic / Snapshot Boundary Artifacts:** `11.9%` of rows have `longest_streak_days > (max_signup_date - signup_date)` and `6.4%` have `days_since_last_active > 30` with `days_active_last_30 > 0`; in production Duolingo pipelines, upstream event-warehouse window alignment and session idle-timeout capping (`>240m`) should be fixed before daily scoring.

---

## Repository Structure

```text
├── README.md                                # Executive brief, ROI roadmap, mathematical & MLOps proof
├── pre-analysis-plan.md                     # Pre-registered methodology committed before clustering
├── Makefile & requirements.txt              # One-command reproduction
├── clusters.csv                             # Complete 6,000-learner assignments (incl. cluster = -1)
├── data/learners.csv                        # Raw learner telemetry (6,000 rows x 18 columns)
├── models/clustering_pipeline.joblib        # 73 KB serialized preprocessor, KMeans, GMM Diag & PCA
├── src/
│   ├── preprocessing.py                     # Physical/temporal audit, two-tier -1 triage, log1p, VIF
│   ├── clustering.py                        # k-sweep, Gap stat, Hennig Jaccard, OOS pred strength, soft boundaries
│   ├── profiling.py                         # Global BH-FDR, Rank-Biserial r, Dunn-Holm, Adjusted Odds Ratios
│   ├── business.py                          # CUPED/FWER A/B power charter, unit-economics ROI & waste audit
│   ├── production.py                        # Pure ANSI SQL compiler (100% parity), latency benchmark, PSI drift
│   ├── visualize.py                         # 13 publication-grade figures & shared Plotly interactive builders
│   └── run_report.py                        # End-to-end orchestration runner
├── app/streamlit_app.py                     # 5-tab Executive ROI & ML Engineering Decision Studio
├── tests/                                   # 25 pytest integrity, statistical, SQL-parity & drift tests
├── notebooks/                               # Executed EDA, clustering ablation & profiling notebooks
├── reports/
│   ├── score_personas.sql                   # Auto-compiled ANSI SQL scoring query ($0 serving infra)
│   ├── *.csv / *.json                       # Audit, Gap stat, Jaccard, OR, CUPED charter, ROI & PSI tables
│   └── figures/01..13_*.png                 # 13 executive & diagnostic figures
└── .github/workflows/ci.yml                 # Automated end-to-end pipeline reproduction + 25-test CI
```

---

## Reproducibility & Engineering Verification

```bash
# Reproduce full pipeline: clustering, Gap stat, Hennig Jaccard, Adjusted OR,
# CUPED charter, ROI scenarios, pure ANSI SQL compiler, PSI drift & all 13 figures
make report
# or directly:
python -m src.run_report

# Run the 25-test pytest suite (preprocessing, determinism, SQL parity, CUPED, PSI drift)
make test

# Launch the 5-tab Executive ROI & ML Engineer Interactive Studio
make app
```
