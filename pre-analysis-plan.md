# Pre-Analysis Plan: Duolingo Learner Personas (Unsupervised Segmentation)

> **Committed prior to clustering execution** to prevent post-hoc metric shopping, p-hacking, or fitting preprocessing thresholds to desired cluster labels.

---

## 1. Decision Memo & Product Context (Phase 0)

### Problem Statement
Duolingo currently sends uniform reminders, streak nudges, and promotional offers across all learners. The product team needs a **small, stable, and actionable set of behavioral learner archetypes** so that:
1. **Notification timing & copy** can match when and how learners practice.
2. **Offer & feature prompts** (e.g., Super trials, speed reviews, leaderboard leagues) can match learner motivation.
3. **Content pacing** can match exploration vs. review intensity.

The deliverable is **not** "the highest silhouette score." The deliverable is a small set of statistically distinguishable learner personas, each linked to **one concrete product intervention** and **one measurable, time-bounded experiment metric** to be evaluated via A/B testing.

### What "Actionable" Means
- **Not a persona:** A cluster defined by `country`, `platform`, or `signup_date` is a demographic or acquisition slice, not a behavioral persona. Product teams cannot change a learner's country. Demographic and platform columns are **strictly excluded** from clustering features and reserved for post-hoc profiling.
- **A valid persona:** A behavioral archetype separated by practice cadence, session length, time-of-day/week timing, content exploration, recency, and social competitiveness—dimensions directly addressable via product levers.

### Epistemic Status & Causal Boundary
- **Clustering is descriptive, not causal.** A persona exhibiting high `share_sessions_morning` and high `longest_streak_days` reflects behavioral co-occurrence (potentially driven by a latent trait such as conscientiousness), **not** evidence that morning practice *causes* streaks.
- **Product recommendations are hypotheses.** Each persona action is a testable hypothesis to be validated via randomized controlled A/B experiments, not a guaranteed causal effect.
- **No observed ground truth.** In production segmentation, true latent classes do not exist. Adjusted Rand Index (ARI) is used strictly to measure **bootstrap resampling stability** and **cross-algorithm agreement** (K-means vs. GMM vs. Ward hierarchical clustering), never "accuracy."

---

## 2. Physical Consistency & Outlier Protocol (Phase 1.2)

Before scaling or clustering, every record is audited against physical and schema invariants. Accounts violating physical limits (automated bots, shared scripts, or telemetry corruption) are **isolated into `cluster = -1`** by rule rather than deleted, preserving full coverage of all 6,000 `learner_id` records in `clusters.csv` while preventing extreme records from distorting scaling statistics or centroids.

### Audit Checks
1. **Hard schema/domain bounds:**
   - `0 <= days_active_last_30 <= 30`
   - `0 <= share_sessions_weekend <= 1`, `0 <= share_sessions_morning <= 1`, `0 <= share_lessons_new_content <= 1`
   - `0 <= leaderboard_weeks_joined <= 13`
   - `sessions_per_week >= 0`, `avg_session_minutes >= 0`, `courses_active >= 1`
2. **Bot & physical impossibility rules (`cluster = -1`):**
   - `sessions_per_week > 84` (> 12 sessions every single day of the week)
   - `avg_session_minutes > 240` (> 4 hours per average session)
   - `weekly_hours = sessions_per_week * avg_session_minutes / 60 > 56` (> 8 hours/day every single day)
   - `lessons_completed_90d > 3600` (> 40 lessons/day sustained for 90 consecutive days)
   - `days_since_last_active > 365` (dormancy exceeding 1 year in a 90-day active cohort)
3. **Schema nuances audited and documented (not flagged as `-1`):**
   - `longest_streak_days > 90`: Reflects lifetime historical streak rather than a 90-day capped counter; verified empirically against the dataset distribution.
   - `days_since_last_active > 30` with `days_active_last_30 > 0`, and `xp_earned_90d / lessons_completed_90d > 100`: Snapshot-window noise / bonus XP events in synthetic behavioral generation; documented transparently in the physical audit table rather than discarding valid burst/dormant learners.
4. **Heavy-tail winsorization (extreme-but-possible accounts):**
   - Continuous right-skewed count/duration features on the **cleaned** subset are winsorized at the **1st and 99th percentiles** prior to `log1p`, and the exact winsorization counts per feature are logged.

---

## 3. Distribution, Missingness & Feature Protocol (Phases 1.1, 1.3, 1.5, 2)

1. **Missingness:** Any column with missingness is inspected; if missingness exceeds 5% or correlates significantly ($p < 0.05$) with `days_since_last_active` or `subscription` (point-biserial / chi-square), an indicator or iterative imputation is mandatory. For MCAR missingness < 5%, `IterativeImputer` (or clean median) is fit strictly on the clean dataset.
2. **Distributional family & `log1p`:** Compare MLE Log-Normal vs. Gamma AIC on strictly positive non-negative behavioral metrics. Features with raw skewness $> 2$ undergo `np.log1p` transformation.
3. **Collinearity:** Compute Pearson/Spearman matrices and Variance Inflation Factor (VIF). Features with `VIF > 10` (expected: `xp_earned_90d` vs `lessons_completed_90d`) are pruned by retaining the more behaviorally interpretable metric (`lessons_completed_90d`) while keeping `xp_earned_90d` for post-hoc profiling.
4. **Engineered Behavioral Dimensions:**
   - **Intensity:** `sessions_per_week`, `avg_session_minutes`, `lessons_completed_90d`, `lessons_per_active_day = lessons_completed_90d / max(days_active_last_30, 1)`
   - **Consistency:** `active_day_rate = days_active_last_30 / 30`, `longest_streak_days`
   - **Timing:** `share_sessions_morning`, `share_sessions_weekend`
   - **Depth vs. Breadth:** `share_lessons_new_content` (and `courses_active` evaluated in ablation)
   - **Recency:** `days_since_last_active` (with binary `is_dormant = 1[days_since_last_active > 14]` reserved for profiling/external validation to avoid degenerate point-mass covariances in GMM)
   - **Social/Competitive:** `leaderboard_rate = leaderboard_weeks_joined / 13`
5. **Scaling:** `StandardScaler` fit strictly on clean transformed features and serialized via `joblib` alongside winsorization bounds and imputer.

---

## 4. Model Selection, Validation & Hypothesis Testing Plan (Phases 3–7)

1. **Candidate range:** Evaluate $k \in \{2, 3, 4, 5, 6, 7, 8, 9, 10\}$ using `KMeans(init='k-means++', n_init=50, random_state=42)`.
2. **Pre-registered $k$ selection rule:**
   - Reject $k=2$ if it only separates coarse active vs. inactive users and finer stable behavioral splits exist.
   - Require every cluster to contain $\ge 5\%$ of the clean sample.
   - Require bootstrap stability mean ARI $> 0.75$ (and 95% CI lower bound $\ge 0.60$).
   - Select the $k \ge 3$ exhibiting a clear consensus inflection across the **Inertia elbow**, **local Silhouette peak**, and **local Davies–Bouldin trough**, corroborated by GMM BIC deceleration and Ward hierarchical clustering agreement.
3. **Stability & Baselines:**
   - $B = 150$ bootstrap resamples (with replacement); compute pairwise ARI across overlapping observations between bootstrap models; report mean ARI and empirical 95% CI.
   - Compare against a size-matched random assignment baseline ($\text{ARI} \approx 0$) and $k=1$ no-segmentation baseline.
4. **Alternative Models:** Compare K-means against `GaussianMixture` (`full` and regularized `diag` covariance, BIC selection, uncertainty rate `max P < 0.70`) and `AgglomerativeClustering(linkage='ward')`.
5. **Dimensionality & Feature Ablation:**
   - Compare clustering in Full scaled space vs. PCA space retaining $\ge 80\%$ cumulative variance via ARI.
   - Leave-one-group-out ablation across Timing, Consistency, Intensity, Social, Depth, Recency, and Base-only sets, plus a shallow Random Forest surrogate + TreeSHAP feature importance.
6. **Statistical & External Validation:**
   - Omnibus tests across clusters (Shapiro-Wilk + Levene -> ANOVA or Kruskal-Wallis $H$, with Cohen's $f$ / $\epsilon^2$ effect sizes) and post-hoc pairwise comparisons (Tukey HSD / Dunn's test with Holm correction).
   - Benjamini–Hochberg FDR at $q = 0.10$ across omnibus feature tests; one-vs-rest Mann–Whitney U with BH FDR $q < 0.05$ and $|d| > 0.5$ to define persona-distinguishing features.
   - External outcome validation via chi-square on held-out `subscription` (`free` vs. `super`), `notifications_enabled`, `platform`, `country`, and dormancy rate.
