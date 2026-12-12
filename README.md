# Duolingo Learner Personas — Behavioral Segmentation

## Phase 0: Decision Memo

Duolingo currently sends identical reminders and promotional offers to every learner. The product team needs a small number of **actionable behavioral learner archetypes** so that reminder timing, offer types, and content pacing can be targeted effectively.

- **Deliverable:** A validated set of behavioral learner personas, complete learner assignments (`clusters.csv`), one targeted product intervention per persona, and one measurable experiment metric to test each intervention.
- **Success criterion:** Personas must exhibit statistically distinguishable behavioral profiles (FDR-corrected omnibus and one-vs-rest tests with meaningful effect sizes), high bootstrap stability ($\text{ARI} > 0.75$), and clear product actionability—not merely a high silhouette score or demographic split.
- **Epistemic status:**
  - *Clustering is descriptive, not causal.* Co-occurring behaviors (e.g., high morning practice and long streaks) do not establish causal direction.
  - *Product recommendations are hypotheses*, designed to be tested via randomized A/B experiments.
  - *No ground-truth labels exist in real segmentation*; Adjusted Rand Index (ARI) is used strictly for bootstrap stability and cross-algorithm agreement.

See [pre-analysis-plan.md](file:///Users/injy/Desktop/DS_project/Learner-Personas-with-Clustering-for-Duolingo/pre-analysis-plan.md) for the pre-registered modeling, validation, and testing protocol.
