# SplitReplay — product brief

**Pitch:** An evidence-first workspace that reveals when model evaluation mixes entities, duplicate observations or chronological boundaries, then compares an alternative validation protocol.

## Audience and core workflow
Data scientists, ML researchers, students and reviewers. Start with the synthetic example or upload a UTF-8 CSV, assign a label and optional group/time/partition columns, select a comparison strategy, inspect computed evidence, then export the report. A split is evaluated with an identical random-forest configuration and train-only preprocessing. No real patient data is bundled.

## Design direction
- [Linear design refresh](https://linear.app/now/behind-the-latest-design-refresh): compact navigation, hierarchy, subdued chrome.
- [Sentry](https://sentry.io/): issues inventory and evidence drill-down.
- [Weights & Biases](https://wandb.ai/): side-by-side experiment metrics and reproducible configuration.
- Original brand mark and styling; no copied assets, gradients, or chat-first UI. Neutral canvas, strong typography, single blue accent, semantic severity colors. 4/8px spacing grid. Mobile layout and visible keyboard focus.

## Acceptance criteria
- Default demo computes results rather than displaying fixed values.
- Group-disjoint, fingerprint-disjoint, chronological and joint entity/fingerprint split modes enforce their chosen constraints, and residual risks remain visible.
- Cross-split overlap reports observed counts; target proxy results are heuristic, not proof.
- Train-only fit of imputers and categorical encoder, identical estimator family, report with configuration and sample counts.
- Optional repeated holdouts report descriptive variability and skipped seeds; they do not provide confidence intervals.
- Uploaded data is processed transiently by the app server; no database or external AI provider is used. Full reports can contain identifiers; aggregate reports omit selected details but are not guaranteed anonymous.
- Accessible downloadable build, readable English README, reproducible screenshots and recorded walkthrough for judging.

## Out of scope for v0.1
Regression, user-provided model code, notebook AST audit, near-duplicate detection, general-purpose multi-constraint splitting beyond the implemented entity/fingerprint joint holdout, model selection, k-fold cross-validation and optional LLM-generated summaries. The included advisor is a deterministic recommendation engine; it does not call an LLM. Public deployment requires abuse controls, security review and hosted smoke tests.

## Scientific limits
The alternative changes the test set, so a performance gap is descriptive, not a causal leakage estimate. Group overlap matters for unseen-group deployment, not every learning task. Fingerprint overlap may be legitimate repetition. Column associations cannot establish prediction-time availability. Full-dataset target proxy review is exploratory, not a training-time selection step. Repeat independent evaluation before scientific claims.
