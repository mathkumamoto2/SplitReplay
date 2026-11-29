# Devpost draft — SplitReplay

**Tagline:** A model can ace a test it has already seen. SplitReplay shows the evidence.

**Inspiration:** Repeated measurements from the same participant, device or user can quietly make random row-level train/test splits optimistic. It is easy to mistake a high score for generalization to new entities.

**What it does:** SplitReplay audits CSV classification datasets, reports cross-partition group and feature-fingerprint overlap, checks chronological boundaries when configured, and flags possible target proxies for human review. It retrains the same estimator under a second split protocol and presents accuracy, balanced accuracy and macro F1 with row counts and reproducible settings. Reports are exportable.

**How we built it:** FastAPI, Python, pandas, NumPy, scikit-learn, native HTML/CSS/JavaScript and Docker. Original English-language dashboard inspired by the information hierarchy of professional developer tools. No external LLM API is required. The code, design and documentation were AI-assisted using ChatGPT; disclose the actual participant contributions and any additional tools used before submitting.

**What we learned:** Overlap and generalization are different questions. Group-disjoint evaluation can reveal that a classifier is relying on repeated entity signatures; different test sets prevent attributing the entire score gap to leakage. The included sample is synthetic, not a clinical result.

**Challenges and limitations:** One classification estimator, a single split per strategy, exact fingerprints, and heuristic target-proxy detection. No uploaded model execution or automatic remediation of all overlap types. Review domain assumptions.

**Demo plan (2–3 minutes):**
1. Show the default synthetic example; contrast random and group-held-out scores.
2. Open group overlap and duplicate evidence, then the overlap map.
3. Show the data roles, comparison settings, and reproduction excerpt.
4. Upload the sample CSV, run the audit, and export the report.
5. Close with limitations, no real patient data, and future repeated evaluation.

Verify the final published project, credits and eligibility. Submission: Dec 4, 2026 5 PM EST (Dec 5, 7 AM JST). Official rules: https://launchpad-hacks.devpost.com/rules
