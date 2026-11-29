# Devpost draft — SplitReplay

**Status:** Submission copy and reproducible recording plan; not a submitted entry or a hosted demo.

## Project description

**Tagline:** Trust your model. Verify your data.

**Inspiration:** Repeated measurements from the same participant, device or user can make random row-level evaluation misleading for an unseen-entity deployment. A high test score alone does not establish generalization.

**What it does:** SplitReplay is an evidence-first workspace for CSV classification audits. It measures cross-partition entity and exact normalized feature overlap, checks chronological boundaries when configured, and surfaces potential target proxies for human review. Compare a baseline or existing partition with group, chronological, fingerprint or joint entity/fingerprint holdouts. The joint mode uses union–find to preserve connected components instead of silently relaxing either constraint. An identical random-forest configuration with independently fitted training-only preprocessing provides accuracy, balanced accuracy and macro F1. Optional 3 or 5 repeated holdouts show mean, sample standard deviation, range and skipped evaluations. Export full evidence or an explicitly projected aggregate JSON report.

**How we built it:** Python, FastAPI, pandas, NumPy, scikit-learn, native HTML/CSS/JavaScript, Docker and Playwright. The original English dashboard organizes evidence, comparison metrics and reproducible settings without a chat-first interface. The deterministic recommendation engine needs no external LLM, account or GPU. Code, design, tests and documentation were AI-assisted using ChatGPT. Credit the actual participant contributions, dependencies, design references and any other tools or prior work before submitting.

**What we learned:** Overlap is observable, but its significance depends on the intended task. Train-only preprocessing and explicit split constraints improve evaluation discipline; different test populations prevent attributing an entire score gap to leakage.

**Challenges and limitations:** One classification estimator; exact normalized fingerprints rather than near-duplicate matching; heuristic target proxy screening; bounded joint split search with no global optimality guarantee; repeated holdouts are dependent and their variability is not a confidence interval. Joint holdout does not impose temporal ordering. Full exports may contain identifiers and aggregate exports are not guaranteed anonymous. The bundled EEG-style example is synthetic, not clinical evidence. No public hosting, external AI transfer, or real patient data is needed for the local workflow.

## Recording checklist

Start with the Python or Docker commands in [README](../README.md#quick-start). Use the included synthetic data only.

| Time | Action | Evidence to show |
| --- | --- | --- |
| 0:00–0:25 | Open the app at http://127.0.0.1:8000 and let the default audit finish. | Overview, actual computed metrics and row counts; no fixed score claim. |
| 0:25–0:50 | Open Findings and the overlap map. | Measured overlap, evidence samples and contextual recommendations; target proxies are candidates, not proof. |
| 0:50–1:40 | Download Sample CSV; open New audit and upload it. Choose target `label`, group `subject_id`, no timestamp or existing partition, Unseen groups + disjoint fingerprints, 25% test fraction, seed 42, and 3 evaluation holdouts. Run the audit. | The 1,404-row synthetic sample, joint boundary diagnostics, both enforced overlaps and actual fraction. If a run fails, show the error rather than hiding it. |
| 1:40–2:10 | Open Evaluation. | Completed/skipped seeds, mean, sample SD, range, class coverage and reproduction excerpt. Explain that variability is descriptive, not a confidence interval. |
| 2:10–2:40 | Export aggregate JSON, then explain full JSON. | Scope warning and absence of individual identifiers and per-seed details in the aggregate projection. Close with scientific limitations and the source/build link. |

The recording timings are a plan, not measured execution times. Pause or edit out waiting time if necessary without altering results. Do not show real data or credentials.

## Verification and assets

- Source: https://github.com/mathkumamoto2/SplitReplay — verify final branch and judge access before submission.
- Verified development snapshot: [PR #26](https://github.com/mathkumamoto2/SplitReplay/pull/26), [Actions run 46245676860](https://github.com/mathkumamoto2/SplitReplay/actions/runs/46245676860), commit `011e904cd1069a46fedf42537f4c18a2afcb8e87`. Its Python suite passed 57 tests (one warning); JavaScript, live HTTP/Chromium and restricted-container jobs succeeded. This is evidence for that snapshot only, not the final merged release.
- Download the `browser-smoke` artifact from the run (authentication or repository permission may be needed). The smoke script captures overview, findings, evaluation, config, repeated holdouts and mobile screenshots. Artifact retention is limited; save the images and inspect them before uploading to Devpost. Alternatively run `python scripts/browser_smoke.py --url http://127.0.0.1:8000 screenshots` after installing browser dependencies and starting Uvicorn.
- Public demo URL: not published. The local build and an accessible recorded walkthrough are alternatives; verify the selected link from a separate browser session.

## Before submission

- [ ] Verify student/team eligibility, contribution attribution, AI assistance, licenses and any pre-existing work.
- [ ] Confirm the final main commit passes CI and replace the development-snapshot link with final-release evidence.
- [ ] Save and review actual screenshots; record the walkthrough with the included sample.
- [ ] Verify the build or recorded walkthrough is accessible to judges; keep links available through judging.
- [ ] Complete the Devpost project page and submit; check its status. Do not claim submission before confirmation.

Official [event page](https://launchpad-hacks.devpost.com/) and [rules](https://launchpad-hacks.devpost.com/rules), checked November 29, 2026: submission deadline December 4, 2026, 5 PM EST (December 5, 7 AM JST). Aim for December 4 evening JST. The event page lists judging December 5–9, while the rules' link-retention date precedes the deadline; confirm the discrepancy with organizers and keep links accessible throughout judging. AI assistance is permitted subject to attribution and applicable terms. No eligibility or submission status has been verified for the individual entrant.
