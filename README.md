# SplitReplay

**Trust your model. Verify your data.**

Evidence-first ML evaluation workspace built for LaunchPad Hacks 2026. Detect cross-partition entity and feature-fingerprint overlap, inspect temporal ordering and potential target proxies, and compare alternative evaluation boundaries with reproducible classification metrics.

## Quick start

Use Python 3.12 or 3.13. No GPU, Node.js build step, database, external API key or paid service is required.

Windows PowerShell (from the project directory):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

macOS / Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000**. The default synthetic EEG-style dataset is evaluated at startup in the UI. Select New audit to upload a CSV, choose column roles and a comparison strategy. Export a full audit or an aggregate report as JSON. Example: select `subject_id` as group and `label` as target. No real EEG or patient records are included.

CSV: UTF-8, 40–20,000 rows, 2–80 unique columns, up to 8 MiB; classification target with 2–20 classes and no missing labels. Optional existing split column must contain `train` and `test`. Empty or whitespace-only values are missing; nonempty identifiers are preserved verbatim (including leading zeros). Column names must be trimmed, unique, and at most 128 characters; fields are limited to 16,384 characters. Numeric feature values are inferred from each training partition only, categorical features are bounded by one-hot encoder category count. Datetimes should be ISO 8601. Every class must appear in both partitions for each comparison. If a split omits a class, change the seed, fraction, or grouping.

## What is implemented

- Original row split or existing train/test partition vs group-held-out, chronological, fingerprint-held-out, or joint entity/fingerprint comparison.
- Cross-split entity and feature-fingerprint overlap, temporal order checks, and target proxy candidates (heuristic).
- Random forest with train-only feature type inference and independently fit preprocessing, accuracy, balanced accuracy, macro F1, class support, and preprocessing diagnostics.
- English dashboard with findings filters, evidence drill-down, overlap map, code excerpt, schema and JSON report export.
- Optional 3 or 5 repeated holdouts with descriptive variability and explicit skipped-seed reporting.
- Deterministic, evidence-based remediation text (no LLM API).

## Report export

The export dialog offers two scopes, both generated in the browser without another API request:

- **Full audit** (`splitreplay-audit.json`): complete audit response, file name, configuration, metrics, evidence samples, preprocessing diagnostics and limitations. May contain sensitive identifiers. Raw CSV rows are not included as records.
- **Aggregate** (`splitreplay-aggregate.json`): explicitly selected metrics, overlap counts, split parameters, joint partition diagnostics, findings and actions. Omits file and column names, group identifiers, class labels, row references and detailed preprocessing. This is not anonymization; aggregate statistics can still reveal information. Not sufficient to reproduce the original run.

Both include `report_version: 1`, a scope and an export timestamp. No external AI integration or telemetry is used. The browser regression exercises both downloads, checks the same-origin CSP and checks for external HTTP(S) browser requests in the tested workflow. These checks do not establish that every possible deployment is private.

## Test

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
node --check app/static/app.js
node --check app/static/report.js
node --test tests/test_report.cjs
```

To exercise the workspace with Chromium, install the browser test dependencies:

```bash
python -m pip install -r requirements-browser.txt
python -m playwright install chromium
python scripts/browser_smoke.py
```

The default smoke test uses an in-process FastAPI transport bridge. With Uvicorn running, use `python scripts/browser_smoke.py --url http://127.0.0.1:8000` to test actual HTTP and browser navigation. Add `--http-only` for the HTTP API checks when Chromium navigation is unavailable. GitHub Actions runs the Python suite, JavaScript syntax check, and a separate live HTTP browser job. Screenshots and the server log are uploaded as CI artifacts. The separate container job checks the Docker build and live HTTP behavior under resource limits.

## Judge walkthrough

For a reproducible 2–3 minute demo, use the included synthetic CSV, the exact settings and the expected checks in [the submission guide](docs/DEVPOST.md#recording-checklist). Use an actual audit result, not a preselected score. The guide also describes the full and aggregate exports and how to retrieve CI screenshots. A publicly hosted demo is not included by default.

## Docker

```bash
docker build -t splitreplay .
docker run --rm -p 127.0.0.1:8000:8000 splitreplay
```

The container has a same-container HTTP health check on `/api/health` and runs as a non-root user. For a more restricted local demo (Bash, macOS/Linux or WSL with Docker), use:

```bash
docker run --rm -p 127.0.0.1:8000:8000 \
  --read-only --tmpfs /tmp:rw,noexec,nosuid,nodev,size=64m \
  --cap-drop ALL --security-opt no-new-privileges \
  --memory 2g --cpus 2 --pids-limit 256 \
  -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 splitreplay
```

The container CI job builds the image and runs `bash scripts/docker_smoke.sh splitreplay:smoke` (requires `requirements-browser.txt` installed on the host; no Chromium installation for this HTTP-only check). The script uses a dynamically allocated loopback port, waits for a healthy container, checks non-root execution, runs the existing live HTTP regression suite and cleans up the container on exit. Consult the actual Actions result before claiming the build or demo is verified. The resource limits are for a synthetic demo, not a capacity guarantee for all supported datasets. The Python base image tag is mutable.

The app admits at most two concurrent POST requests per process, caps the raw request body at 8 MiB plus multipart overhead, and rejects uploads that exceed 30 seconds. These are application-level safeguards, not an internet-facing rate limiter. Before exposing to the internet, enforce independent request-body size and rate limits at an ingress, require authentication if using sensitive data, review dependencies and logs, and use a trusted TLS-enabled host. Local mode is the default. Files are processed transiently by the app server; temporary upload spooling can occur. No persistent dataset storage, analytics or external LLM transfer is implemented. Full exports can include group identifiers, class labels, column names, filenames and row references. Review all exports before sharing. Do not upload sensitive data to an untrusted deployment.

## GitHub setup

The included Windows script requires Git and authenticated [GitHub CLI](https://cli.github.com/). It creates `mathkumamoto2/SplitReplay` privately by default, pushes the source and creates 12 issue definitions with acceptance criteria. Pass `-Public` only if you have reviewed the archive and want to publish publicly. It never force-pushes or changes an existing repository's visibility. Inspect the script before running it.

```powershell
gh auth login
.\scripts\publish.ps1
```

If PowerShell blocks downloaded scripts, inspect and unblock only this script (`Unblock-File .\scripts\publish.ps1`), subject to your organization's policy. Existing unrelated repositories are not overwritten. All issue definitions are in `docs/issues.json`.

## Method and limitations

The two models use the same estimator configuration, with preprocessing fit independently on each training partition. Different test populations can differ in difficulty, so the performance gap is descriptive, not a causal estimate of leakage. A single split is insufficient for robust scientific conclusions. The alternative enforces the selected boundary (both entity and exact fingerprint for joint holdout) and the report shows any remaining overlaps. Exact fingerprints (`exact-normalized-v1`) compare feature rows after dataset-wide audit-only normalization: numeric columns use exact decimal equality (including signed zero and equivalent numeric spellings), categorical values preserve text, and missing values share one token per column. Non-finite numeric values are treated as missing. Column equivalence IDs and row equality, rather than a fixed-width digest alone, determine matches. This does not reproduce train-fitted model preprocessing, detect all near-duplicates, or detect overlapping time windows. Missing-only or repeated legitimate patterns can be flagged and require provenance review. Target proxy screening is exploratory and not proof of data leakage. No medical or clinical claim is made.

## Attribution and submission

Source implementation, UI and documentation were AI-assisted using ChatGPT during the hackathon. Review and disclose all actual team contributions, third-party tools and pre-existing work before submitting. Synthetic data is generated by the included Python function. UI design references are credited in [the product brief](docs/PRODUCT.md); no third-party logos or images are included. [Devpost draft](docs/DEVPOST.md) and [official rules](https://launchpad-hacks.devpost.com/rules).

References: [scikit-learn GroupShuffleSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupShuffleSplit.html), [common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html), [Pipeline and ColumnTransformer](https://scikit-learn.org/stable/modules/compose.html).


### Joint entity/fingerprint holdout

Choose `joint` with a nonmissing group column. Union–find links every pair of rows sharing an entity or exact normalized feature fingerprint, transitively. Whole connected components are assigned to train or test. A seeded search considers prefixes of up to 64 random component permutations, requires every target class in both partitions, and minimizes distance from the requested test-row count among candidates examined. It never uses model scores to choose a split and never falls back to a weaker boundary. One connected component or a class confined to one component proves infeasibility; a bounded search failure does not prove infeasibility. Actual test fraction may differ from the request. JSON `alternative.partition` reports component sizes/counts, fraction, search attempts and enforced constraints; class counts remain in the existing evaluation fields. Temporal ordering and near duplicates are separate risks. The search is deterministic for the same input order, seed and dependency versions; it does not guarantee global optimality or representative sampling. Component construction is near-linear in rows; the bounded search is O(64 × components × classes) time and O(components × classes) working memory.

### Repeated holdouts

Choose **3 or 5 evaluation holdouts** (default: 1), or send `repeats=3` to `POST /api/audit`. Group, exact-fingerprint and joint holdouts use consecutive split seeds modulo 2³², the same fixed model seed and fresh training-only preprocessing. A supplied existing split stays fixed and is not refitted. The first seed must succeed; invalid additional partitions or training configurations are counted as skipped rather than silently retried. Each completed pair contains every target class in both partitions. Full reports include per-seed scores and class coverage counts, mean, sample standard deviation (null for one successful run), and range. Aggregate exports include explicitly projected summary statistics and counts only.

Repeated holdouts can share observations and are not independent. Their descriptive spread is not a confidence interval or causal estimate of leakage, and excluding failed seeds can introduce selection bias. Chronological holdouts reject repeats because the seed does not change the cutoff. Compute is capped at five pairs; repeated audits may take substantially longer.
