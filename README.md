# Ollama Data Chat

FastAPI backend that loads CSV/Excel/JSON files and lets you ask questions about them using a Granite model served by Ollama. A minimal frontend is served at `/`.

## Setup

```powershell
ollama pull granite4.1:8b
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn backend.main:app --reload
```

Open http://localhost:8000.

## Config (env vars)

- `OLLAMA_MODEL` (default `granite4.1:8b`; the smaller `granite4.1:3b` also works and uses less
  memory/VRAM, but struggles with multi-hop/multi-dataset reasoning -- use `granite4.1:3b` only
  if resources are constrained)
- `OLLAMA_HOST` (default `http://localhost:11434`)

## API

- `GET /api/health` – checks Ollama and the model
- `POST /api/upload` – multipart `file`; returns `dataset_id`, columns, preview rows
- `POST /api/chat` – `{dataset_id, question}`; streams answer tokens as SSE


## Trustworthy bay observation analysis

Adapted from the observed-only quality and episode analysis methods in
[the multi-node bay research project](https://github.com/MisterSpacebar/multinode-bay-imputation/tree/main/trustworthy).

This update adds a **Observed oxygen** tab in Streamlit, a
`POST /api/hypoxia-audit` endpoint, and the
`run_data_model(operation="hypoxia_audit")` chat operation.
Select a timestamp, dissolved oxygen in mg/L, and (when present) a station/source
identifier and an explicit `*_observed` provenance flag. It reports eligible
local calendar days (95% valid observations by default), observed events strictly
below 2 and 4 mg/L, identifiable onsets, observed recovery, censored boundaries,
and measured low-oxygen hours as *lower bounds*. A recorded zero remains valid
unless another QC rule invalidates it. Missing days are **unknown**, not healthy.

Example (replace the dataset ID after loading a CSV):

```json
{
  "dataset_id": "your-dataset-id",
  "timestamp_col": "datetime",
  "do_col": "odo_mgL",
  "station_col": "node",
  "observed_col": "odo_mgL_observed",
  "interval_minutes": 5,
  "min_coverage": 0.95,
  "timezone": "America/New_York"
}
```

The FCM adapter now requires a single station and a unique regularly sampled
timestamp axis. Its weights are **exploratory lagged associations, not causal
effects**; its scenario trajectories are not operational forecasts.
The underlying basic FCM still fills missing covariates retrospectively.
Data without explicit DO provenance flags are labeled unverified; they should
not be treated as observed-only if they contain GNN-reconstructed oxygen.
Avoid combining independent sensor deployments merely because their station
names or coordinates match. Naive datetime strings are interpreted as UTC.

**Scope:** These are retrospective diagnostics, not live hypoxia alerts.
The GNN, GAM, Markov onset warnings, and their validation remain in the
upstream scientific repository. Run synthetic regression tests using:

```bash
python -m unittest discover -s tests -v
python -m py_compile backend/*.py streamlit_app.py
```


## Read-only upstream GAM, episode and Markov research outputs

The **Research outputs** Streamlit tab, `GET /api/research/catalog`,
`POST /api/research/query`, and Ollama `query_research_output` tool read
research tables produced by the upstream
[multinode-bay-imputation](https://github.com/MisterSpacebar/multinode-bay-imputation)
pipeline, without refitting models or confusing GNN reconstruction with
observed DO.

Set the environment variable **on the FastAPI server** to the actual
`trustworthy_outputs` directory created locally by that project:

```powershell
$env:BAY_RESEARCH_OUTPUT_DIR = "C:\\path\\to\\multinode-bay-imputation\\trustworthy_outputs"
uvicorn backend.main:app --reload
```

Do **not** point this variable at raw private sensor data or at the repository
root. The adapter is disabled when the directory is absent or unconfigured.
Its catalog lists missing generated artifacts rather than fabricating results.
If no datasets have been loaded, clients can use
`POST /api/chat` with `{"research_only": true, "question": "..."}`.
When a dataset is loaded, the chat agent can also query the research tool.

Supported exports include `environmental_gam/paired_scores.csv` and
`gam_smooth_effects.csv`, episode summary/run records, station-level
transition matrices, Markov uncertainty summaries,
`transition_warning/hindcast_scores.csv`,
`hindcast_predictions.csv`, and optional historical dashboard snapshots.

Example historical query:

```json
{
  "artifact": "warning_hindcasts",
  "station": "EXACT_STATION_ID",
  "horizon_days": 3,
  "issue_date": "2025-07-15",
  "model": "do_history"
}
```

The response returns the exact output file's SHA-256, selected records,
the number of matched rows and provenance/limitations. It never exposes
arbitrary paths to model tool calls. A valid file is **not** independently
verified against its original upstream input hashes; if files from different
analysis runs were combined, results may not be comparable.

**Scientific limitations:** The GAM severity smooth is a conditional
**same-day association**, not a forecast or intervention effect. The GAM
recovery model concerns observed active episodes, not a new-onset warning.
The Markov model is a stationary benchmark; its Monte Carlo paths are
hypothetical. Warning hindcasts predict first Severe onset in 1/3/7 days
from eligible non-Severe end-of-day origins; the reported outcome was
observed later and is included *only* for retrospective evaluation.
Neither historical snapshots nor hindcasts imply current-day live alerts.
Missing files, stations, and dates are not evidence of zero risk.

To validate the adapter and HTTP endpoints, in addition to earlier unit tests:

```bash
python -m unittest discover -s tests -v
python -m py_compile backend/*.py streamlit_app.py
```

The suite uses synthetic CSVs and mocks Ollama; it does not claim to validate
scientific performance against your private source data, nor to exercise a
real browser/Streamlit session.


## Development and test environments

Install the application dependencies and HTTP test client through the separate
[test requirements](requirements-test.txt):

```powershell
python -m pip install -r requirements-test.txt
python -m unittest discover -s tests -v
python -m py_compile backend/*.py streamlit_app.py
```

The application itself only needs `requirements.txt`; `httpx` is used by
FastAPI/Starlette's `TestClient` in the integration tests. The direct runtime
`numpy` dependency is declared explicitly. CI runs the test dependency set
on Python 3.11, while development may use newer interpreters.

On Windows without symlink privileges, the test that creates a **real**
symlink is skipped (Developer Mode or elevated privileges enable it). A
separate mocked-resolution regression test always exercises the path-escape
rejection code without requiring symlink creation. A mocked check does not
replace the Linux CI real-symlink test.

Some newer Starlette/HTTP-client combinations may show deprecation notices.
Treat those as dependency-compatibility warnings to investigate before any
library migration, not as a reason to bypass the integration tests.


## Real `trustworthy_outputs` integration validation

The research browser now works **without uploading a separate sensor dataset**.
Start FastAPI with `BAY_RESEARCH_OUTPUT_DIR` set to the locally generated
`trustworthy_outputs` directory, then run Streamlit. The **Research outputs**
screen can browse results and ask Ollama questions using research-only mode.

From the `ollama-bay-example` repository on Windows PowerShell, point the
API to the **actual generated output directory** of the other repository:

```powershell
python -m pip install -r requirements-test.txt
$env:BAY_RESEARCH_OUTPUT_DIR = "C:\\path\\to\\multinode-bay-imputation\\trustworthy_outputs"
uvicorn backend.main:app --reload
```

From another PowerShell terminal, run the independent source-versus-adapter
validator. The `--api-url` option compares live HTTP responses with the
original output CSV rows, counts and SHA-256 hashes. It does **not** contact
Ollama or regenerate models:

```powershell
python -m scripts.validate_research_outputs --root "C:\\path\\to\\multinode-bay-imputation\\trustworthy_outputs" --api-url http://127.0.0.1:8000 --report validation_report.local.json
```

To use only local files when the API is offline, omit `--api-url`.
The validator reports available/missing supported outputs, checks upstream
observed-only provenance, tests station/model pairing and monotonic warning
horizons, verifies metadata-linked input hashes **where source files exist**,
and compares the actual CSV records to both the backend adapter and optional
running FastAPI endpoints. The command returns a nonzero exit code for missing
all supported outputs, invalid input, mismatched metadata/hashes, and API
disagreement. A pass with unavailable input hashes is labeled
`pass_with_unverified_lineage`, not a fully established scientific lineage.
Never commit a source-specific local validation report or private exports.

The upstream results are generated separately in `multinode-bay-imputation`:

```powershell
# Run these from the *multinode-bay-imputation* repository root.
python -m trustworthy.quality
python -m trustworthy.regimes
python -m trustworthy.episode_dynamics
python -m trustworthy.episode_transitions --regimes trustworthy_outputs/onset/regime_days.csv --out-dir trustworthy_outputs/episode_dynamics
python -m trustworthy.episode_survival
python -m trustworthy.environmental_gam
python -m trustworthy.transition_warning
python -m trustworthy.warning_dashboard
```

These commands assume upstream requirements and observed-only inputs are
available; consult the upstream phase documents for exact options and ordering.
Do not replace missing observed-only source inputs with GNN reconstructions.

Finally, to browse the results:

```powershell
streamlit run streamlit_app.py
```

Open the **Research outputs** screen, query a historical station/date/model,
and use the separate research-only chat input. This is a usability check;
neither a successful validator nor an Ollama answer is a substitute for
independent scientific calibration. If a browser or Ollama server is not
available, note that those stages remain untested.


## Research chat performance and Phase 4 warning evaluation

The research-only agent now uses a **shorter, specialized system prompt** instead
of sending the general CSV/pandas/FCM/chart prompt to Ollama on every request.
The runtime defaults are conservative and configurable in the FastAPI process:

```powershell
$env:OLLAMA_RESEARCH_NUM_CTX = "8192"
$env:OLLAMA_RESEARCH_NUM_PREDICT = "1024"
$env:OLLAMA_RESEARCH_TOOL_ROUNDS = "4"
```

These settings affect `research_only=true` chat, **not** regular uploaded-data
analysis. Smaller budgets may reduce latency but can limit detailed multi-artifact
responses; adjust them based on measured local quality and speed.

For research queries the backend caches up to 12 parsed, allowlisted CSV files
by resolved pathname, byte size and modification time, avoiding repeated
SHA-256 work and pandas parsing on repeated lookups. Changing an export's size
or modification time invalidates its cache entry. As before, the tool does not
allow arbitrary paths, interpolation, retraining, or access to raw measurements.
The full API table view remains capped at 60 rows. When all rows fit the model
context they are now included (rather than silently capping at 12); when they
do not, the tool response explicitly reports `model_context_truncated`.

The new optional read-only Phase 4 exports come from
`trustworthy_outputs/warning_evaluation/` in
`multinode-bay-imputation`. They include held-out climatology and Brier
comparisons, cost-sensitive policy scores and decisions, onset accounting,
episode-level detection and warning clusters, and descriptive detection versus
burden curves. New filters include `cost_ratio`, `policy`, `reference`,
`metric`, `block_scheme` and `series` when present in the selected file.
Existing filters and `/api/research/query` remain compatible. The Streamlit
research browser can inspect these files without a sensor upload. Missing Phase
4 files are reported as missing, **not** fabricated.

**Interpretation:** A Brier improvement is not automatically a useful alert
policy. Cost ratios are missed event:false warning (2:1, 5:1, 10:1).
Alert burden means alerts per **100 policy-evaluable hindcast issue-days**, not
per all observed station-days. The ranked curve is retrospective and not a
deployable threshold. Bootstrap uncertainty holds chronological thresholds
fixed. No current/live warning, independently validated operational calibration,
or causal claim is made by the app.

### Diagnose local Ollama speed

The chat SSE stream now includes non-sensitive `timing` events with model
round-trip duration, tool duration, and Ollama token/timing counters when
available. Streamlit displays these under **Research agent timings**. The
existing backend still returns the final response in chunks **after** it is
generated; these progress/timing events are not true token-by-token model
streaming.

Run an optional, fixed-prompt benchmark **against your locally running
FastAPI+Ollama**:

```powershell
python -m scripts.benchmark_research_agent --api-url http://127.0.0.1:8000 --repeat 2
```

This runs three research-only questions per repetition, reports wall time,
LLM/tool time, tokens and tool-call count, and never sends the local research
files to an external service. It will not run in CI (which mocks Ollama);
compare the before/after timing on the same hardware/model/settings. The
benchmark records *speed*, not numerical correctness: separately check answers
against the upstream exports with
`python -m scripts.validate_research_outputs --root ".../trustworthy_outputs" --api-url http://127.0.0.1:8000`.

The original scientific pipelines and all large datasets remain upstream;
`BAY_RESEARCH_OUTPUT_DIR` continues to point to their **generated results**.


## Deterministic scientific answers (research-only fast path)

On CPU-only installations, model inference can dominate response time. Research
chat now answers a narrow, high-confidence subset of historical questions by
**looking up the correct upstream aggregate and rendering its exact fields in
Python**, without invoking Ollama at all.

Supported fast paths (no hardcoded scientific values):

- **Episode-level warning-policy performance:** request a 1- or 3-day horizon,
  an explicit 2:1, 5:1 or 10:1 cost ratio, and DO-history or state climatology.
  Uses only `evaluation_episode_summary` for *distinct-onset detection*,
  `det_credited`, `alerts100`, policy-evaluable issue days, and optional lead
  time / fixed-threshold cluster-bootstrap intervals. It **never** substitutes
  `evaluation_detection_burden` (descriptive ranking) or individual
  `evaluation_episode_detection` rows for the pooled policy summary.
- **Paired Brier comparison:** request one horizon (1/3/7 days) and explicitly
  identify both models, e.g. *7-day Markov versus state climatology* or
  *1-day DO-history versus state climatology*. Reads
  `evaluation_brier_scores` plus `evaluation_brier_comparisons`, verifies
  matched-case counts and the sign of the paired difference, and reports the
  source interval without asserting operational superiority.
- **Markov block-bootstrap uncertainty:** request Markov bootstrap schemes
  or uncertainty. Reads all available `markov_summary` metrics and scheme
  intervals, rather than the first arbitrary 12 rows, and makes no live
  alert-policy inference.

Ask from **Research outputs → Ask about the research**, or through the
existing `/api/chat` with `research_only=true`. A programmatic,
zero-Ollama endpoint is also available:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/api/research/answer `
  -Method Post -ContentType "application/json" `
  -Body '{"question":"3-day DO-history detection and alert burden at 5:1"}'
```

The result includes `mode`, `status`, `answer`, typed `facts` and the
exact artifact name, filter values, row count and full SHA-256 for each source.
A missing, duplicated, or inconsistent result returns **unavailable**; it is
not silently replaced by a guessed model answer. An unsupported or ambiguous
question returns `mode=agent_required` from this endpoint. The ordinary
research-only chat falls back to Ollama for such questions.

In SSE chat responses, `grounding.route=deterministic` distinguishes
source-rendered answers from `grounding.route=ollama`, whose synthesized
numeric/interpretive claims are **not independently verified**. A limited
safety guard blocks some obvious unsupported operational-deployment claims
in the fallback model prose. It is *not* a general numerical fact-checker
or proof against hallucinations. Direct answers are verified **against the
configured output CSV bytes**, not freshly recalculated from raw observations.
Continue using `validate_research_outputs.py` to audit upstream lineage.

Example historically expected answers (from the previously validated local
export; **not coded into the app**): 1-day DO-history at 5:1 ≈54% distinct
onset detection, ≈15 alert issue-days per 100; 3-day at 5:1 ≈79% detection
and ≈35 alert issue-days per 100. The denominator is always **policy-evaluable
hindcast issue-days**, not all station-days, and the 3-day ≈15 warning
*clusters* per 100 must not be substituted for alert *days*.

The fast path is deliberately strict. Asking for a station-specific pooled
policy statistic, an unspecified cost ratio, unsupported model pairing, or
a conceptual research question does not trigger an unsupported shortcut.
Any 7-day cost-sensitive policy request returns unavailable (only 1/3-day
policies were evaluated), not an invented number.

### Regressions and practical performance

```powershell
python -m unittest discover -s tests -v
python -m py_compile backend/*.py streamlit_app.py
python -m scripts.benchmark_research_agent --api-url http://127.0.0.1:8000 --repeat 2
```

The first three benchmark questions now exercise the **direct, source-grounded
route** and should show zero LLM rounds when the matching outputs exist.
This avoids CPU inference for those queries; it does **not** speed up
open-ended Ollama generation. Synthetic CI checks routing, the two previously
failed episode-policy questions, source hashes, missing/duplicate rows,
Markov schemes, Brier comparison signs, SSE grounding, and fallback safety.
Real-data validation and human review of complex narrative answers remain
separate.
