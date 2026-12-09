# Customer Churn Prediction with Explainable Insights

> Predict which telco customers will churn next cycle, explain *why*, and recommend retention actions — exposed as a FastAPI inference service and a Streamlit ops dashboard.

[![CI](https://github.com/MeetLunagariya/churn-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/MeetLunagariya/churn-prediction/actions)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Use the bundled model to [score a sample customer](#quickstart). See the [model card](reports/model_card.md) for evaluation results and the [deployment guide](docs/deployment.md) to run the dashboard.

## Why this project

Retention teams need two things: an accurate signal of who is about to churn, and a *reason* they can act on. This project ships both, with the rigor expected of a production model: calibrated probabilities, a business-cost-aware decision threshold, slice-level evaluation, and drift monitoring.

## Results

Both models trained on a 70/15/15 stratified split (seed 42), 4,929
training rows. 95% CIs from 1,000-sample bootstrap on the test set.

| Model | ROC-AUC (test) | PR-AUC (test) | Brier | ECE |
|---|---|---|---|---|
| LR baseline (`v0.1.0`) | 0.847 | 0.638 | 0.137 | 0.026 |
| **HGB tuned + calibrated (`v0.2.0`)** | **0.853** [0.831, 0.876] | 0.641 [0.584, 0.696] | **0.134** [0.122, 0.146] | **0.018** |

### Cost-weighted decision (`v0.3.0`)

Under an illustrative cost matrix (`S=$500` revenue per save, `R=$50`
retention offer — see [ADR 0003](docs/decisions/0003-cost-matrix.md)):

| Threshold | Predicted positives | Expected utility | vs. naive |
|---|---|---|---|
| **0.120 (optimal)** | larger cohort | **$100,500** | **+49.9%** |
| 0.500 (naive) | smaller cohort | $67,050 | — |

Sensitivity: thresholds in [0.03, 0.15] are all within 5% of the
optimum, so the operating point is not fragile.

### Slice analysis

Weakest slice on test: **`Contract = One year`** (n=224, ROC-AUC 0.718
— 14 points below the 0.853 global). Strongest: `Contract = Two year`
(0.882) and `InternetService = No` (0.909). Full table in
[reports/model_card.md](reports/model_card.md).

### Explainability

SHAP global ranking (top 5 by mean |SHAP|): `Contract_Month-to-month`,
`charge_ratio` (engineered), `OnlineSecurity_No`, `TechSupport_No`,
`Contract_Two year`. Per-customer waterfalls in
[reports/figures/](reports/figures/).

- HGB picks up +0.6 ROC-AUC and a 30% reduction in ECE versus the
  baseline on test; the bulk of the lift comes from engineered features
  + Optuna tuning. Calibration buys lower Brier and ECE at a tiny
  PR-AUC cost. Best params:
  `learning_rate=0.032, max_iter=200, max_leaf_nodes=88, max_depth=3,
  min_samples_leaf=54, l2_regularization=0.017`.
- scikit-learn's `HistGradientBoostingClassifier` is used in place of
  LightGBM/XGBoost — see [ADR 0002](docs/decisions/0002-hgb-over-lightgbm.md).

Reproduce:

```bash
make data
make train                                                       # LR baseline
uv run python scripts/train.py --config configs/train_hgb.yaml   # tuned HGB
uv run python notebooks/03_model_diagnostics.py                  # threshold, slices, SHAP, drift
```

Full breakdown: [reports/model_card.md](reports/model_card.md).

## Serving (`v1.0.0`)

### Architecture

```
┌──────────────────┐   /predict      ┌────────────────────┐
│ Streamlit (8501) │ ──────────────▶ │  FastAPI (8000)    │
│  customer lookup │ ◀────────────── │  + Prometheus      │
│  what-if         │   /explain      │  + structlog       │
│  about           │                  └────────┬───────────┘
└──────────────────┘                           │
                                               ▼
                                       ┌───────────────┐
                                       │ ChurnPredictor│
                                       │ joblib model  │
                                       │ + SHAP        │
                                       └───────────────┘
```

### API endpoints

| Method | Path | Purpose |
|---|---|---|
| GET  | `/health` | Liveness + model-loaded check |
| GET  | `/metrics` | Prometheus counters and latency histograms |
| GET  | `/model/info` | Version, decision threshold, training metrics |
| POST | `/predict` | Single customer → probability + class + recommended action |
| POST | `/predict/batch` | Up to 1000 customers in one call |
| POST | `/explain?top_k=5` | Per-customer SHAP top-N contributions |

Pydantic v2 schemas reject malformed inputs with 422 at the request boundary.
Structured JSON logs via structlog include request IDs and latency.

## Approach

1. **Data contract** with [pandera](https://pandera.readthedocs.io/); deterministic stratified splits.
2. **Baseline and production models.** Compare logistic regression with scikit-learn’s histogram-based gradient boosting classifier. See [the model selection decision](docs/decisions/0002-hgb-over-lightgbm.md).
3. **Calibration** with isotonic regression; ECE reported pre/post.
4. **Decision threshold** chosen to maximize expected utility under an explicit cost matrix.
5. **Explainability** via SHAP — global feature impact and per-customer waterfalls.
6. **Drift monitoring** with [Evidently](https://www.evidentlyai.com/) on a simulated temporal split.
7. **Serving** via FastAPI; **demo** via Streamlit; both containerized.

## Quickstart

With Git and uv installed, start the API from the repository root. It loads the checked-in model and metadata.

```bash
git clone https://github.com/MeetLunagariya/churn-prediction.git
cd churn-prediction
uv run --locked uvicorn churn.serving.api:app --port 8000
```

In a second terminal in the same directory, score the example customer and request the three features with the largest contributions to the model score.

```bash
curl --fail --silent --show-error -H 'Content-Type: application/json' \
  --data-binary @tests/fixtures/sample_customer.json http://localhost:8000/predict
curl --fail --silent --show-error -H 'Content-Type: application/json' \
  --data-binary @tests/fixtures/sample_customer.json 'http://localhost:8000/explain?top_k=3'
```

Both responses identify customer `demo-001`. The prediction includes the estimated churn probability and decision threshold. The explanation ranks features by the magnitude of their SHAP contributions.

### Evaluate a retention policy with your own predictions

The Python package also exposes the cost calculation independently of the fitted model. In the project environment, pass observed churn labels and probabilities from your own validation set. For these two illustrative customers, a threshold of 0.2 selects the first customer. Under the example's assumed $500 saving and $50 offer cost, the estimated utility is $450.

```python
from churn.models.threshold import expected_utility

utility = expected_utility(
    [1, 0], [0.30, 0.05], threshold=0.2, savings_per_save=500, retention_cost=50
)
assert utility == 450
```

## Contributing

Install the development tools and run the API contract tests against the bundled model.

```bash
make install
uv run --locked --extra dev pytest tests/test_api.py
```

For work on training or data loading, run `make data` to fetch and verify the dataset, then `make test`. To report an integration problem, include a synthetic example input, the command you ran, and the result you expected. If your project uses the API, a link to the integration helps maintainers understand which behavior you rely on. [Project issues](https://github.com/MeetLunagariya/churn-prediction/issues)

## Notebooks

The EDA is authored as a jupytext-paired script: edit
[`notebooks/01_eda.py`](notebooks/01_eda.py), regenerate the .ipynb with
`uv run jupytext --to ipynb --execute notebooks/01_eda.py`. The committed
.ipynb is what renders on GitHub.

## Project structure

```
src/churn/        # importable package
  data/           # loaders, schemas, splits
  features/       # feature engineering
  models/         # training, evaluation, calibration, thresholding
  explain/        # SHAP wrappers
  monitoring/     # drift reports
  serving/        # FastAPI app
app/              # Streamlit dashboard
scripts/          # CLI entrypoints
tests/            # pytest suite
notebooks/        # exploration & diagnostics
reports/          # figures, model card, drift report
docs/             # architecture, ADRs
configs/          # YAML configs (data, train, serve)
```

## Reproducibility

- Single seed (`42`) threaded through splits, CV, and model init.
- All experiments tracked in MLflow (`mlruns/`, gitignored).
- Lockfile (`uv.lock`) committed.
- Dataset SHA-256 checked on download.
- Docker image pinned by digest in `docker-compose.yml`.

## Limitations

- Dataset is a single snapshot; "drift" is simulated, not observed.
- Cost matrix in the model card is illustrative; production deployment requires retention-team-validated costs.
- No causal inference — predictions are correlational; uplift modeling is listed as future work.

## License

[MIT](LICENSE)
