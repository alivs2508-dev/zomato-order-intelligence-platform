# Zomato Order Intelligence Platform

Synthetic end-to-end ML capstone. The data is fictional and generated locally by `data/generate_data.py` with seed 2026.

## Part A — reproduce

From the repository root:

```bash
pip install -r requirements.txt
python data/generate_data.py
PYTHONPATH=. python scripts/partA_clean_and_audit.py
```

The generator writes six CSV files (`restaurants.csv`, `customers.csv`, `orders.csv`, `anomaly_truth.csv`, `interactions.csv`, `tickets.csv`) and two JSON files (`help_center.json`, `golden_set.json`). `orders.csv` is deliberately dirty; do not edit it manually.

## Data dictionary

| File | Columns and meaning |
|---|---|
| `orders.csv` (raw, deliberately dirty) | `order_id` identifier; `customer_id` joins to customers; `restaurant_id` joins to restaurants; `order_ts` order time in two text formats; `city` city with case, whitespace and spelling variants; `items` item count; `order_value_inr` basket value in INR; `distance_km` restaurant-to-customer distance; `prep_time_min` kitchen preparation time; `rider_load` orders already assigned to rider; `weather` weather category or text `NA`; `payment_mode` payment method; `promo_used` promotion indicator; `delivery_time_min` ETA target; `cancelled` cancellation target; `refund_issued` post-outcome field. |
| `restaurants.csv` | `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, `price_tier` (1–3). |
| `customers.csv` | `customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`. |
| `anomaly_truth.csv` | `order_id` values for the 120 injected abnormal baskets; use only to score anomaly detectors. |
| `interactions.csv` | Separate rating panel: `user_id`, `restaurant_id`, `rating` (1–5); `user_id` is not `customer_id`. |
| `tickets.csv` | `ticket_id`, ticket `text`, and one of six support `category` labels. |
| `help_center.json` | 18 synthetic policy documents, each with `doc_id` and `text`. |
| `golden_set.json` | 16 retrieval questions and their expected `doc_id`. |

## Notes

Use Python 3.11 or 3.12. Every experiment should fix its random seed to 42; the supplied generator retains seed 2026. The project is educational and contains no real Zomato data or policy.

## Part A data dictionary and generated files

### `orders.csv` data dictionary

| Column | Meaning |
|---|---|
| `order_id` | Unique identifier for an order (raw file includes exact duplicate rows). |
| `customer_id` | Customer key; joins to `customers.csv`. |
| `restaurant_id` | Restaurant key; joins to `restaurants.csv`. |
| `order_ts` | Order timestamp; supplied in two text formats. |
| `city` | Order city. |
| `items` | Number of items in the basket. |
| `order_value_inr` | Basket value in INR; raw values may be INR-prefixed text. |
| `distance_km` | Delivery distance in kilometres. |
| `prep_time_min` | Restaurant preparation time in minutes. |
| `rider_load` | Rider workload indicator/count. |
| `weather` | Weather category at order time. |
| `payment_mode` | Payment method used. |
| `promo_used` | Whether a promotion was used (binary). |
| `delivery_time_min` | Observed delivery duration in minutes. |
| `cancelled` | Whether the order was cancelled (binary target for Part B). |
| `refund_issued` | Whether a refund was issued (binary). |

### Other generated files

- `restaurants.csv`: restaurant attributes (cuisine, rating, average preparation time and price tier).
- `customers.csv`: customer-level city and behavioural aggregates.
- `anomaly_truth.csv`: ground-truth labels for injected abnormal baskets.
- `interactions.csv`: customer–restaurant interaction/rating events for recommendation work.
- `tickets.csv`: synthetic customer-support tickets for Part D.
- `help_center.json`: synthetic policy/help-centre knowledge documents for retrieval.
- `golden_set.json`: evaluation questions and expected evidence for the support assistant.
- `train.csv`, `test.csv`: cleaned, stratified Part A split with missing values retained and outlier flags added.
- `train_imputed.csv`, `test_imputed.csv`: split files after training-only median/mode imputation.

### Reproduce Part A

```bash
python data/generate_data.py
PYTHONPATH=. python scripts/partA_clean_and_audit.py
```

Full results: `reports/partA_data_audit.md`.


## Part B — predictive modelling reproduction

Run these commands from the repository root, in order, after installing `requirements.txt` and generating/cleaning the Part A data:

```bash
PYTHONPATH=. python scripts/partB_eta.py
PYTHONPATH=. python scripts/partB_cancel.py
PYTHONPATH=. python scripts/partB_neural.py
```

- `partB_eta.py` writes `reports/partB_eta_model.md`, `experiments/experiment_log.csv`, and `models/eta_pipeline.joblib`.
- `partB_cancel.py` writes `reports/partB_cancel_risk.md`, `models/cancel_pipeline.joblib`, and `models/cancel_threshold.json`.
- `partB_neural.py` writes `reports/partB_neural_challenger.md` and `models/cancel_mlp.pt`.
- All three scripts use the fixed Part A `train.csv` and `test.csv` split. Validation/CV drives model and threshold selection; test results are reporting-only. Model artifacts use Python pickle/joblib or PyTorch serialization and must never be loaded from untrusted sources.

## Part B files

- `src/features.py`: shared training-count-aware feature engineering and preprocessing definitions.
- `scripts/partB_eta.py`: ETA regression, cross-validation, tuning, residual analysis and artifact creation.
- `scripts/partB_cancel.py`: cancellation-risk cross-validation, SMOTE-in-fold, cost thresholding, decision-tree analysis and SHAP.
- `scripts/partB_neural.py`: PyTorch challenger, validation early stopping and checkpoint verification.
- `reports/partB_eta_model.md`, `reports/partB_cancel_risk.md`, `reports/partB_neural_challenger.md`: stage reports and computed metrics.


## Part C — customer intelligence reproduction

Run from the repository root after Part A has generated `train.csv`, `test.csv`, `customers.csv`, `interactions.csv` and `anomaly_truth.csv`:

```bash
PYTHONPATH=. python scripts/partC_customer_intelligence.py
```

The script writes `reports/partC_customer_intelligence.md`, K-Means and anomaly metric tables under `experiments/`, segment profiles, and `models/partC_recommendations.json`. It uses seed 42, calculates the Dunn index directly from pairwise distances, evaluates anomaly detectors against the injected truth labels, and evaluates item-based collaborative filtering on a held-out 20% rating split before refitting on all ratings for the requested recommendation lists.

## Part D — support assistant reproduction

Run from the repository root after Part A has generated `tickets.csv`, `help_center.json` and `golden_set.json`:

```bash
PYTHONPATH=. python scripts/partD_build_index.py
PYTHONPATH=. python scripts/partD_support_assistant.py
```

The first command rebuilds the persisted retrieval index and demonstrates the refund-category metadata filter. The second evaluates ticket triage on the fixed 100-ticket sample, checks text-disjoint few-shot examples, compares dense TF-IDF cosine, BM25, reciprocal-rank-fusion hybrid and the cross-encoder fallback, sweeps the similarity refusal threshold, runs input/output guard tests and writes `reports/partD_support_assistant.md`.

**Free-path choices and limitations:** this runtime had no network access and did not have `transformers`, `sentence-transformers` or ChromaDB installed. Ticket triage, RAG answer generation and the judge therefore use deterministic, importable stubs; retrieval uses same-vectorizer, L2-normalised TF-IDF query/document vectors as the explicitly documented embedding fallback; the cross-encoder row equals hybrid as allowed by the brief. `scripts/partD_build_index.py` uses a persisted Chroma cosine collection with category metadata when ChromaDB is installed; otherwise it writes the local persisted TF-IDF fallback and prints the equivalent category-filtered result. Install the pinned project requirements and make the chosen free model packages available locally to replace these fallbacks. The assistant functions are importable from `app/` and safety checks from `guardrails/`.


## Part E — API, MLOps and Responsible AI reproduction

Run these from the repository root after installing the pinned requirements and completing Parts A–D:

```bash
PYTHONPATH=. python tests/api_checks.py
PYTHONPATH=. python mlops/pipeline_gates.py
PYTHONPATH=. python mlops/pipeline_gates.py --force-fail
PYTHONPATH=. python mlops/drift.py
PYTHONPATH=. python scripts/partE_responsible_ai.py
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

- `app/main.py` serves ETA, cancellation risk, support answers and health/model information. Both prediction pipelines load once at startup and retain the Part B `build_features` transformer as their first step.
- `tests/api_checks.py` checks all endpoints, Pydantic validation, injection refusal, five-row API/offline parity and 200 simulated prediction requests.
- `mlops/pipeline_gates.py` implements data, model and output release gates; `--force-fail` deliberately trips the constant-feature check.
- `mlops/monitoring.py` maintains prediction/error counters, the rolling cancellation-flag gauge and latency distribution. `mlops/drift.py` writes train/test and shifted-test KS/PSI tables.
- `scripts/partE_responsible_ai.py` writes city fairness, privacy inventory and human-oversight band tables under `experiments/`.
- `reports/partE_serving_and_responsible_ai.md` and `docs/verification_log.md` contain results. Model cards and decision records are in `docs/`.

**Free-path and environment notes:** the API and release gates run locally with saved Part B artifacts. The Part D fallback is retained as described in its section. Docker was not installed in the build environment, so Docker build/run evidence remains to be collected on a Docker-enabled machine. This workspace does not contain a Git repository; the required real `main` branch history (12 meaningful commits over 8 calendar days) must be established in the submission repository and must not be fabricated by backdating commits.

### Part E command outcomes

- `PYTHONPATH=. python tests/api_checks.py` — prints API route checks, five-row offline/API parity, HTTP 422 validation, injection refusal, 200-request P50/P95/P99 latency and monitoring counters.
- `PYTHONPATH=. python mlops/pipeline_gates.py` — prints `PASS data/model/output release gates` and the ETA/cancellation metrics; exits 0.
- `PYTHONPATH=. python mlops/pipeline_gates.py --force-fail` — prints `FAIL ...` and `constant feature detected`; exits 1 by design.
- `PYTHONPATH=. python mlops/drift.py` — prints the train/test and train/shifted-test KS/PSI tables and writes both CSV reports.
- `PYTHONPATH=. python scripts/partE_responsible_ai.py` — prints the five-city fairness table, fairness gaps, oversight bands and privacy inventory count.
- `uvicorn app.main:app --host 0.0.0.0 --port 8000` — starts the API at port 8000; `GET /health` returns `{"status":"ok"}`.
