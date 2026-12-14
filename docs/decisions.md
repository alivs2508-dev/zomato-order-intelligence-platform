# Architecture and Risk Decisions

## Decision records

### DR-001 — Reuse the training feature function
- **Context:** Independently reimplementing features in the API risks training-serving skew.
- **Decision:** Both saved pipelines retain `build_features` as their first step, including the frozen restaurant-frequency mapping.
- **Consequence:** Offline and API predictions can be compared exactly; serving depends on the same source module and restaurant metadata file.

### DR-002 — Use the saved cancellation threshold
- **Context:** The positive cancellation class is rare and false negatives cost more than false positives.
- **Decision:** Load threshold 0.10 from `models/cancel_threshold.json`; use the score for support prioritisation only.
- **Consequence:** Recall is prioritised, but precision remains modest and human capacity must be managed.

### DR-003 — Keep prediction logs data-minimal
- **Context:** Request bodies contain quasi-identifiers and may contain sensitive customer details.
- **Decision:** Log timestamp, model version, endpoint, numeric prediction, confidence and latency only; never log request bodies, IDs, keys or personal data.
- **Consequence:** Operational observability is retained while direct identifiers are not copied into logs; incident debugging may need aggregate traces.

### DR-004 — Local deterministic support fallback
- **Context:** The workspace cannot download model weights or hosted vector services.
- **Decision:** Use the Part D documented TF-IDF and deterministic policy-text fallback, with a refusal when similarity is low.
- **Consequence:** Offline reproducibility is available, but answer fluency and semantic retrieval are below a generative model and dense sentence encoder.

## Risk register

| Risk | Likelihood | Impact | Mitigation | Owner |
|---|---|---|---|---|
| ETA drift after weather or distance shift | Medium | High | PSI/KS monitoring; retrain and revalidate | ML engineering |
| Unequal cancellation flags by city | Medium | High | Review group metrics, calibration and human override | Responsible AI lead |
| False-positive cancellation alerts | High | Medium | Message first; reserve calls for highest band | Operations |
| Prompt injection or unsupported policy answer | Medium | High | Input guard, similarity refusal, grounded corpus and output sanitisation | Support platform |
| Sensitive data in logs | Low | High | Allow-listed structured fields; periodic log audit | Security |
