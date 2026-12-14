# Verification Log — Part E

## API checks
Command: `PYTHONPATH=. python tests/api_checks.py`

```text
API checks: root/health/info passed; ETA and cancel-risk valid requests passed
Five-row offline parity: max ETA abs diff=0; max cancel abs diff=0
Validation: invalid items=0 returned HTTP 422; injection refused=True
200 simulated requests: P50=9.124 ms, P95=12.353 ms, P99=15.636 ms
Monitoring: {"cancel_flag_share_last_100": 0.4, "latency_ms": {"p50": 7.7815509998799826, "p95": 10.967389649977122, "p99": 15.625364989682565}, "total_errors": 1, "total_predictions": 210}
```

## Release gate pass
Command: `PYTHONPATH=. python mlops/pipeline_gates.py`

```text
PASS data/model/output release gates
features=34; ETA RMSE=4.9098; baseline=14.7496; cancel PR-AUC=0.3372; positive_rate=0.0656
exit status: 0
```

## Deliberately failing release gate
Command: `PYTHONPATH=. python mlops/pipeline_gates.py --force-fail`

```text
FAIL data/model/output release gates
features=34; ETA RMSE=4.9098; baseline=14.7496; cancel PR-AUC=0.3372; positive_rate=0.0656
REASON: data gate: constant feature detected
exit status: 1
```

## Docker
Docker CLI is unavailable in this environment, so image build, container run and container `/health` could not be executed. Commands for a Docker-enabled machine are in `reports/partE_serving_and_responsible_ai.md`.

## Twenty sample structured prediction-log records
The records contain timestamp, model version, endpoint, numeric prediction, confidence and latency only; no raw request bodies or customer identifiers.

```jsonl
{"timestamp": "2026-12-12T15:29:30.426444+00:00", "model_version": "zomato-order-intelligence-1.0", "endpoint": "/predict/eta", "prediction": 49.53026523590553, "confidence": 0.16921046397509223, "latency_ms": 7.143}
{"timestamp": "2026-12-12T15:29:30.435000+00:00", "model_version": "zomato-order-intelligence-1.0", "endpoint": "/predict/cancel-risk", "prediction": 0.2109215978273255, "confidence": 0.7890784021726744, "latency_ms": 7.134}
{"timestamp": "2026-12-12T15:29:30.443426+00:00", "model_version": "zomato-order-intelligence-1.0", "endpoint": "/predict/eta", "prediction": 58.714900321614074, "confidence": 0.16921046397509223, "latency_ms": 7.304}
{"timestamp": "2026-12-12T15:29:30.452482+00:00", "model_version": "zomato-order-intelligence-1.0", "endpoint": "/predict/cancel-risk", "prediction": 0.007234253357329583, "confidence": 0.9927657466426704, "latency_ms": 7.908}
{"timestamp": "2026-12-12T15:29:30.460913+00:00", "model_version": "zomato-order-intelligence-1.0", "endpoint": "/predict/eta", "prediction": 58.48877781928241, "confidence": 0.16921046397509223, "latency_ms": 7.168}
{"timestamp": "2026-12-12T15:29:30.469083+00:00", "model_version": "zomato-order-intelligence-1.0", "endpoint": "/predict/cancel-risk", "prediction": 0.019776876683940632, "confidence": 0.9802231233160593, "latency_ms": 7.041}
{"timestamp": "2026-12-12T15:29:30.477368+00:00", "model_version": "zomato-order-intelligence-1.0", "endpoint": "/predict/eta", "prediction": 56.70409819383626, "confidence": 0.16921046397509223, "latency_ms": 7.012}
{"timestamp": "2026-12-12T15:29:30.486821+00:00", "model_version": "zomato-order-intelligence-1.0", "endpoint": "/predict/cancel-risk", "prediction": 0.011080244440964174, "confidence": 0.9889197555590358, "latency_ms": 7.605}
{"timestamp": "2026-12-12T15:29:30.495483+00:00", "model_version": "zomato-order-intelligence-1.0", "endpoint": "/predict/eta", "prediction": 35.32306458897955, "confidence": 0.16921046397509223, "latency_ms": 7.119}
{"timestamp": "2026-12-12T15:29:30.504237+00:00", "model_version": "zomato-order-intelligence-1.0", "endpoint": "/predict/cancel-risk", "prediction": 0.540723248922927, "confidence": 0.540723248922927, "latency_ms": 7.1}
{"timestamp": "2026-12-12T15:29:30.512643+00:00", "model_version": "zomato-order-intelligence-1.0", "endpoint": "/predict/eta", "prediction": 49.53026523590553, "confidence": 0.16921046397509223, "latency_ms": 7.139}
{"timestamp": "2026-12-12T15:29:30.521480+00:00", "model_version": "zomato-order-intelligence-1.0", "endpoint": "/predict/cancel-risk", "prediction": 0.2109215978273255, "confidence": 0.7890784021726744, "latency_ms": 7.327}
{"timestamp": "2026-12-12T15:29:30.530299+00:00", "model_version": "zomato-order-intelligence-1.0", "endpoint": "/predict/eta", "prediction": 58.714900321614074, "confidence": 0.16921046397509223, "latency_ms": 7.437}
{"timestamp": "2026-12-12T15:29:30.539399+00:00", "model_version": "zomato-order-intelligence-1.0", "endpoint": "/predict/cancel-risk", "prediction": 0.007234253357329583, "confidence": 0.9927657466426704, "latency_ms": 7.804}
{"timestamp": "2026-12-12T15:29:30.548196+00:00", "model_version": "zomato-order-intelligence-1.0", "endpoint": "/predict/eta", "prediction": 58.48877781928241, "confidence": 0.16921046397509223, "latency_ms": 7.613}
{"timestamp": "2026-12-12T15:29:30.556470+00:00", "model_version": "zomato-order-intelligence-1.0", "endpoint": "/predict/cancel-risk", "prediction": 0.019776876683940632, "confidence": 0.9802231233160593, "latency_ms": 7.076}
{"timestamp": "2026-12-12T15:29:30.565101+00:00", "model_version": "zomato-order-intelligence-1.0", "endpoint": "/predict/eta", "prediction": 56.70409819383626, "confidence": 0.16921046397509223, "latency_ms": 7.158}
{"timestamp": "2026-12-12T15:29:30.573532+00:00", "model_version": "zomato-order-intelligence-1.0", "endpoint": "/predict/cancel-risk", "prediction": 0.011080244440964174, "confidence": 0.9889197555590358, "latency_ms": 7.07}
{"timestamp": "2026-12-12T15:29:30.582398+00:00", "model_version": "zomato-order-intelligence-1.0", "endpoint": "/predict/eta", "prediction": 35.32306458897955, "confidence": 0.16921046397509223, "latency_ms": 7.323}
{"timestamp": "2026-12-12T15:29:30.591155+00:00", "model_version": "zomato-order-intelligence-1.0", "endpoint": "/predict/cancel-risk", "prediction": 0.540723248922927, "confidence": 0.540723248922927, "latency_ms": 7.43}
```
