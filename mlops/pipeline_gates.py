"""Release gates for data, saved models and prediction outputs."""
from pathlib import Path
import sys, json, joblib
import numpy as np, pandas as pd
from sklearn.metrics import mean_squared_error, average_precision_score
ROOT=Path(__file__).resolve().parents[1]

def run_gates(force_fail=False):
    train=pd.read_csv(ROOT/'data/train.csv'); test=pd.read_csv(ROOT/'data/test.csv')
    eta=joblib.load(ROOT/'models/eta_pipeline.joblib'); cancel=joblib.load(ROOT/'models/cancel_pipeline.joblib')
    reasons=[]
    expected=len(eta.named_steps['preprocess'].get_feature_names_out())
    if expected != 34: reasons.append(f'data gate: expected exactly 34 engineered features, found {expected}')
    raw=train.drop(columns=['delivery_time_min'])
    if raw.isna().all().any(): reasons.append('data gate: a raw input column is entirely missing')
    if train.cancelled.nunique()!=2: reasons.append('data gate: cancelled target is not binary')
    share=float(train.cancelled.mean())
    if share<.05: reasons.append(f'data gate: minority share {share:.4f} below configurable 0.05 minimum')
    engineered=eta.named_steps['features'].transform(raw)
    transformed=eta.named_steps['preprocess'].transform(engineered)
    if transformed.shape[1]!=expected: reasons.append('data gate: transformed feature count mismatch')
    dense=transformed.toarray() if hasattr(transformed,'toarray') else np.asarray(transformed)
    if not np.isfinite(dense).all(): reasons.append('data gate: imputed feature matrix still contains missing or infinite values')
    variances=np.asarray(transformed.toarray() if hasattr(transformed,'toarray') else transformed).var(axis=0)
    if force_fail: variances[0]=0
    if np.any(variances<1e-12): reasons.append('data gate: constant feature detected')
    # Models evaluated on their common held-out split.
    xt=test.drop(columns=['delivery_time_min']); y=test.delivery_time_min.to_numpy()
    eta_pred=eta.predict(xt); eta_rmse=float(np.sqrt(mean_squared_error(y,eta_pred)))
    baseline=float(np.sqrt(mean_squared_error(y,np.repeat(train.delivery_time_min.mean(),len(test)))))
    if eta_rmse>0.70*baseline: reasons.append(f'model gate: ETA RMSE {eta_rmse:.4f} is not 30% below baseline {baseline:.4f}')
    xc=test.drop(columns=['order_id','delivery_time_min','cancelled','refund_issued','is_value_outlier'])
    prob=cancel.predict_proba(xc)[:,1]
    pr=average_precision_score(test.cancelled,prob); positive=float(test.cancelled.mean())
    if pr<2*positive: reasons.append(f'model gate: PR-AUC {pr:.4f} below twice positive rate {2*positive:.4f}')
    if not np.isfinite(prob).all(): reasons.append('model gate: predicted probabilities contain NaN or infinity')
    labels=(prob>=float(json.loads((ROOT/'models/cancel_threshold.json').read_text())['threshold'])).astype(int)
    if not set(np.unique(labels)).issubset({0,1}): reasons.append('output gate: cancellation labels outside 0/1')
    if not np.all(eta_pred>0): reasons.append('output gate: ETA predictions are not all positive')
    passed=not reasons
    print(f"{'PASS' if passed else 'FAIL'} data/model/output release gates")
    print(f"features={expected}; ETA RMSE={eta_rmse:.4f}; baseline={baseline:.4f}; cancel PR-AUC={pr:.4f}; positive_rate={positive:.4f}")
    for r in reasons: print('REASON:',r)
    return passed,reasons
if __name__=='__main__':
    ok,_=run_gates('--force-fail' in sys.argv); sys.exit(0 if ok else 1)
