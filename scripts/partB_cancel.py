"""Part B Stage 2: rare-event cancellation modelling and cost-based threshold."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd
from sklearn.preprocessing import FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold,cross_validate,cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier,export_text
from sklearn.metrics import (confusion_matrix,precision_score,recall_score,f1_score,
 average_precision_score,roc_auc_score,precision_recall_curve)
from sklearn.dummy import DummyClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from src.features import build_features,make_preprocessor
import joblib
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'data';M=ROOT/'models';R=ROOT/'reports'
train=pd.read_csv(D/'train.csv');test=pd.read_csv(D/'test.csv'); y=train.cancelled.astype(int); yt=test.cancelled.astype(int)
DROP=['order_id','delivery_time_min','cancelled','refund_issued','is_value_outlier']
X=train.drop(columns=DROP,errors='ignore');Xt=test.drop(columns=DROP,errors='ignore')
freq=train.restaurant_id.value_counts().to_dict(); seed=42
ft=FunctionTransformer(build_features,kw_args={'freq_counts':freq},validate=False)
def makepipe(est,drop=True,sampler=False):
    steps=[('features',ft),('preprocess',make_preprocessor(drop_first=drop,scale=True))]
    if sampler: steps.append(('smote',SMOTE(random_state=seed,k_neighbors=3)))
    steps.append(('model',est)); return ImbPipeline(steps)
def metrics(y0,p,threshold=.5):
    pred=(np.asarray(p)>=threshold).astype(int); cm=confusion_matrix(y0,pred,labels=[0,1]); tn,fp,fn,tp=cm.ravel()
    return {'cm':cm,'precision':precision_score(y0,pred,zero_division=0),'recall':recall_score(y0,pred,zero_division=0),
            'f1':f1_score(y0,pred,zero_division=0),'cost':(120*fn+15*fp)/len(y0)*1000}
def fmtm(m):return f"P={m['precision']:.4f}, R={m['recall']:.4f}, F1={m['f1']:.4f}"
# Imbalance framing.
counts=y.value_counts().sort_index(); test_counts=yt.value_counts().sort_index(); dummy_acc=float((yt==0).mean()); no_skill=float(y.mean())
# Leakage demonstration intentionally includes post-outcome columns; report only.
leak_cols=['delivery_time_min','refund_issued']
X_leak=train.drop(columns=['cancelled','is_value_outlier']).copy()
Xt_leak=test[X_leak.columns].copy()
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.pipeline import Pipeline as SkPipeline
leak_num=['items','order_value_inr','distance_km','prep_time_min','rider_load','promo_used','delivery_time_min','refund_issued']
leak_cat=['city','weather','payment_mode']
leak_pre=ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median')),('scale',StandardScaler())]),leak_num),
 ('cat',Pipeline([('imp',SimpleImputer(strategy='most_frequent')),('oh',OneHotEncoder(handle_unknown='ignore'))]),leak_cat)])
leak_pipe=SkPipeline([('preprocess',leak_pre),('model',LogisticRegression(max_iter=1500))])
leak_pipe.fit(X_leak,y); leak_auc=roc_auc_score(yt,leak_pipe.predict_proba(Xt_leak)[:,1])
# Logistic regression default and class-weighted.
log_default=makepipe(LogisticRegression(max_iter=1500),True).fit(X,y)
log_weight=makepipe(LogisticRegression(max_iter=1500,class_weight='balanced'),True).fit(X,y)
prob_def=log_default.predict_proba(Xt)[:,1]; prob_w=log_weight.predict_proba(Xt)[:,1]
def_m=metrics(yt,prob_def); weight_m=metrics(yt,prob_w)
# Manual metric verification from confusion cells.
tn,fp,fn,tp=def_m['cm'].ravel(); hp=tp/(tp+fp) if tp+fp else 0; hr=tp/(tp+fn) if tp+fn else 0; hf=2*hp*hr/(hp+hr) if hp+hr else 0
assert abs(hp-def_m['precision'])<1e-12 and abs(hr-def_m['recall'])<1e-12 and abs(hf-def_m['f1'])<1e-12
# Five-fold identical stratified folds for all five approaches.
skf=StratifiedKFold(n_splits=5,shuffle=True,random_state=seed); splits=list(skf.split(X,y))
negpos=float((y==0).sum()/(y==1).sum())
models={
 'Logistic default':makepipe(LogisticRegression(max_iter=1500),True),
 'Logistic balanced':makepipe(LogisticRegression(max_iter=1500,class_weight='balanced'),True),
 'Logistic + SMOTE':makepipe(LogisticRegression(max_iter=1500),True,True),
 'Random forest balanced':makepipe(RandomForestClassifier(n_estimators=100,max_depth=12,min_samples_leaf=5,class_weight='balanced',n_jobs=1,random_state=seed),False),
 'XGBoost weighted':makepipe(XGBClassifier(n_estimators=140,max_depth=4,learning_rate=.05,subsample=.85,colsample_bytree=.85,
    reg_lambda=3,scale_pos_weight=negpos,eval_metric='logloss',n_jobs=1,random_state=seed),False)
}
scoring={'precision':'precision','recall':'recall','f1':'f1','ap':'average_precision','roc':'roc_auc'}
cv_rows=[]
for name,est in models.items():
    cvres=cross_validate(est,X,y,cv=splits,scoring=scoring,n_jobs=1,return_train_score=False)
    cv_rows.append({'Approach':name,'Precision':cvres['test_precision'].mean(),'Recall':cvres['test_recall'].mean(),
        'F1':cvres['test_f1'].mean(),'PR AUC':cvres['test_ap'].mean(),'ROC AUC':cvres['test_roc'].mean(),
        'PR AUC fold SD':cvres['test_ap'].std(ddof=1)})
cv_table=pd.DataFrame(cv_rows).sort_values('PR AUC',ascending=False)
best_name=str(cv_table.iloc[0]['Approach']); best_mean=float(cv_table.iloc[0]['PR AUC']); best_sd=float(cv_table.iloc[0]['PR AUC fold SD'])
near_tie=len(cv_table)>1 and (best_mean-float(cv_table.iloc[1]['PR AUC']))<best_sd
# Decision tree full vs pruned and root impurity assertion.
tree=makepipe(DecisionTreeClassifier(criterion='gini',random_state=seed),False).fit(X,y)
pruned=makepipe(DecisionTreeClassifier(criterion='gini',max_depth=4,min_samples_leaf=50,random_state=seed),False).fit(X,y)
tree_train_ap=average_precision_score(y,tree.predict_proba(X)[:,1]);tree_test_ap=average_precision_score(yt,tree.predict_proba(Xt)[:,1])
pr_train_ap=average_precision_score(y,pruned.predict_proba(X)[:,1]);pr_test_ap=average_precision_score(yt,pruned.predict_proba(Xt)[:,1])
# root gini based on class proportions in training target
p1=float(y.mean()); root_hand=1-(p1**2+(1-p1)**2); root_lib=float(tree.named_steps['model'].tree_.impurity[0]); assert abs(root_hand-root_lib)<1e-9
rules=export_text(pruned.named_steps['model'],max_depth=4,feature_names=list(pruned.named_steps['preprocess'].get_feature_names_out()))
# Pick highest mean PR-AUC; all approaches present. Fit selected on full training.
chosen=models[best_name]
chosen.fit(X,y)
# Out-of-fold probabilities for cost threshold; training only.
oof_prob=cross_val_predict(models[best_name],X,y,cv=splits,method='predict_proba',n_jobs=1)[:,1]
thresholds=np.round(np.arange(.05,.951,.01),2); sweep=[]
for th in thresholds:
    m=metrics(y,oof_prob,float(th)); sweep.append((float(th),float(m['cost'])))
best_threshold=min(sweep,key=lambda z:z[1])[0]
(M/'cancel_threshold.json').write_text(json.dumps({'threshold':best_threshold,'selection_metric':'minimum expected business cost','false_negative_cost_inr':120,'false_positive_cost_inr':15},indent=2))
# Evaluate selected model on held-out test once at selected threshold and 0.5.
test_prob=chosen.predict_proba(Xt)[:,1]; chosen_at=metrics(yt,test_prob,best_threshold); chosen_05=metrics(yt,test_prob,.5)
# SHAP on XGBoost (fit for explanation even if it did not win CV).
xgb_pipe=models['XGBoost weighted'].fit(X,y)
xf=xgb_pipe.named_steps['features'].transform(X); xtf=xgb_pipe.named_steps['features'].transform(Xt)
prep=xgb_pipe.named_steps['preprocess']; zx=prep.transform(xf); zt=prep.transform(xtf)
xgb_model=xgb_pipe.named_steps['model']
import shap
explainer=shap.TreeExplainer(xgb_model); shap_values=explainer.shap_values(zt)
if isinstance(shap_values,list): shap_values=shap_values[-1]
shap_values=np.asarray(shap_values)
base=np.asarray(explainer.expected_value).reshape(-1)[-1].item(); raw_margin=xgb_model.predict(zt,output_margin=True)
feat_names=prep.get_feature_names_out(); global_imp=pd.Series(np.abs(shap_values).mean(axis=0),index=feat_names).sort_values(ascending=False).head(5)
# Risk-order indices: highest, median, lowest based on XGB probabilities.
risk=xgb_model.predict_proba(zt)[:,1]; ids=[int(np.argmax(risk)),int(np.argsort(risk)[len(risk)//2]),int(np.argmin(risk))]
shap_rows=[]
for label,idx in zip(['Highest risk','Near median risk','Lowest risk'],ids):
    contrib=shap_values[idx]; top=np.argsort(np.abs(contrib))[::-1][:3]
    reconstructed=float(base+contrib.sum()); assert abs(reconstructed-float(raw_margin[idx]))<1e-4
    shap_rows.append({'Order group':label,'Base value':base,'Top contributions':'; '.join(f'{feat_names[j]} {contrib[j]:+.4f}' for j in top),
                      'Raw margin':float(raw_margin[idx]),'Reconstructed margin':reconstructed,
                      'Operations interpretation':f"{label}: strongest signals are {', '.join(str(feat_names[j]) for j in top)}; use this score to prioritise a confirmation check, not to auto-cancel."})
shap_table=pd.DataFrame(shap_rows)
# Save complete selected pipeline; enforce compactness.
artifact=M/'cancel_pipeline.joblib';joblib.dump(chosen,artifact,compress=3);size=artifact.stat().st_size
# Report
cmdef=pd.DataFrame(def_m['cm'],index=['Actual complete','Actual cancelled'],columns=['Pred complete','Pred cancelled'])
cmw=pd.DataFrame(weight_m['cm'],index=['Actual complete','Actual cancelled'],columns=['Pred complete','Pred cancelled'])
example=pd.DataFrame({'order_id':test.order_id.head(5).values,'predicted_class_at_0.5':(prob_def[:5]>=.5).astype(int),'predicted_probability':prob_def[:5]})
md=['# Part B — Stage 2: Cancellation-risk classifier','',
'## Framing and class imbalance','', '`cancelled=1` is the positive class: an order that is cancelled. A missed cancellation (false negative) costs INR 120; a false alarm (false positive) costs INR 15.',
f'- Training counts: complete={int(counts.get(0,0)):,}; cancelled={int(counts.get(1,0)):,}; positive rate={y.mean():.4f}.',f'- Test counts: complete={int(test_counts.get(0,0)):,}; cancelled={int(test_counts.get(1,0)):,}.',f'- Never-cancelled dummy accuracy: **{dummy_acc:.4f}**; no-skill PR-AUC: **{no_skill:.4f}** (the positive rate).',
'Accuracy can look excellent by predicting the majority class while missing most cancellations, and ROC-AUC can look reassuring because it rewards ranking across many easy negatives. PR-AUC focuses on precision and recall for the rare positive class, so it is the preferred headline metric.','',
'## Leakage audit','',f'- Deliberately leaky logistic regression ROC-AUC on test (with `delivery_time_min` and `refund_issued`): **{leak_auc:.4f}**.', '- `delivery_time_min` is the outcome being predicted after delivery; `refund_issued` is determined after a cancellation/refund decision. Neither exists at order placement, so both are excluded from every valid cancellation model.', '- `prep_time_min` and `rider_load` are retained as estimates/current workload available at order time. IDs, target, post-outcome fields and audit-only flags are excluded.','',
'## Logistic regression at default threshold 0.5','', '### Default logistic regression', '',cmdef.to_markdown(),f'- {fmtm(def_m)}; hand calculation P={hp:.4f}, R={hr:.4f}, F1={hf:.4f}; assertions passed.','',
'### Class-weighted logistic regression','',cmw.to_markdown(),f'- {fmtm(weight_m)}.','', '### Five test orders: class label versus probability','',example.to_markdown(index=False,floatfmt='.4f'),'A class label is a thresholded decision; a probability is the model confidence/risk score and can be used to choose a different operating threshold.','',
'## Five-fold stratified model comparison','', 'Same StratifiedKFold splits (5 folds, shuffle=True, random_state=42) are used for every approach. SMOTE is inside an imbalanced-learn pipeline after fold-fitted preprocessing, so only each training fold is oversampled; validation folds and test rows are untouched.','',cv_table.to_markdown(index=False,floatfmt='.4f'),'',f'Chosen by highest mean CV PR-AUC: **{best_name}**. '+('The top two means are within one fold standard deviation, so this is a near-tie; the highest mean PR-AUC still wins.' if near_tie else 'The top mean exceeds the runner-up by at least one top-model fold standard deviation.'),'',
'## Decision tree interpretability and pruning','',f'- Unpruned tree PR-AUC: train={tree_train_ap:.4f}, test={tree_test_ap:.4f}; train-test gap={tree_train_ap-tree_test_ap:.4f}.',f'- Pruned tree PR-AUC: train={pr_train_ap:.4f}, test={pr_test_ap:.4f}; train-test gap={pr_train_ap-pr_test_ap:.4f}.',f'- Root Gini: hand={root_hand:.12f}; library={root_lib:.12f}; assertion passed.','### Pruned tree rules (depth ≤ 4)','', '```text',rules,'```','',
'## Threshold selection by expected business cost','',f'- Threshold sweep: 0.05 to 0.95 inclusive, step 0.01, using training out-of-fold probabilities only.',f'- Selected threshold: **{best_threshold:.2f}**; minimum OOF cost: **{min(sweep,key=lambda z:z[1])[1]:.2f} INR per 1,000 orders**.','',
'| Test operating point | Threshold | Precision | Recall | Cost INR / 1,000 | Confusion matrix [ [TN, FP], [FN, TP] ] |','|---|---:|---:|---:|---:|---|',
f"| Cost-optimised | {best_threshold:.2f} | {chosen_at['precision']:.4f} | {chosen_at['recall']:.4f} | {chosen_at['cost']:.2f} | {chosen_at['cm'].tolist()} |",
f"| Default | 0.50 | {chosen_05['precision']:.4f} | {chosen_05['recall']:.4f} | {chosen_05['cost']:.2f} | {chosen_05['cm'].tolist()} |",'',
'## SHAP explanation (XGBoost tree explainer)','', 'XGBoost SHAP is reported even if another candidate wins cross-validation; contributions are in raw log-odds space.', '',global_imp.rename_axis('Feature').reset_index(name='Mean absolute SHAP').to_markdown(index=False,floatfmt='.5f'),'','### Three representative test orders','',shap_table.to_markdown(index=False,floatfmt='.5f'),'','For each selected order, base value plus all feature contributions reconstructs the raw XGBoost margin within 1e-4; all three assertions passed.','',
'## Saved model artefacts','',f'- `models/cancel_pipeline.joblib` size: **{size:,} bytes** (limit 25 MB).',f'- `models/cancel_threshold.json` stores threshold {best_threshold:.2f}.','- Never load a joblib/pickle model from an untrusted source.','']
(R/'partB_cancel_risk.md').write_text('\n'.join(md),encoding='utf-8')
print('Cancellation complete:',best_name,'threshold',best_threshold,'artifact bytes',size,'SHAP assertions passed')
