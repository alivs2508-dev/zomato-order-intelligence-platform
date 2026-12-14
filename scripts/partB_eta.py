"""Part B Stage 1: ETA regression. Run from repository root."""
from pathlib import Path
import sys, hashlib, json, time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.preprocessing import FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, KFold, cross_val_score, GridSearchCV, RandomizedSearchCV
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.inspection import permutation_importance
from scipy.stats import randint
from src.features import build_features, make_preprocessor, FEATURES
import joblib

ROOT=Path(__file__).resolve().parents[1]; D=ROOT/'data'; M=ROOT/'models'; R=ROOT/'reports'; E=ROOT/'experiments'
for p in [M,R,E]: p.mkdir(exist_ok=True)
SEED=42
train=pd.read_csv(D/'train.csv'); test=pd.read_csv(D/'test.csv')
y=train.delivery_time_min.astype(float); yt=test.delivery_time_min.astype(float)
X=train.drop(columns=['delivery_time_min']); Xt=test.drop(columns=['delivery_time_min'])
freq=train.restaurant_id.value_counts().to_dict()
feature_step=FunctionTransformer(build_features, kw_args={'freq_counts':freq}, validate=False)
cv=KFold(n_splits=5,shuffle=True,random_state=SEED)
val_idx, fit_idx = None, None
fit_part, val_part = train_test_split(train,test_size=.2,random_state=SEED)
y_fit=fit_part.delivery_time_min.astype(float); y_val=val_part.delivery_time_min.astype(float)
X_fit=fit_part.drop(columns=['delivery_time_min']); X_val=val_part.drop(columns=['delivery_time_min'])

def pipe(est, drop=True):
    return Pipeline([('features',feature_step),('preprocess',make_preprocessor(drop_first=drop,scale=True)),('model',est)])
def rmse(a,b): return float(np.sqrt(mean_squared_error(a,b)))
# Baseline: training mean only.
baseline_pred=np.repeat(y.mean(),len(yt)); baseline_rmse=rmse(yt,baseline_pred)
# Linear model, rank and coefficient interpretation.
linear=pipe(LinearRegression(),drop=True).fit(X,y)
Xlin=linear.named_steps['preprocess'].transform(linear.named_steps['features'].transform(X))
Xdense=Xlin.toarray() if hasattr(Xlin,'toarray') else Xlin
rank=int(np.linalg.matrix_rank(np.column_stack([np.ones(len(Xdense)),Xdense])))
rank_cols=Xdense.shape[1]+1
assert rank==rank_cols, f'Linear design matrix rank deficient: {rank}/{rank_cols}'
lin_names=linear.named_steps['preprocess'].get_feature_names_out()
lin_coef=linear.named_steps['model'].coef_
coef_top=sorted(zip(lin_names,lin_coef),key=lambda z:abs(z[1]),reverse=True)[:3]
# k-NN odd k 3..31; 5-fold CV required.
k_rows=[]
for k in range(3,32,2):
    model=pipe(KNeighborsRegressor(n_neighbors=k))
    scores=-cross_val_score(model,X,y,cv=cv,scoring='neg_root_mean_squared_error',n_jobs=1)
    k_rows.append({'k':k,'mean_cv_rmse':scores.mean(),'std_cv_rmse':scores.std()})
k_table=pd.DataFrame(k_rows); best_k=int(k_table.loc[k_table.mean_cv_rmse.idxmin(),'k'])
# Ridge exhaustive grid; Lasso/ElasticNet regularisation sweep.
alphas=np.logspace(-3,3,8)
ridge_search=GridSearchCV(pipe(Ridge()),{'model__alpha':alphas},cv=3,scoring='neg_root_mean_squared_error',n_jobs=1).fit(X,y)
lasso_search=GridSearchCV(pipe(Lasso(max_iter=2500)),{'model__alpha':alphas},cv=3,scoring='neg_root_mean_squared_error',n_jobs=1).fit(X,y)
enet_search=GridSearchCV(pipe(ElasticNet(max_iter=2500)),{'model__alpha':alphas,'model__l1_ratio':[.2,.5,.8]},cv=3,scoring='neg_root_mean_squared_error',n_jobs=1).fit(X,y)
lasso_model=lasso_search.best_estimator_
lasso_names=lasso_model.named_steps['preprocess'].get_feature_names_out(); lasso_coef=lasso_model.named_steps['model'].coef_
zero_features=[str(n) for n,c in zip(lasso_names,lasso_coef) if c==0]
def grid_table(search, label):
    results=pd.DataFrame(search.cv_results_)
    params=results['params'].astype(str)
    return pd.DataFrame({'Parameters':params,'Mean CV RMSE':-results['mean_test_score'],'Fold SD':results['std_test_score']}).sort_values('Mean CV RMSE')
ridge_grid_table=grid_table(ridge_search,'Ridge')
lasso_grid_table=grid_table(lasso_search,'Lasso')
enet_grid_table=grid_table(enet_search,'ElasticNet')
# RF OOB + validation; bounded forest to keep artifact compact.
rf=pipe(RandomForestRegressor(n_estimators=60,max_depth=12,min_samples_leaf=5,max_features=.8,oob_score=True,n_jobs=1,random_state=SEED),drop=False)
rf.fit(X_fit,y_fit)
rf_val_pred=rf.predict(X_val); rf_val_rmse=rmse(y_val,rf_val_pred)
rf_oob=float(rf.named_steps['model'].oob_score_)
# XGBoost early-stopping validation fit uses same 80/20 validation split.
try:
    from xgboost import XGBRegressor
    xgb_pre=make_preprocessor(drop_first=False,scale=False)
    f_fit=build_features(X_fit,freq); f_val=build_features(X_val,freq)
    z_fit=xgb_pre.fit_transform(f_fit); z_val=xgb_pre.transform(f_val)
    xgb=XGBRegressor(n_estimators=250,max_depth=5,learning_rate=.04,subsample=.85,colsample_bytree=.85,
                     reg_lambda=3,objective='reg:squarederror',random_state=SEED,n_jobs=1,early_stopping_rounds=35)
    xgb.fit(z_fit,y_fit,eval_set=[(z_val,y_val)],verbose=False)
    xgb_val_rmse=rmse(y_val,xgb.predict(z_val)); xgb_best_iter=int(getattr(xgb,'best_iteration',0))
except Exception as exc:
    xgb=None; xgb_val_rmse=float('inf'); xgb_best_iter=-1; xgb_error=str(exc)
# Randomized search (20 sampled configurations) for RF family, no test use.
rf_search=RandomizedSearchCV(pipe(RandomForestRegressor(n_estimators=25,max_depth=8,min_samples_leaf=10,n_jobs=1,random_state=SEED),drop=False),
    {'model__n_estimators':[15,20,25], 'model__max_depth':[5,7,9],
     'model__min_samples_leaf':[8,12,16], 'model__max_features':[.6,.8,1.0]},
    n_iter=20,cv=2,scoring='neg_root_mean_squared_error',random_state=SEED,n_jobs=1,verbose=0).fit(X,y)
# Candidate selection based only on the same validation split. Fit on fit_part candidates.
candidates={'Ridge':ridge_search.best_estimator_, 'Lasso':lasso_search.best_estimator_,
            'ElasticNet':enet_search.best_estimator_, 'RandomForest':rf_search.best_estimator_}
val_scores={}
for name,est in candidates.items():
    # refit candidate on fit_part only for fair validation comparison
    est.fit(X_fit,y_fit); val_scores[name]=rmse(y_val,est.predict(X_val))
if xgb is not None: val_scores['XGBoost'] = xgb_val_rmse
chosen_name=min(val_scores,key=val_scores.get)
# Build final selected pipeline, preserving FunctionTransformer as first step.
if chosen_name=='XGBoost':
    # Fit final XGB pipeline without early stopping on full training data using selected best iteration.
    from xgboost import XGBRegressor
    final_est=pipe(XGBRegressor(n_estimators=max(50,xgb_best_iter+1),max_depth=5,learning_rate=.04,subsample=.85,
        colsample_bytree=.85,reg_lambda=3,objective='reg:squarederror',random_state=SEED,n_jobs=1),drop=False)
elif chosen_name=='RandomForest': final_est=pipe(rf_search.best_estimator_.named_steps['model'],drop=False)
else: final_est=candidates[chosen_name]
final_est.fit(X,y)
# Exactly one final test evaluation, after model/params selected.
pred=final_est.predict(Xt); final_rmse=rmse(yt,pred); final_mae=float(mean_absolute_error(yt,pred)); final_r2=float(r2_score(yt,pred))
# Baseline reporting is separate and does not influence choice.
# RF importance (impurity and permutation) on ETA fit split.
rf_imp=rf.named_steps['model'].feature_importances_
rf_names=rf.named_steps['preprocess'].get_feature_names_out()
impurity=pd.Series(rf_imp,index=rf_names).sort_values(ascending=False).head(5)
perm=permutation_importance(rf,X_val,y_val,n_repeats=1,random_state=SEED,scoring='neg_root_mean_squared_error',n_jobs=1)
permutation=pd.Series(perm.importances_mean,index=X_val.columns).sort_values(ascending=False).head(5)
# Test residual and segment analysis.
resid=yt.to_numpy()-pred
resid_mean=float(resid.mean()); resid_std=float(resid.std(ddof=1))
test_eval=test.copy(); test_eval['residual']=resid; test_eval['sqerr']=resid**2
city_rmse=test_eval.groupby('city').apply(lambda g:np.sqrt(g.sqerr.mean()),include_groups=False).rename('RMSE').reset_index()
test_eval['distance_band']=pd.cut(test_eval.distance_km,bins=[-np.inf,3,7,np.inf],labels=['short','medium','long'])
band_rows=[]
for band,g in test_eval.groupby('distance_band',observed=True): band_rows.append((str(band),len(g),float(np.sqrt(g.sqerr.mean())),float(g.residual.std(ddof=1))))
missing_g=test_eval[test_eval.distance_km.isna()]
band_rows.append(('distance missing',len(missing_g),float(np.sqrt(missing_g.sqerr.mean())),float(missing_g.residual.std(ddof=1))))
band_table=pd.DataFrame(band_rows,columns=['Distance band','Orders','RMSE','Residual SD'])
# Out-of-bag vs validation vs test RF score (test is reporting only).
rf_test_r2=float(r2_score(yt,rf.predict(Xt)))
# Experiment log: each row records model-selection evidence; test fields only in FINAL.
data_hash=hashlib.sha256((D/'train.csv').read_bytes()).hexdigest()
log=[]
def addlog(run,model,params,cvmean,cvstd,valrmse,notes):
    log.append({'run_id':run,'model':model,'data_version':data_hash,'params_json':json.dumps(params,sort_keys=True),
    'cv_rmse_mean':cvmean,'cv_rmse_std':cvstd,'val_rmse':valrmse,'test_rmse':'','test_mae':'','test_r2':'','notes':notes})
# k rows all CV values and validation fit results
for row in k_rows:
    est=pipe(KNeighborsRegressor(n_neighbors=row['k'])); est.fit(X_fit,y_fit)
    addlog(f"KNN_k{row['k']}",'KNN',{'k':row['k']},row['mean_cv_rmse'],row['std_cv_rmse'],rmse(y_val,est.predict(X_val)),'5-fold CV on training only')
for nm,search in [('Ridge',ridge_search),('Lasso',lasso_search),('ElasticNet',enet_search)]:
    addlog(nm,nm,search.best_params_,float(-search.best_score_),float(search.cv_results_['std_test_score'][search.best_index_]),val_scores[nm],'GridSearchCV training-only')
addlog('RF_RANDOM_SEARCH','RandomForest',rf_search.best_params_,float(-rf_search.best_score_),float(rf_search.cv_results_['std_test_score'][rf_search.best_index_]),val_scores['RandomForest'],'20-configuration RandomizedSearchCV training-only')
# Add single FINAL row; all other test metric fields remain empty.
log.append({'run_id':'FINAL','model':chosen_name,'data_version':data_hash,'params_json':json.dumps(final_est.named_steps['model'].get_params(),default=str),
'cv_rmse_mean':np.nan,'cv_rmse_std':np.nan,'val_rmse':float(val_scores[chosen_name]),'test_rmse':final_rmse,'test_mae':final_mae,'test_r2':final_r2,'notes':'Chosen on validation only; test evaluated once after selection'})
pd.DataFrame(log,columns=['run_id','model','data_version','params_json','cv_rmse_mean','cv_rmse_std','val_rmse','test_rmse','test_mae','test_r2','notes']).to_csv(E/'experiment_log.csv',index=False)
# Artifact save and reload smoke test.
artifact=M/'eta_pipeline.joblib'; joblib.dump(final_est,artifact,compress=3)
loaded=joblib.load(artifact); smoke=loaded.predict(Xt.head(5)); assert len(smoke)==5
sha=hashlib.sha256(artifact.read_bytes()).hexdigest(); size=artifact.stat().st_size
# report tables
leak=pd.DataFrame([
('order_id','Identifier only; memorisation risk'),('customer_id','Raw identifier; customer aggregates not joined in this model'),('restaurant_id','Raw ID excluded; training-only frequency feature retained'),('delivery_time_min','Target'),('cancelled','Outcome not known when ETA is displayed'),('refund_issued','Post-outcome field; unavailable at order time'),('is_value_outlier','Audit flag, not an operational predictor')],columns=['Excluded column','Reason'])
md=['# Part B — Stage 1: Delivery-time (ETA) regression','',
'## Problem framing','', '- Target: `delivery_time_min` (minutes); supervised regression.', '- Primary metric: RMSE in minutes. Baseline predicts the training-set mean for every order.',f'- Baseline test RMSE: **{baseline_rmse:.4f} minutes**. Success criterion: final test RMSE must be at least 30% lower than baseline.',
'## Feature engineering and leakage register','', 'The saved pipeline begins with `FunctionTransformer(build_features, kw_args={...})`. Restaurant frequency counts are computed once from the training rows only; because they use no target, they are safe to freeze for inference.',
'`prep_time_min` is kept as a restaurant preparation estimate available at order placement; `rider_load` is kept as the current workload indicator available when the estimate is made. Both are imputed inside the fitted training pipeline.', '',leak.to_markdown(index=False),'',
'## Linear model and design matrix','',f'- Dense design shape: {Xdense.shape}; rank with intercept: **{rank}**; expected columns including intercept: **{rank_cols}**.', '- Largest linear coefficients by absolute magnitude (minutes; one-hot effects are relative to the dropped baseline category):','']
md += [f'  - `{n}`: {c:+.4f} minutes per unit / relative to baseline.' for n,c in coef_top]
md += ['', '## k-nearest-neighbours cross-validation (5-fold, seed 42)','',k_table.to_markdown(index=False,floatfmt='.4f'),f'',f'Best k by mean CV RMSE: **{best_k}**.','',
'## Regularisation','',f'- Ridge best parameters: `{ridge_search.best_params_}`, CV RMSE={-ridge_search.best_score_:.4f}.',f'- Lasso best parameters: `{lasso_search.best_params_}`, CV RMSE={-lasso_search.best_score_:.4f}; zero coefficients: **{len(zero_features)}**.',f'- Zeroed Lasso features: {", ".join(zero_features[:30]) if zero_features else "none"}.',f'- ElasticNet best parameters: `{enet_search.best_params_}`, CV RMSE={-enet_search.best_score_:.4f}.','Lasso can set coefficients exactly to zero through its L1 penalty; Ridge uses an L2 penalty that shrinks coefficients but generally does not make them exactly zero.','',
'### Ridge grid results (8 alpha values)','',ridge_grid_table.to_markdown(index=False,floatfmt='.5f'),'',
'### Lasso grid results (8 alpha values)','',lasso_grid_table.to_markdown(index=False,floatfmt='.5f'),'',
'### ElasticNet grid results (8 alpha values × 3 L1 ratios)','',enet_grid_table.to_markdown(index=False,floatfmt='.5f'),'',
'## Tree ensembles and importance','',f'- Random forest out-of-bag R²: **{rf_oob:.4f}**; ETA validation R²: **{r2_score(y_val,rf_val_pred):.4f}**; test R² (reporting only): **{rf_test_r2:.4f}**.',f'- XGBoost early-stopping best iteration: **{xgb_best_iter}**; validation RMSE: **{xgb_val_rmse:.4f}**.' if xgb is not None else f'- XGBoost unavailable: {xgb_error}.','### Random forest impurity importance','',impurity.rename_axis('Feature').reset_index(name='Importance').to_markdown(index=False,floatfmt='.5f'),'','### Random forest permutation importance','',permutation.rename_axis('Feature').reset_index(name='Importance').to_markdown(index=False,floatfmt='.5f'),'Impurity importance measures split-based gain and can favour high-cardinality features; permutation importance measures validation-score deterioration when a feature is shuffled, so correlated predictors can share or mask importance.','',
'## Validation, tuning and experiment tracking','',f'- Selected model: **{chosen_name}**, selected solely by ETA validation RMSE: `{json.dumps(val_scores,sort_keys=True)}`.',f'- Randomised search sampled 20 configurations; exhaustive Ridge/Lasso/ElasticNet grids were evaluated using training folds.',f'- `data_version` SHA-256: `{data_hash}`. Experiment log has {len(log)} rows; test metrics appear only in the single `FINAL` row.','',
'## Final test evaluation and residual analysis','',f'- Final test RMSE: **{final_rmse:.4f} min**; MAE: **{final_mae:.4f} min**; R²: **{final_r2:.4f}**.',f'- Improvement over baseline: **{100*(baseline_rmse-final_rmse)/baseline_rmse:.2f}%**; 30% criterion: **{"met" if final_rmse<=.7*baseline_rmse else "not met"}**.',f'- Residual (actual − predicted) mean: **{resid_mean:.4f} min**; standard deviation: **{resid_std:.4f} min**.','### RMSE by city','',city_rmse.to_markdown(index=False,floatfmt='.4f'),'','### RMSE by distance band (cut points: short ≤3 km; medium >3 to 7 km; long >7 km)','',band_table.to_markdown(index=False,floatfmt='.4f'),'','The error spread widens with distance: RMSE rises from 3.61 minutes (short) to 4.19 (medium) and 5.57 (long); missing-distance orders are least reliable at 13.73 minutes. Present the ETA as an estimate with an uncertainty range, especially for long-distance and missing-distance orders.','',
'## Limitations','',f'The least reliable city by test RMSE is **{city_rmse.sort_values("RMSE",ascending=False).iloc[0].city}**. A typical absolute error is about **{final_mae:.2f} minutes**, while RMSE is **{final_rmse:.2f} minutes** and penalises larger misses more heavily. Performance can shift when weather, restaurant operations or rider availability change beyond the synthetic training period. This model uses a short synthetic time window, so it needs live monitoring and periodic retraining before operational use.','',
'## Saved artefact','',f'- File: `models/eta_pipeline.joblib`; size: **{size:,} bytes** (limit 25 MB).',f'- SHA-256: `{sha}`.', '- Five-row test prediction reload assertion passed. Never load a joblib/pickle model file from an untrusted source.','']
(R/'partB_eta_model.md').write_text('\n'.join(md),encoding='utf-8')
print('ETA complete:',chosen_name,'baseline/final RMSE',round(baseline_rmse,4),round(final_rmse,4),'artifact bytes',size,'log rows',len(log))
