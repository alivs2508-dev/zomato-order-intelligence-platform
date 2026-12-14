"""Reproduce Part E fairness, privacy inventory and human-oversight tables."""
from pathlib import Path
import json
import numpy as np, pandas as pd, joblib
from sklearn.metrics import confusion_matrix
ROOT=Path(__file__).resolve().parents[1]

def main():
    train=pd.read_csv(ROOT/'data/train.csv'); test=pd.read_csv(ROOT/'data/test.csv')
    model=joblib.load(ROOT/'models/cancel_pipeline.joblib'); threshold=json.loads((ROOT/'models/cancel_threshold.json').read_text())['threshold']
    x=test.drop(columns=['order_id','delivery_time_min','cancelled','refund_issued','is_value_outlier']); p=model.predict_proba(x)[:,1]; pred=p>=threshold; y=test.cancelled.to_numpy()
    rows=[]
    for city,g in test.groupby('city'):
        ix=g.index.to_numpy(); yy=y[ix]; pp=pred[ix]
        tn,fp,fn,tp=confusion_matrix(yy,pp,labels=[0,1]).ravel()
        rows.append({'city':city,'n':len(ix),'positives':int(yy.sum()),'selection_rate':float(pp.mean()),'TPR':float(tp/(tp+fn)) if tp+fn else 0.0,'FPR':float(fp/(fp+tn)) if fp+tn else 0.0,'precision':float(tp/(tp+fp)) if tp+fp else 0.0})
    fair=pd.DataFrame(rows); fair.to_csv(ROOT/'experiments/partE_fairness_by_city.csv',index=False)
    # Privacy inventory for every CSV and JSON artifact in data/.
    inventory=[]
    direct={'order_id','customer_id','ticket_id'}; quasi={'restaurant_id','user_id','city','order_ts','weather','payment_mode'}
    for f in sorted((ROOT/'data').iterdir()):
        if f.suffix=='.csv':
            cols=pd.read_csv(f,nrows=0).columns
            for c in cols:
                cls='direct identifier' if c in direct else ('quasi-identifier' if c in quasi else 'non-identifying')
                decision='exclude from prediction logs' if cls!='non-identifying' else 'aggregate or omit unless operationally necessary'
                inventory.append({'file':f.name,'column_or_key':c,'classification':cls,'decision':decision})
        elif f.suffix=='.json':
            obj=json.loads(f.read_text())
            keys=sorted({k for row in obj if isinstance(row,dict) for k in row}) if isinstance(obj,list) else list(obj)
            for c in keys:
                cls=('non-identifying' if c in {'doc_id','expected_doc_id'} else ('direct identifier' if c in direct or c=='ticket_id' else ('quasi-identifier' if c in quasi or c.endswith('_id') else 'non-identifying')))
                inventory.append({'file':f.name,'column_or_key':c,'classification':cls,'decision':'exclude from prediction logs' if cls!='non-identifying' else 'aggregate or omit unless operationally necessary'})
    pd.DataFrame(inventory).to_csv(ROOT/'experiments/partE_privacy_inventory.csv',index=False)
    bands=[('No action',p<.05),('Proactive confirmation', (p>=.05)&(p<threshold)),('Human support call',p>=threshold)]
    oversight=pd.DataFrame([{'risk_band':name,'threshold_rule':rule,'test_orders':int(mask.sum()),'expected_per_1000':float(mask.mean()*1000),'cost_implication':cost} for (name,rule,cost),(_,mask) in zip([
        ('No action','p < 0.05','Lowest operational cost; residual cancellation risk remains.'),('Proactive confirmation','0.05 <= p < 0.10','Low message cost; may create unnecessary customer contacts.'),('Human support call','p >= 0.10','Highest staff cost; prioritise only high-risk orders.')],bands)])
    oversight.to_csv(ROOT/'experiments/partE_oversight_bands.csv',index=False)
    dp=float(fair.selection_rate.max()-fair.selection_rate.min()); eo=float(fair.TPR.max()-fair.TPR.min()); ratio=float(fair.selection_rate.min()/fair.selection_rate.max())
    print('FAIRNESS\n',fair.to_markdown(index=False,floatfmt='.4f'))
    print(f'Demographic parity difference={dp:.4f}; equal opportunity difference={eo:.4f}; selection ratio={ratio:.4f}; flagged_below_0.80={ratio<.8}')
    print('OVERSIGHT\n',oversight.to_markdown(index=False,floatfmt='.2f'))
    print(f'Privacy inventory: {len(inventory)} columns/keys across {len(list(ROOT.joinpath("data").glob("*.csv")))} CSV and {len(list(ROOT.joinpath("data").glob("*.json")))} JSON files')
    return fair,oversight,inventory
if __name__=='__main__': main()
