"""KS and quantile-bin PSI drift checks for numeric and weather inputs."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import ks_2samp
ROOT=Path(__file__).resolve().parents[1]
NUMERIC=['items','order_value_inr','distance_km','prep_time_min','rider_load','promo_used']

def psi_from_bins(ref,actual,edges):
    r=np.histogram(ref,bins=edges)[0].astype(float); a=np.histogram(actual,bins=edges)[0].astype(float)
    r=r/max(r.sum(),1); a=a/max(a.sum(),1)
    r=np.where(r==0,1e-4,r); a=np.where(a==0,1e-4,a)
    return float(np.sum((a-r)*np.log(a/r)))

def psi_cat(ref,actual,cats):
    r=np.array([(pd.Series(ref).fillna('missing')==c).mean() for c in cats],float)
    a=np.array([(pd.Series(actual).fillna('missing')==c).mean() for c in cats],float)
    r=np.where(r==0,1e-4,r); a=np.where(a==0,1e-4,a)
    return float(np.sum((a-r)*np.log(a/r)))

def compare(ref,actual,label):
    rows=[]
    for col in NUMERIC:
        x=ref[col].dropna().astype(float).to_numpy(); y=actual[col].dropna().astype(float).to_numpy()
        edges=np.unique(np.quantile(x,np.linspace(0,1,11)))
        if len(edges)<2: edges=np.array([x.min()-1e-9,x.max()+1e-9])
        else: edges[0]-=1e-9; edges[-1]+=1e-9
        psi=psi_from_bins(x,y,edges); ks=ks_2samp(x,y)
        status='no drift' if psi<.1 else ('monitor' if psi<=.2 else 'significant drift')
        rows.append({'comparison':label,'feature':col,'bins':len(edges)-1,'KS statistic':ks.statistic,'KS p-value':ks.pvalue,'PSI':psi,'status':status,'model_feature':True})
    weather_psi=psi_cat(ref.weather,actual.weather,['clear','rain','heavy_rain','missing'])
    rows.append({'comparison':label,'feature':'weather','bins':4,'KS statistic':np.nan,'KS p-value':np.nan,'PSI':weather_psi,'status':'no drift' if weather_psi<.1 else ('monitor' if weather_psi<=.2 else 'significant drift'),'model_feature':True})
    return pd.DataFrame(rows)

def main():
    ref=pd.read_csv(ROOT/'data/train.csv'); test=pd.read_csv(ROOT/'data/test.csv')
    shifted=test.copy(); shifted.distance_km=shifted.distance_km+4
    target=round(.25*len(shifted)); current=int((shifted.weather=='heavy_rain').sum()); need=max(0,target-current)
    candidates=shifted.index[shifted.weather!='heavy_rain'].to_numpy(); rng=np.random.default_rng(42); chosen=rng.choice(candidates,size=min(need,len(candidates)),replace=False); shifted.loc[chosen,'weather']='heavy_rain'
    a=compare(ref,test,'train_vs_test'); b=compare(ref,shifted,'train_vs_shifted_test')
    a.to_csv(ROOT/'experiments/partE_drift_test.csv',index=False); b.to_csv(ROOT/'experiments/partE_drift_shifted.csv',index=False)
    print(a.to_markdown(index=False,floatfmt='.4f')); print(b.to_markdown(index=False,floatfmt='.4f'))
    return a,b
if __name__=='__main__': main()
