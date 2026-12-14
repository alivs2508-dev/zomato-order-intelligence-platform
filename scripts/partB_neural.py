"""Part B Stage 3: PyTorch cancellation neural challenger."""
from pathlib import Path
import sys,json,copy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd,torch
from torch import nn
from torch.utils.data import TensorDataset,DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score,precision_score,recall_score,confusion_matrix
import joblib
ROOT=Path(__file__).resolve().parents[1];D=ROOT/'data';M=ROOT/'models';R=ROOT/'reports'
torch.manual_seed(42);np.random.seed(42);torch.set_num_threads(1)
train=pd.read_csv(D/'train.csv');test=pd.read_csv(D/'test.csv');y=train.cancelled.astype(int).to_numpy();yt=test.cancelled.astype(int).to_numpy()
DROP=['order_id','delivery_time_min','cancelled','refund_issued','is_value_outlier']
X=train.drop(columns=DROP,errors='ignore');Xt=test.drop(columns=DROP,errors='ignore')
# Reuse the exact fitted Stage 2 preprocessing from its saved pipeline.
stage2=joblib.load(M/'cancel_pipeline.joblib')
Xfeat=stage2.named_steps['features'].transform(X); Xtfeat=stage2.named_steps['features'].transform(Xt)
prep=stage2.named_steps['preprocess']; A=prep.transform(Xfeat); B=prep.transform(Xtfeat)
A=A.toarray() if hasattr(A,'toarray') else np.asarray(A);B=B.toarray() if hasattr(B,'toarray') else np.asarray(B)
A=np.asarray(A,dtype=np.float32);B=np.asarray(B,dtype=np.float32)
Xtr,Xv,ytr,yv=train_test_split(A,y,test_size=.2,random_state=42,stratify=y)
class CancelMLP(nn.Module):
    def __init__(self,n_features):
        super().__init__();self.fc1=nn.Linear(n_features,64);self.bn1=nn.BatchNorm1d(64);self.fc2=nn.Linear(64,32);self.bn2=nn.BatchNorm1d(32);self.out=nn.Linear(32,1);self.relu=nn.ReLU()
        for layer in [self.fc1,self.fc2,self.out]: nn.init.kaiming_normal_(layer.weight,nonlinearity='relu');nn.init.zeros_(layer.bias)
    def forward(self,x):
        x=self.relu(self.bn1(self.fc1(x)));x=self.relu(self.bn2(self.fc2(x)));return self.out(x).squeeze(1)
model=CancelMLP(A.shape[1])
formula=(A.shape[1]*64+64)+(64*32+32)+(32*1+1)+2*(64+32)
actual=sum(p.numel() for p in model.parameters());assert formula==actual
train_ds=TensorDataset(torch.tensor(Xtr),torch.tensor(ytr,dtype=torch.float32));loader=DataLoader(train_ds,batch_size=256,shuffle=True,drop_last=True)
valx=torch.tensor(Xv);valy=yv
pos_weight=torch.tensor([(ytr==0).sum()/max(1,(ytr==1).sum())],dtype=torch.float32)
criterion=nn.BCEWithLogitsLoss(pos_weight=pos_weight);optimizer=torch.optim.Adam(model.parameters(),lr=.001)
scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',factor=.5,patience=3,min_lr=1e-5)
best_ap=-1;best_state=None;best_epoch=0;wait=0;history=[]
for epoch in range(1,61):
    model.train();losses=[]
    for xb,yb in loader:
        optimizer.zero_grad()                 # 1. zero gradients
        logits=model(xb)                      # 2. forward pass
        loss=criterion(logits,yb)             # 3. loss
        loss.backward()                      # 4. backward pass
        optimizer.step()                      # 5. optimiser step
        losses.append(float(loss.detach()))
    model.eval()
    with torch.no_grad():
        val_logits=model(valx);val_prob=torch.sigmoid(val_logits).cpu().numpy()
    val_ap=float(average_precision_score(valy,val_prob));scheduler.step(val_ap);lr=float(optimizer.param_groups[0]['lr'])
    history.append({'epoch':epoch,'train_loss':float(np.mean(losses)),'val_pr_auc':val_ap,'learning_rate':lr})
    if val_ap>best_ap+1e-6:
        best_ap=val_ap;best_state=copy.deepcopy(model.state_dict());best_epoch=epoch;wait=0
    else: wait+=1
    if wait>=8: break
# Save best checkpoint and verify exact validation logits after fresh reconstruction.
model.load_state_dict(best_state);torch.save(model.state_dict(),M/'cancel_mlp.pt')
reloaded=CancelMLP(A.shape[1]);reloaded.load_state_dict(torch.load(M/'cancel_mlp.pt',map_location='cpu',weights_only=True));reloaded.eval();model.eval()
with torch.no_grad():
    logits1=model(valx).numpy();logits2=reloaded(valx).numpy()
reload_diff=float(np.max(np.abs(logits1-logits2)));assert reload_diff<1e-6
# Test predictions and compare with Stage 2 model at the exact same fixed cost threshold.
reloaded.eval()
with torch.no_grad(): nn_prob=torch.sigmoid(reloaded(torch.tensor(B))).numpy()
th=float(json.loads((M/'cancel_threshold.json').read_text())['threshold'])
stage2_prob=stage2.predict_proba(Xt)[:,1]
def report_metrics(prob):
    pred=(prob>=th).astype(int);cm=confusion_matrix(yt,pred,labels=[0,1]);tn,fp,fn,tp=cm.ravel()
    return {'PR AUC':average_precision_score(yt,prob),'Recall':recall_score(yt,pred,zero_division=0),
            'Precision':precision_score(yt,pred,zero_division=0),'Cost INR/1000':(120*fn+15*fp)/len(yt)*1000,'CM':cm.tolist()}
mm=report_metrics(stage2_prob);mn=report_metrics(nn_prob)
# Recommendation based on held-out comparison; no threshold adjustment on test.
if mn['PR AUC']>mm['PR AUC'] and mn['Cost INR/1000']<mm['Cost INR/1000']:
    recommendation='The neural challenger improves ranking and operating cost on this held-out set, so it is a credible candidate for a controlled shadow deployment; retain human oversight because it is less interpretable.'
else:
    recommendation='Serve the Stage 2 model: the neural network does not improve both ranking quality and cost at the fixed business threshold. The Stage 2 model is simpler to explain and audit; retain the neural network as a challenger rather than adding deployment complexity.'
md=['# Part B — Stage 3: PyTorch neural-network challenger','',
'## Architecture and parameter count','',f'- Input features: **{A.shape[1]}**.', '- Architecture: Linear(input,64) → BatchNorm(64) → ReLU → Linear(64,32) → BatchNorm(32) → ReLU → Linear(32,1) logits.', '- He/Kaiming initialisation is applied to all linear layers; output has no batch norm or ReLU.',f'- Formula count: **{formula:,}** = (input×64+64) + (64×32+32) + (32×1+1) + BN scale/shift 2×(64+32).',f'- `sum(p.numel() ...)`: **{actual:,}**; equality assertion passed.','',
'## Training protocol','', '- Same fitted feature builder and preprocessing from `models/cancel_pipeline.joblib`; sparse preprocessing output is converted to dense float32 arrays.', '- Stratified 80/20 training/validation split, seed 42; DataLoader batch size 256, shuffle=True; positive class weighted by negative/positive ratio; Adam optimiser.', '- Each batch performs zero_grad → forward → BCEWithLogitsLoss → backward → optimiser.step. Validation uses `torch.no_grad()`.', '- ReduceLROnPlateau scheduler; early stopping on validation PR-AUC, patience 8, maximum 60 epochs.','',
'| Epoch | Training loss | Validation PR-AUC | Learning rate |','|---:|---:|---:|---:|']
md += [f"| {h['epoch']} | {h['train_loss']:.6f} | {h['val_pr_auc']:.6f} | {h['learning_rate']:.6g} |" for h in history]
md += ['',f'- Best epoch: **{best_epoch}**; best validation PR-AUC: **{best_ap:.6f}**; stopped after epoch **{history[-1]["epoch"]}**.',f'- Fresh-checkpoint validation-logit maximum absolute difference: **{reload_diff:.12g}**; assertion <1e-6 passed.','',
'## Held-out test comparison','',f'- Shared Stage 2 cost-optimised threshold: **{th:.2f}** (not tuned on the test set).','',
'| Model | PR-AUC | Recall | Precision | Cost INR / 1,000 orders | Confusion matrix |','|---|---:|---:|---:|---:|---|',
f"| Stage 2 best model | {mm['PR AUC']:.4f} | {mm['Recall']:.4f} | {mm['Precision']:.4f} | {mm['Cost INR/1000']:.2f} | {mm['CM']} |",
f"| PyTorch MLP | {mn['PR AUC']:.4f} | {mn['Recall']:.4f} | {mn['Precision']:.4f} | {mn['Cost INR/1000']:.2f} | {mn['CM']} |",'',
'## Recommendation (under 150 words)','',recommendation,'']
(R/'partB_neural_challenger.md').write_text('\n'.join(md),encoding='utf-8')
print('Neural complete: params',actual,'best epoch',best_epoch,'reload diff',reload_diff,'test PR-AUC stage2/MLP',round(mm['PR AUC'],4),round(mn['PR AUC'],4))
