#!/usr/bin/env python3
"""Exploratory PhysioNet paired-slot audit of previously extracted covariance matrices.
Run with --input-dir containing BCI_VALID_results_v2.zip. No raw EEG reprocessing.
"""
import argparse,zipfile,io,hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.linalg import eigh
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score,log_loss
from threadpoolctl import threadpool_limits
SEED=20261203
p=argparse.ArgumentParser();p.add_argument('--input-dir',type=Path,default=Path('.'));p.add_argument('--out',type=Path,default=Path('v6_extended'));a=p.parse_args();o=a.out;o.mkdir(parents=True,exist_ok=True)
path=a.input_dir/'BCI_VALID_results_v2.zip'
with zipfile.ZipFile(path) as z:
 q=pd.read_csv(z.open('trial_qc_v2.csv')).sort_values(['subject','run','onset_s']);ix=pd.read_csv(z.open('features_index.csv'));X=dict(np.load(io.BytesIO(z.read('features_v2.npz'))))
q['position']=q.groupby(['subject','run']).cumcount()+1;q['pair']=(q.position-1)//2+1;q['slot']=(q.position-1)%2+1
ix['row']=np.arange(len(ix));k=['subject','run','trial','label'];assert not q.duplicated(k).any() and not ix.duplicated(k).any();q=q.merge(ix[k+['row']],how='left',on=k,validate='one_to_one');assert len(ix)==len(X['motor_csp'])
subs=np.array(sorted(q.subject.unique()));fm={s:j for j,(_,t) in enumerate(KFold(5,shuffle=True,random_state=SEED).split(subs)) for s in subs[t]};q['fold']=q.subject.map(fm)
rows=[];aud=[];methods=['pre_motor','early_posterior','motor_power','motor_erd','motor_csp']
with threadpool_limits(limits=2):
 for lim in [250,500,1000]:
  v=q[q[f'pass{lim}']&q.row.notna()].copy();pairs=v.groupby(['subject','run','pair']).agg(n=('label','size'),classes=('label','nunique'));keys=pairs[(pairs.n==2)&(pairs.classes==2)].index;v=v.set_index(['subject','run','pair']).loc[keys].reset_index();v.row=v.row.astype(int)
  for cond,g in v.groupby('condition'):
   aud.append(dict(threshold=lim,condition=cond,n_subjects=g.subject.nunique(),n_pairs=len(g)//2,n_trials=len(g)))
   for fold in range(5):
    for run in sorted(g.run.unique()):
     tr=g[(g.fold!=fold)&(g.run!=run)];te=g[(g.fold==fold)&(g.run==run)];assert not set(tr.subject)&set(te.subject)
     if te.empty:continue
     y=tr.label.to_numpy();i=tr.row.to_numpy();j=te.row.to_numpy()
     for method in methods:
      A=X[method][i].astype(float);B=X[method][j].astype(float)
      if method=='motor_csp':
       c0=A[y==0].mean(0);c1=A[y==1].mean(0);n=c0.shape[0];eye=np.eye(n)/n;c0=.95*c0+.05*eye;c1=.95*c1+.05*eye;_,w=eigh(c0,c0+c1);w=w[:,[0,1,-2,-1]]
       def trans(c):
        z=np.maximum(np.einsum('ik,nij,jk->nk',w,c,w),1e-15);return np.log(z/z.sum(1,keepdims=True))
       A,B=trans(A),trans(B)
      sc=StandardScaler().fit(A);m=LogisticRegression(C=.1,max_iter=500).fit(sc.transform(A),y);pp=m.predict_proba(sc.transform(B))[:,1]
      for s,slot,lab,p0 in zip(te.subject,te.slot,te.label,pp):rows.append(dict(threshold=lim,condition=cond,subject=s,run=run,slot=slot,model=method,label=lab,p=p0))
pd.DataFrame(aud).to_csv(o/'physionet_complete_pair_counts.csv',index=False);r=pd.DataFrame(rows);r.to_csv(o/'physionet_pair_predictions.csv.gz',index=False,compression='gzip');res=[]
for (lim,cond,s,slot,model),g in r.groupby(['threshold','condition','subject','slot','model']):
 if set(g.label)=={0,1} and len(g)>=4:res.append(dict(threshold=lim,condition=cond,subject=s,slot=slot,model=model,n_trials=len(g),BA=balanced_accuracy_score(g.label,g.p>=.5),LL=log_loss(g.label,g.p,labels=[0,1])))
m=pd.DataFrame(res);m.to_csv(o/'physionet_pair_participant_metrics.csv',index=False)
def boot(x):
 x=np.asarray(x,float);n=len(x);b=x[np.random.default_rng(SEED).integers(0,n,(20000,n))].mean(1);return dict(n=n,mean=x.mean(),low=np.quantile(b,.025),high=np.quantile(b,.975))
w=m.pivot(index=['threshold','condition','subject','model'],columns='slot',values=['BA','LL']).dropna();d=[]
for (lim,cond,model),g in w.groupby(level=['threshold','condition','model']):
 for met in ['BA','LL']:
  for slot in [1,2]:d.append(dict(threshold=lim,condition=cond,model=model,metric=met,comparison=f'slot{slot}',**boot(g[met][slot])))
  d.append(dict(threshold=lim,condition=cond,model=model,metric=met,comparison='slot2 minus slot1',**boot(g[met][2]-g[met][1])))
pd.DataFrame(d).to_csv(o/'physionet_pair_summary.csv',index=False);(o/'physionet_manifest.json').write_text(json.dumps(dict(input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),seed=SEED),indent=2));print('Done')
