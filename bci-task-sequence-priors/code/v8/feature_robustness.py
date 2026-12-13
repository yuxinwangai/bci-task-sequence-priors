#!/usr/bin/env python3
"""V8 real-data secondary check: all-position training and shuffled-history control.
Input is the user's V2 feature archive; no raw EEG claims. Frozen seeds and C.
"""
import argparse, io, zipfile, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits
SEED=20261203

def boot(x):
    x=np.asarray(x,float);b=x[np.random.default_rng(SEED).integers(0,len(x),(20000,len(x)))].mean(1)
    return dict(n=len(x),mean=float(x.mean()),low=float(np.quantile(b,.025)),high=float(np.quantile(b,.975)))

def bits(y,p):
    p=np.clip(p,1e-8,1-1e-8);return 1+np.mean(np.where(y==1,np.log2(p),np.log2(1-p)))

def shuffle(d,seed):
    # Within subject/run/slot: preserves distributions and never shares a donor across train/test.
    # A random permutation can leave a few rows unchanged (reported). Offline perturbation only.
    r=np.random.default_rng(seed);p=d.prev_row.to_numpy().copy()
    for ix in d.groupby(['subject','run','slot'],sort=True).indices.values():p[ix]=r.permutation(p[ix])
    return p

def main():
    a=argparse.ArgumentParser();a.add_argument('--input',type=Path,default=Path('BCI_VALID_results_v2.zip'));a.add_argument('--out',type=Path,default=Path('v8_feature_results'));a=a.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    with zipfile.ZipFile(a.input) as z:
        q=pd.read_csv(z.open('trial_qc_v2.csv'));ix=pd.read_csv(z.open('features_index.csv'));X=dict(np.load(io.BytesIO(z.read('features_v2.npz'))))
    ix['row']=np.arange(len(ix));q=q.merge(ix[['subject','run','trial','label','row']],on=['subject','run','trial','label'],how='left',validate='one_to_one').sort_values(['subject','run','onset_s']);q['position']=q.groupby(['subject','run']).cumcount()+1;q['slot']=(q.position-1)%2+1
    for k in ['row','label','onset_s','pass500']:q['prev_'+k]=q.groupby(['subject','run'])[k].shift(1)
    subs=np.array(sorted(q.subject.unique()));fm={s:j for j,(_,t) in enumerate(KFold(5,shuffle=True,random_state=SEED).split(subs)) for s in subs[t]};q['fold']=q.subject.map(fm)
    q=q[q.pass500 & q.prev_pass500.eq(True) & q.row.notna() & q.prev_row.notna() & (q.onset_s-q.prev_onset_s>3.5)].copy();q.row=q.row.astype(int);q.prev_row=q.prev_row.astype(int)
    C=X['motor_csp'].astype(float);dim=C.shape[1];C=.95*C+.05*np.eye(dim)[None,:,:]/dim;v,w=np.linalg.eigh(C);L=(w*np.log(np.maximum(v,1e-12))[...,None,:])@np.swapaxes(w,-2,-1);ii,jj=np.triu_indices(dim);F=np.concatenate([L[:,ii,jj],X['motor_power']],axis=1)
    pred=[];checks=[]
    with threadpool_limits(limits=2):
        for cond,g in q.groupby('condition'):
            for regime in ['all_slots','slot2_only']:
                for fold in range(5):
                    for run in sorted(g.run.unique()):
                        tr=g[(g.fold!=fold)&(g.run!=run)&((g.slot==2) if regime=='slot2_only' else True)].copy();te=g[(g.fold==fold)&(g.run==run)].copy()
                        assert not set(tr.subject)&set(te.subject) and run not in set(tr.run)
                        models=['current','previous','joint','joint_shuffled']
                        for mod in models:
                            probs=[]
                            for rep in range(5 if mod=='joint_shuffled' else 1):
                                p0=tr.prev_row.to_numpy();p1=te.prev_row.to_numpy()
                                if mod=='joint_shuffled':
                                    p0=shuffle(tr,SEED+fold*1000+run*20+rep);p1=shuffle(te,SEED+1+fold*1000+run*20+rep)
                                    checks.append(dict(condition=cond,regime=regime,fold=fold,run=run,rep=rep,train_unchanged=np.mean(p0==tr.prev_row),test_unchanged=np.mean(p1==te.prev_row)))
                                def design(d,p):
                                    if mod=='current':return F[d.row]
                                    if mod=='previous':return F[p]
                                    return np.concatenate([F[d.row],F[p]],1)
                                A,B=design(tr,p0),design(te,p1);sc=StandardScaler().fit(A);m=LogisticRegression(C=.1,max_iter=500).fit(sc.transform(A),tr.label);probs.append(m.predict_proba(sc.transform(B))[:,1])
                            # Each shuffled replicate scored separately, not an ensemble; predictions retain replicate.
                            for rep,p in enumerate(probs):
                                d=te[['subject','run','position','slot','label']].copy();d['condition']=cond;d['regime']=regime;d['model']=mod;d['rep']=rep;d['p']=p;pred.append(d)
    p=pd.concat(pred,ignore_index=True);p.to_csv(a.out/'trial_predictions.csv.gz',index=False,compression='gzip');pd.DataFrame(checks).to_csv(a.out/'shuffle_diagnostics.csv',index=False)
    res=[];keys=['condition','regime','subject','slot','model','rep']
    for k,g in p.groupby(keys):
        if len(g)>=4 and set(g.label)=={0,1}:res.append(dict(zip(keys,k))|dict(n_trials=len(g),BA=balanced_accuracy_score(g.label,g.p>=.5),gain_bits=bits(g.label.to_numpy(),g.p.to_numpy())))
    m=pd.DataFrame(res).groupby(keys[:-1],as_index=False)[['n_trials','BA','gain_bits']].mean();m.to_csv(a.out/'participant_metrics.csv',index=False);su=[];co=[]
    for (cond,regime),g in m.groupby(['condition','regime']):
        for met in ['BA','gain_bits']:
            w=g.pivot(index='subject',columns=['model','slot'],values=met).dropna()
            for (mod,slot),x in w.items():su.append(dict(condition=cond,regime=regime,metric=met,model=mod,slot=slot,**boot(x)))
            for ref in ['current','joint_shuffled']:
                a1=w['joint',1]-w[ref,1];a2=w['joint',2]-w[ref,2]
                for name,x in [('slot1',a1),('slot2',a2),('interaction',a2-a1)]:co.append(dict(condition=cond,regime=regime,metric=met,contrast='joint minus '+ref+' '+name,**boot(x)))
    pd.DataFrame(su).to_csv(a.out/'summary.csv',index=False);pd.DataFrame(co).to_csv(a.out/'contrasts.csv',index=False);(a.out/'manifest.json').write_text(json.dumps({'input_sha256':hashlib.sha256(a.input.read_bytes()).hexdigest(),'seed':SEED,'status':'post hoc secondary analysis of same cohort; not independent validation'},indent=2));print(pd.DataFrame(co).query("condition=='MI' and metric=='BA'").to_string(index=False))
if __name__=='__main__':main()
