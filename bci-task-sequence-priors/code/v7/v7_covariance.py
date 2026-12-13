#!/usr/bin/env python3
"""Fixed CSP-LDA and tangent-space logistic classifier on saved real covariance matrices.
Exploratory, no original EEG waveforms required or reconstructed."""
import argparse,io,zipfile,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from scipy.linalg import eigh
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from v7_reanalyze import boot,ba,loss,SEED

def symfunc(x,fun):
    v,w=np.linalg.eigh(x);return (w*fun(v)[...,None,:])@np.swapaxes(w,-2,-1)
def logm(x):return symfunc(x,lambda v:np.log(np.maximum(v,1e-12)))
def expm(x):return symfunc(x,np.exp)
def csp(A,B,y):
    c0=A[y==0].mean(0);c1=A[y==1].mean(0);_,w=eigh(c0,c0+c1);w=w[:,[0,1,-2,-1]]
    def f(C):
        z=np.maximum(np.einsum('ik,nij,jk->nk',w,C,w),1e-15);return np.log(z/z.sum(1,keepdims=True))
    return f(A),f(B)
def tangent(A,B):
    ref=expm(logm(A).mean(0));W=symfunc(ref,lambda v:np.maximum(v,1e-12)**(-.5));ii,jj=np.triu_indices(A.shape[1]);wt=np.where(ii==jj,1,np.sqrt(2))
    def f(C):return logm(W@C@W)[...,ii,jj]*wt
    return f(A),f(B)
def main():
    p=argparse.ArgumentParser();p.add_argument('--input-dir',type=Path,default=Path('.'));p.add_argument('--out',type=Path,default=Path('v7a'));a=p.parse_args();out=a.out;out.mkdir(exist_ok=True,parents=True);path=a.input_dir/'BCI_VALID_results_v2.zip'
    with zipfile.ZipFile(path) as z:
        q=pd.read_csv(z.open('trial_qc_v2.csv')).sort_values(['subject','run','onset_s']);ix=pd.read_csv(z.open('features_index.csv'));X=dict(np.load(io.BytesIO(z.read('features_v2.npz'))))
    q['position']=q.groupby(['subject','run']).cumcount()+1;q['pair']=(q.position-1)//2+1;q['slot']=(q.position-1)%2+1;ix['row']=np.arange(len(ix));k=['subject','run','trial','label'];q=q.merge(ix[k+['row']],on=k,how='left',validate='one_to_one')
    subs=np.array(sorted(q.subject.unique()));fm={s:j for j,(_,t) in enumerate(KFold(5,shuffle=True,random_state=SEED).split(subs)) for s in subs[t]};q['fold']=q.subject.map(fm);rows=[]
    with threadpool_limits(limits=2):
        for lim in [250,500,1000]:
            v=q[q[f'pass{lim}']&q.row.notna()].copy();p=v.groupby(['subject','run','pair']).label.agg(['size','nunique']);keys=p[(p['size']==2)&(p['nunique']==2)].index;v=v.set_index(['subject','run','pair']).loc[keys].reset_index();v.row=v.row.astype(int)
            for cond,g in v.groupby('condition'):
                for fold in range(5):
                    for run in sorted(g.run.unique()):
                        tr=g[(g.fold!=fold)&(g.run!=run)];te=g[(g.fold==fold)&(g.run==run)]
                        if te.empty:continue
                        y=tr.label.to_numpy();assert not set(tr.subject)&set(te.subject)
                        for roi in ['motor','posterior']:
                            C=X[roi+'_csp'].astype(float);dim=C.shape[1];C=.95*C+.05*np.eye(dim)[None,:,:]/dim;A=C[tr.row];B=C[te.row]
                            for name in ['CSP_LDA','TS_LR']:
                                if name=='CSP_LDA':
                                    x,b=csp(A,B,y);model=LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto').fit(x,y);pr=model.predict_proba(b)[:,1]
                                else:
                                    x,b=tangent(A,B);sc=StandardScaler().fit(x);model=LogisticRegression(C=.1,max_iter=500).fit(sc.transform(x),y);pr=model.predict_proba(sc.transform(b))[:,1]
                                for s,r,slot,lab,pp in zip(te.subject,te.run,te.slot,te.label,pr):rows.append(dict(threshold=lim,condition=cond,subject=s,run=r,slot=slot,model=name,region=roi,label=lab,p=pp))
            print('covariance QC',lim,flush=True)
    p=pd.DataFrame(rows);p.to_csv(out/'covariance_trial_predictions.csv.gz',index=False,compression='gzip');res=[]
    for key,g in p.groupby(['threshold','condition','subject','slot','model','region']):
        if len(g)>=4 and set(g.label)=={0,1}:res.append(dict(zip(['threshold','condition','subject','slot','model','region'],key))|dict(n_trials=len(g),BA=ba(g.label,g.p),bits=loss(g.label,g.p).mean()))
    m=pd.DataFrame(res);m.to_csv(out/'covariance_participant_metrics.csv',index=False);w=m.pivot(index=['threshold','condition','subject','model','region'],columns='slot',values=['BA','bits']).dropna();r=[]
    for k,g in w.groupby(level=['threshold','condition','model','region']):
        for mt in ['BA','bits']:
            for co,x in [('slot1',g[mt][1]),('slot2',g[mt][2]),('slot2-slot1',g[mt][2]-g[mt][1])]:r.append(dict(zip(['threshold','condition','model','region'],k))|dict(metric=mt,contrast=co)|boot(x))
    pd.DataFrame(r).to_csv(out/'covariance_summary.csv',index=False);(out/'covariance_manifest.json').write_text(json.dumps(dict(seed=SEED,input_sha256=hashlib.sha256(path.read_bytes()).hexdigest()),indent=2));print('Covariance models completed',flush=True)
if __name__=='__main__':main()
