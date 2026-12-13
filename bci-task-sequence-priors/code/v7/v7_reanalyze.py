#!/usr/bin/env python3
"""V7A: exploratory analyses using previously uploaded real data only."""
import argparse, hashlib, json, re, sys, zipfile
from pathlib import Path
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
SEED=20261203

def boot(x):
    x=np.asarray(x,float);x=x[np.isfinite(x)];n=len(x)
    if not n:return dict(n_subjects=0,mean=np.nan,CI_low=np.nan,CI_high=np.nan)
    b=x[np.random.default_rng(SEED).integers(0,n,(20000,n))].mean(1)
    return dict(n_subjects=n,mean=x.mean(),CI_low=np.quantile(b,.025),CI_high=np.quantile(b,.975))
def read(path,name):
    with zipfile.ZipFile(path) as z:return pd.read_csv(z.open(name))
def loss(y,p):
    p=np.clip(p,1e-8,1-1e-8);return -(y*np.log2(p)+(1-y)*np.log2(1-p))
def ba(y,p):
    y=np.asarray(y);p=np.asarray(p);return float(np.mean([(p[y==c]>=.5).mean() if c else (p[y==c]<.5).mean() for c in (0,1)])) if set(y)=={0,1} else np.nan

def blocks(root):
    e=read(root/'BCI_VALID_results_v3.zip','event_sequences.csv');q=read(root/'BCI_VALID_results_v2.zip','trial_qc_v2.csv');rr=[];audit=[];ns={'nm000158':40,'nm000250':40,'nm000329':72,'nm000338':100}
    for (ds,s,rec),g in e.groupby(['dataset','subject','recording']):
        y=g.sort_values('position').label.to_numpy(int);reason=''
        if ds=='nm000158' and s in {'sub-5','sub-15','sub-49'}:reason='previously flagged duplicate candidates'
        elif len(y)!=ns[ds] or y.sum()*2!=len(y):reason='not complete nominal balanced sequence'
        key=re.sub(r'sub-[^/_]+','sub',rec);day=-1;phase='all'
        if ds=='nm000338':day=int(re.search(r'/ses-(\d+)/',rec).group(1));phase=re.search(r'acq-(train|test)_',rec).group(1);key=phase
        audit.append(dict(dataset=ds,subject=s,recording=rec,n_original=len(y),n_used=len(y) if not reason else 0,reason=reason))
        if not reason:rr.append(dict(dataset=ds,phase=phase,subject=s,recording=rec,day=day,key=key,y=y))
    for (s,r),g in q.groupby(['subject','run']):
        y=g.sort_values('onset_s').label.to_numpy(int);n=len(y);ds='EEGMMIDB_'+str(g.condition.iloc[0]);reason=''
        if n!=15:reason='not nominal 15-task run'
        else:
            y=y[:14]
            if y.sum()!=7:reason='14-task prefix not balanced'
        audit.append(dict(dataset=ds,subject=str(s),recording=f'{s}_{r}',n_original=n,n_used=len(y) if not reason else 0,reason=reason))
        if not reason:rr.append(dict(dataset=ds,phase='all',subject=str(s),recording=f'{s}_{r}',day=-1,key=str(r),y=y))
    return pd.DataFrame(rr),pd.DataFrame(audit)

def sequence_analysis(root,out,perms):
    b,a=blocks(root);a.to_csv(out/'sequence_eligibility.csv',index=False);metrics=[];groups=[]
    for (ds,phase,key),g in b.groupby(['dataset','phase','key']):
        g=g.reset_index(drop=True);Y=np.stack(g.y);S=g.subject.to_numpy();D=g.day.to_numpy();M=S[:,None]!=S[None,:]
        if ds=='nm000338':M&=D[:,None]!=D[None,:]
        n=M.sum(1);ok=n>=3;Mf=M.astype(float);p=(Mf@Y+.5)/(n[:,None]+1);pr=np.c_[np.zeros(len(Y)),Y[:,:-1]];ph=p.copy();pc=p.copy()
        for prev in (0,1):
            z=(pr[:,1:]==prev).astype(float);ct=Mf@z;sy=Mf@(z*Y[:,1:]);pp=(sy.sum(1)+.5)/(ct.sum(1)+1);ph[:,1:]=np.where(pr[:,1:]==prev,pp[:,None],ph[:,1:]);cp=(sy+2*p[:,1:])/(ct+2);pc[:,1:]=np.where(pr[:,1:]==prev,cp,pc[:,1:])
        ph[:,0]=.5;quota=(Y.shape[1]/2-np.c_[np.zeros(len(Y)),np.cumsum(Y[:,:-1],axis=1)])/(Y.shape[1]-np.arange(Y.shape[1]))
        for j in np.flatnonzero(ok):
            seq=Y[j];seen=(Y[M[j]]==seq).all(1).any()
            for name,P in [('constant',np.full_like(p,.5)),('position',p),('history',ph),('position_history',pc),('known_balanced_quota',quota)]:
                ll=loss(seq,P[j]).mean();metrics.append(dict(dataset=ds,phase=phase,key=key,subject=S[j],recording=g.recording.iloc[j],model=name,n_trials=Y.shape[1],n_train_blocks=int(n[j]),exact_sequence_seen=seen,BA=ba(seq,P[j]),bits_per_trial=ll,gain_bits_per_trial=1-ll))
        groups.append((ds,phase,Y,S,Mf,n,ok))
    r=pd.DataFrame(metrics);r.to_csv(out/'sequence_block_metrics.csv',index=False);res=[]
    for (ds,ph,model),g in r.groupby(['dataset','phase','model']):
        for m in ['BA','bits_per_trial','gain_bits_per_trial']:res.append(dict(dataset=ds,phase=ph,model=model,metric=m,n_blocks=len(g),n_trials=int(g.n_trials.sum()),**boot(g.groupby('subject')[m].mean())))
    pd.DataFrame(res).to_csv(out/'sequence_summary.csv',index=False)
    # Diagnostic reference distributions; not reconstructed original randomizers.
    rng=np.random.default_rng(SEED);null=[];details=[]
    for (ds,ph),g in r[r.model=='position'].groupby(['dataset','phase']):
        if ds=='nm000158':continue
        gg=[x for x in groups if x[:2]==(ds,ph)];counts=g.groupby('subject').size();ns=len(counts);obs=g.groupby('subject').gain_bits_per_trial.mean().mean()
        for mode in ['balanced_shuffle','pair_preserving_shuffle']:
            vals=[]
            for i in range(perms):
                total=0.
                for _,_,Y,S,Mf,n,ok in gg:
                    nr,nc=Y.shape
                    if mode=='balanced_shuffle':yy=np.take_along_axis(Y,np.argsort(rng.random(Y.shape),axis=1),axis=1)
                    else:
                        a=Y.reshape(nr,nc//2,2);ix=np.argsort(rng.random((nr,nc//2)),axis=1);a=np.take_along_axis(a,ix[:,:,None],axis=1);f=rng.random(a.shape[:2])<.5;yy=np.where(f[:,:,None],a[:,:,::-1],a).reshape(nr,nc)
                    pp=(Mf@yy+.5)/(n[:,None]+1);v=1-loss(yy,pp).mean(1);total+=np.sum(v[ok]/np.array([counts[s] for s in S[ok]]))/ns
                vals.append(total)
            vals=np.array(vals);null.append(dict(dataset=ds,phase=ph,reference_null=mode,permutations=perms,observed_gain_bits=obs,null_mean=vals.mean(),null_95_low=np.quantile(vals,.025),null_95_high=np.quantile(vals,.975),upper_tail_fraction=(1+np.sum(vals>=obs))/(perms+1)));details.extend(dict(dataset=ds,phase=ph,reference_null=mode,replicate=i,gain_bits=v) for i,v in enumerate(vals))
        print('sequence nulls',ds,ph,flush=True)
    pd.DataFrame(null).to_csv(out/'sequence_reference_nulls.csv',index=False);pd.DataFrame(details).to_csv(out/'sequence_reference_draws.csv.gz',index=False,compression='gzip')

def standardization(root,out):
    with zipfile.ZipFile(root/'BCI_VALID_V6_extended_results.zip') as z:
        fn=[x for x in z.namelist() if x.endswith('openbmi_trial_predictions.csv.gz')][0];r=pd.read_csv(z.open(fn),compression='gzip')
    names=['position_raw','LR_early_late_EEG','LR_EEG_position','HGB_early_late_EEG','HGB_EEG_position'];r=r[r.model.isin(names)].copy();r['correct']=((r.p>=.5)==r.label);r['bits']=loss(r.label,r.p)
    z=r[r.model=='position_raw'].copy();assert len(z)==7579 and (r.groupby('model').size()==len(z)).all()
    support=z.groupby(['subject','day','label','discordant']).size().unstack(['label','discordant'],fill_value=0).reindex(columns=pd.MultiIndex.from_product([[0,1],[False,True]],names=['label','discordant']),fill_value=0);support.columns=['y0_agree','y0_conflict','y1_agree','y1_conflict'];support['four_cell_min']=support.min(1);support['eligible_min3']=support.four_cell_min>=3;support.to_csv(out/'openbmi_standardization_support.csv')
    valid=set(support[support.eligible_min3].index);r=r[[(s,d) in valid for s,d in zip(r.subject,r.day)]];rows=[]
    for (s,d,m),g in r.groupby(['subject','day','model']):
        cells=g.groupby(['label','discordant'])[['correct','bits']].mean();assert len(cells)==4
        ac=cells.xs(False,level='discordant').mean(0);di=cells.xs(True,level='discordant').mean(0)
        for pi in [0,.1,.25,.5,.75,.9,1]:
            p=ac*(1-pi)+di*pi;rows.append(dict(subject=s,day=d,model=m,target_conflict_fraction=pi,n_trials=len(g),BA_standardized=p.correct,LL_bits_standardized=p.bits))
    x=pd.DataFrame(rows);x.to_csv(out/'openbmi_standardized_block_metrics.csv',index=False);res=[];contr=[]
    for (m,pi),g in x.groupby(['model','target_conflict_fraction']):
        for met in ['BA_standardized','LL_bits_standardized']:res.append(dict(model=m,target_conflict_fraction=pi,metric=met,n_blocks=len(g),**boot(g.groupby('subject')[met].mean())))
    for pi,g in x.groupby('target_conflict_fraction'):
        w=g.pivot(index=['subject','day'],columns='model',values=['BA_standardized','LL_bits_standardized'])
        for a,b in [('LR_early_late_EEG','LR_EEG_position'),('HGB_early_late_EEG','HGB_EEG_position')]:
            for met in ['BA_standardized','LL_bits_standardized']:contr.append(dict(contrast=b+' minus '+a,target_conflict_fraction=pi,metric=met,n_blocks=len(w),**boot((w[met][b]-w[met][a]).groupby('subject').mean())))
    pd.DataFrame(res).to_csv(out/'openbmi_standardized_summary.csv',index=False);pd.DataFrame(contr).to_csv(out/'openbmi_standardized_contrasts.csv',index=False);print('standardized',len(valid),'blocks',len(set(s for s,d in valid)),'subjects',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--input-dir',type=Path,default=Path('.'));p.add_argument('--out',type=Path,default=Path('v7a'));p.add_argument('--permutations',type=int,default=999);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=2):sequence_analysis(a.input_dir,a.out,a.permutations);standardization(a.input_dir,a.out)
    files=['BCI_VALID_results_v3.zip','BCI_VALID_results_v2.zip','BCI_VALID_V6_extended_results.zip'];(a.out/'manifest.json').write_text(json.dumps(dict(seed=SEED,permutations=a.permutations,python=sys.version,numpy=np.__version__,pandas=pd.__version__,inputs={f:hashlib.sha256((a.input_dir/f).read_bytes()).hexdigest() for f in files}),indent=2));print('V7A completed',flush=True)
if __name__=='__main__':main()
