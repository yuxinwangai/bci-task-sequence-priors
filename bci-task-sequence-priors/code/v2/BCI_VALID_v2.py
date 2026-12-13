#!/usr/bin/env python3
"""BCI-VALID stage 2: post-pilot methods audit, local EDF cache only.
Copy into the existing BCI_VALID_start directory and use its .venv.
All analyses are exploratory until locked on an independent external cohort.
"""
from pathlib import Path
import argparse, json, zipfile, sys, warnings
import numpy as np
import pandas as pd
import mne
from scipy.signal import butter, sosfiltfilt
from scipy.linalg import eigh
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import balanced_accuracy_score
import bci_valid as v1

RUNS=v1.RUNS
MOTOR=v1.REGIONS['motor']; POST=v1.REGIONS['posterior']; CH=MOTOR+POST
SEED=20261202
THRESHOLDS=(250,500,1000) # microvolts, fixed diagnostic sensitivity grid; not tuned by BA
PRIMARY=500
PRE=(-2,-.5); EARLY=(.05,.8); LATE=(1.,3.5)
MOT_NAMES=['motor_power','motor_erd','motor_csp','motor_laplacian','pre_motor']
POST_NAMES=['posterior_power','posterior_erd','posterior_csp','early_posterior']
METHODS=MOT_NAMES+POST_NAMES
mne.set_log_level('ERROR')

def window(x,fs,t,w):
    return x[:,int(round((t+w[0])*fs)):int(round((t+w[1])*fs))]

def logs(x,fs):
    return np.concatenate([np.log10(v1.power(x,fs,(8,13))),np.log10(v1.power(x,fs,(14,30)))])

def cov(x,fs):
    # Filtering an isolated post-cue window prevents importing the early cue or prior rest.
    sos=butter(4,[8,30],btype='bandpass',fs=fs,output='sos')
    z=sosfiltfilt(sos,x,axis=-1); z-=z.mean(axis=-1,keepdims=True)
    c=z@z.T
    return c/max(np.trace(c),1e-30)

def lap(x):
    idx={c:i for i,c in enumerate(MOTOR)}
    return np.vstack([x[idx['C3']]-x[[idx[c] for c in ('C1','C5','FC3','CP3')]].mean(0),
                      x[idx['C4']]-x[[idx[c] for c in ('C2','C6','FC4','CP4')]].mean(0)])

def extract(raw,s,r):
    raw=raw.copy().pick('eeg'); names=[v1.norm(x) for x in raw.ch_names]
    if len(set(names))!=len(names) or not set(CH).issubset(names): raise ValueError('invalid channel names')
    fs=float(raw.info['sfreq']); x=raw.get_data()*1e6 # microvolts throughout v2
    ix=[names.index(c) for c in CH]; im=len(MOTOR)
    # Samplewise median reference; nonfinite/flat whole-run channels excluded from reference.
    finite=np.isfinite(x).all(axis=1)
    good=finite & (np.nanstd(x,axis=1)>0.05)
    if good.sum()<32: raise ValueError('fewer than 32 non-flat finite channels')
    ref=x-np.median(x[good],axis=0,keepdims=True)
    car=x-np.mean(x,axis=0,keepdims=True)
    ann=[(float(a)-float(raw.first_time),float(d),str(l)) for a,d,l in zip(raw.annotations.onset,raw.annotations.duration,raw.annotations.description)]
    entries=[]; rows=[]
    for i,(t,d,lab) in enumerate(ann):
        if lab not in ('T1','T2'): continue
        base={'subject':s,'run':r,'condition':RUNS[r],'trial':i,'onset_s':t,'label':int(lab=='T2'),'sfreq':fs}
        q=dict(base); reason=''
        if t+PRE[0]<0 or t+LATE[1]>x.shape[1]/fs or d<LATE[1]: reason='window_outside_record_or_trial'
        if not reason and not any(l=='T0' and a<=t+PRE[0]+1/fs and a+dur>=t+PRE[1]-1/fs for a,dur,l in ann): reason='no_verified_preceding_rest'
        if reason:
            entries.append(dict(q,reason=reason,pass250=False,pass500=False,pass1000=False));continue
        # Compare the same 26 channels and windows as v1, versus the fixed 18-channel matched ROI.
        old_ix=[names.index(c) for c in set(sum(v1.REGIONS.values(),[]))]
        old=np.concatenate([window(car,fs,t,w)[old_ix] for w in (PRE,EARLY,LATE)],axis=1)
        a,b,c=[window(ref,fs,t,w)[ix] for w in (PRE,EARLY,LATE)]
        xx=np.concatenate((a,b,c),axis=1)
        q.update(old_car_max_ptp=float(np.max(np.ptp(old,axis=1))),roi_raw_max_ptp=float(np.max(np.ptp(np.concatenate([window(x,fs,t,w)[ix] for w in (PRE,EARLY,LATE)],axis=1),axis=1))),roi_robust_max_ptp=float(np.max(np.ptp(xx,axis=1))),n_reference_channels=int(good.sum()))
        valid=np.isfinite(xx).all() and all(np.min(np.std(w,axis=1))>.05 for w in (a,b,c)) and good[ix].all()
        for lim in THRESHOLDS:q[f'pass{lim}']=bool(valid and q['roi_robust_max_ptp']<=lim)
        q['reason']='' if q['pass500'] else ('nonfinite_or_flat' if not valid else 'roi_amplitude')
        entries.append(q)
        if not q['pass1000']: continue
        am,ap=a[:im],a[im:]; bm,bp=b[:im],b[im:]; cm,cp=c[:im],c[im:]
        mpre=logs(am,fs); mlate=logs(cm,fs); ppre=logs(ap,fs); plate=logs(cp,fs)
        # Absolute bandpower and baseline-normalized ERD are both evaluated, not selected on results.
        feat={'motor_power':mlate,'motor_erd':10*(mlate-mpre),'posterior_power':plate,'posterior_erd':10*(plate-ppre),'pre_motor':mpre,'motor_laplacian':logs(lap(cm),fs),'early_posterior':np.stack([np.mean(seg,axis=1) for seg in np.array_split(bp-ap.mean(1,keepdims=True),4,axis=1)],axis=1).ravel(),'motor_csp':cov(cm,fs),'posterior_csp':cov(cp,fs)}
        # Positive = more contralateral than ipsilateral suppression in the mu band.
        feat['mu_delta']=float(10*(mlate-mpre)[MOTOR.index('C3')]-10*(mlate-mpre)[MOTOR.index('C4')]);
        rows.append((q,feat))
    return entries,rows

def mdl():return make_pipeline(StandardScaler(),LogisticRegression(C=1,class_weight='balanced',max_iter=1000,random_state=SEED))

def score(tr,te,name):
    y=np.array([r[0]['label'] for r in tr]); yt=np.array([r[0]['label'] for r in te]);
    if len(y)<12 or len(yt)<4 or min(np.bincount(y,minlength=2))<3 or min(np.bincount(yt,minlength=2))<1:return np.nan
    x=np.stack([r[1][name] for r in tr]); xt=np.stack([r[1][name] for r in te]);
    if name.endswith('_csp'):
        # Fit CSP using only training covariance matrices, with fixed shrinkage.
        a=x[y==0].mean(0); b=x[y==1].mean(0); n=a.shape[0]; eye=np.eye(n)/n
        a=.95*a+.05*eye;b=.95*b+.05*eye
        _,w=eigh(a,a+b);w=w[:,[0,1,-2,-1]]
        def transform(z):
            p=np.einsum('ik,nij,jk->nk',w,z,w);p=np.maximum(p,1e-15);return np.log(p/p.sum(1,keepdims=True))
        x,xt=transform(x),transform(xt)
    model=mdl();model.fit(x,y);return balanced_accuracy_score(yt,model.predict(xt))

def run_cv(rows,name):
    runs=sorted(set(r[0]['run'] for r in rows));
    if len(runs)!=3:return np.nan
    v=[score([r for r in rows if r[0]['run']!=k],[r for r in rows if r[0]['run']==k],name) for k in runs]
    return float(np.mean(v)) if np.isfinite(v).all() else np.nan

def contrast(rows,name):
    return np.mean([r[1][name] for r in rows if r[0]['label']==1],axis=0)-np.mean([r[1][name] for r in rows if r[0]['label']==0],axis=0)

def cosine(a,b):
    denom=np.linalg.norm(a)*np.linalg.norm(b);return float(a@b/denom) if denom>0 else np.nan

def lat(rows):
    a=[r[1]['mu_delta'] for r in rows if r[0]['label']==0];b=[r[1]['mu_delta'] for r in rows if r[0]['label']==1];return float((np.mean(a)-np.mean(b))/2)

def evaluate(allrows):
    res=[]; by={}
    for r in allrows:by.setdefault(r[0]['subject'],[]).append(r)
    for lim in THRESHOLDS:
        for s,rs in sorted(by.items()):
            rs=[r for r in rs if r[0][f'pass{lim}']];me=[r for r in rs if r[0]['condition']=='ME'];mi=[r for r in rs if r[0]['condition']=='MI']
            # Both task conditions and all six runs, each with both labels and >=4 trials.
            n={k:sum(r[0]['run']==k for r in rs) for k in RUNS}
            if any(n[k]<4 or len({r[0]['label'] for r in rs if r[0]['run']==k})<2 for k in RUNS):continue
            out={'subject':s,'threshold_uV':lim,'n_ME':len(me),'n_MI':len(mi),'ME_mu_laterality_dB':lat(me),'MI_mu_laterality_dB':lat(mi)}
            for name in METHODS:
                out['ME_'+name+'_BA']=run_cv(me,name);out['MI_'+name+'_BA']=run_cv(mi,name);out['ME_to_MI_'+name+'_BA']=score(me,mi,name)
            # Alignment measured in first pair only; independent decoding in remaining four runs.
            a=[r for r in me if r[0]['run']==3];b=[r for r in mi if r[0]['run']==4]
            for name in ('motor_erd','motor_power'):
                out['first_pair_'+name+'_alignment']=cosine(contrast(a,name),contrast(b,name))
                out['later_pairs_'+name+'_transfer_BA']=score([r for r in me if r[0]['run']!=3],[r for r in mi if r[0]['run']!=4],name)
            res.append(out)
    return pd.DataFrame(res)

def summary(m):
    rng=np.random.default_rng(SEED);out=[];cor=[]
    if m.empty:return pd.DataFrame(),pd.DataFrame()
    for lim,g in m.groupby('threshold_uV'):
        g=g.copy()
        g['MI_early_posterior_minus_motor_erd_BA']=g.MI_early_posterior_BA-g.MI_motor_erd_BA
        g['MI_early_posterior_minus_motor_csp_BA']=g.MI_early_posterior_BA-g.MI_motor_csp_BA
        for key in g.columns.difference(['subject','threshold_uV','n_ME','n_MI']):
            a=g[key].dropna().to_numpy();n=len(a)
            if not n:continue
            ci=np.quantile(a[rng.integers(0,n,(4000,n))].mean(1),[.025,.975]) if n>1 else [np.nan,np.nan]
            out.append(dict(threshold_uV=lim,metric=key,n=n,mean=a.mean(),median=np.median(a),CI_low=ci[0],CI_high=ci[1]))
        for name in ('motor_erd','motor_power'):
            h=g[['first_pair_'+name+'_alignment','later_pairs_'+name+'_transfer_BA']].dropna()
            rho,p=spearmanr(h.iloc[:,0],h.iloc[:,1]) if len(h)>2 else (np.nan,np.nan)
            cor.append(dict(threshold_uV=lim,feature=name,n=len(h),spearman_rho=rho,p_exploratory=p))
    return pd.DataFrame(out),pd.DataFrame(cor)

def selftest():
    rng=np.random.default_rng(42);fs=160;names=sorted(set(sum(v1.REGIONS.values(),[]))|{f'X{i}' for i in range(40)})
    rows=[];qc=[]
    for r in RUNS:
        x=rng.normal(0,5e-6,(len(names),96*fs));on=[];dur=[];labs=[]
        for i in range(12):
            t=i*8;on.extend([t,t+4]);dur.extend([4,4]);labs.extend(['T0','T1' if i%2==0 else 'T2']);
            j=names.index('C4' if i%2==0 else 'C3');z=np.arange(4*fs)/fs;x[j,int((t+4)*fs):int((t+8)*fs)]+=10e-6*np.sin(2*np.pi*10*z)
        raw=mne.io.RawArray(x,mne.create_info(names,fs,'eeg'),verbose=False);raw.set_annotations(mne.Annotations(on,dur,labs));a,b=extract(raw,1,r);qc+=a;rows+=b
    assert len(rows)==72 and all(q['pass500'] for q in qc)
    m=evaluate(rows);assert len(m)==3 and np.isfinite(m.MI_motor_csp_BA).all();summary(m)
    print('V2 synthetic software self-test passed; no scientific estimates generated.')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--raw',type=Path,default=Path('raw'));ap.add_argument('--out',type=Path,default=Path('results_v2'));ap.add_argument('--self-test',action='store_true');args=ap.parse_args()
    if args.self_test:selftest();return
    files=[(s,r,args.raw/f'S{s:03d}'/f'S{s:03d}R{r:02d}.edf') for s in range(1,110) for r in RUNS]
    missing=[str(p) for s,r,p in files if not p.is_file()]
    if missing:raise SystemExit(f'{len(missing)} EDF files missing. Run in the original BCI_VALID_start folder (raw/ directory required). First missing: {missing[0]}')
    qc=[];rows=[];runs=[]
    for n,(s,r,p) in enumerate(files,1):
        try:
            raw=mne.io.read_raw_edf(p,preload=True,verbose=False);a,b=extract(raw,s,r);qc+=a;rows+=b;runs.append(dict(subject=s,run=r,status='read',candidate=len(a),pass500=sum(x['pass500'] for x in a)))
        except Exception as e:runs.append(dict(subject=s,run=r,status='failed',error=str(e)))
        if n%12==0 or n==len(files):print(f'Processed {n}/{len(files)}, candidate trials={len(qc)}, primary eligible={sum(x["pass500"] for x in qc)}',flush=True)
    args.out.mkdir(parents=True,exist_ok=True)
    q=pd.DataFrame(qc);q.to_csv(args.out/'trial_qc_v2.csv',index=False);pd.DataFrame(runs).to_csv(args.out/'run_qc_v2.csv',index=False)
    # Save compact numeric features and covariance arrays for subsequent local re-analysis.
    if rows:
        meta=pd.DataFrame([r[0] for r in rows]);meta.to_csv(args.out/'features_index.csv',index=False)
        np.savez_compressed(args.out/'features_v2.npz',**{k:np.stack([r[1][k] for r in rows]).astype(np.float32) for k in METHODS+['mu_delta']})
    m=evaluate(rows);m.to_csv(args.out/'participant_metrics_v2.csv',index=False);sm,cor=summary(m);sm.to_csv(args.out/'summary_v2.csv',index=False);cor.to_csv(args.out/'independent_alignment_v2.csv',index=False)
    stat={'stage':'post-pilot methods audit; exploratory','n_files':len(files),'n_read':sum(r['status']=='read' for r in runs),'n_trials':len(q),'thresholds_uV':list(THRESHOLDS),'primary_uV':PRIMARY,'eligible_trials':{str(k):int(q[f'pass{k}'].sum()) if len(q) else 0 for k in THRESHOLDS},'complete_subjects':{str(k):int((m.threshold_uV==k).sum()) if len(m) else 0 for k in THRESHOLDS},'motor_channels':MOTOR,'posterior_channels':POST,'windows_s':{'pre':PRE,'early':EARLY,'late':LATE},'python':sys.version,'mne':mne.__version__,'numpy':np.__version__,'note':'No clinical inference. Thresholds are sensitivity analyses, not accuracy optimization. Cue-dependent tasks; ME is a positive control but not pure intention ground truth.'}
    (args.out/'status_v2.json').write_text(json.dumps(stat,indent=2));
    z=args.out.parent/'BCI_VALID_results_v2.zip'
    with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as zz:
        for p in sorted(args.out.iterdir()):
            if p.is_file():zz.write(p,p.name)
        zz.write(Path(__file__).resolve(),'BCI_VALID_v2.py')
    print(json.dumps(stat,indent=2));print('Output:',z.resolve())
    if m.empty:sys.exit(2)
if __name__=='__main__':main()
