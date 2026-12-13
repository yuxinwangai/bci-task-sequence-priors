#!/usr/bin/env python3
"""BCI-VALID: source EDF stage-marker audit, not a label repair routine.
Run in BCI_VALID_start with existing nm000158.zip. No network needed.
Only extract features if the complete observed stimulus-code sequence matches
the original template and local stage durations pass predefined checks.
"""
import argparse, io, json, re, shutil, tempfile, zipfile, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import welch

EXCLUDE={5,15,49}
MOTOR=['C3','C4','CP3','CP4','FC3','FC4','CZ']
POST=['O1','O2','OZ','P3','P4','PZ']
TOL=.35

def norm(s):
    return re.sub('[^A-Z0-9]','',str(s).upper().replace('EEG ',''))

def template_table(b):
    d=pd.read_csv(io.BytesIO(b),sep='\t')
    for c in ['value','trial_type']:
        if c not in d: raise ValueError(f'template missing {c}')
        d[c]=pd.to_numeric(d[c],errors='raise')
    d=d[d.value.isin([1,2,3])].copy().reset_index(drop=True)
    if len(d)!=120: raise ValueError(f'expected 120 template stage rows, got {len(d)}')
    c=d.value.to_numpy(dtype=int).reshape(40,3)
    y=d.trial_type.to_numpy(dtype=int).reshape(40,3)
    if not np.all(c==[1,2,3]) or not np.all(y==y[:,:1]) or set(y[:,0])!={1,2}:
        raise ValueError('source template not 40 consistent instruction/imagery/break triplets')
    if not np.array_equal(np.bincount(y[:,0],minlength=3)[1:], [20,20]):
        raise ValueError('template class counts not 20/20')
    return d, y[:,0]-1

def pulses(x):
    x=np.asarray(x,float)
    codes=np.zeros(len(x),dtype=int)
    for v in (1,2,3): codes[np.isclose(x,v,atol=1e-3,rtol=0)]=v
    starts=np.flatnonzero((codes!=0)&np.r_[True,codes[1:]!=codes[:-1]])
    return starts,codes[starts]

def power(x,fs):
    fr,p=welch(x,fs=fs,nperseg=min(x.shape[-1],round(fs)),axis=-1)
    return np.concatenate([np.log10(np.maximum(p[:,(fr>=lo)&(fr<=hi)].mean(1),1e-15)) for lo,hi in [(8,13),(14,30)]])

def predict(x,y,xt):
    mu=x.mean(0);sd=x.std(0);sd[sd<1e-12]=1
    x=(x-mu)/sd;xt=(xt-mu)/sd
    w=1/np.bincount(y,minlength=2)[y];w/=w.mean()
    xm=np.average(x,axis=0,weights=w); zz=x-xm
    b=np.linalg.solve(zz.T@(w[:,None]*zz)+10*np.eye(x.shape[1]),zz.T@(w*(y-.5)))
    return ((xt-xm)@b>=0).astype(int)

def metrics(f):
    res=[]
    if f.empty:return pd.DataFrame()
    for lim in [250,500,1000]:
        for sub,g in f[f[f'pass{lim}']].groupby('subject'):
            y=g.label.to_numpy(int);blocks=g.block.to_numpy(int)
            if len(y)<20 or min(np.bincount(y,minlength=2))<5 or len(set(blocks))<4: continue
            for prefix in ['break_motor','break_posterior','instruction_motor','instruction_posterior','MI_early_motor','MI_early_posterior','MI_late_motor','MI_late_posterior']:
                cols=[c for c in g if c.startswith(prefix+'_')]
                X=g[cols].to_numpy(float);p=np.full(len(y),-1)
                for b in sorted(set(blocks)):
                    tr=blocks!=b;te=~tr
                    if min(np.bincount(y[tr],minlength=2))<3:continue
                    p[te]=predict(X[tr],y[tr],X[te])
                if np.any(p<0):continue
                res.append(dict(subject=sub,threshold_uV=lim,feature=prefix,n_trials=len(y),BA=.5*((p[y==0]==0).mean()+(p[y==1]==1).mean())))
    return pd.DataFrame(res)

def extract(x,fs,t,y,sub):
    # t is observed starts of instruction, imagery, break, in seconds.
    rows=[];features=[]
    for i in range(1,40):
        ins,mi,br=t[i];prevbr=t[i-1,2]
        nextins=t[i+1,0] if i<39 else x.shape[1]/fs
        # Local validation: phase boundaries must support the windows, not a synthetic grid.
        durations=[ins-prevbr,mi-ins,br-mi,nextins-br]
        good=all(abs(a-b)<=TOL for a,b in zip(durations,[2,2,4,2]))
        q=dict(subject=sub,position=i+1,label=int(y[i]),previous_label=int(y[i-1]),block=i//8,
               instruction_s=ins,MI_s=mi,break_s=br,prev_break_s=prevbr,
               preceding_break_duration_s=durations[0],instruction_duration_s=durations[1],
               MI_duration_s=durations[2],break_duration_s=durations[3],
               stage_timing_ok=bool(good),reason='')
        vv={};ptp=0.
        if not good:q['reason']='local stage timing differs from documented 2/4/2 s'
        else:
            for name,lo,hi in [('break',prevbr+.2,prevbr+1.8),('instruction',ins+.2,ins+1.8),('MI_early',mi+.05,mi+.8),('MI_late',mi+1.,mi+3.5)]:
                j,k=round(lo*fs),round(hi*fs)
                if j<0 or k>x.shape[1] or k<=j:q['reason']='window out of range';break
                a=x[:,j:k]
                if not np.isfinite(a).all() or np.min(np.std(a,axis=1))<.05:q['reason']='flat/nonfinite channel';break
                ptp=max(ptp,float(np.ptp(a,axis=1).max()))
                for region,ch,arr in [('motor',MOTOR,a[:len(MOTOR)]),('posterior',POST,a[len(MOTOR):])]:
                    p=power(arr,fs)
                    for k,v in enumerate(p):
                        vv[f'{name}_{region}_{"mu" if k<len(ch) else "beta"}_{ch[k%len(ch)]}']=float(v)
        q['max_ptp_uV']=ptp
        for lim in [250,500,1000]:q[f'pass{lim}']=not q['reason'] and ptp<=lim
        rows.append(q)
        if q['pass1000']:features.append({**q,**vv})
    return rows,features

def selftest():
    b=('value\ttrial_type\n'+'\n'.join(f'{k}\t{1+i%2}' for i in range(40) for k in (1,2,3))).encode()
    d,y=template_table(b)
    fs=500; t=np.array([[8*i,8*i+2,8*i+6] for i in range(40)],float)
    stim=np.zeros(160000)
    for j,k in zip((t.ravel()*fs).astype(int),d.value):stim[j:j+3]=k
    s,c=pulses(stim);assert np.array_equal(c,d.value) and np.array_equal(s,t.ravel()*fs)
    x=np.random.default_rng(7).normal(size=(13,160000))*5
    q,f=extract(x,fs,t,y,'sub-test');assert len(q)==len(f)==39
    t[5,1]+=2
    q,f=extract(x,fs,t,y,'sub-test');assert len(f)==38
    print('Synthetic stage marker and feature tests passed.')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,default=Path('nm000158.zip'))
    p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:selftest();return
    import mne
    if not a.input.is_file():raise SystemExit('Missing nm000158.zip in current folder')
    out=Path('BCI_VALID_results_v4_2.zip')
    audits=[];pr=[];qc=[];features=[];event_compare=[]
    with zipfile.ZipFile(a.input) as z:
        names=z.namelist()
        templ=[n for n in names if n.endswith('sourcedata/files/38516084')]
        if len(templ)!=1:raise SystemExit('Source event template 38516084 not uniquely present; do not infer trial labels.')
        b=z.read(templ[0]);d,y=template_table(b)
        expected=d.value.to_numpy(int)
        sources={}
        for n in names:
            m=re.search(r'(?:^|/)sourcedata/sub-(\d+)/eeg/[^/]+_eeg\.edf$',n,re.I)
            if m:sources.setdefault(int(m.group(1)),[]).append(n)
        for i in range(1,51):
            if i in EXCLUDE:continue
            sub=f'sub-{i}'
            row={'subject':sub,'status':'failed','error':''}
            print('Auditing',sub,flush=True)
            try:
                ns=sources.get(i,[])
                if len(ns)!=1:raise ValueError(f'expected exactly one source EDF, found {len(ns)}')
                row['source_file']=ns[0]
                with tempfile.TemporaryDirectory() as td:
                    path=Path(td)/'source.edf'
                    with z.open(ns[0]) as fi,path.open('wb') as fo:shutil.copyfileobj(fi,fo)
                    raw=mne.io.read_raw_edf(path,preload=True,verbose=False,infer_types=True,stim_channel='')
                    fs=float(raw.info['sfreq']);row.update(fs=fs,n_samples=raw.n_times,channels=';'.join(raw.ch_names))
                    # Only explicitly identified stim channels or the original unnamed channel.
                    # If multiple candidates, do not select based on favorable EEG accuracy.
                    cand=[k for k,(nm,ty) in enumerate(zip(raw.ch_names,raw.get_channel_types())) if ty=='stim' or nm.strip()=='' or norm(nm) in {'STI','STIM','TRIGGER','STATUS','STI014'}]
                    row['stim_candidates']=';'.join(str(raw.ch_names[k]) or '<empty>' for k in cand)
                    if len(cand)!=1:raise ValueError(f'cannot uniquely identify source stimulus channel ({len(cand)} candidates)')
                    stim=raw.get_data(picks=[cand[0]])[0]
                    ix,co=pulses(stim)
                    row.update(n_pulses=len(ix),n_marker1=int((co==1).sum()),n_marker2=int((co==2).sum()),n_marker3=int((co==3).sum()),stim_min=float(stim.min()),stim_max=float(stim.max()),stim_unique_preview=';'.join(str(v) for v in np.unique(stim)[:20]))
                    for j,(ix1,c) in enumerate(zip(ix,co)):
                        pr.append(dict(subject=sub,pulse=j+1,sample=int(ix1),onset_s=float(ix1/fs),code=int(c)))
                    # Compare source MI pulse sequence to released BIDS timestamps without relabeling.
                    bids=[n for n in names if re.search(rf'(?:^|/)sub-0*{i}/ses-[^/]+/eeg/[^/]+_events\.tsv$',n) and 'sourcedata/' not in n]
                    if len(bids)==1:
                        bd=pd.read_csv(io.BytesIO(z.read(bids[0])),sep='\t')
                        bd=bd[bd.trial_type.isin(['left_hand','right_hand','left','right'])].sort_values('onset')
                        mi_times=ix[co==2]/fs
                        row['bids_MI_events']=len(bd)
                        for j in range(max(len(bd),len(mi_times))):
                            bt=float(bd.iloc[j].onset) if j<len(bd) else np.nan
                            st=float(mi_times[j]) if j<len(mi_times) else np.nan
                            event_compare.append(dict(subject=sub,ordinal=j+1,bids_onset_s=bt,source_MI_pulse_s=st,delta_s=st-bt))
                    if not np.array_equal(co,expected):
                        raise ValueError('observed stage sequence does not exactly match original template; no label repair performed')
                    t=ix.reshape(40,3)/fs
                    nms=[norm(n) for n in raw.ch_names]
                    if not set(MOTOR+POST).issubset(nms):raise ValueError('required EEG channels missing')
                    x=raw.get_data(picks=[nms.index(n) for n in MOTOR+POST])*1e6
                    qq,ff=extract(x,fs,t,y,sub);qc.extend(qq);features.extend(ff)
                    row.update(status='ok',timing_valid_trials=sum(q['stage_timing_ok'] for q in qq),pass500=sum(q['pass500'] for q in qq))
            except Exception as ex:row['error']=str(ex)
            audits.append(row)
    # Preserve outputs even if some source annotations are not recoverable.
    # No claim of independence from cue/history in this alternating experiment.
    ar=pd.DataFrame(audits);f=pd.DataFrame(features);mm=metrics(f)
    stat={'stage':'source EDF stage audit; exploratory','n_candidates':len(ar),'n_exact_template':int((ar.status=='ok').sum()),
          'n_trials_features':len(f),'n_with_metrics':int(mm.subject.nunique()) if len(mm) else 0,
          'excluded_known_duplicate_candidates':sorted(EXCLUDE),'timing_tolerance_s':TOL,
          'note':'Source EDF is a released preprocessed signal. No artificial timestamps or label repair. Comparisons by ordinal are diagnostic only if pulse counts or phase sequences mismatch. Current and previous label remain aliased; no cue-independent inference.'}
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as zz:
        for name,obj in [('source_recording_audit.csv',ar),('source_stim_pulses.csv',pd.DataFrame(pr)),('source_bids_time_comparison.csv',pd.DataFrame(event_compare)),('source_trial_qc.csv',pd.DataFrame(qc)),('source_trial_features.csv',f),('source_participant_metrics.csv',mm)]:
            zz.writestr(name,obj.to_csv(index=False))
        if len(mm):zz.writestr('summary.csv',mm.groupby(['threshold_uV','feature']).BA.agg(['count','mean','median']).to_csv())
        zz.writestr('status.json',json.dumps(stat,indent=2))
        zz.writestr('source_event_template.tsv',b)
        zz.write(Path(__file__).resolve(),Path(__file__).name)
    print(json.dumps(stat,indent=2));print('Output:',out.resolve())

if __name__=='__main__':main()
