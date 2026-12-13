#!/usr/bin/env python3
"""BCI-VALID: locked post-pilot external audit using OpenBMI offline MI data.
Run in BCI_VALID_start. Only original offline training blocks, two days per subject.
No test labels inferred, no filtering across cue onset, no tuning on test day.
Download-only revision: HTTP Range resume and progress reporting; analysis/cache version unchanged.
History models assume previous true instruction is available (not self-paced BCI).
Sources: DOI 10.5524/100542; DOI 10.1093/gigascience/giz002; MOABB Lee2019 loader.
"""
import argparse, hashlib, json, re, sys, time, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from scipy.io import loadmat, savemat
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score, log_loss, roc_auc_score

VERSION='5.0'
BASE='https://s3.ap-northeast-1.wasabisys.com/gigadb-datasets/live/pub/10.5524/100001_101000/100542/'
MOTOR=['C3','C4','FC3','FC4','CP3','CP4','CZ']
POST=['O1','O2','OZ','PO3','PO4','P3','P4']
FRONT=['FP1','FP2','AF3','AF4','F3','F4','FZ']
REGIONS={'motor':MOTOR,'posterior':POST,'frontal':FRONT}
WINDOWS={'pre':(-2.,-.5),'early':(.05,.8),'late':(1.,3.5)}
LIMS=[250,500,1000]

def norm(s):return re.sub('[^A-Z0-9]','',str(s).upper())
def names(x):
    return [norm(np.asarray(c).squeeze().item()) for c in np.asarray(x,dtype=object).ravel()]
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def extract(p,sub,day):
    d=loadmat(p,variable_names=['EEG_MI_train'],squeeze_me=True,struct_as_record=False)['EEG_MI_train']
    x=np.asarray(d.x); fs=float(np.asarray(d.fs).item()); ch=names(d.chan)
    # MOABB indexes the published sample positions directly; no 1-sample shift selected by accuracy.
    t=np.asarray(d.t).ravel(); y=np.asarray(d.y_dec).ravel()
    if fs!=1000 or x.ndim!=2 or x.shape[1]!=len(ch) or len(ch)!=62 or len(set(ch))!=62:
        raise ValueError(f'unexpected signal shape/rate/channels {x.shape}, {fs}, {len(ch)}')
    if len(t)!=100 or len(y)!=100 or not np.all(t==t.astype(int)) or set(y)!={1,2} or sum(y==1)!=50:
        raise ValueError('offline block does not have expected 100 balanced event labels')
    t=t.astype(int);y=(y==1).astype(int) # right=1, left=0 (source right=1, left=2)
    if np.any(np.diff(t)<5*fs):raise ValueError('unexpected source event spacing')
    mapping=getattr(d,'class',None)
    if mapping is not None:
        try:
            a=np.asarray(mapping,dtype=object)
            if a.ndim==2 and a.shape[1]==2:
                md={int(np.asarray(v).item()):norm(np.asarray(n).item()) for v,n in a}
                if not (md.get(1,'').startswith('RIGHT') and md.get(2,'').startswith('LEFT')):
                    raise ValueError(f'source class mapping differs: {md}')
        except (TypeError,IndexError):raise ValueError('could not verify source class mapping')
    if not set(sum(REGIONS.values(),[])).issubset(ch):raise ValueError('required EEG channels missing')
    em=np.asarray(d.EMG)
    if em.ndim!=2 or em.shape!=(x.shape[0],4):raise ValueError(f'unexpected EMG shape {em.shape}')
    rows=[]
    for i,(s,label) in enumerate(zip(t,y)):
        q=dict(subject=sub,day=day,position=i+1,onset_s=float(s/fs),label=int(label),previous_label=int(y[i-1]) if i else -1,
               previous_right_fraction=float(y[:i].mean()) if i else .5,position_fraction=i/99,reason='')
        features={}; maxptp=0.; rawmax=0.
        if s-2*fs<0 or s+3.5*fs>x.shape[0]:q['reason']='out of range'
        else:
            for win,(lo,hi) in WINDOWS.items():
                z=x[s+round(lo*fs):s+round(hi*fs),:].astype(float).T
                e=em[s+round(lo*fs):s+round(hi*fs),:].astype(float).T
                if not np.isfinite(z).all() or not np.isfinite(e).all():q['reason']='nonfinite signal';break
                # Instantaneous common median reference, no temporal filter crossing cue.
                rawmax=max(rawmax,float(np.ptp(z,axis=1).max()))
                z-=np.median(z,axis=0,keepdims=True)
                if np.any(np.std(z,axis=1)<.05):q['reason']='flat channel';break
                maxptp=max(maxptp,float(np.ptp(z,axis=1).max()))
                for region,channels in REGIONS.items():
                    zz=z[[ch.index(c) for c in channels]]
                    f,power=welch(zz,fs=fs,nperseg=min(1000,zz.shape[1]),axis=1)
                    for band,l,h in [('mu',8,13),('beta',14,30)]:
                        pp=np.log(np.maximum(power[:,(f>=l)&(f<=h)].mean(axis=1),1e-12))
                        for c,v in zip(channels,pp):features[f'{win}_{region}_power_{band}_{c}']=float(v)
                    if win=='pre':
                        for c,v in zip(channels,zz.mean(1)):features[f'pre_{region}_mean_{c}']=float(v)
                    if win=='early':
                        # Equal 150 ms bins; subtract pre-window mean. No future signal in a baseline window.
                        for j,b in enumerate(np.array_split(zz,5,axis=1)):
                            for c,v in zip(channels,b.mean(1)):
                                features[f'early_{region}_erp_{j}_{c}']=float(v-features[f'pre_{region}_mean_{c}'])
                # EMG control: demean within each interval, log RMS + 35–150 Hz spectral power.
                e=e-e.mean(axis=1,keepdims=True)
                f,power=welch(e,fs=fs,nperseg=min(1000,e.shape[1]),axis=1)
                for j in range(4):
                    features[f'{win}_emg_rms_{j}']=float(np.log(max(np.sqrt(np.mean(e[j]**2)),1e-9)))
                    features[f'{win}_emg_hf_{j}']=float(np.log(max(power[j,(f>=35)&(f<=150)].mean(),1e-12)))
        q['max_ptp_uV']=maxptp;q['raw_max_ptp_uV']=rawmax
        for lim in LIMS:q[f'pass{lim}']=not q['reason'] and maxptp<=lim
        rows.append({**q,**features} if not q['reason'] else q)
    return pd.DataFrame(rows)

def fetch(session,url,path):
    """Resume incomplete downloads; retain partial data across process restarts."""
    part=path.with_suffix('.part')
    for attempt in range(8):
        try:
            offset=part.stat().st_size if part.exists() else 0
            headers={'Accept-Encoding':'identity'}
            if offset:
                headers['Range']=f'bytes={offset}-'
                print(f'Resuming download at {offset/1e6:.1f} MB',flush=True)
            with session.get(url,headers=headers,stream=True,timeout=(30,120)) as r:
                if r.status_code==416 and offset:
                    m=re.fullmatch(r'bytes \*/(\d+)',r.headers.get('Content-Range',''))
                    if m and int(m.group(1))==offset and offset>=100000:
                        part.replace(path);return
                    raise IOError('server rejected resume range; partial file retained')
                r.raise_for_status()
                if r.headers.get('Content-Encoding','identity').lower()!='identity':
                    raise IOError('unexpected content encoding; cannot safely resume')
                if r.status_code==206:
                    m=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',r.headers.get('Content-Range',''))
                    if not m:raise IOError('missing or invalid Content-Range')
                    start,end,total=map(int,m.groups())
                    if start!=offset or end<start or end>=total:raise IOError('unexpected resume range')
                    mode='ab' if offset else 'wb'
                    expected=end+1
                elif r.status_code==200:
                    if offset:print('Server ignored Range; restarting this file.',flush=True)
                    mode='wb';offset=0
                    total=int(r.headers.get('Content-Length','0'));expected=total
                else:raise IOError(f'unexpected HTTP status {r.status_code}')
                done=offset;next_report=(done//(25*1024*1024)+1)*25*1024*1024
                with part.open(mode) as f:
                    for block in r.iter_content(256*1024):
                        if not block:continue
                        f.write(block);done+=len(block)
                        if done>=next_report:
                            print(f'Downloaded {done/1e6:.1f} / {total/1e6:.1f} MB' if total else f'Downloaded {done/1e6:.1f} MB',flush=True)
                            next_report=(done//(25*1024*1024)+1)*25*1024*1024
                size=part.stat().st_size
                if expected and size!=expected:raise IOError(f'incomplete response: {size} of {expected} bytes')
                if total and size!=total:raise IOError(f'incomplete file: {size} of {total} bytes')
                if size<100000:raise IOError('download too small to be original EEG file')
                part.replace(path);return
        except (Exception, KeyboardInterrupt) as e:
            saved=part.stat().st_size if part.exists() else 0
            if isinstance(e,KeyboardInterrupt):
                print(f'Interrupted; retained {saved/1e6:.1f} MB of partial download.',flush=True);raise
            if attempt==7:raise
            print(f'Retry {attempt+1}/7; retained {saved/1e6:.1f} MB: {str(e)[:180]}',flush=True)
            time.sleep(min(30,3*(attempt+1)))

def analyze(f):
    metrics=[];predictions=[];labels=[]
    if f.empty:return pd.DataFrame(),pd.DataFrame(),pd.DataFrame()
    pref=lambda p:[c for c in f if c.startswith(p)]
    hist=['previous_label','previous_right_fraction','position_fraction']
    motor=pref('late_motor_power_');post=pref('early_posterior_erp_');emg=pref('late_emg_')
    ctrl=hist+post+emg
    groups={'history':hist,'pre_motor':pref('pre_motor_power_'),'pre_posterior':pref('pre_posterior_power_'),
            'early_motor_erp':pref('early_motor_erp_'),'early_posterior_erp':post,'early_frontal_erp':pref('early_frontal_erp_'),
            'late_motor':motor,'late_posterior':pref('late_posterior_power_'),'late_emg':emg,
            'history_motor':hist+motor,'history_posterior_emg':ctrl,'history_posterior_emg_motor':ctrl+motor}
    for sub,g0 in f.groupby('subject'):
        for day,g in g0.groupby('day'):
            g=g.sort_values('position');a=g[g.previous_label>=0]
            labels.append(dict(subject=sub,day=day,n=len(g),opposite_fraction=float((a.label!=a.previous_label).mean())))
        for lim in LIMS:
            g=g0[(g0[f'pass{lim}']==True)&(g0.previous_label>=0)].copy()
            needed=sorted(set(sum(groups.values(),[])))
            if any(not v for v in groups.values()) or any(c not in g for c in needed):continue
            g=g.dropna(subset=needed)
            if set(g.day)!={1,2}:continue
            for train,test in [(1,2),(2,1)]:
                tr=g[g.day==train];te=g[g.day==test]
                if min(len(tr),len(te))<30 or min(np.bincount(tr.label.astype(int),minlength=2))<10 or min(np.bincount(te.label.astype(int),minlength=2))<10:continue
                yy=te.label.to_numpy(int)
                for key,cols in groups.items():
                    scaler=StandardScaler().fit(tr[cols]);a=scaler.transform(tr[cols]);b=scaler.transform(te[cols])
                    mod=LogisticRegression(C=.1,solver='lbfgs',max_iter=500).fit(a,tr.label.to_numpy(int))
                    prob=mod.predict_proba(b)[:,1]
                    metrics.append(dict(subject=sub,threshold_uV=lim,train_day=train,test_day=test,feature=key,n_train=len(tr),n_test=len(te),BA=balanced_accuracy_score(yy,prob>=.5),AUROC=roc_auc_score(yy,prob),log_loss=log_loss(yy,prob,labels=[0,1])))
                    for pos,y,pr in zip(te.position,yy,prob):predictions.append(dict(subject=sub,threshold_uV=lim,train_day=train,test_day=test,position=pos,label=y,feature=key,p_right=pr))
    return pd.DataFrame(metrics),pd.DataFrame(predictions),pd.DataFrame(labels)

def crosscheck(f,path):
    out=[]
    if not path.is_file() or f.empty:return pd.DataFrame()
    with zipfile.ZipFile(path) as z:d=pd.read_csv(z.open('event_sequences.csv'))
    d=d[(d.dataset=='nm000338')&d.recording.str.contains('acq-train_run-1')]
    for (sub,day),g in f.groupby(['subject','day']):
        a=d[(d.subject==f'sub-{sub}')&d.recording.str.contains(f'/ses-{day}/')].sort_values('position');b=g.sort_values('position')
        out.append(dict(subject=sub,day=day,n_source=len(b),n_bids=len(a),label_agreement=float(np.mean(a.label.to_numpy()==b.label.to_numpy())) if len(a)==len(b) else np.nan,max_abs_onset_difference_s=float(np.max(np.abs(a.onset_s.to_numpy()-b.onset_s.to_numpy()))) if len(a)==len(b) else np.nan))
    return pd.DataFrame(out)

def selftest():
    # Full synthetic MAT parser and model test; no results represented as real EEG.
    import tempfile
    rng=np.random.default_rng(8);chs=sum(REGIONS.values(),[])+[f'X{i}' for i in range(41)]
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'test.mat'; t=np.arange(3000,603000,6000);y=np.tile([1,2],50)
        # ~150MB synthetic array, float32; fit 100 events, 2 days.
        x=rng.normal(0,5,(606000,62)).astype('float32');e=rng.normal(0,2,(606000,4)).astype('float32')
        savemat(p,{'EEG_MI_train':{'x':x,'EMG':e,'chan':np.array(chs,dtype=object),'fs':1000,'t':t,'y_dec':y}})
        f=extract(p,1,1);assert len(f)==100 and f.pass500.all();g=f.copy();g['day']=2
        m,pr,la=analyze(pd.concat([f,g],ignore_index=True));assert len(m)==72 and len(pr)>0 and len(la)==2
    print('Synthetic MAT parsing, feature extraction and cross-day evaluation passed.')

def main():
    p=argparse.ArgumentParser();p.add_argument('--max-subjects',type=int,default=54);p.add_argument('--keep-raw',action='store_true');p.add_argument('--raw-dir',type=Path,default=Path('openbmi_raw'));p.add_argument('--self-test',action='store_true');a=p.parse_args()
    if a.self_test:selftest();return
    if not 1<=a.max_subjects<=54:raise SystemExit('max subjects must be 1–54')
    a.raw_dir.mkdir(parents=True,exist_ok=True); cache=Path('openbmi_v5_cache');cache.mkdir(exist_ok=True)
    session=requests.Session();session.headers['User-Agent']='BCI-VALID research audit/5.0';frames=[];audit=[];failed_in_row=0;stop=False
    for sub in range(1,a.max_subjects+1):
        for day in (1,2):
            name=f'sess{day:02d}_subj{sub:02d}_EEG_MI.mat';url=f'{BASE}session{day}/s{sub}/{name}';raw=a.raw_dir/name;cp=cache/f'{name}.csv';meta=cache/f'{name}.json'
            row=dict(subject=sub,day=day,url=url,status='failed',error='');downloaded=False
            print(f'OpenBMI subject {sub}/{a.max_subjects}, day {day}',flush=True)
            try:
                if cp.is_file() and meta.is_file():
                    previous=json.loads(meta.read_text());f=pd.read_csv(cp)
                    if previous.get('version')!=VERSION or len(f)!=100:raise ValueError('cache version/row count differs; delete only this cache pair and retry')
                    row.update(previous);row['status']='cached'
                else:
                    if not raw.is_file():fetch(session,url,raw);downloaded=True
                    row.update(sha256=sha(raw),bytes=raw.stat().st_size,version=VERSION)
                    f=extract(raw,sub,day)
                    row.update(status='ok',n_trials=len(f),pass500=int(f.pass500.sum()))
                    temp=cp.with_suffix('.tmp');f.to_csv(temp,index=False);temp.replace(cp);meta.write_text(json.dumps(row,indent=2))
                    if downloaded and not a.keep_raw:raw.unlink() # only this program's successful downloads
                frames.append(f);failed_in_row=0
            except Exception as ex:
                row['error']=str(ex);print('Failed:',ex,flush=True);failed_in_row+=1
            audit.append(row)
            if failed_in_row>=3:
                print('Three consecutive failures: stopping, preserving all completed work.',flush=True);stop=True;break
        if stop:break
    f=pd.concat(frames,ignore_index=True) if frames else pd.DataFrame();m,pred,la=analyze(f);ck=crosscheck(f,Path('BCI_VALID_results_v3.zip'))
    status=dict(version=VERSION,requested_subjects=a.max_subjects,requested_blocks=2*a.max_subjects,loaded_blocks=len(frames),n_trials=len(f),n_paired_subjects_500=int(m[m.threshold_uV==500].subject.nunique()) if len(m) else 0,stopped_after_failures=stop,python=sys.version,note='Offline source blocks only. History uses previous true cue. Fixed cross-day models, post-pilot external analysis. No independent intention ground truth.')
    out=Path('BCI_VALID_results_v5.zip')
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
        for name,d in [('download_audit.csv',pd.DataFrame(audit)),('trial_features.csv',f),('participant_day_metrics.csv',m),('predictions.csv',pred),('label_history.csv',la),('bids_source_check.csv',ck)]:z.writestr(name,d.to_csv(index=False))
        if len(m):
            bysub=m.groupby(['threshold_uV','feature','subject'])[['BA','AUROC','log_loss']].mean().reset_index();z.writestr('summary.csv',bysub.groupby(['threshold_uV','feature'])[['BA','AUROC','log_loss']].agg(['count','mean','median']).to_csv())
        z.writestr('status.json',json.dumps(status,indent=2));z.write(Path(__file__).resolve(),Path(__file__).name)
    print(json.dumps(status,indent=2));print('Output:',out.resolve())
if __name__=='__main__':main()
