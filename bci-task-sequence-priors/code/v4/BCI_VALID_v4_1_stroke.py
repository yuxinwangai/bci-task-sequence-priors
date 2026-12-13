#!/usr/bin/env python3
"""BCI-VALID clinical feasibility audit. Local NEMAR BIDS ZIP/folder, BDF/EDF+events.tsv. Revision 4.1.
Only exploratory; the alternating task does not identify current intention independently of history.
"""
import argparse, csv, io, json, re, tempfile, zipfile, shutil, hashlib
from pathlib import Path, PurePosixPath
import numpy as np
import pandas as pd
from scipy.signal import welch

EXCLUDE={'sub-5','sub-15','sub-49'}
MOTOR=['C3','C4','CP3','CP4','FC3','FC4','CZ']
POST=['O1','O2','OZ','P3','P4','PZ']
WINDOWS={'preceding_break_nominal':(-3.8,-2.2),'instruction_nominal':(-1.8,-.2),'MI_early':(.05,.8),'MI_late':(1.,3.5)}

def norm(s):return re.sub('[^A-Z0-9]','',str(s).upper().replace('EEG ',''))
def parse_events(b):
 df=pd.read_csv(io.BytesIO(b),sep='\t');df['label']=df.trial_type.map({'left_hand':0,'right_hand':1,'left':0,'right':1})
 df=df.dropna(subset=['label']).sort_values('onset').reset_index(drop=True);df.label=df.label.astype(int)
 if len(df)!=40 or df.label.value_counts().to_dict()!={0:20,1:20}:raise ValueError(f'expected 40 balanced events, got {len(df)}')
 if not np.isfinite(df.onset).all() or not df.onset.is_unique:raise ValueError('invalid onset')
 if not np.allclose(np.diff(df.onset),8.,atol=.35):raise ValueError('timeline not consistent with 8-s documented trial spacing')
 if abs(float(df.onset.iloc[0])-2)>.35:raise ValueError('first event is not approximately 2 s after recording start; audit time reference')
 return df

def logpower(x,fs):
 f,p=welch(x,fs=fs,nperseg=min(x.shape[-1],round(fs)),axis=-1)
 a=[]
 for lo,hi in [(8,13),(14,30)]:
  mask=(f>=lo)&(f<=hi)
  if not mask.any():raise ValueError('insufficient spectral resolution')
  a.extend(np.log10(np.maximum(p[:,mask].mean(1),1e-15)))
 return np.array(a)

def ridge_predict(x,y,xt):
 mu=x.mean(0);sd=x.std(0);sd[sd<1e-12]=1;x=(x-mu)/sd;xt=(xt-mu)/sd
 w=1/np.bincount(y,minlength=2)[y];w/=w.mean();xm=np.average(x,axis=0,weights=w);z=x-xm
 b=np.linalg.solve(z.T@(w[:,None]*z)+10*np.eye(x.shape[1]),z.T@(w*(y-.5)))
 return ((xt-xm)@b>=0).astype(int)

def ba(y,p):return float(.5*((p[y==0]==0).mean()+(p[y==1]==1).mean()))

def audit_features(raw,df,sub,record):
 names=[norm(c) for c in raw.ch_names]
 if len(set(names))!=len(names) or not set(MOTOR+POST).issubset(names):raise ValueError(f'required channel names missing/duplicated: {names}')
 fs=raw.info['sfreq']; x=raw.get_data(picks=[names.index(c) for c in MOTOR+POST])*1e6
 # No additional continuous filtering; source recordings may already be FIR-filtered.
 # All features extracted separately by window; source-filter temporal leakage cannot be ruled out.
 rows=[]; feats=[]; nm=len(MOTOR)
 for i,r in df.iterrows():
  if i==0:continue # no preceding break in first trial
  q={'subject':sub,'recording':record,'position':i+1,'onset_s':float(r.onset),'label':int(r.label),'previous_label':int(df.label.iloc[i-1]),'block':int(i//8)}
  vv={};maxptp=0.;reason=''
  for name,(lo,hi) in WINDOWS.items():
   j,k=round((float(r.onset)+lo)*fs),round((float(r.onset)+hi)*fs)
   if j<0 or k>x.shape[1] or k<=j:reason='window outside recording';break
   a=x[:,j:k];
   if not np.isfinite(a).all() or np.min(np.std(a,axis=1))<.05:reason='flat/nonfinite window';break
   maxptp=max(maxptp,float(np.ptp(a,axis=1).max()))
   vv[name+'_motor']=logpower(a[:nm],fs);vv[name+'_posterior']=logpower(a[nm:],fs)
  q['max_ptp_uV']=maxptp;q['reason']=reason
  for lim in (250,500,1000):q[f'pass{lim}']=not reason and maxptp<=lim
  rows.append(q)
  if q['pass1000']:feats.append((q,vv))
 return rows,feats

def evaluate(feats):
 res=[]
 for lim in (250,500,1000):
  groups={}
  for q,f in feats:
   if q[f'pass{lim}']:groups.setdefault(q['subject'],[]).append((q,f))
  for sub,rs in groups.items():
   y=np.array([q['label'] for q,f in rs]);blocks=np.array([q['block'] for q,f in rs]);
   if len(rs)<20 or len(np.unique(blocks))<4 or min(np.bincount(y,minlength=2))<5:continue
   for name in rs[0][1]:
    X=np.stack([f[name] for q,f in rs]);pred=np.full(len(y),-1)
    for b in sorted(set(blocks)):
     tr=blocks!=b;te=blocks==b
     if min(np.bincount(y[tr],minlength=2))<3:continue
     pred[te]=ridge_predict(X[tr],y[tr],X[te])
    if (pred<0).any():continue
    res.append({'subject':sub,'threshold_uV':lim,'feature':name,'n_trials':len(y),'BA':ba(y,pred)})
 return res

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,default=Path('nm000158.zip'));ap.add_argument('--out',type=Path,default=Path('BCI_VALID_v4_1_stroke'));ap.add_argument('--self-test',action='store_true');a=ap.parse_args()
 if a.self_test:
  df=parse_events(('onset\ttrial_type\n'+'\n'.join(f'{2+8*i}\t'+('left_hand' if i%2==0 else 'right_hand') for i in range(40))).encode());assert len(df)==40
  x=np.random.default_rng(1).normal(size=(2,200));assert logpower(x,200).shape==(4,);assert ridge_predict(np.array([[0],[1],[0],[1]]),np.array([0,1,0,1]),np.array([[0],[1]])).tolist()==[0,1];print('Synthetic component tests passed.');return
 if not a.input.exists():raise SystemExit('Missing input. Download NEMAR nm000158 archive, name it nm000158.zip, and place it in the working folder.')
 import mne
 a.out.mkdir(parents=True,exist_ok=True)
 z=zipfile.ZipFile(a.input) if a.input.is_file() else None
 names=z.namelist() if z else [str(p.relative_to(a.input)) for p in a.input.rglob('*') if p.is_file()]
 def read(n):return z.read(n) if z else (a.input/n).read_bytes()
 def copy(n,d):
  if z:
   with z.open(n) as s,d.open('wb') as f:shutil.copyfileobj(s,f)
  else:shutil.copyfile(a.input/n,d)
 # Preserve dataset metadata and participant table if included for subsequent audit.
 for base in ('dataset_description.json','participants.tsv','participants.json','CHANGES'):
  candidates=[n for n in names if PurePosixPath(n).name==base and 'sourcedata/' not in n and 'nemar-dotgithub/' not in n]
  if candidates:
   n=min(candidates,key=lambda v:(v.count('/'),len(v)))
   (a.out/base).write_bytes(read(n))
 (a.out/'archive_inventory.txt').write_text('\n'.join(names),encoding='utf-8')
 runs=[];qc=[];feats=[];selected=[];event_rows=[]
 for n in sorted(names):
  if not n.endswith('_events.tsv') or not re.search(r'(?:^|/)sub-\d+/ses-[^/]+/eeg/',n):continue
  sub=re.search(r'(?:^|/)(sub-\d+)/',n).group(1)
  if sub in EXCLUDE:continue
  prefix=n[:-len('_events.tsv')]
  matches=[prefix+'_eeg'+ext for ext in ('.bdf','.edf') if prefix+'_eeg'+ext in names]
  # Only use a recording paired with the BIDS events, never silently mix sourcedata EDF with BIDS timestamps.
  selected.append((sub,n,matches[0] if matches else None))
 for sub,n,edf in selected:
  row={'subject':sub,'events':n,'eeg_file':edf,'format':Path(edf).suffix if edf else ''};print('Processing',sub,flush=True)
  try:
   event_bytes=read(n);df=parse_events(event_bytes);row['event_sha256']=hashlib.sha256(event_bytes).hexdigest()
   for i,r in df.iterrows():event_rows.append(dict(subject=sub,recording=n,position=i+1,onset_s=r.onset,label=r.label))
   if edf is None:raise ValueError('paired BIDS BDF/EDF not in archive; inspect inventory')
   with tempfile.TemporaryDirectory() as d:
    path=Path(d)/('record'+Path(edf).suffix);copy(edf,path);h=hashlib.sha256()
    row['file_bytes']=path.stat().st_size
    if row['file_bytes']<1024:raise ValueError('EEG file too small; may be a git-annex pointer rather than signal data')
    with path.open('rb') as f:
     for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    row['eeg_sha256']=h.hexdigest()
    reader=mne.io.read_raw_bdf if path.suffix=='.bdf' else mne.io.read_raw_edf
    raw=reader(path,preload=True,verbose=False)
    fs=float(raw.info['sfreq']);row.update(sampling_hz=fs,n_channels=len(raw.ch_names),n_samples=int(raw.n_times),channel_names=';'.join(raw.ch_names))
    if 'sample' in df:
     delta=np.abs(pd.to_numeric(df['sample'],errors='raise').to_numpy()-df.onset.to_numpy()*fs)
     row['max_event_sample_error']=float(delta.max())
     if delta.max()>1.1:raise ValueError('event sample/onset do not agree with EEG sampling rate')
    if float(df.onset.iloc[-1])+3.5>raw.n_times/fs:raise ValueError('last event exceeds recording duration')
    names_norm=[norm(c) for c in raw.ch_names]
    if set(MOTOR+POST).issubset(names_norm):
     xx=raw.get_data(picks=[names_norm.index(c) for c in MOTOR+POST])*1e6
     row['median_channel_sd_uV']=float(np.median(np.std(xx,axis=1)))
     row['p99_abs_uV']=float(np.quantile(np.abs(xx),.99))
    a1,b1=audit_features(raw,df,sub,n);qc+=a1;feats+=b1
    row.update(candidate_trials=len(a1),pass250=sum(q['pass250'] for q in a1),pass500=sum(q['pass500'] for q in a1),pass1000=sum(q['pass1000'] for q in a1))
   row['status']='ok'
  except Exception as ex:row.update(status='failed',error=str(ex))
  runs.append(row)
 if z:z.close()
 # Duplicate files and duplicate subject recordings must not contribute to participant metrics.
 rr=pd.DataFrame(runs);eligible=[]
 if len(rr) and 'eeg_sha256' in rr:
  ok=rr[rr.status=='ok'];valid=ok[~ok.subject.duplicated(keep=False)&~ok.eeg_sha256.duplicated(keep=False)];eligible=valid.subject.tolist()
 accepted=[(q,f) for q,f in feats if q['subject'] in eligible]
 res=evaluate(accepted);m=pd.DataFrame(res)
 # Save the actual per-trial features for independent reanalysis; no raw EEG is included.
 feature_rows=[]
 for q,f in accepted:
  fr=dict(q)
  for name,values in f.items():
   ch=MOTOR if name.endswith('_motor') else POST
   for j,v in enumerate(values):fr[f'{name}_{("mu" if j<len(ch) else "beta")}_{ch[j%len(ch)]}']=float(v)
  feature_rows.append(fr)
 pd.DataFrame(feature_rows).to_csv(a.out/'trial_features.csv',index=False)
 if len(m):
  m.groupby(['threshold_uV','feature']).BA.agg(['count','mean','median']).to_csv(a.out/'summary.csv')
 elif (a.out/'summary.csv').exists(): (a.out/'summary.csv').unlink()
 rr.to_csv(a.out/'recording_audit.csv',index=False);pd.DataFrame(qc).to_csv(a.out/'trial_qc.csv',index=False);pd.DataFrame(event_rows).to_csv(a.out/'events.csv',index=False);m.to_csv(a.out/'participant_metrics.csv',index=False)
 
 stat={'revision':'4.1','n_candidate_recordings':len(selected),'n_matched_eeg_files':sum(e is not None for _,_,e in selected),'n_read':sum(r['status']=='ok' for r in runs),'eligible_subjects':len(eligible),'n_with_metrics':int(m.subject.nunique()) if len(m) else 0,'excluded_known_duplicate_candidates':sorted(EXCLUDE),'windows_relative_to_MI_event_s':WINDOWS,'note':'Exploratory clinical feasibility only. Event at approximately 2 s after instruction begins; preceding break and instruction windows nominal, based on documented schedule. No cue-independent intention claim. History and current label are aliased in alternating design. BIDS BDF/EDF dispatch revision 4.1. The original source may have been filtered before release, so pre-cue features cannot establish anticipation. Real clinical signal archive not available to developer.'}
 (a.out/'status.json').write_text(json.dumps(stat,indent=2));target=a.out.parent/'BCI_VALID_results_v4_1.zip'
 with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as out:
  for p in a.out.iterdir():
   if p.is_file():out.write(p,p.name)
  out.write(Path(__file__).resolve(),'BCI_VALID_v4_1_stroke.py')
 print(json.dumps(stat,indent=2));print('Output:',target.resolve())
if __name__=='__main__':main()
