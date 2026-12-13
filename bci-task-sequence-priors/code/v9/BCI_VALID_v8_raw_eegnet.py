#!/usr/bin/env python3
"""BCI-VALID V8 raw-waveform EEGNet-style stress test, protocol locked 2026-12-03.
Use existing PhysioNet EDFs and V2 QC; CPU, no downloading EEG. See V8_PROTOCOL.md.
Synthetic self-test is a software test only. No confirmatory claim on this reused cohort.
"""
from pathlib import Path
import argparse, hashlib, json, math, re, sys, zipfile, warnings
from fractions import Fraction
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, resample_poly
from sklearn.model_selection import KFold
from sklearn.metrics import balanced_accuracy_score
import mne
import torch
from torch import nn

SEED=20261203
SEEDS=(20261203,20261204)
RUNS=(4,8,12)
SUBS=tuple(range(1,110))
MOTOR='C1 C2 C3 C4 C5 C6 FC3 FC4 CP3 CP4'.split()
FS=128; T=320; WINDOW=(1.,3.5); EPOCHS=20; BATCH=64
MODELS=('current','previous','joint','joint_shuffled')
mne.set_log_level('ERROR')

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def save_json(p,d):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(d,indent=2));tmp.replace(p)
def norm(s):return re.sub('[^A-Z0-9]','',s.upper())

def read_run(raw,q):
    # Match every original cue to V2 chronology before using QC flags or pairing trials.
    raw=raw.copy().pick('eeg');fs=float(raw.info['sfreq']);names=[norm(c) for c in raw.ch_names]
    if len(names)!=len(set(names)) or not set(MOTOR)<=set(names):raise ValueError('missing or duplicate motor channels')
    ix=[names.index(c) for c in MOTOR];x=raw.get_data()*1e6
    ann=sorted([(float(t)-float(raw.first_time),float(d),int(str(l)=='T2')) for t,d,l in zip(raw.annotations.onset,raw.annotations.duration,raw.annotations.description) if str(l) in ('T1','T2')])
    q=q.sort_values('onset_s').reset_index(drop=True).copy()
    if len(ann)!=len(q):raise ValueError(f'EDF/V2 event count mismatch {len(ann)} != {len(q)}')
    if not np.array_equal(np.array([a[2] for a in ann]),q.label.to_numpy(int)) or not np.allclose([a[0] for a in ann],q.onset_s,rtol=0,atol=max(.02,2/fs)):raise ValueError('EDF/V2 label or onset mismatch')
    wave=[];rows=[]
    for i,(t,d,y) in enumerate(ann):
        rec=dict(subject=int(q.subject.iloc[i]),run=int(q.run.iloc[i]),position=i+1,slot=i%2+1,label=y,onset_s=t,pass500=bool(q.pass500.iloc[i]),raw_idx=-1,reason='')
        if not rec['pass500']:rec['reason']='V2_QC';rows.append(rec);continue
        a,b=[int(round((t+u)*fs)) for u in WINDOW]
        if a<0 or b>x.shape[1] or d<WINDOW[1] or b-a<32:rec['reason']='window_bounds';rows.append(rec);continue
        epoch=x[:,a:b];good=np.isfinite(epoch).all(1)&(np.std(epoch,axis=1)>.05)
        if good.sum()<32 or not good[ix].all():rec['reason']='flat_or_invalid_channels';rows.append(rec);continue
        z=epoch[ix]-np.median(epoch[good],axis=0,keepdims=True)
        if not np.isfinite(z).all() or np.min(np.std(z,axis=1))<=.05:rec['reason']='invalid_reference';rows.append(rec);continue
        # Only isolated late epoch: no information from past/future windows through the filter.
        z=sosfiltfilt(butter(4,[4,40],fs=fs,btype='bandpass',output='sos'),z,axis=-1)
        f=Fraction(FS/fs).limit_denominator(1000);z=resample_poly(z,f.numerator,f.denominator,axis=-1)
        if abs(z.shape[1]-T)>2:raise ValueError('unexpected resampled duration')
        if z.shape[1]<T:z=np.pad(z,((0,0),(0,T-z.shape[1])),mode='edge')
        z=z[:,:T];z-=z.mean(axis=1,keepdims=True)
        rec['raw_idx']=len(wave);wave.append(z.astype(np.float32));rows.append(rec)
    return pd.DataFrame(rows),np.stack(wave) if wave else np.empty((0,len(MOTOR),T),np.float32)

def make_pairs(q):
    q=q.sort_values(['subject','run','position']).copy();g=q.groupby(['subject','run'],sort=False)
    for k in ['raw_idx','position','onset_s','label']:q['prev_'+k]=g[k].shift(1)
    # Shift BEFORE QC. Do not skip across a rejected or missing trial, or a run boundary.
    ok=(q.raw_idx>=0)&(q.prev_raw_idx>=0)&(q.position-q.prev_position==1)&(q.onset_s-q.prev_onset_s>3.5)
    q=q.loc[ok].copy();q.prev_raw_idx=q.prev_raw_idx.astype(int);q['opposite']=q.label!=q.prev_label
    fmap={int(s):j for j,(_,te) in enumerate(KFold(5,shuffle=True,random_state=SEED).split(SUBS)) for s in np.array(SUBS)[te]};q['fold']=q.subject.map(fmap)
    return q.reset_index(drop=True)

def extract_all(raw_dir,qc_zip,out):
    with zipfile.ZipFile(qc_zip) as z:q=pd.read_csv(z.open('trial_qc_v2.csv'))
    q=q[q.run.isin(RUNS)].copy()
    assert set(q.subject)==set(SUBS) and set(q.label)=={0,1}
    files=[(s,r,raw_dir/f'S{s:03d}'/f'S{s:03d}R{r:02d}.edf') for s in SUBS for r in RUNS]
    missing=[str(p) for s,r,p in files if not p.is_file()]
    if missing:raise SystemExit(f'{len(missing)} EDFs missing. Run inside original BCI_VALID_start; example: {missing[0]}')
    hashes=[dict(subject=s,run=r,sha256=sha(p),bytes=p.stat().st_size) for s,r,p in files]
    fingerprint=dict(protocol='V8-2026-12-03',script_sha256=sha(Path(__file__)),qc_sha256=sha(qc_zip),inputs=hashes,epochs=EPOCHS,seeds=SEEDS,window=WINDOW,fs=FS,channels=MOTOR,torch=str(torch.__version__),numpy=np.__version__,mne=mne.__version__,python=sys.version,threads=torch.get_num_threads())
    # JSON roundtrip to normalize tuples. Refuse accidental cache reuse with changed files/code/environment.
    fingerprint=json.loads(json.dumps(fingerprint));lock=out/'run_manifest.json'
    if lock.exists() and json.loads(lock.read_text())!=fingerprint:raise SystemExit('Existing output has different inputs, code or environment. Use --out results_v8_raw_new to start separately; do not mix runs.')
    save_json(lock,fingerprint)
    if (out/'extraction_complete.json').is_file():
        a=np.load(out/'wave_cache.npz',allow_pickle=False)['wave'];q=pd.read_csv(out/'trial_audit.csv');return a,make_pairs(q)
    allq=[];waves=[];audit=[];offset=0
    for n,(s,r,p) in enumerate(files,1):
        try:
            raw=mne.io.read_raw_edf(p,preload=True,verbose=False);qr,w=read_run(raw,q[(q.subject==s)&(q.run==r)]);qr.loc[qr.raw_idx>=0,'raw_idx']+=offset;offset+=len(w);allq.append(qr);waves.append(w);audit.append(dict(subject=s,run=r,status='read',events=len(qr),eligible=len(w),error=''))
        except Exception as e:audit.append(dict(subject=s,run=r,status='failed',error=repr(e)))
        if n%12==0 or n==len(files):print(f'Raw extraction {n}/{len(files)}; eligible epochs {offset}',flush=True)
    pd.DataFrame(audit).to_csv(out/'run_audit.csv',index=False)
    if any(a['status']!='read' for a in audit):raise RuntimeError('Some raw runs could not be matched to V2 QC. See run_audit.csv. No training or scientific ZIP created.')
    x=np.concatenate(waves);q=pd.concat(allq,ignore_index=True);q.to_csv(out/'trial_audit.csv',index=False);np.savez_compressed(out/'wave_cache.npz',wave=x);save_json(out/'extraction_complete.json',{'epochs':len(x),'runs':len(audit)})
    return x,make_pairs(q)

class Encoder(nn.Module):
    # EEGNet-style adaptation (Lawhern et al., 2018): temporal conv, spatial depthwise
    # conv, depthwise separable temporal conv, BN, ELU, pooling, dropout.
    def __init__(self):
        super().__init__();self.net=nn.Sequential(
            nn.Conv2d(1,8,(1,64),padding='same',bias=False),nn.BatchNorm2d(8),
            nn.Conv2d(8,16,(len(MOTOR),1),groups=8,bias=False),nn.BatchNorm2d(16),nn.ELU(),nn.AvgPool2d((1,4)),nn.Dropout(.25),
            nn.Conv2d(16,16,(1,16),groups=16,padding='same',bias=False),nn.Conv2d(16,16,(1,1),bias=False),nn.BatchNorm2d(16),nn.ELU(),nn.AvgPool2d((1,8)),nn.Dropout(.25),nn.Flatten())
    def forward(self,x):return self.net(x)
class Model(nn.Module):
    def __init__(self,joint):
        super().__init__();self.enc=Encoder();self.joint=joint;self.head=nn.Linear(16*(T//32)*(2 if joint else 1),2)
    def forward(self,a,b=None):
        if self.joint:
            # One encoder, both epochs in same batch: shared weights and BN distribution.
            z=self.enc(torch.cat([a,b],0));u,v=z.chunk(2,0);return self.head(torch.cat([u,v],1))
        return self.head(self.enc(a))

def shuffled(d,seed):
    rng=np.random.default_rng(seed);p=d.prev_raw_idx.to_numpy().copy()
    # Label-independent offline shuffle within subject/run/slot. No train/test sharing.
    for ix in d.groupby(['subject','run','slot'],sort=True).indices.values():p[ix]=rng.permutation(p[ix])
    return p

def fit_predict(x,tr,te,model_name,seed,split_seed,epochs=EPOCHS):
    torch.manual_seed(seed);rng=np.random.default_rng(seed);joint=model_name in ('joint','joint_shuffled')
    tr0=tr.raw_idx.to_numpy(int);te0=te.raw_idx.to_numpy(int);tr1=tr.prev_raw_idx.to_numpy(int);te1=te.prev_raw_idx.to_numpy(int)
    if model_name=='joint_shuffled':tr1=shuffled(tr,split_seed);te1=shuffled(te,split_seed+1)
    # Same training-only scale for all models; use unique current and historical epochs from training rows.
    xx=x[np.unique(np.r_[tr.raw_idx.to_numpy(int),tr.prev_raw_idx.to_numpy(int)])];scale=np.maximum(np.sqrt(np.mean(xx.astype(np.float64)**2,axis=(0,2))),.1).astype(np.float32);del xx
    def tensor(ids):return torch.from_numpy(np.clip(x[ids]/scale[None,:,None],-8,8)[:,None,:,:].astype(np.float32,copy=False))
    if model_name=='previous':tr0,te0=tr1,te1
    A=tensor(tr0);B=tensor(tr1) if joint else None;y=torch.from_numpy(tr.label.to_numpy(np.int64));net=Model(joint);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=1e-4);loss=nn.CrossEntropyLoss()
    for ep in range(epochs):
        net.train();order=rng.permutation(len(y))
        for j in range(0,len(y),BATCH):
            k=order[j:j+BATCH];opt.zero_grad();z=net(A[k],B[k] if joint else None);l=loss(z,y[k]);l.backward();opt.step()
        if not torch.isfinite(l):raise RuntimeError('nonfinite training loss')
    net.eval()
    def pred(a,b):
        ans=[]
        with torch.no_grad():
            for j in range(0,len(a),BATCH):
                aa=tensor(a[j:j+BATCH]);bb=tensor(b[j:j+BATCH]) if joint else None;ans.append(net(aa,bb).softmax(1)[:,1].numpy())
        return np.concatenate(ans)
    result=[(model_name,0,pred(te0,te1))];diag={'train_history_unchanged':float(np.mean(tr1==tr.prev_raw_idx.to_numpy())),'test_history_unchanged':float(np.mean(te1==te.prev_raw_idx.to_numpy()))}
    if model_name=='joint':
        for rep in range(5):
            p=shuffled(te,split_seed+100+rep);result.append(('joint_test_shuffled',rep,pred(te0,p)))
    return result,diag

def boot(x):
    x=np.asarray(x,float);b=x[np.random.default_rng(SEED).integers(0,len(x),(20000,len(x)))].mean(1)
    return dict(n=len(x),mean=float(x.mean()),low=float(np.quantile(b,.025)),high=float(np.quantile(b,.975)))

def summarize(p,out):
    keys=['subject','slot','model','seed','rep'];rows=[]
    for k,g in p.groupby(keys):
        if len(g)<4 or set(g.label)!={0,1}:continue
        prob=np.clip(g.p.to_numpy(dtype=float),1e-8,1-1e-8);y=g.label.to_numpy();rows.append(dict(zip(keys,k))|dict(n_trials=len(y),BA=balanced_accuracy_score(y,prob>=.5),gain_bits=1+np.mean(np.where(y==1,np.log2(prob),np.log2(1-prob)))))
    m0=pd.DataFrame(rows);m0.to_csv(out/'participant_by_seed.csv',index=False)
    m=m0.groupby(keys[:3],as_index=False)[['n_trials','BA','gain_bits']].mean();m.to_csv(out/'participant_metrics.csv',index=False);summ=[];diff=[]
    for met in ['gain_bits','BA']:
        w=m.pivot(index='subject',columns=['model','slot'],values=met).dropna()
        if w.empty:raise RuntimeError('no complete participant-level paired metrics')
        for (mod,slot),v in w.items():summ.append(dict(metric=met,model=mod,slot=slot,**boot(v)))
        for ref in ['current','joint_shuffled','joint_test_shuffled']:
            d1=w['joint',1]-w[ref,1];d2=w['joint',2]-w[ref,2]
            for name,v in [('slot1',d1),('slot2',d2),('interaction',d2-d1)]:diff.append(dict(metric=met,contrast='joint minus '+ref+' '+name,**boot(v)))
    pd.DataFrame(summ).to_csv(out/'summary.csv',index=False);pd.DataFrame(diff).to_csv(out/'contrasts.csv',index=False);print(pd.DataFrame(diff).to_string(index=False),flush=True)

def run(x,q,out):
    q.to_csv(out/'matched_pairs.csv',index=False);parts=out/'parts';parts.mkdir(exist_ok=True);allp=[];diags=[];split_rows=[]
    total=5*len(RUNS)*len(SEEDS)*len(MODELS);done=0
    for fold in range(5):
        for r in RUNS:
            tr=q[(q.fold!=fold)&(q.run!=r)].copy();te=q[(q.fold==fold)&(q.run==r)].copy()
            assert not set(tr.subject)&set(te.subject) and r not in set(tr.run) and set(tr.label)=={0,1} and len(te)>0
            assert not set(np.r_[tr.raw_idx,tr.prev_raw_idx])&set(np.r_[te.raw_idx,te.prev_raw_idx])
            split_rows.append(dict(fold=fold,run=r,train_n=len(tr),test_n=len(te),train_subjects=';'.join(map(str,sorted(tr.subject.unique()))),test_subjects=';'.join(map(str,sorted(te.subject.unique())))))
            for seed in SEEDS:
                for mod in MODELS:
                    pth=parts/f'f{fold}_r{r}_s{seed}_{mod}.csv.gz';dg=pth.with_name(pth.name+'.json');ss=seed+1000*fold+20*r
                    if pth.is_file() and dg.is_file():
                        p=pd.read_csv(pth);diag=json.loads(dg.read_text());expected=len(te)*(6 if mod=='joint' else 1)
                        if len(p)!=expected:raise RuntimeError('invalid cached prediction part '+str(pth))
                    else:
                        result,diag=fit_predict(x,tr,te,mod,seed,ss);lst=[]
                        for model,rep,pr in result:
                            a=te[['subject','run','position','slot','label','opposite']].copy();a['fold']=fold;a['seed']=seed;a['model']=model;a['rep']=rep;a['p']=pr;lst.append(a)
                        p=pd.concat(lst,ignore_index=True);tmp=pth.with_name(pth.name+'.tmp');p.to_csv(tmp,index=False,compression='gzip');tmp.replace(pth);save_json(dg,diag)
                    allp.append(p);diags.append(dict(fold=fold,run=r,seed=seed,model=mod,**diag));done+=1;print(f'Fit {done}/{total}: fold {fold+1} run {r} seed {seed} {mod}',flush=True)
    p=pd.concat(allp,ignore_index=True);p.to_csv(out/'trial_predictions.csv.gz',index=False,compression='gzip');pd.DataFrame(diags).to_csv(out/'shuffle_diagnostics.csv',index=False);pd.DataFrame(split_rows).to_csv(out/'outer_splits.csv',index=False);summarize(p,out)
    save_json(out/'status.json',{'status':'complete_raw_waveform_same_cohort_stress_test','matched_trials':len(q),'subjects':int(q.subject.nunique()),'models':list(MODELS),'seeds':list(SEEDS),'note':'Reused PhysioNet participants; not independent validation. Offline QC and history-shuffle diagnostic.'})

def self_test():
    rng=np.random.default_rng(23);fs=160.;names=MOTOR+[f'X{k}' for k in range(30)];raw=mne.io.RawArray(rng.normal(0,8e-6,(40,160*100)),mne.create_info(names,fs,'eeg'),verbose=False)
    labels=[0,1]*6;on=np.arange(12)*8+2;raw.set_annotations(mne.Annotations(on,[4]*12,['T1' if i==0 else 'T2' for i in labels]));q=pd.DataFrame(dict(subject=1,run=4,onset_s=on,label=labels,pass500=True));q.loc[3,'pass500']=False;qr,w=read_run(raw,q);assert len(qr)==12 and len(w)==11 and w.shape[1:]==(10,320);pairs=make_pairs(qr);assert 4 not in set(pairs.position) and 5 not in set(pairs.position)
    # Exercise all four models and true-joint test-shuffle prediction.
    x=rng.normal(0,3,(80,10,T)).astype('float32');d=pd.DataFrame(dict(subject=np.repeat([1,2,3,4],10),run=4,slot=np.tile([1,2],20),label=np.tile([0,1,1,0],10),raw_idx=np.arange(40),prev_raw_idx=np.arange(40,80)))
    for mod in MODELS:
        result,diag=fit_predict(x,d.iloc[:30].copy(),d.iloc[30:].copy(),mod,SEED,SEED+4,epochs=1)
        assert all(np.isfinite(p).all() and len(p)==10 and np.all((p>=0)&(p<=1)) for _,_,p in result)
    print('Synthetic waveform extraction, QC, no-gap pairing and four-model training tests passed. NOT real EEG results.')

def main():
    a=argparse.ArgumentParser();a.add_argument('--raw',type=Path,default=Path('raw'));a.add_argument('--qc',type=Path,default=Path('BCI_VALID_results_v2.zip'));a.add_argument('--out',type=Path,default=Path('results_v8_raw'));a.add_argument('--threads',type=int,default=4);a.add_argument('--self-test',action='store_true');a=a.parse_args();torch.set_num_threads(max(1,a.threads));torch.use_deterministic_algorithms(True)
    if a.self_test:self_test();return
    a.out.mkdir(parents=True,exist_ok=True);x,q=extract_all(a.raw,a.qc,a.out);print('Matched eligible previous/current trials:',len(q),'subjects:',q.subject.nunique(),flush=True);run(x,q,a.out)
    z=a.out.parent/'BCI_VALID_results_v8_raw.zip'
    with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as zz:
        for p in sorted(a.out.iterdir()):
            if p.is_file() and p.name!='wave_cache.npz':zz.write(p,p.name)
        zz.write(Path(__file__).resolve(),Path(__file__).name)
    print('Output:',z.resolve(),flush=True)
if __name__=='__main__':main()
