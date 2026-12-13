#!/usr/bin/env python3
"""Pan2023 released-order raw EEG validation. Actual acquisition chronology remains unverified.
Uses the frozen V8 EEGNet-style architecture. See V9_PROTOCOL.md.
V9.1 format-only amendment: the returned V9 source audit reported (28,120,1750) after the previous transpose, implying native HDF5 shape (120,1750,28).
Resolve axes by unique dimension lengths and verify exact shape/label count. Record native shape and axis mapping.
Unchanged cohort, labels, QC, model, folds and primary endpoint; chronology remains unverified.
"""
from pathlib import Path
import argparse, hashlib, json, time, zipfile, sys, re
from fractions import Fraction
import numpy as np
import pandas as pd
import h5py, requests, certifi, torch
from scipy.signal import butter, sosfiltfilt, resample_poly
from sklearn.model_selection import KFold
import BCI_VALID_v8_raw_eegnet as v8

HERE=Path(__file__).resolve().parent
DOI='10.7910/DVN/251NOW'
IDS={1:(7574475,7574479),2:(7574481,7574472),3:(7574469,7574484),4:(7574476,7574467),5:(7574489,7574491),6:(7574464,7574466),7:(7574483,7574470),8:(7574474,7574488),9:(7574486,7574482),10:(7574471,7574487),11:(7574473,7574485),12:(7574477,7574480),13:(7574468,7574478),14:(7574490,7574465)}
CHANNELS='FC5 FC3 FC1 FCZ FC2 FC4 FC6 C5 C3 C1 CZ C2 C4 C6 CP5 CP3 CP1 CPZ CP2 CP4 CP6 P5 P3 P1 PZ P2 P4 P6'.split()
SUBS=tuple(range(1,15)); DAYS=(1,2); QC=500.; FS=250.; SEED=v8.SEED
# Actual V8 architecture and training unchanged. Day is the outer holdout; block is a shuffle/pairing group.
v8.SUBS=SUBS; v8.RUNS=DAYS

def save(p,d):v8.save_json(p,d)
def download(id,path):
    if path.exists():return
    path.parent.mkdir(parents=True,exist_ok=True); part=path.with_suffix('.part')
    url=f'https://dataverse.harvard.edu/api/access/datafile/{id}'
    for attempt in range(6):
        offset=part.stat().st_size if part.exists() else 0
        try:
            with requests.get(url,stream=True,timeout=(25,90),headers={'Accept-Encoding':'identity',**({'Range':f'bytes={offset}-'} if offset else {})},verify=certifi.where()) as r:
                if r.status_code==416:
                    if offset and h5py.is_hdf5(part):
                        # Do not trust a possibly incomplete file; full parse below will verify.
                        part.replace(path);return
                    part.unlink(missing_ok=True);continue
                r.raise_for_status(); append=(offset>0 and r.status_code==206)
                total=None
                if r.status_code==206:
                    m=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+|\*)',r.headers.get('Content-Range',''))
                    if not m or int(m[1])!=offset:raise ValueError('unexpected Content-Range')
                    total=int(m[3]) if m[3]!='*' else None
                elif r.status_code==200:
                    total=int(r.headers['Content-Length']) if 'Content-Length' in r.headers else None
                else:raise ValueError(f'unexpected HTTP status {r.status_code}')
                with part.open('ab' if append else 'wb') as f:
                    for chunk in r.iter_content(1024*1024):
                        if chunk:f.write(chunk)
                if total is not None and part.stat().st_size!=total:raise IOError('incomplete response')
                if not h5py.is_hdf5(part):part.unlink(missing_ok=True);raise IOError('download is not HDF5 MAT')
                part.replace(path);return
        except Exception as e:
            print(f'  attempt {attempt+1}: {e}',flush=True);time.sleep(min(2**attempt,15))
    raise IOError(f'Download failed: {url}; rerun to retry')

def read_mat(path):
    with h5py.File(path,'r') as f:
        fs=float(np.asarray(f['fs']).ravel()[0]); lab=np.asarray(f['label']).ravel()
        d=f['data']; native_shape=tuple(d.shape); target=(120,28,1750)
        # All three dimensions differ, so the mapping is unique for this fixed dataset.
        if len(native_shape)!=3 or sorted(native_shape)!=sorted(target):
            raise ValueError(f'unexpected native HDF5 EEG shape {native_shape}; expected permutation of {target}')
        axes=tuple(native_shape.index(n) for n in target)
        x=np.ascontiguousarray(np.asarray(d,dtype=np.float32).transpose(axes))
        inventory=[]
        def visitor(n,o):
            # Metadata only; not HDF object dereference or inferred chronology.
            if not n.startswith('#refs#'):inventory.append(dict(key=n,shape=list(o.shape) if hasattr(o,'shape') else None,dtype=str(o.dtype) if hasattr(o,'dtype') else 'group'))
        f.visititems(visitor)
    if fs!=FS or x.shape!=(120,28,1750) or lab.shape!=(120,) or set(lab)!={1,2}:
        raise ValueError(f'unexpected fs/shape/labels {fs}, native={native_shape}, normalized={x.shape}, label_shape={lab.shape}, unique_labels={np.unique(lab).tolist()}')
    if np.sum(lab==1)!=60:raise ValueError('session class quota mismatch')
    return x,lab.astype(int)-1,inventory+[dict(key="__axis_mapping__",native_shape=list(native_shape),normalized_shape=list(x.shape),transpose_axes=list(axes))]

def extract(x,y,s,day):
    ix=[CHANNELS.index(c) for c in v8.MOTOR]; waves=[];rows=[]; sos=butter(4,[4,40],fs=FS,btype='bandpass',output='sos'); ratio=Fraction(v8.FS/FS).limit_denominator(1000)
    for i in range(120):
        rec=dict(subject=s,run=day,block=i//30+1,position=i+1,slot=i%2+1,label=int(y[i]),raw_idx=-1,reason='',ptp_uV=np.nan)
        # Source units µV per MOABB. Late MI 1–3.5 s after cue, stored epoch begins -3 s.
        epoch=x[i,:,1000:1625];good=np.isfinite(epoch).all(1)&(epoch.std(axis=1)>.05)
        if good.sum()<24 or not good[ix].all():rec['reason']='flat_or_invalid';rows.append(rec);continue
        z=epoch[ix]-np.median(epoch[good],axis=0,keepdims=True);rec['ptp_uV']=float(np.max(np.ptp(z,axis=1)))
        if not np.isfinite(z).all() or np.min(z.std(axis=1))<=.05 or rec['ptp_uV']>QC:rec['reason']='late_epoch_QC';rows.append(rec);continue
        z=sosfiltfilt(sos,z,axis=-1);z=resample_poly(z,ratio.numerator,ratio.denominator,axis=-1)
        assert z.shape==(len(ix),v8.T);z-=z.mean(axis=1,keepdims=True);rec['raw_idx']=len(waves);waves.append(z.astype('float32'));rows.append(rec)
    return pd.DataFrame(rows),np.stack(waves) if waves else np.empty((0,len(ix),v8.T),np.float32)

def pairs(q):
    q=q.sort_values(['subject','run','block','position']).copy(); g=q.groupby(['subject','run','block'],sort=False)
    for c in ['raw_idx','position','label']:q['prev_'+c]=g[c].shift(1)
    q=q[(q.raw_idx>=0)&(q.prev_raw_idx>=0)&(q.position-q.prev_position==1)].copy();q.prev_raw_idx=q.prev_raw_idx.astype(int);q['opposite']=q.label!=q.prev_label
    fmap={int(s):j for j,(_,te) in enumerate(KFold(5,shuffle=True,random_state=SEED).split(SUBS)) for s in np.array(SUBS)[te]};q['fold']=q.subject.map(fmap)
    return q.reset_index(drop=True)

def shuffle(d,seed):
    rng=np.random.default_rng(seed);p=d.prev_raw_idx.to_numpy().copy()
    for ix in d.groupby(['subject','run','block','slot'],sort=True).indices.values():p[ix]=rng.permutation(p[ix])
    return p
v8.shuffled=shuffle

def package(out):
    z=out.parent/'BCI_VALID_results_v9_1_pan.zip'
    with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as f:
        for p in sorted(out.iterdir()):
            if p.is_file() and p.name!='wave_cache.npz':f.write(p,p.name)
        for p in [Path(__file__),HERE/'BCI_VALID_v8_raw_eegnet.py',HERE/'pan_v7_events.csv',HERE/'V9_PROTOCOL.md']:
            if p.exists():f.write(p,p.name)
    print('Output:',z.resolve(),flush=True)

def main():
    a=argparse.ArgumentParser();a.add_argument('--raw',type=Path,default=HERE/'pan_raw');a.add_argument('--out',type=Path,default=HERE/'results_v9_1_pan');a.add_argument('--threads',type=int,default=4);a.add_argument('--self-test',action='store_true');args=a.parse_args();torch.set_num_threads(max(1,args.threads));torch.use_deterministic_algorithms(True)
    if args.self_test:
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'s.mat'; rng=np.random.default_rng(17);x=rng.normal(0,10,(120,28,1750)).astype('float32');y=np.tile([1,2,2,1],30)
            # Test both the actual reported native layout and the original synthetic layout.
            for stored in (x.transpose(0,2,1),x.transpose(1,2,0)):
                with h5py.File(p,'w') as f:f['data']=stored;f['label']=y;f['fs']=250.
                xx,yy,inv=read_mat(p);assert np.array_equal(xx,x) and np.array_equal(yy,y-1)
            q,w=extract(xx,yy,1,1);assert w.shape==(120,10,320);pr=pairs(q);assert len(pr)==116 and not set(pr.position)&{1,31,61,91};assert all(pr.loc[pr.slot==2,'opposite']);assert len(shuffle(pr,12))==116
            # One epoch on actual model classes (synthetic only), disjoint rows and identities.
            for mod in v8.MODELS:
                tr=pr.iloc[:58].copy();te=pr.iloc[58:].copy();result,_=v8.fit_predict(w,tr,te,mod,SEED,12,epochs=1);assert all(np.isfinite(pp).all() for _,_,pp in result)
        print('Synthetic HDF5 format, extraction, within-block pairing and all four model tests passed. Not real EEG validation.');return
    out=args.out;out.mkdir(parents=True,exist_ok=True);args.raw.mkdir(parents=True,exist_ok=True);events=pd.read_csv(HERE/'pan_v7_events.csv');audit=[];qs=[];waves=[];inv=[];offset=0
    for s in SUBS:
        for day,id in zip(DAYS,IDS[s]):
            p=args.raw/f'S{s:02d}D{day}.mat';r=dict(subject=s,day=day,file_id=id,status='failed',chronology='unverified_released_order')
            print(f'Pan2023 subject {s}/14 day {day}: {p.name}',flush=True)
            try:
                download(id,p);r.update(bytes=p.stat().st_size,sha256=v8.sha(p));x,y,keys=read_mat(p);r['native_shape']=str(keys[-1]['native_shape']);r['normalized_shape']=str(keys[-1]['normalized_shape']);r['transpose_axes']=str(keys[-1]['transpose_axes'])
                ref=events[(events.subject==s)&(events.day==day)].sort_values('position')
                r['BIDS_order_match']='not_available' if ref.empty else str(np.array_equal(y,ref.label.to_numpy(int)))
                r['balanced_candidate_blocks']=sum(int(np.sum(y[i:i+30]==0)==15) for i in range(0,120,30));r['within_pair_opposition']=float(np.mean(y[::2]!=y[1::2]));r['status']='read';inv.append(dict(subject=s,day=day,inventory=keys))
                q,w=extract(x,y,s,day);q.loc[q.raw_idx>=0,'raw_idx']+=offset;offset+=len(w);qs.append(q);waves.append(w);r['eligible_epochs']=len(w)
                if r['BIDS_order_match']=='False' or r['balanced_candidate_blocks']!=4:r['status']='order_or_block_mismatch'
            except Exception as e:r['status']='failed';r['error']=repr(e);print('  FAILED:',e,flush=True)
            audit.append(r);pd.DataFrame(audit).to_csv(out/'source_audit.csv',index=False);save(out/'mat_metadata_inventory.json',inv)
    if qs:pd.concat(qs,ignore_index=True).to_csv(out/'trial_audit.csv',index=False)
    if len(audit)!=28 or any(r['status']!='read' for r in audit):
        save(out/'status.json',dict(status='incomplete_or_order_mismatch_no_model_training',note='Resolve source coverage/mapping first; original chronology is unverified.'));package(out);return
    fingerprint=dict(protocol='V9.1-format-only-released-order-2026-12-03',script=v8.sha(Path(__file__)),model=v8.sha(HERE/'BCI_VALID_v8_raw_eegnet.py'),labels=v8.sha(HERE/'pan_v7_events.csv'),inputs=[r['sha256'] for r in audit],torch=str(torch.__version__),numpy=np.__version__,python=sys.version,threads=torch.get_num_threads());lock=out/'run_manifest.json'
    if lock.exists() and json.loads(lock.read_text())!=fingerprint:raise SystemExit('Changed code or input; use a new --out directory to avoid mixing model caches.')
    save(lock,fingerprint);x=np.concatenate(waves);q=pairs(pd.concat(qs,ignore_index=True));v8.run(x,q,out)
    save(out/'status.json',dict(status='complete_independent_dataset_released_order_diagnostic',subjects=int(q.subject.nunique()),matched_trials=len(q),seeds=list(v8.SEEDS),chronology='unverified; do not interpret array adjacency as acquisition-time history without source evidence',note='Different source QC; small independent sample; original time order and block boundaries not established by class quotas or BIDS agreement.'))
    package(out)
if __name__=='__main__':main()
