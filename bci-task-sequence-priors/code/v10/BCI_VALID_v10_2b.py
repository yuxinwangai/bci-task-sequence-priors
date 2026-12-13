#!/usr/bin/env python3
"""V10: BCI Competition IV 2b, originally labelled screening sessions 01T and 02T.
Source GDF markers, no reconstructed run boundaries. See V10_PROTOCOL.md.
Uses the frozen V8 EEGNet adaptation, with 3 bipolar channels rather than 10.
No EOG classification inputs; no raw data or synthetic outputs in result archive.
"""
from pathlib import Path
import argparse, json, hashlib, re, time, zipfile, tempfile, shutil
from fractions import Fraction
import numpy as np
import pandas as pd
import requests, certifi, mne, torch
from scipy.signal import butter, sosfiltfilt, resample_poly
from sklearn.model_selection import KFold
from sklearn.metrics import balanced_accuracy_score
import BCI_VALID_v8_raw_eegnet as v8

HERE=Path(__file__).resolve().parent
URL='https://www.bbci.de/competition/download/competition_iv/BCICIV_2b_gdf.zip'
SUBS=tuple(range(1,10)); SESS=(1,2); FS=250.; QC=500.
v8.SUBS=SUBS;v8.RUNS=SESS;v8.MOTOR=['C3','CZ','C4']
EXPECTED={f'B{s:02d}{r:02d}T.GDF':(s,r) for s in SUBS for r in SESS}

def valid_archive(path):
    with zipfile.ZipFile(path) as z:
        bad=z.testzip()
        if bad:raise IOError(f'CRC error: {bad}')
        members={}
        for info in z.infolist():
            key=Path(info.filename).name.upper()
            if key in EXPECTED:
                if key in members:raise ValueError('duplicate GDF basename: '+key)
                members[key]=info.filename
        if set(members)!=set(EXPECTED):raise ValueError('archive missing screening GDFs: '+str(sorted(set(EXPECTED)-set(members))))
        return members

def obtain(path):
    if path.exists():return valid_archive(path)
    path.parent.mkdir(parents=True,exist_ok=True);part=path.with_suffix('.zip.part')
    for attempt in range(6):
        offset=part.stat().st_size if part.exists() else 0
        try:
            with requests.get(URL,stream=True,timeout=(30,90),verify=certifi.where(),headers={'Accept-Encoding':'identity',**({'Range':f'bytes={offset}-'} if offset else {})}) as response:
                if response.status_code==416:
                    try:members=valid_archive(part);part.replace(path);return members
                    except Exception:part.unlink(missing_ok=True);continue
                response.raise_for_status();append=response.status_code==206 and offset>0
                if response.status_code==206:
                    match=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+|\*)',response.headers.get('Content-Range',''))
                    if not match or int(match[1])!=offset:raise IOError('bad Content-Range')
                    total=int(match[3]) if match[3]!='*' else None
                elif response.status_code==200:total=int(response.headers['Content-Length']) if response.headers.get('Content-Length') else None
                else:raise IOError(f'Unexpected HTTP status {response.status_code}')
                n=offset if append else 0;last=time.monotonic()
                with part.open('ab' if append else 'wb') as f:
                    for chunk in response.iter_content(1024*1024):
                        if not chunk:continue
                        f.write(chunk);n+=len(chunk)
                        if time.monotonic()-last>5:
                            print(f'Archive: {n/1e6:.1f} MB'+(f' / {total/1e6:.1f} MB' if total else ''),flush=True);last=time.monotonic()
                if total is not None and n!=total:raise IOError('truncated archive')
            try:members=valid_archive(part)
            except Exception:part.unlink(missing_ok=True);raise
            part.replace(path);return members
        except Exception as e:
            print(f'Download attempt {attempt+1}/6: {e}',flush=True);time.sleep(min(2**attempt,10))
    raise IOError('Download failed. Download the official ZIP in browser and put it beside this script, then rerun. '+URL)

def extract(raw,s,session):
    fs=float(raw.info['sfreq']);
    if not np.isclose(fs,FS):raise ValueError(f'Unexpected sampling frequency {fs}')
    names=[v8.norm(c) for c in raw.ch_names]
    ix=[]
    for c in v8.MOTOR:
        ids=[i for i,n in enumerate(names) if n in (c,'EEG'+c)]
        if len(ids)!=1:raise ValueError(f'Missing/ambiguous bipolar channel {c}: {raw.ch_names}')
        ix.append(ids[0])
    x=raw.get_data(picks=ix)*1e6
    events=[]
    for t,d,k in zip(raw.annotations.onset,raw.annotations.duration,raw.annotations.description):
        key=str(k).strip()
        if key in {'32766','768','769','770','783','1023'}:
            events.append((int(round((float(t)-raw.first_time)*fs)),int(key),float(d)))
    events.sort(key=lambda a:a[0]);bounds=sorted(set(t for t,k,d in events if k==32766));starts=[t for t,k,d in events if k==768]
    cues=[(t,k) for t,k,d in events if k in (769,770,783)];art=[(t,t+int(round(d*fs))) for t,k,d in events if k==1023]
    if not bounds or not starts or not cues:raise ValueError('Missing original run, trial-start or cue annotations. No inferred run boundaries.')
    if len(starts)!=len(set(starts)) or len(set(t for t,k in cues))!=len(cues):raise ValueError('Duplicate trial/cue onset')
    if any(t<bounds[0] or t>=x.shape[1] for t in starts):raise ValueError('Trial onset outside original run bounds')
    sos=butter(4,[4,40],fs=fs,btype='bandpass',output='sos');ratio=Fraction(v8.FS/fs).limit_denominator(1000)
    rows=[];waves=[];block_summary=[];used=[];session_position=0
    for b,(left,right) in enumerate(zip(bounds,bounds[1:]+[x.shape[1]]),1):
        st=[t for t in starts if left<=t<right]
        if not st:continue
        for j,(a,nxt) in enumerate(zip(st,st[1:]+[right]),1):
            cc=[(t,k) for t,k in cues if a<=t<nxt]
            session_position+=1
            if len(cc)!=1 or cc[0][1]==783:raise ValueError(f'Unresolved screening cue subject {s}, session {session}, block {b}, trial {j}')
            t,k=cc[0];used.append(t)
            if not 0<=(t-a)/fs<=5:raise ValueError('Cue onset inconsistent with trial start')
            rec=dict(subject=s,run=session,block=b,block_position=j,position=session_position,slot=(j-1)%2+1,label=int(k==770),trial_start_sample=a,cue_sample=t,cue_s=t/fs,raw_idx=-1,reason='',ptp_uV=np.nan)
            lo=t+int(round(v8.WINDOW[0]*fs));hi=t+int(round(v8.WINDOW[1]*fs))
            # Artifact markers that begin inside the trial or overlap its analysis window.
            if any(a<=u<nxt or (u<hi and v>lo) for u,v in art):rec['reason']='source_artifact'
            elif not (a<=lo<hi<=nxt and hi<=x.shape[1]):rec['reason']='window_bounds'
            else:
                z=x[:,lo:hi].copy()
                # Original bipolar signals, no average/median re-reference across 3 electrodes.
                if not np.isfinite(z).all():rec['reason']='nonfinite'
                else:
                    rec['ptp_uV']=float(np.max(np.ptp(z,axis=1)))
                    if np.min(z.std(axis=1))<=.05 or rec['ptp_uV']>QC:rec['reason']='flat_or_amplitude_QC'
                    else:
                        z=sosfiltfilt(sos,z,axis=-1);z=resample_poly(z,ratio.numerator,ratio.denominator,axis=-1);z-=z.mean(axis=1,keepdims=True)
                        if z.shape!=(3,v8.T) or not np.isfinite(z).all():raise ValueError('Unexpected filtered shape')
                        rec['raw_idx']=len(waves);waves.append(z.astype(np.float32))
            rows.append(rec)
        bb=rows[-len(st):];block_summary.append(dict(subject=s,run=session,block=b,start_sample=left,end_sample=right,n_trials=len(bb),n_left=sum(r['label']==0 for r in bb),n_right=sum(r['label']==1 for r in bb),n_pass=sum(r['raw_idx']>=0 for r in bb)))
    if sorted(used)!=sorted(t for t,k in cues) or not rows:raise ValueError('Not all original cues matched exactly once')
    return pd.DataFrame(rows),np.stack(waves) if waves else np.empty((0,3,v8.T),np.float32),pd.DataFrame(block_summary)

def pairs(q,eligible=True):
    q=q.sort_values(['subject','run','block','block_position']).copy();g=q.groupby(['subject','run','block'],sort=False)
    for c in ['raw_idx','block_position','label']:q['prev_'+c]=g[c].shift(1)
    q=q[(q.block_position-q.prev_block_position)==1].copy();q['opposite']=q.label!=q.prev_label
    if eligible:q=q[(q.raw_idx>=0)&(q.prev_raw_idx>=0)].copy()
    q.prev_raw_idx=q.prev_raw_idx.astype(int);q.prev_label=q.prev_label.astype(int)
    fmap={int(s):j for j,(_,te) in enumerate(KFold(5,shuffle=True,random_state=v8.SEED).split(SUBS)) for s in np.array(SUBS)[te]};q['fold']=q.subject.map(fmap)
    return q.reset_index(drop=True)

def shuffle(d,seed):
    rng=np.random.default_rng(seed);p=d.prev_raw_idx.to_numpy().copy()
    for ix in d.groupby(['subject','run','block','slot'],sort=True).indices.values():p[ix]=rng.permutation(p[ix])
    return p
v8.shuffled=shuffle

def label_report(q,out):
    a=pairs(q,False);rows=[]
    for (s,slot),g in a.groupby(['subject','slot']):
        if set(g.label)=={0,1}:rows.append(dict(subject=s,slot=slot,n=len(g),opposite=float(g.opposite.mean()),history_BA=balanced_accuracy_score(g.label,1-g.prev_label)))
    pd.DataFrame(rows).to_csv(out/'source_history_by_subject_slot.csv',index=False)
    # Training-only position and previous-label templates (separate from EEG models).
    pp=[]
    for (s,session),te in a.groupby(['subject','run']):
        tr=q[(q.subject!=s)&(q.run!=session)]
        pos=tr.groupby('block_position').label.agg(['sum','count']);p=(pos['sum']+.5)/(pos['count']+1)
        z=te[['subject','run','block','block_position','position','slot','label','prev_label']].copy();z['p_position']=te.block_position.map(p).fillna(.5).to_numpy();pp.append(z)
    pd.concat(pp,ignore_index=True).to_csv(out/'source_position_predictions.csv',index=False)

def overall(p,out):
    # Overall log-score and BA: the weak-prior control is not defined by a slot interaction.
    rows=[]
    for (s,mod,seed,rep),g in p.groupby(['subject','model','seed','rep']):
        if set(g.label)!={0,1}:continue
        prob=np.clip(g.p.to_numpy(float),1e-8,1-1e-8);y=g.label.to_numpy()
        rows.append(dict(subject=s,model=mod,seed=seed,rep=rep,n=len(g),BA=balanced_accuracy_score(y,prob>=.5),gain_bits=1+np.mean(np.where(y==1,np.log2(prob),np.log2(1-prob)))))
    m=pd.DataFrame(rows).groupby(['subject','model'],as_index=False)[['BA','gain_bits','n']].mean();m.to_csv(out/'overall_participant_metrics.csv',index=False);summ=[];diff=[]
    for met in ['gain_bits','BA']:
        w=m.pivot(index='subject',columns='model',values=met).dropna()
        if w.empty:raise RuntimeError('No common participants for overall contrast')
        for model in w.columns:summ.append(dict(metric=met,model=model,**v8.boot(w[model])))
        for ref in ['current','joint_shuffled','joint_test_shuffled']:diff.append(dict(metric=met,contrast='joint minus '+ref,**v8.boot(w['joint']-w[ref])))
    pd.DataFrame(summ).to_csv(out/'overall_summary.csv',index=False);pd.DataFrame(diff).to_csv(out/'overall_contrasts.csv',index=False)

def package(out):
    path=out.parent/'BCI_VALID_results_v10_2b.zip'
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.iterdir()):
            if p.is_file() and p.name!='wave_cache.npz':z.write(p,p.name)
        for p in (Path(__file__),HERE/'BCI_VALID_v8_raw_eegnet.py',HERE/'V10_PROTOCOL.md'):
            if p.exists():z.write(p,p.name)
    print('Output:',path.resolve(),flush=True)

def test():
    rng=np.random.default_rng(10);fs=250.;names=['EEG:C3','EEG:Cz','EEG:C4','EOG:ch01'];raw=mne.io.RawArray(rng.normal(0,8e-6,(4,int(fs*120))),mne.create_info(names,fs,['eeg']*3+['eog']),verbose=False)
    events=[(0,0,'32766'),(60,0,'32766')]
    for b in (0,60):
        for j,l in enumerate([769,770,770,769,769,770]):events.extend([(b+1+9*j,0,'768'),(b+4+9*j,0,str(l))])
    events.append((19,0,'1023')) # third trial rejected; no pairing across its gap.
    raw.set_annotations(mne.Annotations(*zip(*events)))
    q,w,bb=extract(raw,1,1);assert len(q)==12 and len(w)==11 and len(bb)==2
    a=pairs(q);assert not set(a.position)&{1,3,4,7};assert len(a)==8
    assert len(pairs(q,False))==10
    tr=a.iloc[:4].copy();te=a.iloc[4:].copy();assert set(tr.label)=={0,1}
    for mod in v8.MODELS:
        result,diag=v8.fit_predict(w,tr,te,mod,v8.SEED,42,epochs=1)
        assert all(np.isfinite(p).all() and len(p)==len(te) for _,_,p in result)
    print('Synthetic marker parsing, source artifact exclusion, no-gap and no-block-crossing pairing, and four model smoke tests passed. NOT actual GDF validation.')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--archive',type=Path,default=HERE/'BCICIV_2b_gdf.zip');ap.add_argument('--out',type=Path,default=HERE/'results_v10_2b');ap.add_argument('--threads',type=int,default=4);ap.add_argument('--self-test',action='store_true');args=ap.parse_args();torch.set_num_threads(max(1,args.threads));torch.use_deterministic_algorithms(True)
    if args.self_test:test();return
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    # Automatically discover common download locations; no recursive search.
    if not args.archive.exists():
        for p in [HERE.parent/'BCICIV_2b_gdf.zip',Path.home()/'Downloads'/'BCICIV_2b_gdf.zip']:
            if p.exists():args.archive=p;break
    try:
        members=obtain(args.archive)
    except Exception as e:
        v8.save_json(out/'status.json',{'status':'source_download_failed','error':str(e),'source':URL});package(out);raise
    audit=[];qs=[];waves=[];bs=[];offset=0
    with zipfile.ZipFile(args.archive) as z, tempfile.TemporaryDirectory() as tmp:
        for key,(s,r) in sorted(EXPECTED.items()):
            print(f'2b subject {s}/9, screening session {r}/2',flush=True)
            p=Path(tmp)/key.lower();rec=dict(subject=s,run=r,member=members[key],status='failed')
            try:
                with z.open(members[key]) as src,p.open('wb') as dst:shutil.copyfileobj(src,dst)
                rec['sha256']=v8.sha(p);raw=mne.io.read_raw_gdf(p,preload=True,verbose=False);rec['channels']=';'.join(raw.ch_names);rec['annotation_types']=';'.join(sorted(set(raw.annotations.description)))
                q,w,bb=extract(raw,s,r);q.loc[q.raw_idx>=0,'raw_idx']+=offset;offset+=len(w);qs.append(q);waves.append(w);bs.append(bb);rec.update(status='read',n_trials=len(q),n_pass=len(w),n_blocks=len(bb))
            except Exception as e:rec['error']=str(e);print('  FAILED:',e,flush=True)
            finally:p.unlink(missing_ok=True);audit.append(rec);pd.DataFrame(audit).to_csv(out/'source_audit.csv',index=False)
    v8.save_json(out/'run_manifest.json',dict(source=URL,archive_sha256=v8.sha(args.archive),python=__import__('sys').version,mne=mne.__version__,torch=torch.__version__,numpy=np.__version__,scope='screening 01T and 02T only',QC_uV=QC,channels=v8.MOTOR,window_from_cue_s=list(v8.WINDOW),protocol_sha256=v8.sha(HERE/'V10_PROTOCOL.md'),v8_code_sha256=v8.sha(HERE/'BCI_VALID_v8_raw_eegnet.py'),script_sha256=v8.sha(Path(__file__))))
    if qs:
        q=pd.concat(qs,ignore_index=True);q.to_csv(out/'trial_audit.csv',index=False);pd.concat(bs,ignore_index=True).to_csv(out/'block_audit.csv',index=False);label_report(q,out)
    # Require all screening sessions to parse before running models. Preserve audit if not.
    if len(qs)!=18:
        v8.save_json(out/'status.json',{'status':'incomplete_source_audit','sessions_read':len(qs),'expected':18});package(out);return
    x=np.concatenate(waves);a=pairs(q);a.to_csv(out/'matched_pairs.csv',index=False)
    # Protect checkpoint reuse against changed source archive, code or QC. No silent stale results.
    sig=hashlib.sha256((v8.sha(args.archive)+v8.sha(Path(__file__))+v8.sha(HERE/'BCI_VALID_v8_raw_eegnet.py')+v8.sha(out/'matched_pairs.csv')).encode()).hexdigest();sp=out/'checkpoint_signature.json'
    if (out/'parts').exists() and (not sp.exists() or json.loads(sp.read_text()).get('signature')!=sig):raise RuntimeError('Cached predictions do not match source/code/pairs; use a new --out directory.')
    v8.save_json(sp,{'signature':sig})
    v8.run(x,a,out);overall(pd.read_csv(out/'trial_predictions.csv.gz'),out)
    v8.save_json(out/'status.json',dict(status='complete_weak_prior_candidate_control',subjects=int(a.subject.nunique()),n_source_sessions=len(qs),n_source_trials=len(q),n_qc_trials=len(x),matched_trials=len(a),note='Independent screening data; original run markers; small cohort, three bipolar EEG channels. Overall joint versus shuffled log-score is the primary control endpoint. Slot interaction secondary; not proof of equivalence.'))
    package(out)
if __name__=='__main__':main()
