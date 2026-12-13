"""Recalculate held-out prediction metrics from three uploaded result archives.
Does not retrain models or inspect source waveforms. Input: directory containing ZIPs.
"""
import argparse, hashlib, io, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

SEED=20261203
FILES={
    'PhysioNet':'BCI_VALID_results_v8_raw.zip',
    'Pan2023':'BCI_VALID_results_v9_1_pan.zip',
    'BCI_IV_2b':'BCI_VALID_results_v10_2b.zip',
}
MODELS=['current','previous','joint','joint_shuffled','joint_test_shuffled']
KEY=['subject','run','position']
def sha(b):return hashlib.sha256(b).hexdigest()
def ba(y,p):
    y=np.asarray(y);p=np.asarray(p)
    return ((p[y==1]>=.5).mean()+(p[y==0]<.5).mean())/2

def boot(a):
    x=np.asarray(a,float);draw=x[np.random.default_rng(SEED).integers(0,len(x),(20000,len(x)))].mean(1)
    lo,hi=np.quantile(draw,[.025,.975]);return dict(n=len(x),mean=x.mean(),low=lo,high=hi)

def csv(z,name):return pd.read_csv(io.BytesIO(z.read(name)),compression='gzip' if name.endswith('.gz') else None)
def check_metrics(actual,reference,keys):
    j=actual.merge(reference,on=keys,suffixes=('_new','_old'),validate='one_to_one');assert len(j)==len(actual)==len(reference)
    error=max(float(np.max(np.abs(j[c+'_new']-j[c+'_old']))) for c in ['n','mean','low','high']);assert error<1e-6,error;return error

def main(input_dir,out):
    out.mkdir(parents=True,exist_ok=True)
    checks=[]; contrast_all=[]; summaries_all=[]; participants_all=[]; hist_all=[]; hist_detail=[]; split_all=[]; sha_rows=[]; overall_all=[]; overall_summ=[]; pred_counts=[]
    for name,fn in FILES.items():
        path=input_dir/fn; archive_hash=sha(path.read_bytes());z=zipfile.ZipFile(path);assert z.testzip() is None
        a=csv(z,'trial_audit.csv');q=csv(z,'matched_pairs.csv');p=csv(z,'trial_predictions.csv.gz');s=csv(z,'outer_splits.csv');manifest=json.loads(z.read('run_manifest.json'))
        assert not q.duplicated(KEY).any();assert not p.duplicated(KEY+['seed','model','rep']).any();assert p.p.between(0,1).all() and np.isfinite(p.p).all()
        assert set(p.seed)=={20261203,20261204};assert set(p.model)==set(MODELS)
        assert len(p)==18*len(q)
        chk=p.merge(q[KEY+['slot','label','opposite','fold']],on=KEY,how='left',validate='many_to_one',suffixes=('_p','_q'))
        assert len(chk)==len(p) and all((chk[c+'_p']==chk[c+'_q']).all() for c in ['slot','label','opposite','fold'])
        for seed in [20261203,20261204]:
            for model in MODELS:
                g=p[(p.seed==seed)&(p.model==model)]; reps=range(5) if model=='joint_test_shuffled' else [0]
                assert set(g.rep)==set(reps)
                for rep in reps:assert len(g[g.rep==rep])==len(q)
        # Verify pairs against complete eligible audit without bridging artefact gaps or blocks.
        aa=a[a.raw_idx>=0].set_index('raw_idx',verify_integrity=True);cur=aa.loc[q.raw_idx];pre=aa.loc[q.prev_raw_idx];
        assert np.array_equal(cur.subject,pre.subject) and np.array_equal(cur.run,pre.run)
        assert np.array_equal(cur.subject,q.subject) and np.array_equal(cur.run,q.run) and np.array_equal(cur.label,q.label) and np.array_equal(pre.label,q.prev_label)
        assert np.array_equal(cur.position.to_numpy()-pre.position.to_numpy(),np.ones(len(q)))
        if 'block' in a: assert np.array_equal(cur.block,pre.block)
        for r in s.itertuples(index=False):
            tr=q[(q.fold!=r.fold)&(q.run!=r.run)];te=q[(q.fold==r.fold)&(q.run==r.run)]
            assert len(tr)==r.train_n and len(te)==r.test_n
            assert set(tr.subject)==set(map(int,str(r.train_subjects).split(';')));assert set(te.subject)==set(map(int,str(r.test_subjects).split(';')))
            assert not set(tr.subject)&set(te.subject)
            assert not set(np.r_[tr.raw_idx,tr.prev_raw_idx])&set(np.r_[te.raw_idx,te.prev_raw_idx])
            split_all.append({'cohort':name,'fold':r.fold,'run':r.run,'train_n':len(tr),'test_n':len(te),'disjoint_subjects_and_epochs':True})
        # Validate embedded program hashes against run manifests.
        if name=='PhysioNet': hash_pairs={'BCI_VALID_v8_raw_eegnet.py':manifest['script_sha256']}
        elif name=='Pan2023':hash_pairs={'BCI_VALID_v9_1_pan.py':manifest['script'],'BCI_VALID_v8_raw_eegnet.py':manifest['model'],'pan_v7_events.csv':manifest['labels']}
        else:hash_pairs={'BCI_VALID_v10_2b.py':manifest['script_sha256'],'BCI_VALID_v8_raw_eegnet.py':manifest['v8_code_sha256'],'V10_PROTOCOL.md':manifest['protocol_sha256']}
        for member,expected in hash_pairs.items():
            observed=sha(z.read(member));sha_rows.append(dict(cohort=name,member=member,expected=expected,observed=observed,match=observed==expected));assert observed==expected
        # Independent calculation of per-person metrics; repeat-level metrics averaged, no pseudo-replication.
        p['p']=p.p.clip(1e-8,1-1e-8);p['log_gain']=1+np.where(p.label==1,np.log2(p.p),np.log2(1-p.p))
        ms=[];ss=[];cc=[];oo=[];os=[];oc=[]
        for k,g in p.groupby(['subject','slot','model','seed','rep']):
            if len(g)<4 or g.label.nunique()!=2:continue
            ms.append(dict(zip(['subject','slot','model','seed','rep'],k),n_trials=len(g),BA=ba(g.label,g.p),gain_bits=g.log_gain.mean()))
        m=pd.DataFrame(ms).groupby(['subject','slot','model'],as_index=False)[['n_trials','BA','gain_bits']].mean()
        for met in ['gain_bits','BA']:
            w=m.pivot(index='subject',columns=['model','slot'],values=met).dropna();n_complete=len(w)
            for (mod,slot),v in w.items():ss.append(dict(metric=met,model=mod,slot=slot,**boot(v)))
            for ref in ['current','joint_shuffled','joint_test_shuffled']:
                d1=w['joint',1]-w[ref,1];d2=w['joint',2]-w[ref,2]
                for k,v in [('slot1',d1),('slot2',d2),('interaction',d2-d1)]:cc.append(dict(metric=met,contrast='joint minus '+ref+' '+k,**boot(v)))
        new_s=pd.DataFrame(ss);new_c=pd.DataFrame(cc)
        err=max(check_metrics(new_s,csv(z,'summary.csv'),['metric','model','slot']),check_metrics(new_c,csv(z,'contrasts.csv'),['metric','contrast']))
        # Overall endpoints: use cohort-specific complete paired population, to support descriptive comparison.
        for k,g in p.groupby(['subject','model','seed','rep']):
            if g.label.nunique()!=2:continue
            oo.append(dict(zip(['subject','model','seed','rep'],k),BA=ba(g.label,g.p),gain_bits=g.log_gain.mean()))
        om=pd.DataFrame(oo).groupby(['subject','model'],as_index=False)[['BA','gain_bits']].mean();valid=set(w.index);om=om[om.subject.isin(valid)]
        for met in ['gain_bits','BA']:
            ow=om.pivot(index='subject',columns='model',values=met).dropna()
            for mod,v in ow.items():os.append(dict(metric=met,model=mod,**boot(v)))
            for ref in ['current','joint_shuffled','joint_test_shuffled']:oc.append(dict(metric=met,contrast='joint minus '+ref,**boot(ow['joint']-ow[ref])))
        if name=='BCI_IV_2b':err=max(err,check_metrics(pd.DataFrame(os),csv(z,'overall_summary.csv'),['metric','model']),check_metrics(pd.DataFrame(oc),csv(z,'overall_contrasts.csv'),['metric','contrast']))
        # Direct source-history audit on full labels prior to QC. Preserve chronology caveat for Pan.
        groups=['subject','run']+(['block'] if 'block' in a else []);a=a.sort_values(groups+['position']);a['prev_label']=a.groupby(groups).label.shift();a['prev_pos']=a.groupby(groups).position.shift();a=a[a.position-a.prev_pos==1].copy()
        for slot in ['all',1,2]:
            g=a if slot=='all' else a[a.slot==slot];v=[]
            for subject,k in g.groupby('subject'):
                if k.label.nunique()==2:
                    row=dict(cohort=name,slot=slot,subject=subject,n_trials=len(k),opposite=(k.label!=k.prev_label).mean(),history_BA=ba(k.label,1-k.prev_label));hist_detail.append(row);v.append(row['history_BA'])
            hist_all.append(dict(cohort=name,slot=slot,n_transitions=len(g),fraction_opposite=(g.label!=g.prev_label).mean(),**boot(v)))
        if name=='BCI_IV_2b':
            old=csv(z,'source_history_by_subject_slot.csv');new=pd.DataFrame(hist_detail);new=new[(new.cohort==name)&(new.slot!='all')].copy();new.slot=new.slot.astype(int);j=old.merge(new,on=['subject','slot']);assert len(j)==18 and np.max(np.abs(j.history_BA_x-j.history_BA_y))<1e-10
        for d,arr in [(new_c,contrast_all),(new_s,summaries_all),(m,participants_all),(pd.DataFrame(oc),overall_all),(pd.DataFrame(os),overall_summ)]:d.insert(0,'cohort',name);arr.append(d)
        checks.append(dict(cohort=name,archive=fn,sha256=archive_hash,source_subjects=csv(z,'trial_audit.csv').subject.nunique(),source_sessions=csv(z,'trial_audit.csv')[['subject','run']].drop_duplicates().shape[0],source_trials=len(csv(z,'trial_audit.csv')),qc_trials=len(aa),matched_trials=len(q),matched_subjects=q.subject.nunique(),complete_paired_subjects=n_complete,prediction_rows=len(p),outer_splits=len(s),fits_expected=len(s)*2*4,max_metric_difference=err))
        print(name,checks[-1],flush=True)
    for arr,f in [(checks,'cohort_flow.csv'),(hist_all,'source_history_summary.csv'),(hist_detail,'source_history_participant.csv'),(split_all,'split_audit.csv'),(sha_rows,'embedded_hash_audit.csv')]:pd.DataFrame(arr).to_csv(out/f,index=False)
    for arr,f in [(contrast_all,'slot_contrasts.csv'),(summaries_all,'slot_summary.csv'),(participants_all,'participant_metrics.csv'),(overall_all,'overall_contrasts.csv'),(overall_summ,'overall_summary.csv')]:pd.concat(arr,ignore_index=True).to_csv(out/f,index=False)
    print(pd.DataFrame(hist_all).to_string(index=False))
    print(pd.concat(overall_all).query("contrast=='joint minus joint_shuffled'").to_string(index=False))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,default=Path('..'));ap.add_argument('--out',type=Path,default=Path('results'));args=ap.parse_args();main(args.input,args.out)
