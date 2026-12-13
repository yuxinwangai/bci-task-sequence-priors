"""Independent metadata recalculation and exploratory previous-EEG stress test.
Inputs: user's V7 external and V2 results ZIPs. No network/raw EEG needed.
Run python recheck.py --input-dir PATH --out PATH.
"""
import argparse, hashlib, io, zipfile, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits
SEED=20261203

def boot(x):
    x=np.asarray(x,float); b=x[np.random.default_rng(SEED).integers(0,len(x),size=(20000,len(x)))].mean(1)
    return dict(n=len(x),mean=x.mean(),low=np.quantile(b,.025),high=np.quantile(b,.975))

def bits(y,p):
    p=np.clip(p,1e-8,1-1e-8);return 1+np.mean(np.where(y==1,np.log2(p),np.log2(1-p)))

def metadata(path,out):
    with zipfile.ZipFile(path) as z:
        a=pd.read_csv(z.open('recording_audit.csv')); e=pd.read_csv(z.open('event_sequences.csv')); orig=pd.read_csv(z.open('block_metrics.csv')); reg=pd.read_csv(z.open('locked_registry.csv')); summ=pd.read_csv(z.open('summary.csv'))
    e=e.sort_values(['dataset','recording','position']);g=e.groupby(['dataset','recording']);seq=[];pred=[];coverage=[]
    for (ds,k),v in a[(a.status=='read') & a.reason.isna()].groupby(['dataset','group']):
        v=v.sort_values('recording');Y=np.stack([g.get_group((ds,r)).label.to_numpy(int) for r in v.recording]);S=v.subject.to_numpy();
        assert (Y.mean(1)==.5).all(); assert all(np.all(np.diff(g.get_group((ds,r)).onset_s)>0) for r in v.recording)
        h=np.array([hashlib.sha256(y.astype('uint8').tobytes()).hexdigest() for y in Y]);ct=pd.Series(h).value_counts();seq.append(dict(dataset=ds,group=k,n_records=len(v),n_subjects=len(set(S)),n_trials_per_record=Y.shape[1],unique_sequences=len(ct),max_reuse=int(ct.iloc[0]),n_records_exact_reuse=int(ct[ct>1].sum()),class_sorted_records=int(sum(np.sum(y[1:]!=y[:-1])==1 for y in Y))))
        for i in range(len(v)):
            tr=S!=S[i];
            if len(set(S[tr]))<3:continue
            p=(Y[tr].sum(0)+.5)/(tr.sum()+1);row=dict(dataset=ds,subject=S[i],recording=v.recording.iloc[i],n_trials=len(Y[i]),position_BA=np.mean((p>=.5)==Y[i]),position_gain_bits=bits(Y[i],p),exact_sequence_seen=bool(np.any(h[tr]==h[i])),n_train_blocks=int(tr.sum()));
            # Retrospective stress test; grouping on test-label sequence is not deployable or independent prospective validation.
            tr=tr&(h!=h[i]);row['sequence_excluded_train_subjects']=len(set(S[tr]));
            if len(set(S[tr]))>=3:
                p2=(Y[tr].sum(0)+.5)/(tr.sum()+1);row.update(exclude_same_sequence_BA=np.mean((p2>=.5)==Y[i]),exclude_same_sequence_gain_bits=bits(Y[i],p2))
            pred.append(row)
    r=pd.DataFrame(pred);s=pd.DataFrame(seq);r.to_csv(out/'external_block_recalculation.csv',index=False);s.to_csv(out/'external_sequence_groups.csv',index=False)
    j=r.merge(orig,on=['dataset','subject','recording'],validate='one_to_one',suffixes=('_recalc','_original'));assert len(j)==len(r)==len(orig)
    for m in ['position_BA','position_gain_bits','n_train_blocks']:
        assert np.allclose(j[m+'_recalc'],j[m+'_original'],atol=1e-12)
    for _,row in reg.iterrows():
        ds=row.dataset;d=r[r.dataset==ds];aa=a[a.dataset==ds];ss=s[s.dataset==ds];valid=d[d.sequence_excluded_train_subjects>=3];record=dict(dataset=ds,name=row['name'],nominal_subjects=row.nominal_subjects,files_listed=len(aa),files_read=int(sum(aa.status=='read')),eligible_subjects=d.subject.nunique(),eligible_blocks=len(d),eligible_trials=int(d.n_trials.sum()),blocks_with_exact_reuse=int(d.exact_sequence_seen.sum()),blocks_with_sequence_exclusion_support=len(valid),subjects_with_sequence_exclusion_support=valid.subject.nunique())
        if len(d):
            for metric in ['position_BA','position_gain_bits']:
                for key,val in boot(d.groupby('subject')[metric].mean()).items():record[metric+'_'+key]=val
        if len(valid):
            for metric in ['position_BA','position_gain_bits','exclude_same_sequence_BA','exclude_same_sequence_gain_bits']:
                record['supported_subset_'+metric]=valid.groupby('subject')[metric].mean().mean()
        coverage.append(record)
    pd.DataFrame(coverage).to_csv(out/'external_recalculated_summary.csv',index=False)
    print('Metadata: exact agreement with supplied results:',len(r),'blocks',r.n_trials.sum(),'trials')

def eeg(path,out):
    with zipfile.ZipFile(path) as z:
        q=pd.read_csv(z.open('trial_qc_v2.csv')).sort_values(['subject','run','onset_s']); ix=pd.read_csv(z.open('features_index.csv'));X=dict(np.load(io.BytesIO(z.read('features_v2.npz'))))
    ix['row']=np.arange(len(ix));q=q.merge(ix[['subject','run','trial','label','row']],on=['subject','run','trial','label'],how='left',validate='one_to_one');q=q.sort_values(['subject','run','onset_s']);q['position']=q.groupby(['subject','run']).cumcount()+1;q['slot']=(q.position-1)%2+1;q['prev_row']=q.groupby(['subject','run']).row.shift(1);q['prev_label']=q.groupby(['subject','run']).label.shift(1);q['prev_onset']=q.groupby(['subject','run']).onset_s.shift(1)
    # ensure nonoverlapping prior trial's late feature interval (ends +3.5 s)
    q['separation']=q.onset_s-q.prev_onset;subs=np.array(sorted(q.subject.unique()));fm={s:j for j,(_,t) in enumerate(KFold(5,shuffle=True,random_state=SEED).split(subs)) for s in subs[t]};q['fold']=q.subject.map(fm)
    assert (q.loc[q.slot==2,'prev_label']!=q.loc[q.slot==2,'label']).all()
    # Fixed, per-trial log-Euclidean covariance transform, no test-trained parameters.
    C=X['motor_csp'].astype(float);dim=C.shape[1];C=.95*C+.05*np.eye(dim)[None,:,:]/dim;v,w=np.linalg.eigh(C);L=(w*np.log(np.maximum(v,1e-12))[...,None,:])@np.swapaxes(w,-2,-1);ii,jj=np.triu_indices(dim);F=np.concatenate([L[:,ii,jj],X['motor_power']],axis=1)
    rows=[];counts=[]
    with threadpool_limits(limits=2):
        for lim in [250,500,1000]:
            # Previous trial must itself be QC eligible; shift before selection.
            q['prev_pass']=q.groupby(['subject','run'])[f'pass{lim}'].shift(1).eq(True)
            v=q[q[f'pass{lim}'] & q.prev_pass & q.row.notna() & q.prev_row.notna() & (q.separation>3.5)].copy();v.row=v.row.astype(int);v.prev_row=v.prev_row.astype(int)
            for cond,g in v.groupby('condition'):
                for slot,sg in g.groupby('slot'):
                    counts.append(dict(threshold=lim,condition=cond,slot=slot,subjects=sg.subject.nunique(),trials=len(sg),prev_opposite_fraction=(sg.prev_label!=sg.label).mean()))
                for fold in range(5):
                    for run in sorted(g.run.unique()):
                        tr=g[(g.fold!=fold)&(g.run!=run)&(g.slot==2)];te=g[(g.fold==fold)&(g.run==run)];
                        if te.empty:continue
                        assert not set(tr.subject)&set(te.subject);assert set(tr.label)=={0,1}
                        for model in ('current_EEG','previous_EEG','current_plus_previous_EEG'):
                            def design(d):
                                if model=='current_EEG':return F[d.row]
                                if model=='previous_EEG':return F[d.prev_row]
                                return np.concatenate([F[d.row],F[d.prev_row]],axis=1)
                            A,B=design(tr),design(te);sc=StandardScaler().fit(A);m=LogisticRegression(C=.1,max_iter=500).fit(sc.transform(A),tr.label);p=m.predict_proba(sc.transform(B))[:,1]
                            for s,r,pos,slot,y,pr in zip(te.subject,te.run,te.position,te.slot,te.label,p):rows.append(dict(threshold=lim,condition=cond,subject=s,run=r,position=pos,slot=slot,label=y,model=model,p=pr))
    p=pd.DataFrame(rows);p.to_csv(out/'previous_eeg_trial_predictions.csv.gz',index=False,compression='gzip');pd.DataFrame(counts).to_csv(out/'previous_eeg_coverage.csv',index=False)
    res=[]
    for k,g in p.groupby(['threshold','condition','subject','slot','model']):
        if len(g)>=4 and set(g.label)=={0,1}:res.append(dict(zip(['threshold','condition','subject','slot','model'],k))|dict(n_trials=len(g),BA=balanced_accuracy_score(g.label,g.p>=.5),gain_bits=bits(g.label.to_numpy(),g.p.to_numpy())))
    m=pd.DataFrame(res);m.to_csv(out/'previous_eeg_participant_metrics.csv',index=False);summ=[];diff=[]
    for (lim,cond),g in m.groupby(['threshold','condition']):
        # Complete support for both slots and all three models at each threshold.
        for met in ['BA','gain_bits']:
            w=g.pivot(index='subject',columns=['model','slot'],values=met).dropna()
            for (mod,slot),col in w.items():summ.append(dict(threshold=lim,condition=cond,metric=met,model=mod,slot=slot,**boot(col)))
            for mod in w.columns.get_level_values(0).unique():
                diff.append(dict(threshold=lim,condition=cond,metric=met,contrast=mod+' slot2-slot1',**boot(w[(mod,2)]-w[(mod,1)])))
            for slot in [1,2]:diff.append(dict(threshold=lim,condition=cond,metric=met,contrast='joint minus current slot'+str(slot),**boot(w[('current_plus_previous_EEG',slot)]-w[('current_EEG',slot)])))
            diff.append(dict(threshold=lim,condition=cond,metric=met,contrast='joint incremental effect slot2 minus slot1',**boot((w[('current_plus_previous_EEG',2)]-w[('current_EEG',2)])-(w[('current_plus_previous_EEG',1)]-w[('current_EEG',1)]))))
    pd.DataFrame(summ).to_csv(out/'previous_eeg_summary.csv',index=False);pd.DataFrame(diff).to_csv(out/'previous_eeg_contrasts.csv',index=False);print('Previous-EEG stress test done')

def main():
    p=argparse.ArgumentParser();p.add_argument('--input-dir',type=Path,default=Path('.'));p.add_argument('--out',type=Path,default=Path('followup'));a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);p1=a.input_dir/'BCI_VALID_results_v7_external.zip';p2=a.input_dir/'BCI_VALID_results_v2.zip';metadata(p1,a.out);eeg(p2,a.out);(a.out/'manifest.json').write_text(json.dumps({'seed':SEED,'inputs':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [p1,p2]},'status':'exploratory follow-up, not independent confirmation'},indent=2))
if __name__=='__main__':main()
