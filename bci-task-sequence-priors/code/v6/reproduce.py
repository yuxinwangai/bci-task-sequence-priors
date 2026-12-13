#!/usr/bin/env python3
"""Exploratory derived-data audit; run with --input-dir containing original v3/v5 ZIPs."""
import argparse,zipfile,json,hashlib,sys
from pathlib import Path
import numpy as np,pandas as pd,sklearn
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score,log_loss,roc_auc_score
from threadpoolctl import threadpool_limits
SEED=20261203
p=argparse.ArgumentParser();p.add_argument('--input-dir',type=Path,default=Path('.'));p.add_argument('--out',type=Path,default=Path('v6_extended'));a=p.parse_args();o=a.out;o.mkdir(parents=True,exist_ok=True)
def load(v,name):
 with zipfile.ZipFile(a.input_dir/f'BCI_VALID_results_{v}.zip') as z:return pd.read_csv(z.open(name))
def met(y,p):
 y=np.asarray(y);p=np.asarray(p);assert set(y)=={0,1} and np.isfinite(p).all()
 return dict(BA=balanced_accuracy_score(y,p>=.5),LL=log_loss(y,p,labels=[0,1]),Brier=np.mean((y-p)**2),AUC=roc_auc_score(y,p))
def boot(x):
 x=np.asarray(x,float);n=len(x);b=x[np.random.default_rng(SEED).integers(0,n,(20000,n))].mean(1);return dict(n=n,mean=x.mean(),low=np.quantile(b,.025),high=np.quantile(b,.975))
def summary(r,keys):
 rows=[]
 for ix,g in r.groupby(keys):
  if not isinstance(ix,tuple):ix=(ix,)
  for m in ['BA','LL','Brier','AUC']:rows.append(dict(zip(keys,ix))|dict(metric=m,n_blocks=len(g))|boot(g.groupby('subject')[m].mean()))
 return pd.DataFrame(rows)
def model(X,y,fam):
 if fam=='LR':
  sc=StandardScaler().fit(X);m=LogisticRegression(C=.1,max_iter=500).fit(sc.transform(X),y);return lambda v:m.predict_proba(sc.transform(v))[:,1]
 m=HistGradientBoostingClassifier(max_iter=40,max_leaf_nodes=15,min_samples_leaf=25,l2_regularization=1,learning_rate=.1,random_state=SEED).fit(X,y);return lambda v:m.predict_proba(v)[:,1]
def phase(f):
 e=load('v3','event_sequences.csv');e=e[e.dataset=='nm000338'].copy();e['day']=e.recording.str.extract(r'/ses-(\d+)/').astype(int);e['phase']=e.recording.str.extract(r'acq-(train|test)_');e['subject']=e.subject.str.replace('sub-','',regex=False).astype(int)
 assert len(e)==21500 and not e.duplicated(['subject','day','phase','position']).any()
 s=e.pivot(index=['subject','day','phase'],columns='position',values='label').astype(int);assert s.shape==(215,100) and (s.sum(axis=1)==50).all()
 sf=f.pivot(index=['subject','day'],columns='position',values='label').astype(int)
 for sub,day in sf.index:assert np.array_equal(sf.loc[(sub,day)],s.loc[(sub,day,'train')])
 S=s.index.get_level_values('subject');D=s.index.get_level_values('day');P=s.index.get_level_values('phase');st=s.apply(lambda x:''.join(map(str,x)),axis=1);counts=[];rows=[]
 for ph,g in st.groupby(level='phase'):
  for i,(seq,n) in enumerate(g.value_counts().items()):counts.append(dict(phase=ph,rank=i+1,n_blocks=n,sequence=seq))
 for sub,day,ph in s.index:
  for trainph in ['train','test']:
   tr=s[(S!=sub)&(D!=day)&(P==trainph)];p=(tr.sum(axis=0)+.5)/(len(tr)+1);y=s.loc[(sub,day,ph)].to_numpy();tst=st.loc[tr.index];rows.append(dict(subject=sub,day=day,test_phase=ph,train_phase=trainph,n_train_blocks=len(tr),exact_sequence_seen=st.loc[(sub,day,ph)] in set(tst),matches_mode=st.loc[(sub,day,ph)]==tst.value_counts().index[0],**met(y,p)))
 pd.DataFrame(counts).to_csv(o/'phase_sequence_frequencies.csv',index=False);r=pd.DataFrame(rows);r.to_csv(o/'phase_template_block_metrics.csv',index=False);summary(r,['test_phase','train_phase']).to_csv(o/'phase_template_summary.csv',index=False)
 d=[]
 for ph,g in r.groupby('test_phase'):
  w=g.pivot(index=['subject','day'],columns='train_phase',values=['BA','LL'])
  for m in ['BA','LL']:d.append(dict(test_phase=ph,metric=m,contrast='same phase minus other phase',**boot((w[m][ph]-w[m]['test' if ph=='train' else 'train']).groupby('subject').mean())))
 pd.DataFrame(d).to_csv(o/'phase_template_paired_differences.csv',index=False)
def eeg(f):
 pr=load('v5','predictions.csv');pr=pr[(pr.threshold_uV==500)&(pr.feature=='history')];assert pr.groupby(['subject','test_day']).ngroups==90
 wanted=set(zip(pr.subject,pr.test_day,pr.position));seq=f.pivot(index=['subject','day'],columns='position',values='label').astype(int);st=seq.apply(lambda x:''.join(map(str,x)),axis=1)
 subs=np.array(sorted(f.subject.unique()));fm={s:j for j,(_,t) in enumerate(KFold(5,shuffle=True,random_state=SEED).split(subs)) for s in subs[t]};S=seq.index.get_level_values('subject');D=seq.index.get_level_values('day');F=np.array([fm[s] for s in S])
 pref=lambda p:[c for c in f if c.startswith(p)];early=sum([pref('early_'+r+'_erp_') for r in ['motor','posterior','frontal']],[]);late=sum([pref('late_'+r+'_power_') for r in ['motor','posterior','frontal']],[]);motor=pref('late_motor_power_');ctrl=pref('early_posterior_erp_')+pref('late_emg_')
 groups={'early_EEG':early,'late_EEG':late,'early_late_EEG':early+late,'control':ctrl,'control_motor':ctrl+motor,'position_control':['tpl']+ctrl,'position_control_motor':['tpl']+ctrl+motor,'EEG_position':early+late+['tpl'],'pre_motor':pref('pre_motor_power_')}
 needed=sorted(set(sum(groups.values(),[]))-{'tpl'});v=f[f.pass500.astype(bool)&(f.previous_label>=0)].dropna(subset=needed).copy();v['fold']=v.subject.map(fm);v['is_test']=[(s,d,p) in wanted for s,d,p in zip(v.subject,v.day,v.position)];assert v.is_test.sum()==len(pr)
 rows=[];stress=[];agree=[];splits=[];pred=[]
 for fold in range(5):
  for day in [1,2]:
   tr=v[(v.fold!=fold)&(v.day!=day)].copy();te=v[(v.fold==fold)&(v.day==day)&v.is_test].copy();assert not set(tr.subject)&set(te.subject)
   ts=seq[(F!=fold)&(D!=day)];mode=st.loc[ts.index].value_counts().index[0];seen=set(st.loc[ts.index]);n=len(ts);counts=ts.sum(axis=0);prior=(counts+.5)/(n+1);tr['tpl']=np.nan
   for sub,idx in tr.groupby('subject').groups.items():
    pp=(counts-ts.loc[(sub,3-day)]+.5)/n;p=pp.loc[tr.loc[idx,'position']].to_numpy();tr.loc[idx,'tpl']=np.log(p/(1-p))
   pt=prior.loc[te.position].to_numpy();te['tpl']=np.log(pt/(1-pt));qc=tr.groupby('position').label.agg(['sum','count']).reindex(range(1,101),fill_value=0);pq=((qc['sum']+.5)/(qc['count']+1)).loc[te.position].to_numpy()
   te['common']=[st.loc[(s,d)]==mode for s,d in zip(te.subject,te.day)];te['seen']=[st.loc[(s,d)] in seen for s,d in zip(te.subject,te.day)];te['discordant']=te.label.to_numpy()!=(pt>=.5)
   splits.append(dict(fold=fold,day=day,n_train_subjects=tr.subject.nunique(),n_train_blocks=n,n_train_trials=len(tr),n_test_subjects=te.subject.nunique(),n_test_trials=len(te),test_subjects=';'.join(map(str,sorted(te.subject.unique())))))
   probs={'position_raw':pt,'position_QC':pq}
   for fam,keys in [('LR',list(groups)),('HGB',['early_late_EEG','late_EEG','EEG_position'])]:
    for key in keys:
     cs=groups[key];m=model(tr[cs].to_numpy(),tr.label.to_numpy(),fam);name=f'{fam}_{key}';probs[name]=m(te[cs].to_numpy())
     if key=='EEG_position':
      for off in range(10,100,10):
       xx=te[cs].to_numpy().copy();p=prior.loc[(te.position.to_numpy()-1+off)%100+1].to_numpy();xx[:,-1]=np.log(p/(1-p));p=m(xx)
       for sub,idx in te.groupby('subject').indices.items():
        g=te.iloc[idx];stress.append(dict(subject=sub,day=day,common=bool(g.common.iloc[0]),family=fam,offset=off,**met(g.label,p[idx])))
   for sub,idx in te.groupby('subject').indices.items():
    g=te.iloc[idx];base=dict(subject=sub,day=day,fold=fold,common=bool(g.common.iloc[0]),seen=bool(g.seen.iloc[0]))
    for name,ps in probs.items():
     p=ps[idx];rows.append(base|dict(model=name,n_trials=len(g))|met(g.label,p))
     for pos,y,dis,pp in zip(g.position,g.label,g.discordant,p):pred.append(base|dict(model=name,position=pos,label=y,discordant=dis,p=pp))
     for flag in [False,True]:
      mask=g.discordant.to_numpy()==flag;y=g.label.to_numpy()[mask]
      if len(y) and set(y)=={0,1}:agree.append(base|dict(discordant=flag,model=name,n_trials=len(y))|met(y,p[mask]))
   print('fold',fold,'day',day,'test',len(te),flush=True)
 pd.DataFrame(splits).to_csv(o/'openbmi_outer_splits.csv',index=False);r=pd.DataFrame(rows);r.to_csv(o/'openbmi_block_metrics.csv',index=False);pd.DataFrame(pred).to_csv(o/'openbmi_trial_predictions.csv.gz',index=False,compression='gzip')
 stt=pd.concat([r.assign(stratum='all'),r.assign(stratum=np.where(r.common,'modal','other')),r.assign(stratum=np.where(r.seen,'seen','unseen'))]);summary(stt,['stratum','model']).to_csv(o/'openbmi_model_summary.csv',index=False)
 d=pd.DataFrame(agree);d.to_csv(o/'openbmi_agreement_block_metrics.csv',index=False);summary(d[~d.common],['discordant','model']).to_csv(o/'openbmi_other_sequence_agreement_summary.csv',index=False)
 pairs=[('LR_early_late_EEG','LR_EEG_position'),('HGB_early_late_EEG','HGB_EEG_position'),('LR_control','LR_control_motor'),('LR_position_control','LR_position_control_motor'),('LR_late_EEG','LR_early_late_EEG'),('position_raw','position_QC')];d=[]
 for name,g in stt.groupby('stratum'):
  w=g.pivot(index=['subject','day'],columns='model',values=['BA','LL'])
  for aa,b in pairs:
   for m in ['BA','LL']:d.append(dict(stratum=name,contrast=b+' minus '+aa,metric=m,n_blocks=len(w),**boot((w[m][b]-w[m][aa]).groupby('subject').mean())))
 pd.DataFrame(d).to_csv(o/'openbmi_paired_differences.csv',index=False)
 z=pd.DataFrame(stress);z.to_csv(o/'openbmi_context_rotation_metrics.csv',index=False);z=z.groupby(['subject','day','common','family'])[['BA','LL']].mean().reset_index();z['model']=z.family+'_EEG_position';z=z.merge(r[['subject','day','model','BA','LL']],on=['subject','day','model'],suffixes=('_shift','_aligned'));d=[]
 for (fam,c),g in z.groupby(['family','common']):
  for m in ['BA','LL']:d.append(dict(family=fam,common=c,metric=m,n_blocks=len(g),**boot((g[m+'_shift']-g[m+'_aligned']).groupby(g.subject).mean())))
 pd.DataFrame(d).to_csv(o/'openbmi_context_rotation_summary.csv',index=False)
f=load('v5','trial_features.csv');phase(f)
with threadpool_limits(limits=2):eeg(f)
(o/'manifest.json').write_text(json.dumps(dict(seed=SEED,python=sys.version,numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,input_sha256={f'v{v}':hashlib.sha256((a.input_dir/f'BCI_VALID_results_{v}.zip').read_bytes()).hexdigest() for v in ['v3','v5']}),indent=2));print('Done',flush=True)
