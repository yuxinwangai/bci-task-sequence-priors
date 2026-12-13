from pathlib import Path
import numpy as np,pandas as pd,zipfile,io,json,shutil
p=Path(__file__).resolve().parents[2];root=p/'reproduction_inputs'
(p/'audit/v13').mkdir(exist_ok=True); (p/'reproduction_inputs').mkdir(exist_ok=True)
coh={'PhysioNet':'BCI_VALID_results_v8_raw.zip','Pan2023':'BCI_VALID_results_v9_1_pan.zip','BCI_IV_2b':'BCI_VALID_results_v10_2b.zip'}
rows=[];sh=[];seedrows=[];software=[]; qc=[]
for name,fn in coh.items():
 with zipfile.ZipFile(root/fn) as z:
  a=pd.read_csv(z.open('participant_metrics.csv')); d=pd.read_csv(z.open('shuffle_diagnostics.csv')); tr=pd.read_csv(z.open('trial_audit.csv')); pr=pd.read_csv(z.open('trial_predictions.csv.gz'),compression='gzip'); m=json.loads(z.read('run_manifest.json'))
  print(name,a.columns.tolist(),d.columns.tolist(),flush=True)
  software.append({'cohort':name,**{k:m.get(k,'not recorded') for k in ['python','numpy','mne','torch']}})
  g=d[d.model=='joint_shuffled'];sh.append(dict(cohort=name,fits=len(g),train_mean=g.train_history_unchanged.mean(),train_min=g.train_history_unchanged.min(),train_max=g.train_history_unchanged.max(),test_mean=g.test_history_unchanged.mean(),test_min=g.test_history_unchanged.min(),test_max=g.test_history_unchanged.max()))
  for reason,n in tr.reason.fillna('eligible').value_counts().items():qc.append(dict(cohort=name,reason=reason,n=n))
  for metric in ['gain_bits','BA']:
   w=a.pivot(index='subject',columns=['model','slot'],values=metric).dropna();v=(w['joint',2]-w['joint_shuffled',2])-(w['joint',1]-w['joint_shuffled',1]);loo=(v.sum()-v)/(len(v)-1)
   rows.append(dict(cohort=name,metric=metric,n=len(v),mean=v.mean(),median=v.median(),n_positive=(v>0).sum(),n_negative=(v<0).sum(),leave_one_out_min=loo.min(),leave_one_out_max=loo.max()))
  pr['gain_bits']=1+np.log2(np.where(pr.label==1,pr.p,1-pr.p).clip(1e-8,1));pr['correct']=((pr.p>=.5)==pr.label).astype(float)
  for seed in [20261203,20261204]:
   for metric in ['gain_bits','BA']:
    r=[]
    for (s,slot,mod),g in pr[(pr.seed==seed)&pr.model.isin(['joint','joint_shuffled'])].groupby(['subject','slot','model']):
     if len(g)<4 or g.label.nunique()!=2:continue
     r.append([s,slot,mod,g.gain_bits.mean() if metric=='gain_bits' else g.groupby('label').correct.mean().mean()])
    w=pd.DataFrame(r,columns=['subject','slot','model','metric']).pivot(index='subject',columns=['model','slot'],values='metric').dropna();v=(w['joint',2]-w['joint_shuffled',2])-(w['joint',1]-w['joint_shuffled',1]);b=v.to_numpy()[np.random.default_rng(20261203).integers(0,len(v),(20000,len(v)))].mean(1);lo,hi=np.quantile(b,[.025,.975]);seedrows.append(dict(cohort=name,seed=seed,metric=metric,n=len(v),mean=v.mean(),low=lo,high=hi))
for n,r in [('influence',rows),('shuffle_retention',sh),('seed_specific',seedrows),('software',software),('qc_reasons',qc)]:
 pd.DataFrame(r).to_csv(p/'audit/v13'/f'{n}.csv',index=False);print(n,pd.DataFrame(r).to_string(index=False),flush=True)
