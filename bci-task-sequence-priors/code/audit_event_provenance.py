from pathlib import Path
import pandas as pd,numpy as np,zipfile,hashlib
import argparse,re,json
P=argparse.ArgumentParser();P.add_argument('--input-dir',type=Path,default=Path('.'));P.add_argument('--out',type=Path,default=Path('audit'));a=P.parse_args();a.out.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(a.input_dir/'BCI_VALID_results_v3.zip') as z:
 e=pd.read_csv(z.open('event_sequences.csv'));r=pd.read_csv(z.open('recording_audit.csv'));t=pd.read_csv(z.open('tree_log.csv'))
r.groupby(['dataset','status','route'],dropna=False).size().rename('files').reset_index().to_csv(a.out/'event_routes.csv',index=False);t.to_csv(a.out/'event_commits.csv',index=False)
e=e.merge(r[['dataset','recording','route']],on=['dataset','recording'],validate='many_to_one');rows=[]
for ds,g in e.groupby('dataset'):
 ns={'nm000158':40,'nm000250':40,'nm000329':72,'nm000338':100}[ds]
 for mode in ['all','pinned_git_only']:
  d=g if mode=='all' else g[g.route=='pinned_git'];blocks=[]
  for (s,rec),h in d.groupby(['subject','recording']):
   y=h.sort_values('position').label.to_numpy(int)
   if ds=='nm000158' and s in {'sub-5','sub-15','sub-49'}:continue
   if len(y)!=ns or sum(y)*2!=ns:continue
   phase='all';key=re.sub(r'sub-[^/_]+','sub',rec);day=-1
   if ds=='nm000338':phase=re.search(r'acq-(train|test)_',rec).group(1);key=phase;day=int(re.search(r'/ses-(\d+)/',rec).group(1))
   blocks.append((s,rec,phase,key,day,y))
  b=pd.DataFrame(blocks,columns=['subject','recording','phase','key','day','y']);pred=[]
  for (ph,k),v in b.groupby(['phase','key']):
   Y=np.stack(v.y);S=v.subject.to_numpy();D=v.day.to_numpy();M=(S[:,None]!=S[None,:]);
   if ds=='nm000338':M&=D[:,None]!=D[None,:]
   n=M.sum(1);p=(M.astype(float)@Y+.5)/(n[:,None]+1)
   for j in np.flatnonzero(n>=3):
    pred.append((ph,S[j],v.recording.iloc[j],np.mean((p[j]>=.5)==Y[j]),1+np.mean(np.where(Y[j]==1,np.log2(p[j]),np.log2(1-p[j])))))
  d=pd.DataFrame(pred,columns=['phase','subject','recording','BA','gain'])
  for ph,h in d.groupby('phase'):
   v=h.groupby('subject')[['BA','gain']].mean();n=len(v);rng=np.random.default_rng(20261203);ind=rng.integers(0,n,(20000,n));s={'dataset':ds,'phase':ph,'mode':mode,'participants':n,'records':len(h),'trials':len(h)*ns}
   for m in ['BA','gain']:
    z=v[m].to_numpy();lo,hi=np.quantile(z[ind].mean(1),[.025,.975]);s.update({m:z.mean(),m+'_low':lo,m+'_high':hi})
   rows.append(s)
pd.DataFrame(rows).to_csv(a.out/'pinned_route_sensitivity.csv',index=False);print(pd.DataFrame(rows).to_string(index=False))
# Retain original route and hash metadata without republishing raw event files.
r.to_csv(a.out/'v3_file_provenance.csv',index=False)
with zipfile.ZipFile(a.input_dir/'BCI_VALID_results_v7_external.zip') as z:
 for n in ['recording_audit.csv','listing_audit.csv','coverage.csv','locked_registry.csv']:
  (a.out/('v7_'+n)).write_bytes(z.read(n))
