#!/usr/bin/env python3
"""BCI-VALID V7B. Locked independent event-only audit; no EEG downloads.
Run from the original BCI_VALID_start directory using its Python environment.
Sources fixed before inspecting these eight datasets' event labels. Network/format
failures and exclusion reasons are retained; missing data are not imputed.
"""
import argparse, csv, hashlib, io, json, os, re, time, zipfile
from pathlib import Path
from urllib.parse import quote, urlparse, unquote
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
import numpy as np
import pandas as pd
import requests
import certifi
from threadpoolctl import threadpool_limits
SEED=20261203
# Convenience confirmation panel selected on published catalog metadata, NOT an
# exhaustive MOABB sample; one prior clinical cohort, several classic datasets,
# and different session/feedback designs. Kodera2023 (single-class runs) excluded.
REGISTRY=[
 ('nm000135','BNCI2014_004','v1.1.0',9,'healthy','BCI Competition IV 2b; 5 sessions'),
 ('nm000245','Cho2017','v1.0.2',52,'healthy','kinesthetic finger imagery; EEG/EMG'),
 ('nm000327','Leeuwis2021','v1.0.0',55,'healthy','calibration and feedback runs'),
 ('nm000291','Pan2023','v1.0.0',14,'healthy','two days; 60 trials per class per session'),
 ('nm000306','Jia2019','v1.0.0',15,'stroke','paretic and unaffected hand imagery'),
 ('nm000265','GuttmannFlury2025','v1.0.3',31,'healthy','ocular activity study; multiple sessions'),
 ('nm000315','Shin2022','v1.0.0',10,'healthy','closed-loop cursor control; live recordings'),
 ('nm000145','GrosseWentrup2009','v1.0.1',10,'healthy','high-density EEG; 150 trials per class'),
]
LEFT={'left','lefthand','lefthandmi','leftmi','lefthandimagery','motorimagerylefthand','imagerylefthand','lefthandmotorimagery','leftmotorimagery'}
RIGHT={x.replace('left','right') for x in LEFT}
# Additional aliases must be justified against original metadata; never guess
# numeric class codes, paretic-hand side, or unrecognized annotation strings.

def norm(s):return re.sub(r'[^a-z0-9]','',str(s).lower())
def parse(raw):
    rd=csv.DictReader(io.StringIO(raw.decode('utf-8-sig')),delimiter='\t')
    if not {'onset','trial_type'}.issubset(rd.fieldnames or []):raise ValueError('missing onset/trial_type: '+str(rd.fieldnames))
    ev=[];counts=Counter()
    for row in rd:
        typ=str(row.get('trial_type','')).strip();counts[typ]+=1;n=norm(typ)
        if n in LEFT or n in RIGHT:
            t=float(row['onset']);
            if not np.isfinite(t):raise ValueError('nonfinite event onset')
            ev.append((t,int(n in RIGHT),typ))
    ev.sort(key=lambda a:a[0]);return ev,dict(counts)

def get(url,attempts=3,limit=32_000_000):
    for i in range(attempts):
        try:
            with requests.get(url,headers={'User-Agent':'BCI-VALID-v7-locked-event-audit','Accept':'*/*'},verify=(os.environ.get('REQUESTS_CA_BUNDLE') or certifi.where()),timeout=(12,45),stream=True) as r:
                r.raise_for_status();buf=bytearray()
                for chunk in r.iter_content(65536):
                    buf.extend(chunk)
                    if len(buf)>limit:raise ValueError('metadata exceeds size limit')
                return bytes(buf)
        except Exception:
            if i+1==attempts:raise
            time.sleep(i+1)

def eeg_events(path):return bool(re.match(r'^sub-[^/]+/',path) and '/eeg/' in path and path.endswith('_events.tsv'))
def manifest_paths(raw,ds,ver):
    j=json.loads(raw);entries=j if isinstance(j,list) else next((j[k] for k in ['files','entries','items','manifest'] if isinstance(j.get(k),list)),None)
    if entries is None:raise ValueError('unrecognized manifest shape')
    found=[]
    for e in entries:
        if isinstance(e,str):e={'url':e}
        if not isinstance(e,dict):continue
        p=next((str(e[k]) for k in ['path','relative_path','name','key'] if isinstance(e.get(k),str)),'')
        if not eeg_events(p):
            url=str(e.get('url',''));u=unquote(urlparse(url).path);m=re.search(r'/(sub-[^/]+/.*_events\.tsv)$',u);p=m.group(1) if m else p
        if eeg_events(p):found.append(p)
    if not found:raise ValueError('manifest has no recognized EEG event paths')
    return sorted(set(found))

def get_paths(ds,ver,cache):
    api='https://api.github.com/repos/nemarDatasets/'+ds;root=f'https://data.nemar.org/{ds}/{ver}/';errors=[]
    # Prefer exact-version public manifest. Never substitute a latest data URL.
    try:
        raw=get(root+'manifest.json',attempts=2);paths=manifest_paths(raw,ds,ver);(cache/(ds+'_manifest.json')).write_bytes(raw)
        return paths,'version_manifest','',errors,hashlib.sha256(raw).hexdigest()
    except Exception as e:errors.append('manifest: '+str(e))
    # Use a version tag if published. HEAD is permitted only as a path-discovery
    # fallback; actual file contents must still come from the fixed version URL.
    for ref in (ver,ver[1:],'main'):
        try:
            obj=json.loads(get(api+'/commits/'+ref,attempts=2));commit=obj['sha'];tree=obj['commit']['tree']['sha'];raw=get(api+'/git/trees/'+tree+'?recursive=1',attempts=2);t=json.loads(raw)
            if t.get('truncated'):raise ValueError('truncated git tree')
            paths=sorted(x['path'] for x in t['tree'] if x.get('type')=='blob' and eeg_events(x['path']))
            if not paths:raise ValueError('no EEG event paths')
            (cache/(ds+'_tree.json')).write_bytes(raw)
            return paths,('git_version_tag' if ref!='main' else 'HEAD_path_discovery_only'),commit,errors,hashlib.sha256(raw).hexdigest()
        except Exception as e:errors.append(ref+': '+str(e))
    raise RuntimeError(' | '.join(errors))

def one(ds,ver,path,route,commit,cache):
    sub=path.split('/')[0];base=dict(dataset=ds,version=ver,subject=sub,recording=path,listing_route=route,listing_commit=commit)
    key=hashlib.sha256((ds+'\0'+ver+'\0'+path).encode()).hexdigest();f=cache/(key+'.tsv');m=cache/(key+'.json');errors=[];raw=None;prov={}
    if f.exists() and m.exists():
        try:
            raw=f.read_bytes();prov=json.loads(m.read_text());assert hashlib.sha256(raw).hexdigest()==prov['sha256'];parse(raw)
        except Exception:raw=None;prov={}
    if raw is None:
        q=quote(path,safe='/');urls=[f'https://data.nemar.org/{ds}/{ver}/{q}']
        if route=='git_version_tag':urls.append(f'https://raw.githubusercontent.com/nemarDatasets/{ds}/{commit}/{q}')
        for url in urls:
            try:
                raw=get(url,limit=8_000_000);ev,counts=parse(raw);prov=dict(url=url,sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw));f.write_bytes(raw);m.write_text(json.dumps(prov));break
            except Exception as e:raw=None;errors.append(url+': '+str(e))
    if raw is None:return base|dict(status='failed',error=' | '.join(errors)),[]
    ev,counts=parse(raw);ys=[x[1] for x in ev];n=len(ys);reason=''
    if not ev:reason='no_recognized_binary_labels'
    elif len(set(x[0] for x in ev))!=n:reason='duplicate_class_event_onsets'
    elif len(set(ys))!=2:reason='single_class_recording'
    elif n<10:reason='fewer_than_10_events'
    elif sum(ys)*2!=n:reason='unbalanced_recording'
    # Exact matching within acquisition/session/run and length. No inference of
    # chronology across files. All reasons retained, including unsupported blocks.
    key0=re.sub(r'sub-[^/_]+','sub',path)+'|n='+str(n)
    return base|prov|dict(status='read',reason=reason,group=key0,n_events=n,left=n-sum(ys),right=sum(ys),event_types=json.dumps(counts,ensure_ascii=False)),ev

def boot(x):
    x=np.asarray(x,float);n=len(x);b=x[np.random.default_rng(SEED).integers(n,size=(20000,n))].mean(1);return x.mean(),np.quantile(b,.025),np.quantile(b,.975)
def loss(y,p):p=np.clip(p,1e-8,1-1e-8);return -(y*np.log2(p)+(1-y)*np.log2(1-p))
def ba(Y,P):return ((P>=.5)==Y).mean(1) # equal class counts by eligibility

def analyze(audit,events,perms=999):
    rows=[];null=[];summ=[];rng=np.random.default_rng(SEED)
    if audit.empty or events.empty:return pd.DataFrame(),pd.DataFrame(),pd.DataFrame()
    gby=events.groupby(['dataset','recording']);allgroups={}
    for (ds,key),g in audit[(audit.status=='read')&(audit.reason.fillna('')=='')].groupby(['dataset','group']):
        g=g.sort_values('recording');Y=np.stack([gby.get_group((ds,r)).sort_values('position').label.to_numpy(int) for r in g.recording]);S=g.subject.to_numpy();M=(S[:,None]!=S[None,:]).astype(float);n=M.sum(1);good=np.array([len(set(S[m.astype(bool)]))>=3 for m in M]);
        if not good.any():continue
        p=(M@Y+.5)/(n[:,None]+1);bs=ba(Y,p);ls=loss(Y,p).mean(1);prev=Y[:,:-1];trans=(Y[:,1:]!=prev).mean(1);pairs=(Y[:,1::2]!=Y[:,::2]).mean(1);hist=np.full_like(p,.5)
        for prevclass in (0,1):
            h=(prev==prevclass);pp=(M@(h*Y[:,1:])).sum(1);nn=(M@h).sum(1);hist[:,1:]=np.where(h,((pp+.5)/(nn+1))[:,None],hist[:,1:])
        for i in np.flatnonzero(good):rows.append(dict(dataset=ds,subject=S[i],recording=g.recording.iloc[i],group=key,n_trials=Y.shape[1],n_train_blocks=int(n[i]),position_BA=bs[i],position_gain_bits=1-ls[i],history_BA=ba(Y[i:i+1],hist[i:i+1])[0],history_gain_bits=1-loss(Y[i],hist[i]).mean(),opposite_transition_fraction=trans[i],opposite_pair_fraction=pairs[i],exact_sequence_seen=bool((Y[M[i].astype(bool)]==Y[i]).all(1).any())))
        allgroups.setdefault(ds,[]).append((Y,S,M,n,good))
    r=pd.DataFrame(rows)
    if r.empty:return r,pd.DataFrame(),pd.DataFrame()
    for ds,g in r.groupby('dataset'):
        gg=allgroups[ds];counts=g.groupby('subject').size();ns=len(counts);observed=g.groupby('subject').position_gain_bits.mean().mean()
        for metric in ['position_BA','position_gain_bits','history_BA','history_gain_bits','opposite_transition_fraction','opposite_pair_fraction','exact_sequence_seen']:
            m,l,h=boot(g.groupby('subject')[metric].mean());summ.append(dict(dataset=ds,n_subjects=ns,n_blocks=len(g),n_trials=int(g.n_trials.sum()),metric=metric,mean=m,CI_low=l,CI_high=h))
        for mode in ('balanced_shuffle','pair_preserving_shuffle'):
            vals=[]
            for i in range(perms):
                total=0.
                for Y,S,M,n,good in gg:
                    nr,nc=Y.shape
                    if mode=='balanced_shuffle':yy=np.take_along_axis(Y,np.argsort(rng.random(Y.shape),axis=1),axis=1)
                    else:
                        x=Y.reshape(nr,nc//2,2);ii=np.argsort(rng.random((nr,nc//2)),axis=1);x=np.take_along_axis(x,ii[:,:,None],axis=1);x=np.where((rng.random(x.shape[:2])<.5)[:,:,None],x[:,:,::-1],x);yy=x.reshape(nr,nc)
                    p=(M@yy+.5)/(n[:,None]+1);v=1-loss(yy,p).mean(1);total+=np.sum(v[good]/np.array([counts[s] for s in S[good]]))/ns
                vals.append(total)
            null.append(dict(dataset=ds,reference_null=mode,permutations=perms,observed_gain_bits=observed,null_mean=np.mean(vals),null_95_low=np.quantile(vals,.025),null_95_high=np.quantile(vals,.975),upper_tail_fraction=(1+sum(v>=observed for v in vals))/(1+perms)))
    n=pd.DataFrame(null);n['holm_8_panel']=np.nan
    for mode,gg in n.groupby('reference_null'):
        # All eight locked cohorts count toward the family, including failures.
        gg=gg.sort_values('upper_tail_fraction');adj=np.minimum(1,np.maximum.accumulate(gg.upper_tail_fraction.to_numpy()*(8-np.arange(len(gg)))));n.loc[gg.index,'holm_8_panel']=adj
    return r,pd.DataFrame(summ),n

def selftest():
    raw=b'onset\ttrial_type\n0\tleft_hand\n1\tright_hand\n2\trest\n';assert len(parse(raw)[0])==2
    assert manifest_paths(json.dumps([{'url':'https://data.nemar.org/nm000135/v1.1.0/sub-1/eeg/sub-1_task-imagery_events.tsv'}]).encode(),'nm000135','v1.1.0')==['sub-1/eeg/sub-1_task-imagery_events.tsv']
    a=[];e=[]
    for i in range(5):
        r=f'sub-{i}/eeg/sub-{i}_task-imagery_events.tsv';a.append(dict(dataset='test',recording=r,subject=str(i),status='read',reason='',group='same'))
        for j in range(12):e.append(dict(dataset='test',recording=r,subject=str(i),position=j+1,label=j%2))
    r,s,n=analyze(pd.DataFrame(a),pd.DataFrame(e),19);assert len(r)==5 and (r.position_BA==1).all() and len(n)==2
    print('Synthetic parser, manifest, held-out prediction and permutation self-test passed. No scientific data used.')

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path('BCI_VALID_v7_external'));p.add_argument('--self-test',action='store_true');args=p.parse_args()
    if args.self_test:selftest();return
    out=args.out;out.mkdir(parents=True,exist_ok=True);cache=out/'cache';cache.mkdir(exist_ok=True);registry=pd.DataFrame(REGISTRY,columns=['dataset','name','version','nominal_subjects','population','design']);registry['catalog_url']='https://nemar.org/dataset/'+registry.dataset+'?v='+registry.version;registry.to_csv(out/'locked_registry.csv',index=False);audit=[];events=[];listings=[]
    for ds,name,ver,nsub,pop,desc in REGISTRY:
        print('\n'+name+' ('+ds+' '+ver+')',flush=True)
        try:
            paths,route,commit,errors,treehash=get_paths(ds,ver,cache);listings.append(dict(dataset=ds,version=ver,status='listed',listing_route=route,listing_commit=commit,listing_sha256=treehash,n_paths=len(paths),prior_errors=' | '.join(errors)));print('Metadata paths:',len(paths),flush=True)
        except Exception as e:listings.append(dict(dataset=ds,version=ver,status='failed',error=str(e)));print('Listing failed:',e,flush=True);continue
        with ThreadPoolExecutor(max_workers=6) as ex:
            futures={ex.submit(one,ds,ver,path,route,commit,cache):path for path in paths}
            for i,ft in enumerate(as_completed(futures),1):
                try:rec,ev=ft.result()
                except Exception as err:
                    path=futures[ft];audit.append(dict(dataset=ds,version=ver,subject=path.split('/')[0],recording=path,status='failed',error=str(err)));print('Unexpected file worker error:',err,flush=True);continue
                audit.append(rec)
                for j,(t,y,typ) in enumerate(ev,1):events.append(dict(dataset=ds,subject=rec['subject'],recording=rec['recording'],position=j,onset_s=t,label=y,trial_type=typ))
                if i%25==0 or i==len(paths):print(f'{name}: {i}/{len(paths)} metadata files inspected',flush=True)
        pd.DataFrame(audit).to_csv(out/'recording_audit.csv',index=False);pd.DataFrame(events).to_csv(out/'event_sequences.csv',index=False);pd.DataFrame(listings).to_csv(out/'listing_audit.csv',index=False)
    a=pd.DataFrame(audit);e=pd.DataFrame(events);l=pd.DataFrame(listings)
    for df,fn in [(a,'recording_audit.csv'),(e,'event_sequences.csv'),(l,'listing_audit.csv')]:df.to_csv(out/fn,index=False)
    with threadpool_limits(limits=2):r,s,n=analyze(a,e)
    for df,fn in [(r,'block_metrics.csv'),(s,'summary.csv'),(n,'reference_nulls.csv')]:df.to_csv(out/fn,index=False)
    coverage=[]
    for ds,name,ver,ns,pop,desc in REGISTRY:
        aa=a[a.dataset==ds] if 'dataset' in a else a;rr=r[r.dataset==ds] if 'dataset' in r else r;ll=l[l.dataset==ds] if 'dataset' in l else l;listed=int(ll.n_paths.fillna(0).sum()) if 'n_paths' in ll else 0;read=aa[aa.status=='read'] if 'status' in aa else aa
        coverage.append(dict(dataset=ds,name=name,version=ver,nominal_subjects=ns,listed_files=listed,files_read=len(read),subjects_read=read.subject.nunique() if 'subject' in read else 0,eligible_blocks=len(rr),eligible_subjects=rr.subject.nunique() if 'subject' in rr else 0,listing_route=';'.join(ll.listing_route.dropna().astype(str)) if 'listing_route' in ll else '',status='event_analysis_available' if len(rr) else 'no_evaluable_event_blocks'))
    c=pd.DataFrame(coverage);c.to_csv(out/'coverage.csv',index=False)
    (out/'README.txt').write_text('Locked eight-cohort convenience confirmation panel (catalog-based; not exhaustive MOABB). Primary endpoint: participant-averaged held-out-subject position-only log-loss gain in bits/trial versus constant 0.5. Equal-count binary blocks with >=10 recognized unique-onset events, same session/acquisition/run/path normalized to remove subject, same length, >=3 other distinct subjects. No guessing label codes or imputing missing files. Two reference nulls preserve class counts; the second also preserves pair composition but not original fixed phase/orientation. They are diagnostics, not assertions about the actual randomizer. Source versions fixed; HEAD path discovery does not establish full coverage. All failed/unknown/unbalanced/single-class blocks remain in audit. History requires previous true cue; no EEG analysis or autonomous intention claim. Full original-source metadata and nominal trial counts still need human validation before final confirmation. Holm within each diagnostic across all eight locked cohorts. Bootstrap conditional on fitted models. No inference from missing files. Synthetic self-test only prior to actual download.\n',encoding='utf-8')
    target=out.parent/'BCI_VALID_results_v7_external.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f.is_file():z.write(f,f.name)
        z.write(Path(__file__).resolve(),Path(__file__).name)
    print('\n'+c.to_string(index=False));print('\nOutput:',target.resolve(),flush=True)
if __name__=='__main__':main()
