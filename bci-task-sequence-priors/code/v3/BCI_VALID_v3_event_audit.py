#!/usr/bin/env python3
"""BCI-VALID stage 3. Metadata-only external audit (no EEG downloads).
Python standard library only. Each BIDS events file is an independent recording;
never infer chronology across files. Preserve unknown labels and all failures.
All estimates exploratory; no raw EEG or clinical inference.
"""
import argparse, csv, hashlib, io, json, re, time, urllib.request, urllib.parse, zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from collections import Counter

DATASETS = {
    'nm000250': ('Dreyer2023', 87, 240),
    'nm000338': ('OpenBMI', 54, 400),
    'nm000329': ('Brandl2020', 16, 504),
    'nm000158': ('Liu2024', 50, 40),
}
LEFT={'left','lefthand','lefthandmi','leftmi','lefthandimagery','motorimagerylefthand','imagerylefthand'}
RIGHT={'right','righthand','righthandmi','rightmi','righthandimagery','motorimageryrighthand','imageryrighthand'}

def norm(s): return re.sub(r'[^a-z0-9]', '', str(s).lower())
def label(s):
    s=norm(s)
    return 0 if s in LEFT else 1 if s in RIGHT else None

def fetch(url, attempts=2):
    for i in range(attempts):
        try:
            req=urllib.request.Request(url, headers={'User-Agent':'BCI-VALID-metadata-audit/3.0', 'Accept':'*/*'})
            with urllib.request.urlopen(req,timeout=25) as f:
                return f.read(8_000_001)
        except Exception:
            if i+1==attempts: raise
            time.sleep(0.5)

def get_tree(ds):
    api='https://api.github.com/repos/nemarDatasets/'+ds
    commit_obj=json.loads(fetch(api+'/commits/main'))
    commit=commit_obj['sha']; tree_sha=commit_obj['commit']['tree']['sha']
    obj=json.loads(fetch(api+'/git/trees/'+tree_sha+'?recursive=1'))
    if obj.get('truncated'): raise ValueError('Incomplete GitHub tree; no exhaustive claim possible')
    paths=sorted(t['path'] for t in obj['tree'] if t.get('type')=='blob' and re.match(r'^sub-[^/]+/',t['path']) and t['path'].endswith('_events.tsv'))
    if not paths: raise ValueError('No BIDS events.tsv files in repository tree')
    return commit,paths

def parse_events(raw):
    if len(raw)>8_000_000: raise ValueError('Unexpectedly large event metadata')
    text=raw.decode('utf-8-sig')
    reader=csv.DictReader(io.StringIO(text),delimiter='\t')
    fields=reader.fieldnames or []
    if 'onset' not in fields or 'trial_type' not in fields: raise ValueError('Missing onset/trial_type: '+str(fields))
    counts=Counter(); events=[]
    for row in reader:
        t=str(row.get('trial_type','')).strip(); counts[t]+=1; y=label(t)
        if y is None: continue
        onset=float(row['onset'])
        if not (-float('inf')<onset<float('inf')): raise ValueError('Nonfinite onset')
        events.append((onset,y,t))
    events.sort(key=lambda r:r[0])
    if len({x[0] for x in events})!=len(events): raise ValueError('Duplicate class-event onsets, review schema')
    if not events: raise ValueError('No recognized left/right events; event types: '+json.dumps(counts,ensure_ascii=False))
    return fields,counts,events

def measure(ys):
    n=len(ys); trans=[ys[j]!=ys[j-1] for j in range(1,n)]
    pair=[ys[j]!=ys[j-1] for j in range(1,n,2)]
    boundary=[ys[j]!=ys[j-1] for j in range(2,n,2)]
    return {'trials':n,'left':ys.count(0),'right':ys.count(1),'transitions':len(trans),'opposite_transitions':sum(trans),'complete_pairs':len(pair),'opposite_pairs':sum(pair),'pair_boundaries':len(boundary),'opposite_boundaries':sum(boundary),
            'current_left_transitions':sum(ys[j]==0 for j in range(1,n)), 'correct_left_transitions':sum(ys[j]==0 and ys[j-1]==1 for j in range(1,n)),
            'current_right_transitions':sum(ys[j]==1 for j in range(1,n)), 'correct_right_transitions':sum(ys[j]==1 and ys[j-1]==0 for j in range(1,n))}

def one(ds,commit,path,cache):
    subject=path.split('/')[0]; base={'dataset':ds,'subject':subject,'recording':path,'git_commit':commit}
    quoted=urllib.parse.quote(path,safe='/')
    key=hashlib.sha256((ds+'\0'+commit+'\0'+path).encode()).hexdigest()
    cf=cache/(key+'.tsv'); mf=cache/(key+'.json')
    errors=[]
    if cf.exists() and mf.exists():
        try:
            raw=cf.read_bytes(); provenance=json.loads(mf.read_text()); fields,counts,events=parse_events(raw)
            if hashlib.sha256(raw).hexdigest()!=provenance['sha256']: raise ValueError('Cache hash mismatch')
            return base|provenance|{'status':'ok','fields':';'.join(fields),'event_types':json.dumps(counts,ensure_ascii=False)}|measure([x[1] for x in events]),events
        except Exception as e: errors.append('cache: '+str(e))
    urls=[('pinned_git',f'https://raw.githubusercontent.com/nemarDatasets/{ds}/{commit}/{quoted}'),('nemar_latest_fallback',f'https://data.nemar.org/{ds}/latest/{quoted}')]
    for route,url in urls:
        try:
            raw=fetch(url); fields,counts,events=parse_events(raw)
            prov={'url':url,'route':route,'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)}
            cf.write_bytes(raw);mf.write_text(json.dumps(prov))
            return base|prov|{'status':'ok','fields':';'.join(fields),'event_types':json.dumps(counts,ensure_ascii=False)}|measure([x[1] for x in events]),events
        except Exception as e: errors.append(route+': '+str(e))
    return base|{'status':'failed','error':' | '.join(errors)},[]

def write_csv(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        if keys:
            w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
        else: f.write('no_rows\n')

def aggregate(rows):
    groups={}
    for r in rows:
        if r['status']!='ok': continue
        groups.setdefault((r['dataset'],r['subject']),[]).append(r)
    subs=[]
    cols=list(measure([]))
    for (ds,sub),rs in sorted(groups.items()):
        a={k:sum(r[k] for r in rs) for k in cols}
        a.update(dataset=ds,subject=sub,recordings=len(rs),expected_trials=DATASETS[ds][2],class_only_recordings=sum(r['left']==0 or r['right']==0 for r in rs))
        a['count_matches_nominal']=a['trials']==a['expected_trials']
        l=a['current_left_transitions'];r=a['current_right_transitions']
        a['previous_opposite_BA']=.5*(a['correct_left_transitions']/l+a['correct_right_transitions']/r) if l and r else ''
        subs.append(a)
    summaries=[]
    for ds,(name,expected,ntrial) in DATASETS.items():
        h=[s for s in subs if s['dataset']==ds]; rs=[r for r in rows if r['dataset']==ds]
        vals=[s['previous_opposite_BA'] for s in h if s['previous_opposite_BA']!='']
        summaries.append({'dataset':ds,'name':name,'subjects_with_events':len(h),'nominal_subjects':expected,'events_files_ok':sum(r['status']=='ok' for r in rs),'files_failed':sum(r['status']!='ok' for r in rs),'subjects_matching_nominal_trials':sum(s['count_matches_nominal'] for s in h),'class_only_recordings':sum(s['class_only_recordings'] for s in h),'trials':sum(s['trials'] for s in h),'complete_pairs':sum(s['complete_pairs'] for s in h),'opposite_pairs':sum(s['opposite_pairs'] for s in h),'participant_mean_history_BA_descriptive':sum(vals)/len(vals) if vals else ''})
    return subs,summaries

def selftest():
    raw=b'onset\tduration\ttrial_type\n0\t1\tleft_hand\n1\t1\tright_hand\n2\t1\trest\n3\t1\tright_hand\n4\t1\tleft_hand\n'
    _,counts,events=parse_events(raw);a=measure([x[1] for x in events]);assert a['complete_pairs']==2 and a['opposite_pairs']==2 and a['opposite_transitions']==2 and counts['rest']==1
    assert measure([0,1,0,1])['opposite_transitions']==3
    try:parse_events(b'onset\ttrial_type\n1\tleft_hand\n1\tright_hand\n');raise AssertionError('duplicate not detected')
    except ValueError:pass
    print('Self-test passed (synthetic metadata only).')

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path('BCI_VALID_v3'));p.add_argument('--workers',type=int,default=6);p.add_argument('--self-test',action='store_true');p.add_argument('--datasets',nargs='+',choices=list(DATASETS),default=list(DATASETS));args=p.parse_args()
    if args.self_test: selftest();return
    out=args.out;out.mkdir(exist_ok=True,parents=True);cache=out/'cache';cache.mkdir(exist_ok=True)
    rows=[];sequences=[];tree_log=[]
    for ds in args.datasets:
        try:
            commit,paths=get_tree(ds);tree_log.append({'dataset':ds,'git_commit':commit,'listed_files':len(paths),'status':'ok'})
        except Exception as e:
            tree_log.append({'dataset':ds,'status':'failed','error':str(e)});print(ds,'listing failed:',e,flush=True);continue
        print(ds,'metadata files:',len(paths),flush=True)
        with ThreadPoolExecutor(max_workers=max(1,min(8,args.workers))) as ex:
            futures=[ex.submit(one,ds,commit,path,cache) for path in paths]
            for i,ft in enumerate(as_completed(futures),1):
                rec,events=ft.result();rows.append(rec)
                for pos,(t,y,typ) in enumerate(events): sequences.append({'dataset':ds,'subject':rec['subject'],'recording':rec['recording'],'position':pos+1,'onset_s':t,'label':y,'trial_type':typ})
                if i%25==0 or i==len(paths):print(f'{ds}: {i}/{len(paths)} files inspected',flush=True)
        write_csv(out/'recording_audit.csv',sorted(rows,key=lambda r:(r['dataset'],r['recording'])))
        write_csv(out/'tree_log.csv',tree_log)
    rows.sort(key=lambda r:(r['dataset'],r['recording']));sequences.sort(key=lambda r:(r['dataset'],r['recording'],r['position']))
    subs,summaries=aggregate(rows)
    write_csv(out/'recording_audit.csv',rows);write_csv(out/'event_sequences.csv',sequences);write_csv(out/'subject_audit.csv',subs);write_csv(out/'dataset_summary.csv',summaries);write_csv(out/'tree_log.csv',tree_log)
    note='Exploratory external metadata audit. No EEG downloaded. Unknown trial types, missing files, nominal-count mismatches, class-only recordings, duplicate subjects and NEMAR conversion/chronology require manual review before inference. The fallback uses NEMAR latest, not the pinned Git commit; URL and hash recorded. History rule uses previous true instruction, not autonomous intent. Stroke duplicate candidates sub-5, sub-15, sub-49 retained in audit; exclude from primary participant inference pending verification. Brandl original publication uses mixed blocks within runs; do not assume distraction condition equals run. No original labels are re-sorted by class.\n'
    (out/'README.txt').write_text(note,encoding='utf-8');target=out.parent/'BCI_VALID_results_v3.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.iterdir()):
            if f.is_file():z.write(f,f.name)
        z.write(Path(__file__).resolve(),'BCI_VALID_v3_event_audit.py')
    print('Output:',target.resolve(),flush=True)
    print(json.dumps(summaries,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
