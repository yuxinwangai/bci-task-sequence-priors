#!/usr/bin/env python3
"""Audit existing V7 Pan2023 event rows; candidate 30-trial partitions, not verified acquisition chronology."""
from pathlib import Path
import argparse,zipfile
import pandas as pd
p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=Path('BCI_VALID_results_v7_external.zip'));p.add_argument('--out',type=Path,default=Path('pan_released_order_audit.csv'));a=p.parse_args()
with zipfile.ZipFile(a.input) as z:e=pd.read_csv(z.open('event_sequences.csv'))
p=e[e.dataset=='nm000291'].sort_values(['recording','position']);rows=[]
for k,g in p.groupby('recording'):
    y=g.label.to_numpy();assert len(y)==120;v=y.reshape(4,30);q=v.sum(1);opp=(v[:,::2]!=v[:,1::2]);rows.append(dict(recording=k,blocks_balanced=int(sum(q==15)),opposite_pairs=int(opp.sum()),pairs=int(opp.size),other_transition_opposition=float((v[:,1:-1:2]!=v[:,2::2]).mean()),min_right=int(min(q)),max_right=int(max(q))))
d=pd.DataFrame(rows);d.to_csv(a.out,index=False);print('Candidate balanced blocks:',d.blocks_balanced.sum(),'/',4*len(d),'opposite pairs:',d.opposite_pairs.sum(),'/',d.pairs.sum(),'between-pair transitions:',round((d.other_transition_opposition*56).sum()),'/',56*len(d))
