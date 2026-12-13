"""Consolidate earlier event-level result tables without recalculating them."""
import argparse, io, zipfile
from pathlib import Path
import pandas as pd

def load(root,archive,member):
    with zipfile.ZipFile(root/archive) as z:return pd.read_csv(io.BytesIO(z.read(member)))

def main(root,out):
    a=load(root,'BCI_VALID_V7_results_and_protocol.zip','results/sequence_summary.csv')
    b=load(root,'BCI_VALID_V7_external_rechecked.zip','external_recalculated_summary.csv')
    registry={
       'EEGMMIDB_ME':('PhysioNet','source EDF chronology','Same participant cohort as MI; positive-control motor execution; not a separate cohort'),
       'EEGMMIDB_MI':('PhysioNet','source EDF chronology','Run-level source chronology; repeated paired allocation'),
       'nm000158':('Acute stroke (Liu2024)','converted event chronology; strict source subset','Exclude three reported suspected duplicates; 29 strict waveform cases, not all 46 event participants'),
       'nm000250':('Dreyer2023','released events','Original order provenance should be documented in manuscript; do not equate stored order with anticipation'),
       'nm000329':('Brandl2020','released events','Position log-score confidence interval crosses zero; source chronology audit needed'),
       'nm000338':('OpenBMI','MAT sequence checked against released event labels in V5/V6','Offline and online phases share participants; raw MAT cross-check available for offline records'),
       'nm000135':('BCI Competition IV 2b','released events; original GDF screening subset separately verified','Broad converted-event audit and V10 source-screening analysis use different session scope; report separately'),
       'nm000245':('Cho2017','class-grouped storage / loading','Do not infer temporal predictability from class-grouped concatenation'),
       'nm000327':('Leeuwis2021','released epoched storage order; source chronology unresolved','Do not infer acquisition chronology'),
       'nm000291':('Pan2023','released epoched storage order; source chronology unresolved','V9.1 raw waveforms are an independent released-order diagnostic only'),
       'nm000306':('Jia2019','unavailable in V7','Retain in screening flow; not included in analyzed cohorts'),
       'nm000265':('Guttmann-Flury2025','released events','Source chronology provenance should be documented in manuscript'),
       'nm000315':('Shin2022','unavailable in V7','Retain in screening flow; not included in analyzed cohorts'),
       'nm000145':('GrosseWentrup2009','released events; source chronology unresolved','Repeated sequence in released files; verify chronology before temporal claim')}
    rows=[]
    for (ds,phase),g in a[a.model=='position'].groupby(['dataset','phase']):
        x=g[g.metric=='BA'].iloc[0];y=g[g.metric=='gain_bits_per_trial'].iloc[0];name,prov,note=registry[ds]
        rows.append(dict(dataset=ds,name=name,phase=phase,n=x.n_subjects,blocks=x.n_blocks,trials=x.n_trials,position_BA=x['mean'],BA_low=x.CI_low,BA_high=x.CI_high,position_gain_bits=y['mean'],gain_low=y.CI_low,gain_high=y.CI_high,source_table='V7 sequence_summary.csv',order_provenance=prov,interpretation=note))
    for r in b.itertuples(index=False):
        name,prov,note=registry[r.dataset];rows.append(dict(dataset=r.dataset,name=name,phase='V7 external',n=r.eligible_subjects,blocks=r.eligible_blocks,trials=r.eligible_trials,position_BA=r.position_BA_mean,BA_low=r.position_BA_low,BA_high=r.position_BA_high,position_gain_bits=r.position_gain_bits_mean,gain_low=r.position_gain_bits_low,gain_high=r.position_gain_bits_high,source_table='V7 external_recalculated_summary.csv',order_provenance=prov,interpretation=note))
    pd.DataFrame(rows).to_csv(out/'event_evidence_registry.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=Path('..'));p.add_argument('--out',type=Path,default=Path('results'));a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);main(a.input,a.out)
