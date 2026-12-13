"""Recompute the principal numerical audits from the archived derived inputs, without new EEG training."""
from pathlib import Path
import argparse, sys, subprocess, os, json
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]; INPUT=ROOT/'reproduction_inputs'
a=argparse.ArgumentParser();a.add_argument('--waveform-only',action='store_true');args=a.parse_args()
OUT=ROOT/'reproduction_check';OUT.mkdir(exist_ok=True)
env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
def run(rel,*a):
 subprocess.run([sys.executable,str(ROOT/rel),*map(str,a)],check=True,env=env,cwd=ROOT)
def compare(folder,reference,names):
 for name in names:
  x=pd.read_csv(folder/(name+'.csv'));y=pd.read_csv(reference/(name+'.csv'))
  pd.testing.assert_frame_equal(x,y,check_exact=False,rtol=1e-5,atol=1e-5,check_dtype=False);print('PASS',name,flush=True)
run('code/v11/recheck_waveforms.py','--input',INPUT,'--out',OUT/'waveforms')
compare(OUT/'waveforms',ROOT/'audit/v11_waveform',['cohort_flow','slot_summary','slot_contrasts','overall_summary','overall_contrasts','source_history_summary','split_audit'])
if not args.waveform_only:
 # V13 robustness program writes to audit/v13; run in an isolated mirror to preserve archival outputs.
 import shutil
 mir=OUT/'robustness_mirror';(mir/'code/v13').mkdir(parents=True,exist_ok=True);(mir/'audit').mkdir(exist_ok=True)
 if not (mir/'reproduction_inputs').exists():(mir/'reproduction_inputs').symlink_to(INPUT,target_is_directory=True)
 script=mir/'code/v13/recheck_robustness.py';shutil.copy2(ROOT/'code/v13/recheck_robustness.py',script);subprocess.run([sys.executable,str(script)],check=True,env=env,cwd=mir)
 compare(mir/'audit/v13',ROOT/'audit/v13',['influence','seed_specific','shuffle_retention','qc_reasons','software'])
 run('code/audit_event_provenance.py','--input-dir',INPUT,'--out',OUT/'event_provenance')
 compare(OUT/'event_provenance',ROOT/'audit',['pinned_route_sensitivity'])
 run('code/v7/v7_reanalyze.py','--input-dir',INPUT,'--out',OUT/'v7','--permutations',999)
 compare(OUT/'v7',ROOT/'audit/v7_recomputed',['sequence_summary','sequence_reference_nulls','openbmi_standardized_summary','openbmi_standardized_contrasts'])
print('Requested numerical audit completed. No raw EEG models were retrained.',flush=True)
