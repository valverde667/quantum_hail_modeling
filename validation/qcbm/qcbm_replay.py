"""Verify exact seeded replay of one historical-mode and one corrected-mode pipeline."""
import argparse,json
from pathlib import Path
import numpy as np
from qcbm_validate import run_tests,run_one,padded
def main():
    a=argparse.ArgumentParser();a.add_argument('--repo',type=Path,required=True);a.add_argument('--out',type=Path,required=True);ns=a.parse_args()
    out=ns.out
    replay=out/'replay';(replay/'runs').mkdir(parents=True,exist_ok=False)
    qc,tc,backend,fns,source_hash,labels,mc,cc=run_tests(ns.repo)
    rows=[]
    for scenario,loss,p in [('mixed_postselected','kl_divergence',padded(mc/mc.sum())),('county_full','js_divergence',padded(cc/cc.sum()))]:
        seed=0; name=f'{scenario}_{loss}_{seed}'
        run_one(qc,tc,backend,fns,seed,scenario,loss,p,replay)
        old=json.loads((out/'runs'/f'{name}.json').read_text());new=json.loads((replay/'runs'/f'{name}.json').read_text())
        for field in ['trained_parameters','seeded_initial_parameters','target_pmf','exact_pmf','holdout_counts','training_trace_objective_unused_count_seed']:
            assert old[field]==new[field],f'{name} differs on {field}'
        oldl=[json.loads(k) for k in (out/'runs'/f'{name}_ledger.jsonl').read_text().splitlines()]
        newl=[json.loads(k) for k in (replay/'runs'/f'{name}_ledger.jsonl').read_text().splitlines()]
        for rr in oldl+newl:rr.pop('runtime_s',None)
        assert oldl==newl
        rows.append({'pipeline':name,'exact_replay':True,'actual_shots':new['metrics']['total_shots'],'calls':new['metrics']['nfev']+1})
    (out/'replay_validation.json').write_text(json.dumps({'pipelines':rows,'actual_pipeline_shots':sum(x['actual_shots'] for x in rows),'actual_calls':sum(x['calls'] for x in rows),'preflight_test_shots':4096},indent=2)+'\n')
    print('Exact seeded replay of all per-call measurements, training traces, fitted parameters and heldout data for 2 pipelines passed.')
if __name__=='__main__': main()
