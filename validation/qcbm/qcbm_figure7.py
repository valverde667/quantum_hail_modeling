"""Manuscript-budget Figure 7 replication, separately capped and archived."""
from pathlib import Path
import argparse, json, time, platform
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import qcbm_validate as v
import qcbm_analysis as audit
SCENARIOS=['county_postselected','county_full']; SEEDS=[20,21,22,23]; LOSS='js_divergence'; BUDGET=1000; TOL=1e-10

def run(repo,out,primary,analysis_only=False):
    v.BUDGET=BUDGET; v.TRAINING_TOL=TOL
    out.mkdir(exist_ok=True,parents=True); (out/'runs').mkdir(exist_ok=True)
    if not analysis_only:
        cq,tc,backend,ns,source,labels,mc,cc=v.run_tests(repo)
        meta=json.loads((primary/'manifest.json').read_text())
        meta.update(seeds=SEEDS,function_evaluation_budget=BUDGET,tol=TOL,objectives=[LOSS],scenario_definitions={k:meta['scenario_definitions'][k] for k in SCENARIOS},scope='Manuscript Fig7 budget, 2 scenarios x 4 original figure seeds, separately capped at 285 wall-clock seconds.')
        (out/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
        p=v.padded(cc/cc.sum()); rows=[]
        for s in SCENARIOS:
            for seed in SEEDS:
                name=f'{s}_{LOSS}_{seed}'
                path=out/'runs'/f'{name}.json'
                if path.exists():row=json.loads(path.read_text())['metrics']
                else:row=v.run_one(cq,tc,backend,ns,seed,s,LOSS,p,out)
                rows.append(row);pd.DataFrame(rows).to_csv(out/'results.csv',index=False)
    else:
        labels,mc,cc=v.targets(repo)
    audit.SCENARIOS=SCENARIOS; audit.LOSS_NAMES=[LOSS]; audit.RUN_SEEDS=SEEDS
    d,sumry=audit.check(out,repo)
    pd.read_csv(primary/'pmfs.csv').to_csv(out/'pmfs.csv',index=False)
    f=out/'figures';f.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':140,'pdf.fonttype':42,'axes.grid':True,'grid.alpha':.15})
    xl=[f'{i:g}' for i in labels]+[f'U{i}' for i in range(v.N_LABELS,v.N_STATES)]
    fig,axes=plt.subplots(2,2,figsize=(12,7.0),layout='constrained',sharex=True,sharey=True)
    for seed,ax in zip(SEEDS,axes.flat):
        a=json.loads((out/'runs'/f'county_full_{LOSS}_{seed}.json').read_text())
        target=np.array(a['target_pmf']);q=np.array(a['exact_pmf']);count=np.array(a['holdout_counts'])/v.SHOTS
        i=np.arange(v.N_STATES);ax.axvspan(17.5,31.5,color='.7',alpha=.14,zorder=0)
        ax.bar(i-.25,target,width=.25,color='#546b93',label='Tarrant target')
        ax.bar(i,q,width=.25,color='#2e907e',label='Exact learned Born PMF')
        ax.bar(i+.25,count,width=.25,color='#d2a35a',label='Held-out 2,048 shots')
        m=a['metrics'];ax.set_title(f"Seed {seed} | JS: exact {m['exact_full_js_divergence']:.3f}, shots {m['shot_full_js_divergence']:.3f}\nUnused exact={q[18:].sum():.2%}; {m['nfev']} evaluations")
        ax.set_xticks(i,xl,rotation=65,ha='right',fontsize=7);ax.axvline(17.5,color='.4',ls=':',lw=.7);ax.set_xlim(-.5,31.5)
    for ax in axes[:,0]:ax.set_ylabel('Unconditional probability')
    for ax in axes[-1]:ax.set_xlabel('Hail diameter (in.) / unassigned basis indices U18–U31')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False)
    fig.savefig(f/'figure7_strict_county_full_1000.pdf',metadata={'CreationDate':None,'ModDate':None});fig.savefig(f/'figure7_strict_county_full_1000.png',dpi=300);plt.close(fig)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--repo',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--primary',type=Path,required=True);a.add_argument('--analysis-only',action='store_true');ns=a.parse_args();run(ns.repo,ns.out,ns.primary,ns.analysis_only)
