"""Audit QCBM resources and generate publication review tables/figures."""
from pathlib import Path
import argparse, json, hashlib, math
import numpy as np
import pandas as pd
from scipy.special import rel_entr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from qcbm_validate import SCENARIOS, LOSS_NAMES, RUN_SEEDS, SHOTS, N_LABELS, N_STATES, conditional, recover_historical, metric_values
ALIASES=dict(zip(LOSS_NAMES,['KL','JS','Hellinger','TV','MMD']))
COLORS=['#546b93','#ca7a4a','#2e907e']

def aggregate(d,cols,group):
    out=[]
    for keys,dd in d.groupby(group,sort=False):
        keys=keys if isinstance(keys,tuple) else (keys,)
        for col in cols:
            x=dd[col].to_numpy()
            out.append(dict(zip(group,keys))|dict(metric=col,n=len(x),mean=float(x.mean()),sd=float(x.std(ddof=1)),median=float(np.median(x)),q25=float(np.quantile(x,.25)),q75=float(np.quantile(x,.75))))
    return pd.DataFrame(out)

def check(out,repo):
    fns,_=recover_historical(repo)
    expected={(s,l,k) for s in SCENARIOS for l in LOSS_NAMES for k in RUN_SEEDS}
    actual=set()
    rows=[]; total=0; calls=0; t=0.; maxerr=0.
    for p in sorted((out/'runs').glob('*.json')):
        a=json.loads(p.read_text()); r=a['metrics']; key=r['scenario'],r['objective'],r['seed']
        assert key in expected and key not in actual;actual.add(key)
        trace=a['training_trace_objective_unused_count_seed']; target=np.array(a['target_pmf']); exact=np.array(a['exact_pmf'])
        records=[json.loads(s) for s in p.with_name(p.stem+'_ledger.jsonl').read_text().splitlines()]
        assert len(records)==2*(r['nfev']+1)
        stages=[]
        for i in range(0,len(records),2):
            start,done=records[i:i+2]
            for k in ['stage','call_index','seed','requested_shots']:assert start[k]==done[k]
            assert start['event']=='START' and done['event']=='COMPLETE'
            counts=np.array(done['counts']);assert len(counts)==N_STATES and counts.sum()==done['returned_shots']==SHOTS
            calls+=1;total+=done['returned_shots'];t+=done['runtime_s'];stages.append(done['stage'])
            if done['stage']=='train':
                j=done['call_index']; assert 0<=j<len(trace)
                assert trace[j][1]==sum(counts[N_LABELS:]) and trace[j][2]==done['seed']
                q=counts/SHOTS; objective=fns[r['objective']]
                if r['scenario']=='county_full':f=objective(target,q)
                else:f=objective(target[:N_LABELS],conditional(q)) if counts[:N_LABELS].sum() else 1e6
                assert np.isclose(f,trace[j][0],atol=1e-12)
            else:assert np.array_equal(counts,a['holdout_counts'])
        assert stages==['train']*r['nfev']+['holdout']
        observed=np.array([v[0] for v in trace])
        # With noisy objectives and a successful trust-region stop, result.fun can
        # be the selected/last noisy iterate, rather than the smallest sampled value.
        assert np.any(np.isclose(r['training_objective'],observed,rtol=1e-12,atol=1e-14))
        r['training_observed_min']=float(observed.min())
        r['training_returned_minus_observed_min']=float(r['training_objective']-observed.min())
        r['training_returned_equals_last']=bool(np.isclose(r['training_objective'],observed[-1],rtol=1e-12,atol=1e-14))
        d=a['holdout_counts']; shot=np.array(d)/sum(d)
        assert r['holdout_valid_shots']==sum(d[:N_LABELS]) and r['holdout_unused_shots']==sum(d[N_LABELS:])
        assert abs(exact.sum()-1)<1e-12 and np.isclose(exact[N_LABELS:].sum(),r['exact_unused_probability'])
        for label,ref,pred in [('exact_full',target,exact),('exact_cond',target[:N_LABELS],conditional(exact)),('shot_full',target,shot),('shot_cond',target[:N_LABELS],conditional(shot)),('shot_vs_exact_full',exact,shot)]:
            for k,v in metric_values(fns,ref,pred).items(): assert np.isclose(v,r[f'{label}_{k}'],atol=2e-8)
        # Independent identity/inequality: because target has no mass outside support,
        # full TV >= total probability of unused labels.
        assert r['exact_full_total_variation_distance']>=r['exact_unused_probability']-1e-12
        assert r['shot_full_total_variation_distance']>=r['holdout_unused_shots']/SHOTS-1e-12
        rows.append(r)
    assert actual==expected, f'Missing pipelines {expected-actual}'
    df=pd.DataFrame(rows).sort_values(['scenario','objective','seed']).reset_index(drop=True)
    assert total==df.total_shots.sum() and calls==sum(df.nfev+1)
    df.to_csv(out/'verified_results.csv',index=False)
    cols=['training_objective','training_observed_min','training_returned_minus_observed_min','exact_unused_probability','mean_training_unused_shot_fraction','holdout_unused_fraction']+[k for k in df if k.startswith(('exact_full_','exact_cond_','shot_full_','shot_cond_','shot_vs_exact_full_'))]
    df['holdout_unused_fraction']=df.holdout_unused_shots/SHOTS
    summary=aggregate(df,cols,['scenario','objective']);summary.to_csv(out/'summary.csv',index=False)
    resources={'completed_pipelines':len(df),'failed_pipelines':0,'total_actual_measurement_shots':int(total),'training_shots':int(df.training_shots.sum()),'holdout_shots':int(df.holdout_shots.sum()),'total_calls':int(calls),'train_calls':int(df.nfev.sum()),'holdout_calls':len(df),'returned_valid_holdout_shots':int(df.holdout_valid_shots.sum()),'returned_unused_holdout_shots':int(df.holdout_unused_shots.sum()),'train_seconds':float(df.training_runtime_s.sum()),'holdout_and_exact_seconds':float(df.holdout_and_exact_runtime_s.sum()),'ledger_simulator_seconds':t,'success_optimizer_count':int(df.success.sum()),'stopped_at_budget_count':int((df.nfev==json.loads((out/'manifest.json').read_text())['function_evaluation_budget']).sum()),'zero_valid_training_evaluations':int(df.zero_valid_evaluations.sum()),'deterministic_seed_replay_test_shots':4096}
    (out/'resource_validation.json').write_text(json.dumps(resources,indent=2)+'\n')
    print(json.dumps(resources,indent=2))
    return df,summary

def archive(archive_dir,out_name):
    rows=[]
    for file,obj in zip(['kl','js','hellinger','tvd','mmd'],LOSS_NAMES):
        p=archive_dir/f'qcbm_summary_{file}.csv'
        if not p.exists():return None
        provenance=json.loads((archive_dir/'archive_provenance.json').read_text())
        assert hashlib.sha256(p.read_bytes()).hexdigest()==provenance['source_files'][p.name]['sha256']
        d=pd.read_csv(p); assert len(d)==20 and set(d.seed)==set(range(20))
        assert d.loss_used.nunique()==1 and d.loss_used.iloc[0]==obj
        d['objective']=obj; rows.append(d)
    old=pd.concat(rows)
    summ=aggregate(old,['F','KL','JS','Hellinger','TV','MMD'],['objective'])
    summ.to_csv(out_name,index=False)
    return summ

def plots(df,summary,out):
    f=out/'figures'; f.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':140,'pdf.fonttype':42,'axes.grid':True,'grid.alpha':.17})
    # Compare physical mass leakage and full vs conditional exact TV across all seed blocks.
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),layout='constrained',sharey=True)
    metrics=['exact_unused_probability','exact_cond_total_variation_distance','exact_full_total_variation_distance']
    titles=['Unassigned-basis probability','Conditional valid-label TV','Full 32-state TV']
    for ax,metric,title in zip(axes,metrics,titles):
        for j,scenario in enumerate(SCENARIOS):
            for i,loss in enumerate(LOSS_NAMES):
                z=df[(df.scenario==scenario)&(df.objective==loss)][metric].to_numpy()
                x=i+(.27*j-.27)
                ax.scatter(np.repeat(x,len(z)),z,color=COLORS[j],s=15,alpha=.34,zorder=3)
                q1,m,q3=np.quantile(z,[.25,.5,.75])
                ax.errorbar(x,m,yerr=np.array([[m-q1],[q3-m]]),fmt='o',markersize=4,color=COLORS[j],capsize=2,lw=1.5,label=scenario if i==0 else None,zorder=4)
        ax.set_xticks(range(5),[ALIASES[k] for k in LOSS_NAMES],rotation=20)
        ax.set_title(title);ax.set_xlabel('Training objective');ax.set_ylim(0,1)
    axes[0].set_ylabel('Probability / TV distance')
    fig.legend(axes[0].get_legend_handles_labels()[0],['Historical PMF, postselected','Tarrant PMF, postselected','Tarrant PMF, full target'],loc='outside lower center',ncol=3,frameon=False)
    fig.savefig(f/'qcbm_leakage_tv.pdf',metadata={'CreationDate':None,'ModDate':None});fig.savefig(f/'qcbm_leakage_tv.png',dpi=300);plt.close(fig)
    # Predeclared seeds zero through three; no best-seed selection. Group unused states visibly.
    labels=pd.read_csv(out/'pmfs.csv').iloc[:18].hail_size_inches.tolist()
    xl=[f'{i:g}' for i in labels]+['Unused\n18–31']
    fig,axes=plt.subplots(2,2,figsize=(11,6.6),layout='constrained',sharex=True,sharey=True)
    for seed,ax in zip(range(4),axes.flat):
        a=json.loads((out/'runs'/f'county_full_js_divergence_{seed}.json').read_text())
        p=np.array(a['target_pmf']);q=np.array(a['exact_pmf']); counts=np.array(a['holdout_counts'])/SHOTS
        compress=lambda x:np.r_[x[:18],x[18:].sum()]
        i=np.arange(19)
        ax.bar(i-.26,compress(p),width=.25,color='#546b93',label='Tarrant target')
        ax.bar(i,compress(q),width=.25,color='#2e907e',label='Exact learned Born PMF')
        ax.bar(i+.26,compress(counts),width=.25,color='#d2a35a',label='Independent 2,048-shot PMF')
        ax.set_title(f"Seed {seed}: exact full JS={a['metrics']['exact_full_js_divergence']:.3f}, unused={q[18:].sum():.1%}")
        ax.set_xticks(i,xl,rotation=55,ha='right')
        ax.axvline(17.5,color='.4',ls=':',lw=.7)
    for ax in axes[:,0]:ax.set_ylabel('Unconditional probability')
    for ax in axes[-1]:ax.set_xlabel('Hail diameter (in.) / unused label group')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False)
    fig.savefig(f/'qcbm_strict_county_js_examples.pdf',metadata={'CreationDate':None,'ModDate':None});fig.savefig(f/'qcbm_strict_county_js_examples.png',dpi=300);plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path);p.add_argument('--repo',type=Path);p.add_argument('--archive',type=Path);a=p.parse_args()
    df,s=check(a.out,a.repo)
    if a.archive:archive(a.archive,a.out/'historical_summary.csv')
    plots(df,s,a.out)
