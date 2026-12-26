"""Historical QCBM forensic replay and strict-county full-PMF pilots.
No QAE or insurance loss data used. All probabilities are exact categorical
frequencies of NOAA hail diameter, not annual aggregate losses.
"""
from pathlib import Path
import argparse, ast, contextlib, csv, hashlib, json, os, platform, subprocess, time
import numpy as np
import pandas as pd
import scipy, qiskit, qiskit_aer
from scipy.optimize import minimize
from scipy.special import rel_entr
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

REVISION='aa709c419cfa8274a701471ff35c9d5918f7ea76'
RUN_SEEDS=list(range(5)); SHOTS=2048; BUDGET=100; TRAINING_TOL=1e-6
N_LABELS=18; N_STATES=32; NUM_QUBITS=5
LOSS_NAMES=['kl_divergence','js_divergence','hellinger_distance','total_variation_distance','mmd_loss']
SCENARIOS=['mixed_postselected','county_postselected','county_full']
DEFAULT_REPO=Path(__file__).resolve().parents[2]

def digest(b): return hashlib.sha256(b).hexdigest()

def recover_historical(repo):
    # Exact circuit and metrics, obtained only as AST FunctionDefs; never run module side effects.
    source=subprocess.check_output(['git','show',f'{REVISION}:QMC_hail.py'],cwd=repo,text=True)
    assert digest(source.encode())=='503284ded721b6ad8ef6dcdfc837ccfa95d512aeb7a7cb14fc36c7ac62b3c147', 'historical QCBM source mismatch'
    tree=ast.parse(source)
    names=set(['create_qcbm_circuit']+LOSS_NAMES)
    module=ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[])
    ns=dict(np=np,rel_entr=rel_entr,ParameterVector=ParameterVector,QuantumCircuit=QuantumCircuit)
    exec(compile(module,'QMC_hail.py','exec'),ns)
    return ns,digest(source.encode())

def targets(repo):
    raw=pd.concat([pd.read_csv(repo/'data'/x) for x in ['hail_data_1980to2000.csv','hail_data_2018to2024.csv','hail_data_2001to2017.csv']],ignore_index=True)
    raw.MAGNITUDE=pd.to_numeric(raw.MAGNITUDE,errors='coerce')
    mixed=raw.loc[raw.MAGNITUDE.notna() & (raw.MAGNITUDE!=0)].copy()
    county=mixed.loc[(mixed.CZ_TYPE=='C')&(mixed.CZ_FIPS==439)&(mixed.STATE_ABBR=='TX')]
    a=mixed.MAGNITUDE.value_counts().sort_index(); b=county.MAGNITUDE.value_counts().sort_index()
    assert len(mixed)==1253 and len(county)==1246 and len(a)==N_LABELS and np.array_equal(a.index,b.index)
    return a.index.to_numpy(),a.to_numpy(),b.to_numpy()

def padded(p): return np.pad(p,(0,N_STATES-len(p)))

def hist_counts(counts):
    c=np.zeros(N_STATES,dtype=np.int64)
    for key,v in counts.items():
        c[int(key,2)]+=v
    return c

def conditional(p):
    if p[:N_LABELS].sum()<=0: raise ValueError('no valid-label probability')
    return p[:N_LABELS]/p[:N_LABELS].sum()

def metric_values(ns,p,q):
    return {metric:float(ns[metric](p,q)) for metric in LOSS_NAMES}

def deterministic_numpy(theta):
    """Independent little-endian Rx,Rz,CX statevector implementation; same ordering as Qiskit."""
    z=np.zeros(N_STATES,dtype=np.complex128);z[0]=1
    k=0; basis=np.arange(N_STATES)
    def gate(q,kind,v):
        nonlocal z
        if kind=='rz':
            z=z*np.where((basis>>q)&1,np.exp(1j*v/2),np.exp(-1j*v/2))
        else:
            z=np.cos(v/2)*z-1j*np.sin(v/2)*z[basis^(1<<q)]
    for layer in [('rx','rz'),('rz','rx','rz'),('rz','rx')]:
        for q in range(NUM_QUBITS):
            for kind in layer:
                gate(q,kind,theta[k]); k+=1
        if k<35:
            for q in range(NUM_QUBITS):
                target=(q+1)%NUM_QUBITS
                z=z[basis^(((basis>>q)&1)<<target)]
    assert k==35 and np.isclose(np.sum(abs(z)**2),1)
    return np.abs(z)**2

def state_probs(qc,theta):
    return Statevector.from_instruction(qc.remove_final_measurements(inplace=False).assign_parameters(theta)).probabilities()

def run_tests(repo):
    ns,source_hash=recover_historical(repo)
    labels,mc,cc=targets(repo)
    cq,ps=ns['create_qcbm_circuit'](NUM_QUBITS,4)
    assert len(ps)==35 and cq.count_ops()['cx']==10 and cq.count_ops()['rx']==15 and cq.count_ops()['rz']==20
    assert cq.count_ops()['measure']==5
    cq2,_=ns['create_qcbm_circuit'](NUM_QUBITS,19)
    assert cq.count_ops()==cq2.count_ops(),'Historical depth argument ignored'
    assert np.array_equal(np.sort(labels),labels)
    for seed in [0,1,2,99,101]:
        a=np.random.RandomState(seed).uniform(0,2*np.pi,35)
        assert np.max(np.abs(state_probs(cq,a)-deterministic_numpy(a)))<1e-13
    # Exact little endian measurement decoding (including unused state).
    assert hist_counts({'00000':2,'00001':3,'10001':4,'11111':5})[[0,1,17,31]].tolist()==[2,3,4,5]
    p=padded(cc/cc.sum())
    q=.5*p; q[-1]=.5
    assert np.allclose(conditional(q),p[:N_LABELS])
    assert np.isclose(ns['total_variation_distance'](p,q),.5)
    assert max(abs(v) for v in metric_values(ns,p,p).values())<1e-7
    assert max(abs(v) for v in metric_values(ns,conditional(p),conditional(q)).values())<1e-7
    # Analytic metrics on two point distributions; KL natural logs after epsilon renorm.
    a=np.array([.5,.5]); b=np.array([1.,0.]); eps=1e-9
    ae=(a+eps)/(1+2*eps); be=(b+eps)/(1+2*eps)
    assert np.isclose(ns['kl_divergence'](a,b),np.sum(ae*np.log(ae/be)))
    m=.5*(ae+be)
    assert np.isclose(ns['js_divergence'](a,b),.5*np.sum(ae*np.log(ae/m)+be*np.log(be/m)))
    assert np.isclose(ns['hellinger_distance'](a,b),np.linalg.norm(np.sqrt(a+eps)-np.sqrt(b+eps))/np.sqrt(2))
    assert np.isclose(ns['total_variation_distance'](a,b),.5)
    assert np.isclose(ns['mmd_loss'](a,b),np.sqrt(.5*(1-np.exp(-1/(2*.63**2)))),atol=1e-9)
    # Transpiled-vs-original exact probabilities.
    backend=AerSimulator(method='statevector',max_parallel_threads=1)
    tc=transpile(cq,backend,seed_transpiler=20261225)
    theta=np.random.RandomState(42).uniform(0,2*np.pi,35)
    assert np.max(np.abs(state_probs(cq,theta)-state_probs(tc,theta)))<1e-13
    # Repeated real Aer shot sampler seeded identically must reproduce.
    c1=hist_counts(backend.run(tc.assign_parameters(theta),shots=SHOTS,seed_simulator=9876).result().get_counts())
    c2=hist_counts(backend.run(tc.assign_parameters(theta),shots=SHOTS,seed_simulator=9876).result().get_counts())
    assert c1.sum()==SHOTS and np.array_equal(c1,c2)
    print('All 11 deterministic groups passed (circuit, labels, metrics, leakage counterexample, transpose, seed replay).',flush=True)
    return cq,tc,backend,ns,source_hash,labels,mc,cc

def run_one(cq,tc,backend,ns,seed,scenario,loss,p,out):
    initial_rng=np.random.RandomState(seed)
    diagnostic_theta=initial_rng.uniform(0,2*np.pi,35)
    theta0=initial_rng.uniform(0,2*np.pi,35) # original second draw, first for diagnostic
    shot_rng=np.random.default_rng(np.random.SeedSequence([seed,20261225]))
    # Common seeds within paired scenario/objective evaluations; independent across seed blocks.
    shot_seeds=shot_rng.integers(0,2**32,size=BUDGET+2,dtype=np.uint32)
    evals=[]
    ledger=out/'runs'/f'{scenario}_{loss}_{seed}_ledger.jsonl'
    if ledger.exists(): raise RuntimeError(f'Incomplete ledger already exists; preserve before restart: {ledger}')
    def emit(record):
        with ledger.open('a') as h:
            h.write(json.dumps(record)+'\n'); h.flush(); os.fsync(h.fileno())
    def shot(theta,ss,stage='train'):
        call=dict(stage=stage,call_index=len(evals),seed=int(ss),requested_shots=SHOTS)
        emit(dict(event='START',**call))
        t=time.perf_counter()
        r=backend.run(tc.assign_parameters(theta),shots=SHOTS,seed_simulator=int(ss)).result()
        c=hist_counts(r.get_counts()); assert c.sum()==SHOTS
        emit(dict(event='COMPLETE',runtime_s=time.perf_counter()-t,returned_shots=int(c.sum()),counts=c.tolist(),**call))
        return c
    loss_fn=ns[loss]
    full=(scenario=='county_full')
    def objective(theta):
        if len(evals)>=BUDGET: raise RuntimeError('evaluation budget exceeded')
        c=shot(theta,shot_seeds[len(evals)])
        q=c/SHOTS
        if full:
            f=loss_fn(p,q)
        elif c[:N_LABELS].sum()==0:
            f=1e6 # explicit invalid penalization; rare, tracked
        else:
            f=loss_fn(p[:N_LABELS],conditional(q))
        evals.append((float(f),int(c[N_LABELS:].sum()),int(shot_seeds[len(evals)])))
        return f
    t=time.perf_counter()
    result=minimize(objective,theta0,method='COBYLA',options={'maxiter':BUDGET,'tol':TRAINING_TOL})
    eval_seconds=time.perf_counter()-t
    assert result.nfev==len(evals)<=BUDGET
    t=time.perf_counter()
    c=shot(result.x,shot_seeds[-1],stage='holdout'); q=c/SHOTS; exact=state_probs(cq,result.x)
    eval_holdout_seconds=time.perf_counter()-t
    assert np.isclose(exact.sum(),1)
    row=dict(seed=seed,scenario=scenario,objective=loss,training_objective=float(result.fun),success=bool(result.success),status=int(result.status),message=str(result.message),nfev=int(result.nfev),training_shots=int(result.nfev*SHOTS),holdout_shots=SHOTS,total_shots=int((result.nfev+1)*SHOTS),training_runtime_s=eval_seconds,holdout_and_exact_runtime_s=eval_holdout_seconds,mean_training_unused_shot_fraction=float(np.mean([x[1]/SHOTS for x in evals])),exact_unused_probability=float(exact[N_LABELS:].sum()),holdout_unused_shots=int(c[N_LABELS:].sum()),holdout_valid_shots=int(c[:N_LABELS].sum()),holdout_seed=int(shot_seeds[-1]),zero_valid_evaluations=int(sum(x[1]==SHOTS for x in evals)))
    for label,ref,estimate in [('exact_full',p,exact),('exact_cond',p[:N_LABELS],conditional(exact)),('shot_full',p,q),('shot_cond',p[:N_LABELS],conditional(q)),('shot_vs_exact_full',exact,q)]:
        row.update({f'{label}_{key}':value for key,value in metric_values(ns,ref,estimate).items()})
    path=out/'runs'/f'{scenario}_{loss}_{seed}.json'
    path.write_text(json.dumps({'metrics':row,'seeded_initial_parameters':theta0.tolist(),'diagnostic_initial_parameters':diagnostic_theta.tolist(),'trained_parameters':result.x.tolist(),'target_pmf':p.tolist(),'exact_pmf':exact.tolist(),'holdout_counts':c.tolist(),'training_trace_objective_unused_count_seed':evals},indent=2)+'\n')
    print(scenario,loss,seed,'nfev',result.nfev,'sec',round(eval_seconds,2),'leak',round(row['exact_unused_probability'],3),'fullTV',round(row['exact_full_total_variation_distance'],3),flush=True)
    return row

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--repo',type=Path,default=DEFAULT_REPO); ap.add_argument('--out',type=Path,default=Path('qcbm_outputs'))
    ap.add_argument('--tests-only',action='store_true'); ap.add_argument('--pilot',action='store_true')
    ns=ap.parse_args(); out=ns.out.resolve(); out.mkdir(parents=True,exist_ok=True); (out/'runs').mkdir(exist_ok=True)
    cq,tc,backend,fns,source_hash,labels,mc,cc=run_tests(ns.repo)
    pd.DataFrame({'label':np.arange(N_STATES),'bitstring':[format(i,'05b') for i in range(N_STATES)],'hail_size_inches':list(labels)+[None]*14,'mixed_count':padded(mc),'county_count':padded(cc),'mixed_pmf':padded(mc/mc.sum()),'county_pmf':padded(cc/cc.sum())}).to_csv(out/'pmfs.csv',index=False)
    meta={'source_revision':REVISION,'historical_source_sha256':source_hash,'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'pandas':pd.__version__,'qiskit':qiskit.__version__,'qiskit_aer':qiskit_aer.__version__,'seeds':RUN_SEEDS,'shots_per_call':SHOTS,'optimizer':'COBYLA','function_evaluation_budget':BUDGET,'tol':TRAINING_TOL,'transpile_seed':20261225,'circuit_ops':dict(cq.count_ops()),'transpiled_ops':dict(tc.count_ops()),'circuit_depth':cq.depth(),'transpiled_depth':tc.depth(),'backend':'AerSimulator(method=statevector,max_parallel_threads=1)','parameter_rng':'legacy RandomState(seed), second 35 uniforms after diagnostic draw','shot_seed_rng':'default_rng(SeedSequence([seed,20261225])); paired common per-call seeds across conditions, independent across seed blocks; holdout separate last draw','diagnostic_shots':'omitted unused historical diagnostic circuit; initial parameters generated to preserve second stream','raw_data_hashes':{x.name:digest(x.read_bytes()) for x in sorted((ns.repo/'data').glob('hail_data*.csv'))},'scenario_definitions':{'mixed_postselected':'archival target, conditioned on valid indices','county_postselected':'approved PMF, conditioned on valid indices','county_full':'approved PMF padded with 14 zeros, all measured states retained'},'data_pmf_TV':float(.5*np.sum(abs(mc/mc.sum()-cc/cc.sum())))}
    (out/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
    if ns.tests_only:return
    rows=[]
    for scenario in SCENARIOS:
        for loss in LOSS_NAMES:
            for seed in RUN_SEEDS:
                if ns.pilot and not (scenario=='mixed_postselected' and loss=='kl_divergence' and seed==0):continue
                key=out/'runs'/f'{scenario}_{loss}_{seed}.json'
                if key.is_file():
                    row=json.loads(key.read_text())['metrics']
                else:
                    p=padded(mc/mc.sum()) if scenario=='mixed_postselected' else padded(cc/cc.sum())
                    row=run_one(cq,tc,backend,fns,seed,scenario,loss,p,out)
                rows.append(row); pd.DataFrame(rows).to_csv(out/'results.csv',index=False)

if __name__=='__main__':main()
