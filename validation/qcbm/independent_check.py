"""Independent read-only arithmetic and resource verification of archived QCBM runs."""
from pathlib import Path
import argparse,json,math
import numpy as np
import pandas as pd
def compare(p,q):
    p=np.array(p,dtype=float);q=np.array(q,dtype=float)
    assert np.isclose(p.sum(),1) and np.isclose(q.sum(),1)
    ps=(p+1e-9)/(1+len(p)*1e-9);qs=(q+1e-9)/(1+len(q)*1e-9)
    m=(ps+qs)/2
    kl=sum(a*math.log(a/b) for a,b in zip(ps,qs))
    js=.5*sum(a*math.log(a/c)+b*math.log(b/c) for a,b,c in zip(ps,qs,m))
    h=math.sqrt(.5*sum((math.sqrt(a+1e-9)-math.sqrt(b+1e-9))**2 for a,b in zip(p,q)))
    tv=.5*sum(abs(a-b) for a,b in zip(p,q))
    pp=np.maximum(p,1e-10);qq=np.maximum(q,1e-10);delta=pp/pp.sum()-qq/qq.sum()
    kernel=np.exp(-np.square(np.arange(len(p))[:,None]-np.arange(len(p))[None,:])/(2*.63**2))
    mmd=math.sqrt(max(float(delta@kernel@delta),0))
    return dict(kl_divergence=kl,js_divergence=js,hellinger_distance=h,total_variation_distance=tv,mmd_loss=mmd)
def verify(out,approved,figure7=False):
    target=pd.read_csv(approved)['count'].to_numpy()
    target=np.pad(target/target.sum(),(0,14))
    mixed=None
    if not figure7:
        mixed=pd.read_csv(out/'pmfs.csv')['mixed_count'].to_numpy()
        mixed=mixed/mixed.sum()
    scenarios=['county_postselected','county_full'] if figure7 else ['mixed_postselected','county_postselected','county_full']
    seeds=range(20,24) if figure7 else range(5)
    losses=['js_divergence'] if figure7 else ['kl_divergence','js_divergence','hellinger_distance','total_variation_distance','mmd_loss']
    design={(sc,obj,k) for sc in scenarios for obj in losses for k in seeds}
    seen=set();verified=0;calls=0;shots=0;maxerr=0.0
    for f in sorted((out/'runs').glob('*.json')):
        a=json.loads(f.read_text());r=a['metrics'];key=(r['scenario'],r['objective'],r['seed'])
        assert key in design and key not in seen;seen.add(key)
        p=np.asarray(a['target_pmf']);np.testing.assert_allclose(p,mixed if key[0]=='mixed_postselected' else target,rtol=0,atol=2e-16)
        q=np.asarray(a['exact_pmf']);c=np.asarray(a['holdout_counts']);s=c/c.sum()
        assert np.isclose(q.sum(),1) and np.all(q>=0) and c.sum()==2048
        def cond(x):return x[:18]/x[:18].sum()
        for prefix,ideal,pred in [('exact_full',p,q),('exact_cond',cond(p),cond(q)),('shot_full',p,s),('shot_cond',cond(p),cond(s)),('shot_vs_exact_full',q,s)]:
            for metric,value in compare(ideal,pred).items():
                err=abs(value-r[f'{prefix}_{metric}']);maxerr=max(maxerr,err)
                assert err<1e-7,(key,prefix,metric,err)
                verified+=1
        rec=[json.loads(line) for line in f.with_name(f.stem+'_ledger.jsonl').read_text().splitlines()]
        assert len(rec)==2*(r['nfev']+1)
        assert r['nfev']<=(1000 if figure7 else 100)
        for j in range(0,len(rec),2):
            st,co=rec[j:j+2];assert st['event']=='START' and co['event']=='COMPLETE'
            assert all(st[k]==co[k] for k in ['seed','stage','call_index','requested_shots'])
            counts=np.array(co['counts']);assert counts.shape==(32,) and counts.sum()==co['returned_shots']==2048 and (counts>=0).all()
            if co['stage']=='train':
                i=co['call_index'];trace=a['training_trace_objective_unused_count_seed'][i]
                assert trace[1]==counts[18:].sum() and trace[2]==co['seed']
                if key[0]=='county_full':vv=compare(p,counts/2048)[key[1]]
                elif counts[:18].sum():vv=compare(cond(p),cond(counts))[key[1]]
                else:vv=1e6
                err=abs(float(vv)-trace[0]);maxerr=max(maxerr,err);assert err<1e-7,(key,i,err)
                verified+=1
            else:np.testing.assert_array_equal(counts,c)
            calls+=1;shots+=2048
        assert r['total_shots']==(r['nfev']+1)*2048
        assert q[18:].sum()<=compare(p,q)['total_variation_distance']+1e-12
    assert seen==design,(len(seen),len(design),design-seen)
    result=dict(pipelines=len(seen),calls=calls,actual_shots=shots,metric_and_training_checks=verified,max_abs_metric_discrepancy=maxerr)
    print(json.dumps(result,indent=2));return result
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',required=True,type=Path);a.add_argument('--approved',required=True,type=Path);a.add_argument('--figure7',action='store_true');p=a.parse_args();verify(p.out,p.approved,p.figure7)
