"""Classical-only audit, isolated from original scripts and quantum code.
Run from any directory: python validation/reproduce.py --out outputs
"""
from pathlib import Path
from fractions import Fraction
import argparse, hashlib, json, platform, subprocess, time
import numpy as np
import pandas as pd
import scipy

ROOT = Path(__file__).resolve().parents[1]
BASE = 'aa709c419cfa8274a701471ff35c9d5918f7ea76'
OLD = '88fb2b5'
DATA_ORDER = ('hail_data_1980to2000.csv','hail_data_2018to2024.csv','hail_data_2001to2017.csv')
CONCAT_SHA = '30c874ed09b3a475b92bc47b7fd715a25c442d226c65803dfae3509a97ea25d0'
SEED = 42

def digest(b):
    return hashlib.sha256(b).hexdigest()

def reconstruct():
    raw = pd.concat([pd.read_csv(ROOT/'data'/p) for p in DATA_ORDER],ignore_index=True)
    cols = ['BEGIN_DATE','END_DATE','BEGIN_LAT','BEGIN_LON','END_LAT','END_LON','MAGNITUDE']
    df = raw[cols].copy()
    for col in ['BEGIN_DATE','END_DATE']:
        df[col] = pd.to_datetime(df[col])
    df = df.dropna(subset=['MAGNITUDE','BEGIN_DATE','END_DATE'])
    df['MAGNITUDE'] = pd.to_numeric(df.MAGNITUDE,errors='coerce')
    df = df[df.MAGNITUDE != 0].copy()
    df['MONTH']=df.BEGIN_DATE.dt.month
    df['WEEK_IN_MONTH']=(df.BEGIN_DATE.dt.day-1)//7+1
    df['MONTH_WEEK_INDEX']=(df.MONTH-1)*4+df.WEEK_IN_MONTH
    df['year']=df.BEGIN_DATE.dt.year
    assert digest(df.to_csv(index=False).encode()) == CONCAT_SHA, 'historical concat mismatch'
    return raw, df

def lookup(s):
    s=np.asarray(s)
    return np.select([s<2,s<3,s<5],[0.,.1,.4],default=.9)

def parameters(df):
    c=df.groupby('year').size().reindex(range(1980,2025),fill_value=0)
    en=float(c.mean()); vn=float(c.var(ddof=1))
    if vn<=en: raise ValueError('NB moment fit requires variance > mean')
    r=en**2/(vn-en); p=r/(r+en)
    sc=df.groupby('MAGNITUDE').size().sort_index()
    wc=df.groupby('MONTH_WEEK_INDEX').size().reindex(range(1,49),fill_value=0)
    if wc.sum()!=len(df): raise ValueError('out-of-range seasonal index')
    return c,r,p,sc.index.to_numpy(),sc.to_numpy()/len(df),wc.to_numpy()/len(df)

def moments(r,p,w,m,v):
    en=r*(1-p)/p; vn=r*(1-p)/p**2
    em=float(w@m); ev=float(w@(v+m*m)-em**2)
    return dict(event_mean=em,event_variance=ev,event_sd=ev**.5,annual_mean=en*em,annual_variance=en*ev+vn*em**2,annual_sd=(en*ev+vn*em**2)**.5,
                annual_zero=float((p/(1-(1-p)*float(w[m==0].sum())))**r))

def calibrate(r,p,w,mu,target):
    en=r*(1-p)/p; vn=r*(1-p)/p**2
    em=float(w@mu); e2=float(w@(mu**2))
    min_var=en*(e2-em**2)+vn*em**2
    if not np.isfinite(target) or target<=min_var+1e-12: raise ValueError('finite Gamma shape requires annual variance > lookup annual variance')
    k=en*e2/(target-min_var)
    return k,mu/k

def risk(x,alpha=Fraction(95,100)):
    x=np.asarray(x)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():raise ValueError('finite nonempty loss vector required')
    a=Fraction(alpha); n=len(x); rank=(a.numerator*n+a.denominator-1)//a.denominator
    y=np.sort(x); q=float(y[rank-1])
    qlin=float(np.quantile(x,float(a),method='linear')); tail=x[x>qlin]
    es=q+float(np.maximum(x-q,0).mean())/float(1-a)
    # independent fractional top-order-statistic reference, including atoms
    m=(1-a)*n; whole=m.numerator//m.denominator; frac=float(m-whole)
    e2=(float(y[n-whole:].sum())+(frac*float(y[n-whole-1]) if frac else 0.))/float(m)
    assert np.isclose(es,e2,rtol=2e-14,atol=1e-12) and es>=q-1e-10
    return dict(n=n,mean=float(x.mean()),sd=float(x.std(ddof=0)),var95=q,es95=es,
                legacy_var95=qlin,legacy_strict_tvar95=float(tail.mean()) if len(tail) else None,
                max=float(x.max()),zero_count=int((x==0).sum()),at_var=int((x==q).sum()),above_var=int((x>q).sum()),
                mean_mcse=float(x.std(ddof=0)/np.sqrt(n)))

def historical(concat,model,old=False,float_lookup=False,override=False,seed=SEED):
    """Execute historical numerical body, only controlling switches and missing RNG seed.
    No historical files are written or imported; no plots are executed.
    """
    filename='MC_hail_gamma_calibrated.py' if model=='scaled' else 'MC_hail.py'
    revision=OLD if old else BASE
    source=subprocess.check_output(['git','show',f'{revision}:{filename}'],cwd=ROOT,text=True)
    h=digest(source.encode())
    code=source.split('# Plot cumulative distribution')[0]
    code='\n'.join(l for l in code.splitlines() if not l.startswith(('import matplotlib','import seaborn','from library import','set_plot_style()')))
    if model=='lookup':
        assert 'model="gamma")  # or' in code
        code=code.replace('model="gamma")  # or','model="lookup")  # or')
    if float_lookup:
        code=code.replace('np.vectorize(damage_function)','np.vectorize(damage_function, otypes=[float])')
    if override:
        needle='        print(f"[Gamma calibration] Solved constant shape k = {k:.6g}")'
        assert needle in code
        code=code.replace(needle,'        k = 0.0691\n'+needle)
    # use exact reconstructed numeric table instead of historical cwd CSV import
    code=code.replace('pd.read_csv("concat_hail_data.csv")','prepared_data.copy()')
    # historical random functions still use the legacy global RandomState; seed it explicitly for replay
    np.random.seed(seed)
    g={'prepared_data':pd.read_csv(concat)}
    exec(compile(code,filename,'exec'),g)
    return g['losses'],dict(revision=revision,source_sha256=h,seed=seed,legacy_numpy_seed=seed,
                            model=model,old_pmf=old,float_lookup=float_lookup,dirty_override=override)

def simulate(r,p,s,w,week_pmf,mode,n,k=None,theta=None,seed=SEED,chunk=20000):
    """Separate explicit Generator streams; fixed chunks. Preserve rounded Gamma draws and seasonal independence."""
    count,week,size,sev = [np.random.default_rng(t) for t in np.random.SeedSequence(seed).spawn(4)]
    out=np.empty(n)
    for start in range(0,n,chunk):
        nn=count.negative_binomial(r,p,size=min(chunk,n-start))
        idx=np.repeat(np.arange(len(nn)),nn)
        week.choice(np.arange(1,49),len(idx),p=week_pmf) # unused by annual severity model
        j=size.choice(len(s),len(idx),p=w)
        if mode=='lookup':
            # exact integer tenths avoid artificical splits at atoms
            val=np.rint(lookup(s[j])*10).astype(int)
        elif mode=='unscaled':
            val=np.round(sev.gamma(2+.3*s[j],100*np.exp(.8*s[j])),2)
        elif mode=='scaled':
            val=np.zeros(len(j)); pos=theta[j]>0
            val[pos]=sev.gamma(k,theta[j[pos]])
        else: raise ValueError(mode)
        total=np.bincount(idx,weights=val,minlength=len(nn))
        out[start:start+len(nn)]=total/10 if mode=='lookup' else total
    return out

def run(out):
    out.mkdir(parents=True,exist_ok=True)
    raw,pre=reconstruct(); concat=out/'reconstructed_concat.csv'; pre.to_csv(concat,index=False)
    df=pre.dropna(); c,r,p,s,w,wp=parameters(df); mu=lookup(s)
    en=float(c.mean()); vn=float(c.var()); e2=float(w@(mu**2)); em=float(w@mu)
    base_mom=moments(r,p,w,mu,mu*0)
    k_exact,th_exact=calibrate(r,p,w,mu,17.29)
    k_hard=e2/((17.29-vn*(2.76/en)**2)/en-(e2-em**2))
    s_old=df.MAGNITUDE.unique()
    raw_mag=pd.to_numeric(raw.MAGNITUDE,errors='coerce')
    off=~((raw.CZ_FIPS==439)&(raw.CZ_TYPE=='C')&(raw.STATE_ABBR=='TX'))
    # Geography sensitivity, do not silently filter the historical baseline.
    county=raw.loc[~off].copy(); county['MAGNITUDE']=pd.to_numeric(county.MAGNITUDE,errors='coerce')
    county=county.loc[county.MAGNITUDE.notna()&(county.MAGNITUDE!=0)].copy()
    county['BEGIN_DATE']=pd.to_datetime(county.BEGIN_DATE); county['year']=county.BEGIN_DATE.dt.year
    county['MONTH_WEEK_INDEX']=(county.BEGIN_DATE.dt.month-1)*4+(county.BEGIN_DATE.dt.day-1)//7+1
    cc,cr,cp,cs,cw,cwp=parameters(county)
    # Historical PMF mismatch and dtype defect analytically.
    def legacy_lookup(labels):
        m=lookup(labels); a=float(w@m); a2=float(w@(m*m)); q=float(w[m>0].sum())
        p0=p**r; m1=en-(1-p0); m2=vn+en**2-2*en+1-p0
        lm=a*(1-p0)+q*a*m1
        l2=a2*(1-p0)+2*a*a*m1+q*((a2-a*a)*m1+a*a*m2)
        return dict(annual_mean=lm,annual_sd=(l2-lm*lm)**.5,annual_zero=1-q*(1-p0))
    analytic={
      'lookup_correct':base_mom, 'lookup_old_dtype_and_pmf':legacy_lookup(s_old),
      'lookup_sorted_dtype_bug':legacy_lookup(s), 'lookup_old_pmf_float':moments(r,p,w,lookup(s_old),s_old*0),
      'unscaled_correct':moments(r,p,w,(2+.3*s)*100*np.exp(.8*s),(2+.3*s)*(100*np.exp(.8*s))**2),
      'unscaled_old_pmf':moments(r,p,w,(2+.3*s_old)*100*np.exp(.8*s_old),(2+.3*s_old)*(100*np.exp(.8*s_old))**2),
      'scaled_committed':moments(r,p,w,mu,k_hard*(mu/k_hard)**2),
      'scaled_dirty_override':moments(r,p,w,.0691*mu/k_hard,.0691*(mu/k_hard)**2),
      'scaled_explicit_shape':moments(r,p,w,mu,.0691*(mu/.0691)**2),
      'scaled_fixed_annual_variance':moments(r,p,w,mu,k_exact*th_exact**2),
      'strict_county_lookup':moments(cr,cp,cw,lookup(cs),cs*0),
      'strict_county_unscaled':moments(cr,cp,cw,(2+.3*cs)*100*np.exp(.8*cs),(2+.3*cs)*(100*np.exp(.8*cs))**2)}
    info=dict(base_commit=BASE,python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
      source_hashes={i:digest((ROOT/'data'/i).read_bytes()) for i in DATA_ORDER},source_order=DATA_ORDER,
      concat_sha256=digest(concat.read_bytes()),raw_rows=len(raw),raw_duplicate_event_ids=int(raw.EVENT_ID.duplicated().sum()),processed_rows=len(pre),usable_rows=len(df),
      missing_magnitude=int(raw_mag.isna().sum()),zero_magnitude=int((raw_mag==0).sum()),offscope_raw=int(off.sum()),offscope_valid=int((off&raw_mag.notna()&(raw_mag!=0)).sum()),
      count_years=len(c),count_mean=en,count_sample_variance=vn,r=r,p=p,annual_counts={str(i):int(v) for i,v in c.items()},
      size_values=s.tolist(),size_probabilities=w.tolist(),historic_unique_order=s_old.tolist(),season_pmf=wp.tolist(),
      month_day_29_plus=int((df.BEGIN_DATE.dt.day>=29).sum()),week_49=int((df.MONTH_WEEK_INDEX==49).sum()),mean_hail_size=float(df.MAGNITUDE.mean()),
      k_hardcoded_legacy_solved=k_hard,k_correct_fixed_target=k_exact,legacy_mu_per_event=2.76/en,legacy_reported_var_mu=e2-(2.76/en)**2,
      exact_mu_per_event=em,strict_county_n=len(county),strict_county_r=cr,strict_county_p=cp,
      analytic=analytic,canonical_seed=SEED,chunk=20000,canonical_streams=['count','season','size','severity'])
    (out/'manifest.json').write_text(json.dumps(info,indent=2)+'\n')
    pd.DataFrame({'size_inches':s,'probability':w,'legacy_wrong_label':s_old,'lookup_mean':mu,'gamma_shape':2+.3*s,'gamma_scale':100*np.exp(.8*s),'scaled_theta_shape_0.0691':mu/.0691,'scaled_theta_var_17.29':th_exact}).to_csv(out/'size_pmf.csv',index=False)
    pd.DataFrame({'year':c.index,'count':c.values}).to_csv(out/'annual_counts.csv',index=False)
    pd.DataFrame({'legacy_bin':np.arange(1,49),'probability':wp}).to_csv(out/'season_pmf.csv',index=False)
    results=[]
    jobs=[('lookup_old_both','lookup',True,False,False),('lookup_old_float','lookup',True,True,False),('lookup_sorted_dtype_bug','lookup',False,False,False),('lookup_sorted_float','lookup',False,True,False),('unscaled_old_pmf','unscaled',True,False,False),('unscaled_sorted','unscaled',False,False,False),('scaled_committed','scaled',False,False,False),('scaled_dirty_override','scaled',False,False,True)]
    def save(name,x,config,seconds):
        path=out/f'{name}.npy'; np.save(path,x)
        row=dict(name=name,**risk(x),array_sha256=digest(path.read_bytes()),runtime_s=seconds,config=config)
        results.append(row); print(name,row['mean'],row['sd'],row['var95'],row['es95'],flush=True)
        (out/'results.json').write_text(json.dumps(results,indent=2)+'\n')
    for name,model,old,flt,ov in jobs:
        t=time.monotonic(); x,config=historical(concat,model,old,flt,ov); save(name,x,config,time.monotonic()-t)
    for name,mode,k,theta in [('lookup_correct','lookup',None,None),('unscaled_correct','unscaled',None,None),('scaled_explicit_shape','scaled',.0691,mu/.0691),('scaled_fixed_annual_variance','scaled',k_exact,th_exact)]:
        t=time.monotonic(); x=simulate(r,p,s,w,wp,mode,1_000_000,k,theta)
        config=dict(mode=mode,k=k,seed=SEED,stream='SeedSequence.spawn(4)',chunk=20000,annual_years=1000000)
        save(name+'_1m',x,config,time.monotonic()-t); save(name+'_100k',x[:100000],dict(config,annual_years=100000,source='first 100000 of same seeded 1m path'),0)
        # Distribution-free batch sensitivity (not a formal CI for extremes).
        pd.DataFrame([risk(a) for a in np.array_split(x,20)]).to_csv(out/f'{name}_block_metrics.csv',index=False)
    pd.DataFrame([{k:v for k,v in x.items() if k!='config'} for x in results]).to_csv(out/'results.csv',index=False)

if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('--out',type=Path,default=ROOT/'outputs'); run(a.parse_args().out.resolve())
