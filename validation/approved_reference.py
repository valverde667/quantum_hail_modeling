"""Materialize the approved strict-county classical references; no quantum code."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from reproduce import ROOT, reconstruct, parameters, lookup, moments, digest

def run(out,arrays=None):
    out.mkdir(parents=True,exist_ok=True)
    raw,_=reconstruct()
    county=raw.loc[(raw.CZ_FIPS==439)&(raw.CZ_TYPE=='C')&(raw.STATE_ABBR=='TX')].copy()
    county['MAGNITUDE']=pd.to_numeric(county.MAGNITUDE,errors='coerce')
    county=county.loc[county.MAGNITUDE.notna()&(county.MAGNITUDE!=0)].copy()
    county['BEGIN_DATE']=pd.to_datetime(county.BEGIN_DATE)
    county['year']=county.BEGIN_DATE.dt.year
    county['MONTH_WEEK_INDEX']=(county.BEGIN_DATE.dt.month-1)*4+np.minimum((county.BEGIN_DATE.dt.day-1)//7+1,4)
    counts,r,p,s,w,wp=parameters(county);mu=lookup(s)
    assert len(county)==1246
    pd.DataFrame({'year':counts.index,'count':counts.values}).to_csv(out/'annual_counts.csv',index=False)
    pd.DataFrame({'label':np.arange(len(s)),'bitstring':[f'{i:05b}' for i in range(len(s))],'hail_size_inches':s,'count':county.MAGNITUDE.value_counts().sort_index().to_numpy(),'pmf':w,'lookup_severity':mu,'scaled_gamma_shape':.0691,'scaled_gamma_scale_for_positive_or_zero_degenerate':mu/.0691}).to_csv(out/'size_pmf.csv',index=False)
    pd.DataFrame({'bin':np.arange(1,49),'month':(np.arange(48)//4+1),'submonth_bin':(np.arange(48)%4+1),'count':county.groupby('MONTH_WEEK_INDEX').size().reindex(range(1,49),fill_value=0).values,'pmf':wp}).to_csv(out/'season_pmf.csv',index=False)
    rows=[r for r in json.loads((ROOT/'validation/results/county_sensitivity.json').read_text()) if r['name'] in ('lookup','unscaled','scaled_shape')]
    if arrays:
        for k in rows:assert digest((arrays/f"county_{k['name']}_1m.npy").read_bytes())==k['array_sha256']
    manifest=dict(source_base_commit='aa709c419cfa8274a701471ff35c9d5918f7ea76',classical_validation_commit='41a1e3701c0b5be483e19f144d0b35acbfb85518',approved_on='2026-12-25',county='Tarrant County, TX (state TX, CZ_TYPE C, CZ_FIPS 439)',n_valid=1246,year_span=[1980,2024],years=45,simulation_years=1000000,seed=42,nb_r=r,nb_p=p,mean_count=float(counts.mean()),variance_count=float(counts.var(ddof=1)),scaled_gamma_shape=.0691,scaled_gamma_conditional_mean='lookup D(s)',canonical_risk='inverse-ECDF VaR and integrated-quantile expected shortfall',raw_array_hashes_verified=bool(arrays),analytic={'lookup':moments(r,p,w,mu,np.zeros_like(s)),'unscaled':moments(r,p,w,(2+.3*s)*100*np.exp(.8*s),(2+.3*s)*(100*np.exp(.8*s))**2),'scaled_shape':moments(r,p,w,mu,mu**2/.0691)},empirical=rows)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'validation/approved')
    p.add_argument('--arrays',type=Path,help='directory with archived or regenerated county_*.npy; if supplied verify hashes')
    a=p.parse_args();run(a.out,a.arrays)
