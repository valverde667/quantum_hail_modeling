"""Separate sensitivity to the documented Tarrant County boundary and seasonal bin clamp."""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
from reproduce import ROOT,reconstruct,parameters,lookup,simulate,risk,digest,calibrate
def run(out):
    raw,pre=reconstruct(); df=pre.dropna().copy()
    fixed=(df.BEGIN_DATE.dt.month-1)*4+np.minimum((df.BEGIN_DATE.dt.day-1)//7+1,4)
    legacy=df.MONTH_WEEK_INDEX
    counts=pd.DataFrame({'bin':range(1,49),'legacy':legacy.value_counts().reindex(range(1,49),fill_value=0).values,'clamped':fixed.value_counts().reindex(range(1,49),fill_value=0).values})
    counts.to_csv(out/'season_bin_comparison.csv',index=False)
    mask=(raw.CZ_FIPS==439)&(raw.CZ_TYPE=='C')&(raw.STATE_ABBR=='TX')
    county=raw.loc[mask].copy()
    county['MAGNITUDE']=pd.to_numeric(county.MAGNITUDE,errors='coerce')
    county=county.loc[county.MAGNITUDE.notna()&(county.MAGNITUDE!=0)].copy()
    county['BEGIN_DATE']=pd.to_datetime(county.BEGIN_DATE)
    county['year']=county.BEGIN_DATE.dt.year
    county['MONTH_WEEK_INDEX']=(county.BEGIN_DATE.dt.month-1)*4+np.minimum((county.BEGIN_DATE.dt.day-1)//7+1,4)
    c,r,p,s,w,wp=parameters(county); mu=lookup(s)
    k,t=calibrate(r,p,w,mu,17.29)
    results=[]
    for name,mode,shape,theta in [('lookup','lookup',None,None),('unscaled','unscaled',None,None),('scaled_shape','scaled',.0691,mu/.0691),('scaled_fixed_target','scaled',k,t)]:
        x=simulate(r,p,s,w,wp,mode,1_000_000,shape,theta)
        path=out/f'county_{name}_1m.npy';np.save(path,x)
        results.append(dict(name=name,k=shape,**risk(x),array_sha256=digest(path.read_bytes()),seed=42,county_only=True))
    (out/'county_sensitivity.json').write_text(json.dumps(results,indent=2)+'\n')
    # Test exact aggregate identity when only independent, unused weekly probabilities change.
    c,r,p,s,w,wp=parameters(df)
    new=counts.clamped.to_numpy()/len(df)
    for mode,k,t in [('lookup',None,None),('unscaled',None,None),('scaled',.0691,lookup(s)/.0691)]:
        np.testing.assert_array_equal(simulate(r,p,s,w,wp,mode,10000,k,t),simulate(r,p,s,w,new,mode,10000,k,t))
if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('--out',type=Path,default=ROOT/'outputs');run(a.parse_args().out)
