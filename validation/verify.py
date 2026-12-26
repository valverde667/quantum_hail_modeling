"""Verify every archived loss array directly and replay the 4 canonical full runs."""
import json, math
from pathlib import Path
from fractions import Fraction
import numpy as np
from reproduce import ROOT,reconstruct,parameters,lookup,calibrate,simulate,digest
def verify(out):
    rows=json.loads((out/'results.json').read_text()); county=json.loads((out/'county_sensitivity.json').read_text())
    for row in rows+county:
        name=row['name'] if row in rows else 'county_'+row['name']+'_1m'
        path=out/f'{name}.npy'
        assert digest(path.read_bytes())==row['array_sha256']
        x=np.load(path); y=np.sort(x); n=len(x)
        assert len(x)==row['n'] and np.isfinite(y).all() and y[0]>=0
        mean=math.fsum(x)/n; sd=math.sqrt(math.fsum((x-mean)**2)/n)
        assert math.isclose(mean,row['mean'],rel_tol=1e-13)
        assert math.isclose(sd,row['sd'],rel_tol=1e-13)
        assert y[n*95//100-1]==row['var95']
        assert math.isclose(math.fsum(y[n*95//100:])/(n//20),row['es95'],rel_tol=1e-13)
        assert y[-1]==row['max'] and int((x==0).sum())==row['zero_count']
        assert row['es95']>=row['var95']
    print(f'{len(rows)+len(county)} arrays verified independently (hash, moments, VaR, top-5% ES, maximum, zeros)')
    _,df=reconstruct();_,r,p,s,w,wp=parameters(df.dropna());mu=lookup(s);k,t=calibrate(r,p,w,mu,17.29)
    for name,mode,shape,theta in [('lookup_correct','lookup',None,None),('unscaled_correct','unscaled',None,None),('scaled_explicit_shape','scaled',.0691,mu/.0691),('scaled_fixed_annual_variance','scaled',k,t)]:
        x=simulate(r,p,s,w,wp,mode,1000000,shape,theta)
        np.testing.assert_array_equal(x,np.load(out/f'{name}_1m.npy'))
        np.testing.assert_array_equal(x[:100000],np.load(out/f'{name}_100k.npy'))
        print(name, 'complete 1m exact replay and 100k prefix verified')
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'outputs');verify(p.parse_args().out)
