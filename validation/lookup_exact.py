"""Independent discrete compound-NB benchmark by Panjer recursion in tenths."""
import numpy as np
from reproduce import reconstruct,parameters,lookup
def compound_lookup(r,p,s,prob,limit=1000):
    d=np.rint(lookup(s)*10).astype(int)
    f=np.bincount(d,weights=prob,minlength=10); a=1-p;b=(r-1)*a
    g=np.zeros(limit+1); g[0]=(p/(1-a*f[0]))**r
    for i in range(1,limit+1):
        j=np.arange(1,min(i,len(f)-1)+1)
        g[i]=np.sum((a+b*j/i)*f[j]*g[i-j])/(1-a*f[0])
    if abs(1-g.sum())>1e-13:raise ValueError('Increase support')
    x=np.arange(len(g))/10
    q=x[np.searchsorted(g.cumsum(),.95)]
    return dict(mean=float(g@x),sd=float(np.sqrt(g@(x*x)-(g@x)**2)),var95=float(q),
                es95=float(q+g@np.maximum(x-q,0)/.05),strict_tvar95=float(g[x>q]@x[x>q]/g[x>q].sum()),
                zero_probability=float(g[0]),at_var_probability=float(g[x==q].sum()),tail_probability=float(g[x>q].sum()),
                omitted_mass_numeric=float(max(0,1-g.sum())),
                omitted_mass_chernoff=float(np.exp(-.05*(limit+1))*(p/(1-a*np.sum(f*np.exp(.05*np.arange(len(f))))))**r))
if __name__=='__main__':
    import json
    _,d=reconstruct(); _,r,p,s,w,_=parameters(d.dropna())
    print(json.dumps(compound_lookup(r,p,s,w),indent=2))
