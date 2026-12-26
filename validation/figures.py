"""Generate review figures from archived annual arrays; no recalculation of sample paths."""
from pathlib import Path
import argparse, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reproduce import ROOT,risk
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.grid':True,'grid.alpha':.18,'figure.dpi':150})
def figure(src,dest,name,title,scale=1):
    x=np.load(src/f'{name}.npy'); m=risk(x); y=np.sort(x)/scale
    cap=float(np.quantile(y,.999)); q=m['var95']/scale
    fig,ax=plt.subplots(1,2,figsize=(9,3.6),layout='constrained')
    if 'lookup' in name:
        vals,counts=np.unique(y[(y>0)&(y<=cap)],return_counts=True)
        ax[0].bar(vals,counts/len(y),width=.075,color='#356b9a',alpha=.85)
        ax[0].set_ylabel('Unconditional positive-loss probability')
    else:
        bins=np.linspace(0,cap,51)
        counts,_=np.histogram(y[y>0],bins=bins)
        ax[0].stairs(counts/len(y)/np.diff(bins),bins,fill=True,color='#356b9a',alpha=.75)
        ax[0].set_ylabel('Unconditional positive-loss density')
    ax[0].text(.97,.96,f'Zero-loss mass: {100*m["zero_count"]/len(y):.2f}%\nPlot ends at sample 99.9th percentile',ha='right',va='top',transform=ax[0].transAxes,fontsize=8)
    grid=np.unique(np.r_[0,y[y<=cap] if 'lookup' in name else np.linspace(0,cap,2500),q])
    f=np.searchsorted(y,grid,side='right')/len(y)
    ax[1].step(grid,f,where='post',color='#356b9a',lw=1.5)
    ax[1].axhline(.95,color='.45',ls=':',lw=1)
    ax[1].set(ylim=(0,1.015),ylabel='Empirical CDF')
    for a in ax:
        a.axvline(q,c='#b23a48',ls='--',lw=1.3)
        a.set_xlim(0,cap)
        a.set_xlabel('Annual proxy loss' + (' (thousands of units)' if scale!=1 else ' (arbitrary units)'))
    ax[1].text(.97,.05,f'VaR95 = {q:,.5g}\nES95 = {m["es95"]/scale:,.5g}',ha='right',va='bottom',transform=ax[1].transAxes,fontsize=9)
    fig.suptitle(title+' | 1,000,000 simulated years',fontsize=12)
    fig.savefig(dest/f'{name}.pdf',metadata={'CreationDate':None,'ModDate':None});fig.savefig(dest/f'{name}.png',dpi=300);plt.close(fig)

def season(src,dest):
    import pandas as pd
    d=pd.read_csv(src/'season_bin_comparison.csv')
    fig,ax=plt.subplots(figsize=(8,3.2),layout='constrained')
    ax.bar(d.bin-.19,d.legacy,width=.38,label='Legacy bins',color='#356b9a')
    ax.bar(d.bin+.19,d.clamped,width=.38,label='Corrected final submonth bin',color='#ca7b42')
    ax.set_xticks(np.arange(1,49,4)+1.5, ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'])
    ax.set(xlabel='Calendar month (four submonth bins)',ylabel='Historical event count')
    ax.legend(frameon=False);fig.savefig(dest/'season_bin_comparison.pdf',metadata={'CreationDate':None,'ModDate':None});fig.savefig(dest/'season_bin_comparison.png',dpi=300);plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--src',type=Path,default=ROOT/'outputs');p.add_argument('--dest',type=Path,default=ROOT/'outputs'/'figures');a=p.parse_args();a.dest.mkdir(parents=True,exist_ok=True)
    for name,title,scale in [('lookup_correct_1m','Corrected lookup severity',1),('unscaled_correct_1m','Corrected unscaled conditional Gamma severity',1000),('scaled_explicit_shape_1m','Scaled Gamma: illustrative shape 0.0691',1),('scaled_fixed_annual_variance_1m','Scaled Gamma: illustrative annual variance 17.29',1),('county_lookup_1m','Tarrant-only corrected lookup severity',1),('county_unscaled_1m','Tarrant-only corrected unscaled Gamma severity',1000),('county_scaled_shape_1m','Tarrant-only scaled Gamma: shape 0.0691',1)]:
        figure(a.src,a.dest,name,title,scale)
    season(a.src,a.dest)
