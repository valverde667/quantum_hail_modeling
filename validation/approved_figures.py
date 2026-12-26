"""Strict-county event-size and four-bin seasonal PMF figures."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reproduce import ROOT
def run(src,out):
    out.mkdir(parents=True,exist_ok=True)
    size=pd.read_csv(src/'size_pmf.csv');season=pd.read_csv(src/'season_pmf.csv')
    assert size['count'].sum()==season['count'].sum()==1246
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.grid':True,'grid.alpha':.17})
    fig,ax=plt.subplots(figsize=(8,3.4),layout='constrained')
    x=np.arange(len(size))
    ax.bar(x,size.pmf,color='#356b9a',width=.76);ax.set_xticks(x,[f'{v:g}' for v in size.hail_size_inches],rotation=45,ha='right')
    ax.set(xlabel='Observed hail diameter (in.)',ylabel='Empirical probability',title='Tarrant County hail-size PMF | 1,246 observations, 1980–2024')
    for suffix in ['pdf','png']:fig.savefig(out/f'county_hail_size_pmf.{suffix}',dpi=300,metadata={'CreationDate':None,'ModDate':None} if suffix=='pdf' else None)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,3.4),layout='constrained')
    ax.bar(season.bin,season.pmf,color='#356b9a',width=.76)
    for v in np.arange(4.5,48,4):ax.axvline(v,color='.7',lw=.5)
    ax.set_xticks(np.arange(1,49,4)+1.5,['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'])
    ax.set(xlabel='Calendar month (four submonth bins)',ylabel='Empirical probability',title='Tarrant County corrected seasonal PMF | 1,246 observations')
    for suffix in ['pdf','png']:fig.savefig(out/f'county_season_pmf.{suffix}',dpi=300,metadata={'CreationDate':None,'ModDate':None} if suffix=='pdf' else None)
    plt.close(fig)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--src',type=Path,default=ROOT/'validation/approved');p.add_argument('--out',type=Path,default=ROOT/'validation/approved/figures');args=p.parse_args();run(args.src,args.out)
