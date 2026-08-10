#!/usr/bin/env python3
"""One-at-a-time normalization-anchor sensitivity for the revised fuzzy benchmark."""
from __future__ import annotations
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[v]='1'
from pathlib import Path
import numpy as np
import pandas as pd
os.environ.setdefault('BENCHMARK_OUT','/mnt/data/final_benchmark_outputs')
import revised_benchmark_v2 as b

OUT=Path(os.environ['BENCHMARK_OUT']); OUT.mkdir(parents=True,exist_ok=True)
COMPONENTS={
    'Export':['economic_profit','service_shortage','environmental_emissions'],
    'Portfolio':['economic_return','diversification','risk_cvar'],
    'Dispatch':['economic_cost','service_shortage','environmental_emissions'],
}

def make_oat(domain,seed,alpha,regime,scales):
    s=np.asarray(scales,float); w=b.REGIMES[regime]
    if domain=='Export':
        d=b._export_data(seed,alpha); n=d['P']*d['M']
        pr=d['Uprofit']*s[0]; sr=d['DT']*s[1]; er=d['Uem']*s[2]
        H=np.eye(n)*(2*.045/d['DT']**2)
        c=w[0]*(-d['margin'].ravel())/pr+w[1]*(-np.ones(n))/sr+w[2]*d['em'].ravel()/er
        const=w[0]*d['Uprofit']/pr+w[1]*d['DT']/sr
        return b.QP(domain,seed,alpha,regime,H,c,const,None,None,d['A'],d['b'],d['lb'],d['ub'],d['x0'],{'anchor_scale':1.0})
    if domain=='Portfolio':
        d=b._portfolio_data(seed,alpha); N=d['N']; S=d['S']; n=d['n']; eta=d['eta']; beta=d['beta']
        rr=(d['rethi']-d['retlo'])*s[0]; dr=(d['divhi']-d['divlo'])*s[1]; cr=(d['cvhi']-d['cvlo'])*s[2]
        H=np.zeros((n,n)); H[np.arange(N),np.arange(N)]=2*w[1]/dr
        c=np.zeros(n); c[:N]=w[0]*(-d['mu'])/rr; c[eta]=w[2]/cr; c[N+1:]=w[2]/(cr*(1-beta)*S)
        const=-w[0]*d['retlo']/rr-w[1]*d['divlo']/dr-w[2]*d['cvlo']/cr
        return b.QP(domain,seed,alpha,regime,H,c,const,d['Aeq'],d['beq'],d['Aub'],d['bub'],d['lb'],d['ub'],d['x0'],{'anchor_scale':1.0})
    if domain=='Dispatch':
        d=b._dispatch_data(seed,alpha); G=d['G']; T=d['T']; n=d['n']
        costr=d['cost_cap']*s[0]; shr=d['shortage_target']*s[1]; emr=d['em_cap']*s[2]
        H=np.zeros((n,n)); c=np.zeros(n)
        for g in range(G):
            idx=np.arange(g*T,(g+1)*T)
            H[idx,idx]+=2*w[0]*d['qa'][g]/costr
            c[idx]+=w[0]*d['qb'][g]/costr-w[1]/shr+w[2]*d['em'][g]/emr
            for t in range(1,T):
                i,j=idx[t],idx[t-1]; v=2*.035/5000
                H[i,i]+=v; H[j,j]+=v; H[i,j]-=v; H[j,i]-=v
        const=w[1]*d['net'].sum()/shr
        return b.QP(domain,seed,alpha,regime,H,c,const,None,None,d['A'],d['b'],d['lb'],d['ub'],d['x0'],{'anchor_scale':1.0})
    raise KeyError(domain)

def main():
    main_df=pd.read_csv(OUT/'raw_runs.csv')
    baseline=main_df[(main_df.alpha==.5)&main_df.method.isin(['SLSQP','trust-constr'])].copy()
    baseline['anchor_component']='baseline'; baseline['perturbation']=0.0; baseline['anchor_multiplier']=1.0
    rows=baseline.to_dict('records')
    tasks=[]
    for domain,names in COMPONENTS.items():
        for j,name in enumerate(names):
            for mult in (.9,1.1):
                sc=np.ones(3); sc[j]=mult
                tasks.append((domain,name,j,mult,sc))
    total=len(tasks)*len(b.SEEDS)*len(b.REGIMES); done=0
    for domain,name,j,mult,sc in tasks:
        for seed in b.SEEDS:
            for regime in b.REGIMES:
                qp=make_oat(domain,seed,.5,regime,sc)
                xo,vo,so,to,io=b.solve_osqp(qp)
                for meth in ['SLSQP','trust-constr']:
                    r,t=b.scipy_solve(qp,meth)
                    rec=b.record(qp,meth,r.x,r.success,r.message,t,r.nit,vo)
                    rec.update(anchor_component=name,perturbation=mult-1,anchor_multiplier=mult)
                    rows.append(rec)
                done+=1
                print(f'OAT {done}/{total} {domain} {name} {mult} seed={seed} {regime}',flush=True)
    df=pd.DataFrame(rows); df.to_csv(OUT/'anchor_oat_raw.csv',index=False)
    summ=df.groupby(['domain','regime','anchor_component','anchor_multiplier','method']).agg(
        n=('reference_gap','size'),mean_gap=('reference_gap','mean'),median_gap=('reference_gap','median'),
        q90_gap=('reference_gap',lambda x:np.quantile(x,.9)),success_rate=('success','mean'),
        feasible_rate=('feasible','mean'),median_time_s=('time_s','median')).reset_index()
    summ.to_csv(OUT/'anchor_oat_summary.csv',index=False)
    leads=[]
    for keys,g in summ.groupby(['domain','regime','anchor_component','anchor_multiplier']):
        domain,regime,comp,mult=keys
        best=g.sort_values(['mean_gap','median_time_s']).iloc[0]
        sub=df[(df.domain==domain)&(df.regime==regime)&(df.anchor_component==comp)&(df.anchor_multiplier==mult)]
        piv=sub.pivot(index='seed',columns='method',values='reference_gap')
        leads.append({'domain':domain,'regime':regime,'anchor_component':comp,'anchor_multiplier':mult,
                      'leading_method':best.method,'leading_mean_gap':best.mean_gap,
                      'trust_constr_seed_win_rate':float((piv['trust-constr']<piv['SLSQP']).mean()),
                      'n_seed':len(piv)})
    lead=pd.DataFrame(leads); lead.to_csv(OUT/'anchor_oat_ranking.csv',index=False)
    base=lead[lead.anchor_component=='baseline'][['domain','regime','leading_method']].rename(columns={'leading_method':'baseline_leader'})
    pert=lead[lead.anchor_component!='baseline'].merge(base,on=['domain','regime'],how='left')
    pert['ranking_preserved']=pert.leading_method==pert.baseline_leader
    stability=pert.groupby('domain').agg(cells=('ranking_preserved','size'),preserved=('ranking_preserved','sum'),preservation_rate=('ranking_preserved','mean')).reset_index()
    stability.to_csv(OUT/'anchor_oat_stability.csv',index=False)
    print(stability.to_string(index=False),flush=True)

if __name__=='__main__': main()
