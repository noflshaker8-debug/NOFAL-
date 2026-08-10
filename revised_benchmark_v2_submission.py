#!/usr/bin/env python3
"""Scale-expanded fuzzy solver benchmark with independently validated convex-QP references.
Generates reproducible numerical instances and writes raw/summary CSVs and figures.
"""
from __future__ import annotations
import json, math, os, platform, sys, time, hashlib
# Enforce single-thread numerical kernels before importing NumPy/SciPy.
for _var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[_var] = '1'
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy import sparse
from scipy.optimize import minimize, LinearConstraint, Bounds, linprog
from scipy.stats import wilcoxon, kruskal, binomtest
import cvxpy as cp
import matplotlib.pyplot as plt

OUT = Path(os.environ.get('BENCHMARK_OUT', Path(__file__).resolve().parent / 'final_benchmark_outputs'))
OUT.mkdir(parents=True, exist_ok=True)
REGIMES = {
    'Economic': np.array([0.70,0.20,0.10]),
    'Balanced': np.array([0.40,0.30,0.30]),
    'GreenRisk': np.array([0.20,0.30,0.50]),
}
ALPHAS=(0.0,0.5,1.0)
SEEDS=tuple(range(1,31))
FEAS_TOL=1e-6

@dataclass
class QP:
    domain:str; seed:int; alpha:float; regime:str
    H:np.ndarray; c:np.ndarray; const:float
    Aeq:np.ndarray|None; beq:np.ndarray|None
    Aub:np.ndarray|None; bub:np.ndarray|None
    lb:np.ndarray; ub:np.ndarray; x0:np.ndarray
    meta:dict


def fuzzy(mode, rel, minw, rng, alpha):
    mode=np.asarray(mode,float)
    width=np.maximum(np.abs(mode)*rel,minw)
    z=rng.random(mode.shape)
    return mode+(1-alpha)*width*(2*z-1)


def scale_linear_rows(A, b):
    """Scale each linear-constraint row by max(|b_i|, ||a_i||_inf, 1)."""
    if A is None:
        return None, None
    A=np.asarray(A,float); b=np.asarray(b,float)
    if A.size==0:
        return A,b
    row_norm=np.max(np.abs(A),axis=1)
    scale=np.maximum.reduce([np.abs(b),row_norm,np.ones_like(b)])
    return A/scale[:,None], b/scale


def _export_data(seed,alpha,P=10,M=12):
    rng=np.random.default_rng(110000+seed)
    supply=100+30*rng.random(P)
    demand=70+35*rng.random(M); demand*=0.92*supply.sum()/demand.sum()
    price=105+45*rng.random(M); fx=.92+.16*rng.random(M)
    cost=28+28*rng.random((P,M)); em=.35+.65*rng.random((P,M))
    supply=fuzzy(supply*(1+rng.normal(0,.015,P)),.08,2,rng,alpha)
    demand=fuzzy(demand*(1+rng.normal(0,.02,M)),.10,2,rng,alpha)
    price=fuzzy(price*(1+rng.normal(0,.015,M)),.06,2,rng,alpha)
    fx=fuzzy(fx*(1+rng.normal(0,.01,M)),.04,.005,rng,alpha)
    cost=fuzzy(cost*(1+rng.normal(0,.02,(P,M))),.08,1,rng,alpha)
    em=fuzzy(em*(1+rng.normal(0,.02,(P,M))),.12,.02,rng,alpha)
    margin=price[None,:]*fx[None,:]-cost
    n=P*M; DT=demand.sum()
    Uprofit=sum(demand[j]*max(0.0,float(margin[:,j].max())) for j in range(M))
    Uem=sum(demand[j]*float(em[:,j].max()) for j in range(M))
    rows=[]; bs=[]
    for i in range(P):
        row=np.zeros(n); row[i*M:(i+1)*M]=1; rows.append(row); bs.append(supply[i])
    for j in range(M):
        row=np.zeros(n); row[np.arange(j,n,M)]=1; rows.append(row); bs.append(demand[j])
    avgcost=(cost*demand[None,:]/P).sum(); B=.88*avgcost
    rows.append(cost.ravel());bs.append(B)
    A=np.array(rows); b=np.array(bs)
    # Equivalent row scaling balances the solve and the independent feasibility audit.
    A,b=scale_linear_rows(A,b)
    lb=np.zeros(n); ub=np.full(n,np.inf)
    # fixed reference-free initialization: equal-weight linear surrogate, no quadratic penalty
    c0=(-margin.ravel()/Uprofit) - np.ones(n)/DT + em.ravel()/Uem
    lp=linprog(c0,A_ub=A,b_ub=b,bounds=(0,None),method='highs')
    
    if not lp.success:
        raise RuntimeError(f'HiGHS initialization failed: status={lp.status}, message={lp.message}')
    x0=lp.x
    return dict(P=P,M=M,supply=supply,demand=demand,margin=margin,cost=cost,em=em,DT=DT,Uprofit=Uprofit,Uem=Uem,A=A,b=b,lb=lb,ub=ub,x0=x0,B=B)


def make_export(seed,alpha,regime,anchor_scale=1.0):
    d=_export_data(seed,alpha); w=REGIMES[regime]; n=d['P']*d['M']
    # Data-derived fixed anchors: attainable-profit and emission envelopes; total shortage envelope.
    pr=d['Uprofit']*anchor_scale; sr=d['DT']*anchor_scale; er=d['Uem']*anchor_scale
    H=np.eye(n)*(2*0.045/d['DT']**2)
    c=w[0]*(-d['margin'].ravel())/pr + w[1]*(-np.ones(n))/sr + w[2]*d['em'].ravel()/er
    const=w[0]*d['Uprofit']/pr+w[1]*d['DT']/sr
    return QP('Export',seed,alpha,regime,H,c,const,None,None,d['A'],d['b'],d['lb'],d['ub'],d['x0'],{'P':d['P'],'M':d['M'],'n':n,'anchor_scale':anchor_scale})


def _portfolio_data(seed,alpha,N=50,S=40):
    rng=np.random.default_rng(220000+seed)
    means=.004+.016*np.linspace(0,1,N)+rng.normal(0,.001,N)
    load=rng.normal(0,.01,(N,3)); Y=means+rng.normal(0,1,(S,3))@load.T+rng.normal(0,.008,(S,N))
    Y=fuzzy(Y,.22,.0015,rng,alpha); mu=Y.mean(0); beta=.90; cap=.08
    n=N+1+S; eta=N
    Aeq=np.zeros((1,n));Aeq[0,:N]=1;beq=np.array([1.])
    Aub=np.zeros((S,n));Aub[:,:N]=-Y;Aub[:,eta]=-1;Aub[:,N+1:]=-np.eye(S);bub=np.zeros(S)
    Aeq,beq=scale_linear_rows(Aeq,beq); Aub,bub=scale_linear_rows(Aub,bub)
    lb=np.r_[np.zeros(N),-np.inf,np.zeros(S)];ub=np.r_[np.full(N,cap),np.inf,np.full(S,np.inf)]
    w0=np.full(N,1/N);eta0=float(np.quantile(-Y@w0,beta));x0=np.r_[w0,eta0,np.maximum(0,-Y@w0-eta0)]
    retlo=-float(mu.max()); rethi=-float(mu.min())
    divlo=1/N;k=int(1/cap);rem=1-k*cap;divhi=k*cap**2+rem**2
    losses=-Y;cvlo=float(losses.min());cvhi=float(losses.max())
    return locals()


def make_portfolio(seed,alpha,regime,anchor_scale=1.0):
    d=_portfolio_data(seed,alpha);w=REGIMES[regime];N=d['N'];S=d['S'];n=d['n'];eta=d['eta'];beta=d['beta']
    rr=(d['rethi']-d['retlo'])*anchor_scale;dr=(d['divhi']-d['divlo'])*anchor_scale;cr=(d['cvhi']-d['cvlo'])*anchor_scale
    H=np.zeros((n,n));H[np.arange(N),np.arange(N)]=2*w[1]/dr
    c=np.zeros(n);c[:N]=w[0]*(-d['mu'])/rr;c[eta]=w[2]/cr;c[N+1:]=w[2]/(cr*(1-beta)*S)
    const=-w[0]*d['retlo']/rr-w[1]*d['divlo']/dr-w[2]*d['cvlo']/cr
    return QP('Portfolio',seed,alpha,regime,H,c,const,d['Aeq'],d['beq'],d['Aub'],d['bub'],d['lb'],d['ub'],d['x0'],{'N':N,'S':S,'n':n,'anchor_scale':anchor_scale})


def _dispatch_data(seed,alpha,G=8,T=24):
    rng=np.random.default_rng(330000+seed);h=np.arange(T)
    demand=500+100*np.sin((h-7)/24*2*np.pi)+60*np.sin((h-17)/24*4*np.pi);demand=np.maximum(demand,380)
    renewable=80+120*np.maximum(0,np.sin((h-6)/24*np.pi))+30*rng.random(T)
    pmax=np.linspace(80,135,G)+rng.normal(0,3,G);qa=np.linspace(.012,.035,G);qb=np.linspace(10,24,G);em=np.linspace(.85,.25,G)
    demand=fuzzy(demand*(1+rng.normal(0,.018,T)),.08,3,rng,alpha)
    renewable=fuzzy(renewable*(1+rng.normal(0,.035,T)),.20,3,rng,alpha)
    qa=fuzzy(qa,.10,.001,rng,alpha);qb=fuzzy(qb,.10,.5,rng,alpha);em=fuzzy(em,.12,.02,rng,alpha)
    net=np.maximum(demand-renewable,0);n=G*T
    Aupper=np.zeros((T,n))
    for t in range(T):Aupper[t,[g*T+t for g in range(G)]]=1
    # A 90% service floor makes the unmet-energy anchor a physical feasible-range bound:
    # 0 <= unmet_t <= 0.10*net_t for every period.
    service_floor=.90
    A=np.vstack([Aupper,-Aupper]); b=np.r_[net,-service_floor*net]
    A,b=scale_linear_rows(A,b)
    lb=np.zeros(n);ub=np.repeat(pmax,T)
    # deterministic equal-weight linear surrogate initialization
    cost_cap=T*np.sum(qa*pmax**2+qb*pmax);em_cap=T*np.sum(em*pmax);shortage_target=(1-service_floor)*net.sum()
    c0=np.zeros(n)
    for g in range(G):
        idx=np.arange(g*T,(g+1)*T);c0[idx]=qb[g]/cost_cap-1/shortage_target+em[g]/em_cap
    lp=linprog(c0,A_ub=A,b_ub=b,bounds=list(zip(lb,ub)),method='highs')
    
    if not lp.success:
        raise RuntimeError(f'HiGHS initialization failed: status={lp.status}, message={lp.message}')
    x0=lp.x
    return locals()


def make_dispatch(seed,alpha,regime,anchor_scale=1.0):
    d=_dispatch_data(seed,alpha);w=REGIMES[regime];G=d['G'];T=d['T'];n=d['n']
    costr=d['cost_cap']*anchor_scale;emr=d['em_cap']*anchor_scale;shr=d['shortage_target']*anchor_scale
    H=np.zeros((n,n));c=np.zeros(n)
    for g in range(G):
        idx=np.arange(g*T,(g+1)*T)
        H[idx,idx]+=2*w[0]*d['qa'][g]/costr
        c[idx]+=w[0]*d['qb'][g]/costr-w[1]/shr+w[2]*d['em'][g]/emr
        for t in range(1,T):
            i,j=idx[t],idx[t-1];v=2*0.035/5000
            H[i,i]+=v;H[j,j]+=v;H[i,j]-=v;H[j,i]-=v
    const=w[1]*d['net'].sum()/shr
    return QP('Dispatch',seed,alpha,regime,H,c,const,None,None,d['A'],d['b'],d['lb'],d['ub'],d['x0'],{'G':G,'T':T,'n':n,'anchor_scale':anchor_scale})

MAKERS={'Export':make_export,'Portfolio':make_portfolio,'Dispatch':make_dispatch}


def objective(qp,x):return float(.5*x@(qp.H@x)+qp.c@x+qp.const)
def violation(qp,x):
    """Maximum scaled feasibility residual; linear rows are pre-scaled in each QP."""
    vals=[0.0]
    if qp.Aeq is not None:
        vals.append(float(np.max(np.abs(qp.Aeq@x-qp.beq))))
    if qp.Aub is not None:
        vals.append(float(np.max(np.maximum(qp.Aub@x-qp.bub,0))))
    finite_lb=np.isfinite(qp.lb)
    if finite_lb.any():
        den=np.maximum(1.0,np.abs(qp.lb[finite_lb]))
        vals.append(float(np.max(np.maximum(qp.lb[finite_lb]-x[finite_lb],0)/den)))
    finite_ub=np.isfinite(qp.ub)
    if finite_ub.any():
        den=np.maximum(1.0,np.abs(qp.ub[finite_ub]))
        vals.append(float(np.max(np.maximum(x[finite_ub]-qp.ub[finite_ub],0)/den)))
    return max(vals)


def solve_osqp(qp):
    x=cp.Variable(len(qp.c))
    H=(qp.H+qp.H.T)/2
    obj=.5*cp.quad_form(x,cp.psd_wrap(H))+qp.c@x+qp.const
    cons=[]
    if qp.Aeq is not None:cons.append(qp.Aeq@x==qp.beq)
    if qp.Aub is not None:cons.append(qp.Aub@x<=qp.bub)
    finite_lb=np.isfinite(qp.lb);finite_ub=np.isfinite(qp.ub)
    if finite_lb.any():cons.append(x[finite_lb]>=qp.lb[finite_lb])
    if finite_ub.any():cons.append(x[finite_ub]<=qp.ub[finite_ub])
    prob=cp.Problem(cp.Minimize(obj),cons)
    t=time.perf_counter();val=prob.solve(solver='OSQP',eps_abs=1e-9,eps_rel=1e-9,max_iter=200000,polishing=True,verbose=False,warm_start=False);elapsed=time.perf_counter()-t
    if x.value is None:raise RuntimeError(f'OSQP failed: {prob.status}')
    return np.asarray(x.value).ravel(),float(val),prob.status,elapsed,getattr(prob.solver_stats,'num_iters',np.nan)


def scipy_solve(qp,method,x0=None,maxiter=120):
    x0=qp.x0.copy() if x0 is None else np.asarray(x0).copy(); Hs=sparse.csc_matrix(qp.H)
    constraints=[]
    if method=='trust-constr':
        if qp.Aeq is not None:constraints.append(LinearConstraint(sparse.csr_matrix(qp.Aeq),qp.beq,qp.beq))
        if qp.Aub is not None:constraints.append(LinearConstraint(sparse.csr_matrix(qp.Aub),-np.inf,qp.bub))
        fun=lambda x:.5*x@(Hs@x)+qp.c@x+qp.const;jac=lambda x:Hs@x+qp.c
        opts={'gtol':1e-7,'xtol':1e-8,'barrier_tol':1e-8,'maxiter':maxiter,'verbose':0,'sparse_jacobian':True}
        t=time.perf_counter();r=minimize(fun,x0,jac=jac,hess=lambda x:Hs,method=method,bounds=Bounds(qp.lb,qp.ub),constraints=constraints,options=opts);elapsed=time.perf_counter()-t
    else:
        if qp.Aeq is not None:constraints.append(LinearConstraint(qp.Aeq,qp.beq,qp.beq))
        if qp.Aub is not None:constraints.append(LinearConstraint(qp.Aub,-np.inf,qp.bub))
        fun=lambda x:.5*x@(qp.H@x)+qp.c@x+qp.const;jac=lambda x:qp.H@x+qp.c
        opts={'ftol':1e-8,'maxiter':maxiter,'disp':False}
        t=time.perf_counter();r=minimize(fun,x0,jac=jac,method=method,bounds=Bounds(qp.lb,qp.ub),constraints=constraints,options=opts);elapsed=time.perf_counter()-t
    return r,elapsed


def rb_effect(diff):
    d=np.asarray(diff);d=d[d!=0]
    if len(d)==0:return 0.0
    ranks=pd.Series(np.abs(d)).rank(method='average').to_numpy();pos=ranks[d>0].sum();neg=ranks[d<0].sum();return float((pos-neg)/(pos+neg))

def hodges_lehmann(diff):
    d=np.asarray(diff,float);walsh=(d[:,None]+d[None,:])/2;return float(np.median(walsh[np.triu_indices(len(d))]))

def holm(pvals):
    m=len(pvals);order=np.argsort(pvals);adj=np.empty(m);running=0
    for rank,idx in enumerate(order):running=max(running,(m-rank)*pvals[idx]);adj[idx]=min(1,running)
    return adj


def run_main():
    rows=[]
    total=3*len(SEEDS)*len(ALPHAS)*len(REGIMES);done=0
    for domain,maker in MAKERS.items():
      for seed in SEEDS:
       for alpha in ALPHAS:
        for regime in REGIMES:
          qp=maker(seed,alpha,regime)
          xo,vo,so,to,io=solve_osqp(qp)
          ref=vo
          rows.append(record(qp,'OSQP',xo,True,so,to,io,ref))
          rs,ts=scipy_solve(qp,'SLSQP');rows.append(record(qp,'SLSQP',rs.x,rs.success,rs.message,ts,rs.nit,ref))
          rt,tt=scipy_solve(qp,'trust-constr');rows.append(record(qp,'trust-constr',rt.x,rt.success,rt.message,tt,rt.nit,ref))
          # sequential polishing, excluded from independent-solver ranking
          rh,th=scipy_solve(qp,'trust-constr',x0=rs.x,maxiter=120);rows.append(record(qp,'Hybrid-polish',rh.x,rh.success,rh.message,ts+th,rs.nit+rh.nit,ref,extra={'polish_only_time':th}))
          done+=1
          print(f'{done}/{total} {domain} seed={seed} alpha={alpha} {regime}',flush=True)
    df=pd.DataFrame(rows);df.to_csv(OUT/'raw_runs.csv',index=False)
    return df

def record(qp,method,x,success,status,elapsed,nit,ref,extra=None):
    obj=objective(qp,x);viol=violation(qp,x);gap=max(0.0,(obj-ref)/(1+abs(ref)))
    r={'domain':qp.domain,'seed':qp.seed,'alpha':qp.alpha,'regime':qp.regime,'method':method,'nvar':len(qp.c),'success':bool(success),'status':str(status),'feasible':viol<=FEAS_TOL,'violation':viol,'objective':obj,'reference':ref,'reference_gap':gap,'iterations':nit,'time_s':elapsed,'anchor_scale':qp.meta['anchor_scale']}
    if extra:r.update(extra)
    return r


def summaries(df):
    main=df[df.method!='OSQP'].copy()
    # Descriptive totals across all matched instances plus cluster-robust uncertainty across seed families.
    base=main.groupby(['domain','method']).agg(
        n=('reference_gap','size'),success_rate=('success','mean'),feasible_rate=('feasible','mean'),
        mean_gap=('reference_gap','mean'),median_gap=('reference_gap','median'),
        q90_gap=('reference_gap',lambda x:np.quantile(x,.9)),median_iter=('iterations','median'),
        median_time=('time_s','median'),max_violation=('violation','max')).reset_index()
    seedmeans=main.groupby(['domain','method','seed'],as_index=False).agg(seed_mean_gap=('reference_gap','mean'))
    se=seedmeans.groupby(['domain','method']).seed_mean_gap.agg(cluster_se=lambda x:x.std(ddof=1)/np.sqrt(len(x))).reset_index()
    summ=base.merge(se,on=['domain','method'],how='left')
    summ.to_csv(OUT/'summary_domain_method.csv',index=False)
    strata=main.groupby(['domain','regime','method']).agg(
        n=('reference_gap','size'),mean_gap=('reference_gap','mean'),median_gap=('reference_gap','median'),
        median_time=('time_s','median'),success_rate=('success','mean')).reset_index()
    strata.to_csv(OUT/'summary_regime_method.csv',index=False)
    ref=df[df.method=='OSQP'].groupby('domain').agg(
        n=('objective','size'),optimal_rate=('success','mean'),feasible_rate=('feasible','mean'),
        median_time=('time_s','median'),max_violation=('violation','max')).reset_index()
    ref.to_csv(OUT/'reference_summary.csv',index=False)
    # Inferential unit = independent seed family. Alpha and preference strata are averaged within seed.
    stats=[]
    for domain in MAKERS:
      pvt=df[(df.domain==domain)&(df.method.isin(['SLSQP','trust-constr']))].pivot(
          index=['seed','alpha','regime'],columns='method',values='reference_gap').dropna().reset_index()
      pvt['diff']=pvt['SLSQP']-pvt['trust-constr']
      diff=pvt.groupby('seed')['diff'].mean().to_numpy()
      try:W,p=wilcoxon(diff,zero_method='pratt',alternative='two-sided',method='exact',correction=False)
      except ValueError:W,p=0,1
      stats.append({'domain':domain,'comparison':'SLSQP - trust-constr','n_seed':len(diff),
          'wilcoxon_W':W,'p':p,'mean_seed_diff':diff.mean(),'median_seed_diff':np.median(diff),
          'HL':hodges_lehmann(diff),'rank_biserial':rb_effect(diff)})
    adj=holm([s['p'] for s in stats])
    for st,a in zip(stats,adj):st['holm_p']=a
    pd.DataFrame(stats).to_csv(OUT/'paired_effects.csv',index=False)
    # Solver-by-regime heterogeneity: Friedman test on seed-level mean paired differences.
    from scipy.stats import friedmanchisquare
    ints=[]
    for domain in MAKERS:
      pvt=df[(df.domain==domain)&(df.method.isin(['SLSQP','trust-constr']))].pivot(
          index=['seed','alpha','regime'],columns='method',values='reference_gap').dropna().reset_index()
      pvt['diff']=pvt['SLSQP']-pvt['trust-constr']
      sr=pvt.groupby(['seed','regime'])['diff'].mean().unstack('regime')
      groups=[sr[r].to_numpy() for r in REGIMES]
      chi,p=friedmanchisquare(*groups);k=len(groups);n=len(sr);W=chi/(n*(k-1))
      ints.append({'domain':domain,'friedman_chi2':chi,'p_interaction':p,'kendall_W':W,
          'mean_diff_economic':groups[0].mean(),'mean_diff_balanced':groups[1].mean(),
          'mean_diff_greenrisk':groups[2].mean()})
    pd.DataFrame(ints).to_csv(OUT/'solver_regime_interaction.csv',index=False)
    return summ

def anchor_sensitivity_representative_legacy():
    rows=[]
    for domain,maker in MAKERS.items():
      for regime in REGIMES:
       for scale in (.9,1.0,1.1):
        qp=maker(1,.5,regime,anchor_scale=scale);xo,vo,so,to,io=solve_osqp(qp)
        for meth in ['SLSQP','trust-constr']:
          r,t=scipy_solve(qp,meth);rows.append(record(qp,meth,r.x,r.success,r.message,t,r.nit,vo))
    df=pd.DataFrame(rows);df.to_csv(OUT/'anchor_sensitivity_raw.csv',index=False)
    ranks=[]
    for (domain,regime,scale),g in df.groupby(['domain','regime','anchor_scale']):
      best=g.sort_values(['reference_gap','time_s']).iloc[0]
      ranks.append({'domain':domain,'regime':regime,'anchor_scale':scale,'best_method':best.method,'best_gap':best.reference_gap})
    pd.DataFrame(ranks).to_csv(OUT/'anchor_sensitivity_ranking.csv',index=False)


def sign_test_detectable(n,alpha=.05,target=.8):
    from scipy.stats import binom
    # exact two-sided rejection threshold under p=.5
    ks=np.arange(n+1);tail=np.array([2*min(binom.cdf(k,n,.5),binom.sf(k-1,n,.5)) for k in ks]);rej=tail<=alpha
    for p in np.linspace(.5,.95,451):
      power=binom.pmf(ks,n,p)[rej].sum()
      if power>=target:return p,power
    return np.nan,np.nan

def write_power():
    rows=[]
    for n in [30,270]:
      p,powr=sign_test_detectable(n);rows.append({'matched_n':n,'detectable_win_probability_80pct_power':p,'achieved_power':powr})
    pd.DataFrame(rows).to_csv(OUT/'design_sensitivity.csv',index=False)


def performance_profiles(df):
    d=df[df.method.isin(['SLSQP','trust-constr'])].copy();threshold=1e-5
    key=['domain','seed','alpha','regime'];d['qualifies']=(d.reference_gap<=threshold)&d.feasible
    ratios=[]
    for _,g in d.groupby(key):
      q=g[g.qualifies]
      mint=q.time_s.min() if len(q) else np.nan
      for _,r in g.iterrows():
        ratios.append({'method':r.method,'ratio':r.time_s/mint if r.qualifies and np.isfinite(mint) else np.inf})
    rr=pd.DataFrame(ratios);taus=np.linspace(1,10,91)
    prof=[]
    plt.figure(figsize=(6.4,4.2))
    for meth in ['SLSQP','trust-constr']:
      vals=rr.loc[rr.method==meth,'ratio'].to_numpy();y=np.array([(vals<=t).mean() for t in taus]);prof.extend({'method':meth,'tau':t,'fraction':v} for t,v in zip(taus,y));plt.step(taus,y,where='post',label=meth)
    plt.xlabel('Performance ratio $\\tau$');plt.ylabel('Fraction meeting independent-reference gap $\\leq10^{-5}$');plt.ylim(0,1.02);plt.xlim(1,10);plt.legend();plt.tight_layout();plt.savefig(OUT/'performance_profile.png',dpi=220);plt.close()
    pd.DataFrame(prof).to_csv(OUT/'performance_profile.csv',index=False)
    # gap distribution figure
    plt.figure(figsize=(6.4,4.2))
    data=[];labels=[]
    for domain in MAKERS:
      for meth in ['SLSQP','trust-constr','Hybrid-polish']:
        vals=df[(df.domain==domain)&(df.method==meth)].reference_gap.to_numpy()+1e-14;data.append(vals);labels.append(domain+'\n'+meth)
    plt.boxplot(data,labels=labels,showfliers=False);plt.yscale('log');plt.ylabel('Independent-reference gap');plt.xticks(rotation=45,ha='right');plt.tight_layout();plt.savefig(OUT/'gap_boxplot.png',dpi=220);plt.close()


def manifest():
    meta={'python':sys.version,'platform':platform.platform(),'scipy':scipy.__version__,'numpy':np.__version__,'pandas':pd.__version__,'cvxpy':cp.__version__,'seeds':SEEDS,'alphas':ALPHAS,'regimes':{k:v.tolist() for k,v in REGIMES.items()},'feas_tol':FEAS_TOL}
    (OUT/'environment.json').write_text(json.dumps(meta,indent=2))
    hashes={}
    for p in sorted(OUT.iterdir()):
      if p.is_file():hashes[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
    (OUT/'sha256_manifest.json').write_text(json.dumps(hashes,indent=2))



def _cvxpy_problem(qp):
    x=cp.Variable(len(qp.c))
    H=(qp.H+qp.H.T)/2
    obj=.5*cp.quad_form(x,cp.psd_wrap(H))+qp.c@x+qp.const
    cons=[]
    if qp.Aeq is not None:cons.append(qp.Aeq@x==qp.beq)
    if qp.Aub is not None:cons.append(qp.Aub@x<=qp.bub)
    finite_lb=np.isfinite(qp.lb);finite_ub=np.isfinite(qp.ub)
    if finite_lb.any():cons.append(x[finite_lb]>=qp.lb[finite_lb])
    if finite_ub.any():cons.append(x[finite_ub]<=qp.ub[finite_ub])
    return x,cp.Problem(cp.Minimize(obj),cons)


def solve_reference_pair(qp):
    """OSQP reference plus an independently canonicalized CLARABEL cross-check."""
    x,prob=_cvxpy_problem(qp)
    t=time.perf_counter()
    val_osqp=prob.solve(solver='OSQP',eps_abs=1e-9,eps_rel=1e-9,max_iter=200000,
                        polishing=True,verbose=False,warm_start=False)
    elapsed_osqp=time.perf_counter()-t
    if x.value is None:raise RuntimeError(f'OSQP failed: {prob.status}')
    xo=np.asarray(x.value).ravel().copy(); status_o=str(prob.status)
    stats_o=prob.solver_stats
    info=getattr(getattr(stats_o,'extra_stats',None),'info',None)
    diag={
        'osqp_status':status_o,
        'osqp_iterations':getattr(stats_o,'num_iters',np.nan),
        'osqp_time_s':elapsed_osqp,
        'osqp_prim_res':getattr(info,'prim_res',np.nan),
        'osqp_dual_res':getattr(info,'dual_res',np.nan),
        'osqp_duality_gap':getattr(info,'duality_gap',np.nan),
        'osqp_rel_kkt_error':getattr(info,'rel_kkt_error',np.nan),
        'osqp_polish_status':getattr(info,'status_polish',np.nan),
    }
    t=time.perf_counter()
    val_cl=prob.solve(solver='CLARABEL',verbose=False,warm_start=False,
                      tol_gap_abs=1e-9,tol_gap_rel=1e-9,tol_feas=1e-9,max_iter=500)
    elapsed_cl=time.perf_counter()-t
    if x.value is None:raise RuntimeError(f'CLARABEL failed: {prob.status}')
    xc=np.asarray(x.value).ravel().copy(); status_c=str(prob.status)
    diag.update({
        'clarabel_status':status_c,
        'clarabel_time_s':elapsed_cl,
        'clarabel_iterations':getattr(prob.solver_stats,'num_iters',np.nan),
        'osqp_objective':float(val_osqp),
        'clarabel_objective':float(val_cl),
        'objective_abs_difference':abs(float(val_osqp)-float(val_cl)),
        'objective_scaled_difference':abs(float(val_osqp)-float(val_cl))/(1+abs(float(val_osqp))),
        'osqp_feasible':violation(qp,xo)<=FEAS_TOL,
        'clarabel_feasible':violation(qp,xc)<=FEAS_TOL,
        'osqp_violation':violation(qp,xo),
        'clarabel_violation':violation(qp,xc),
    })
    return xo,float(val_osqp),status_o,elapsed_osqp,getattr(stats_o,'num_iters',np.nan),diag,xc


def _save_solution(store,index_rows,qp,method,x):
    key=f'{qp.domain}__{method}'.replace('-','_').replace('>','to')
    store.setdefault(key,[]).append(np.asarray(x,dtype=float))
    index_rows.append({'domain':qp.domain,'seed':qp.seed,'alpha':qp.alpha,'regime':qp.regime,
                       'method':method,'array_file':f'solutions/{key}.npz','row_index':len(store[key])-1,
                       'nvar':len(x)})


def run_main_v2():
    rows=[]; refs=[]; sol_store={}; sol_index=[]
    total=3*len(SEEDS)*len(ALPHAS)*len(REGIMES);done=0
    for domain,maker in MAKERS.items():
      for seed in SEEDS:
       for alpha in ALPHAS:
        for regime in REGIMES:
          qp=maker(seed,alpha,regime)
          xo,vo,so,to,io,diag,xc=solve_reference_pair(qp)
          ref=vo
          refs.append({'domain':domain,'seed':seed,'alpha':alpha,'regime':regime,**diag})
          rows.append(record(qp,'OSQP',xo,so=='optimal',so,to,io,ref));_save_solution(sol_store,sol_index,qp,'OSQP',xo)
          rs,ts=scipy_solve(qp,'SLSQP');rows.append(record(qp,'SLSQP',rs.x,rs.success,rs.message,ts,rs.nit,ref));_save_solution(sol_store,sol_index,qp,'SLSQP',rs.x)
          rt,tt=scipy_solve(qp,'trust-constr');rows.append(record(qp,'trust-constr',rt.x,rt.success,rt.message,tt,rt.nit,ref));_save_solution(sol_store,sol_index,qp,'trust-constr',rt.x)
          rh,th=scipy_solve(qp,'trust-constr',x0=rs.x,maxiter=120)
          rows.append(record(qp,'Hybrid-polish',rh.x,rh.success,rh.message,ts+th,rs.nit+rh.nit,ref,extra={'polish_only_time':th}));_save_solution(sol_store,sol_index,qp,'Hybrid-polish',rh.x)
          done+=1
          print(f'MAIN {done}/{total} {domain} seed={seed} alpha={alpha} {regime}',flush=True)
    df=pd.DataFrame(rows);df.to_csv(OUT/'raw_runs.csv',index=False)
    pd.DataFrame(refs).to_csv(OUT/'reference_crosscheck.csv',index=False)
    sol_dir=OUT/'solutions';sol_dir.mkdir(exist_ok=True)
    for key,arrs in sol_store.items():np.savez_compressed(sol_dir/f'{key}.npz',x=np.vstack(arrs))
    pd.DataFrame(sol_index).to_csv(OUT/'solution_index.csv',index=False)
    return df


def anchor_sensitivity_full(main_df):
    """Global +/-10% scaling of all predeclared component ranges across 30 seeds."""
    rows=[]
    baseline=main_df[(main_df.alpha==.5)&(main_df.method.isin(['SLSQP','trust-constr']))].copy()
    rows.extend(baseline.to_dict('records'))
    total=len(MAKERS)*len(SEEDS)*len(REGIMES)*2;done=0
    for scale in (.9,1.1):
      for domain,maker in MAKERS.items():
       for seed in SEEDS:
        for regime in REGIMES:
          qp=maker(seed,.5,regime,anchor_scale=scale)
          xo,vo,so,to,io=solve_osqp(qp)
          for meth in ['SLSQP','trust-constr']:
            r,t=scipy_solve(qp,meth);rows.append(record(qp,meth,r.x,r.success,r.message,t,r.nit,vo))
          done+=1;print(f'ANCHOR {done}/{total} scale={scale} {domain} seed={seed} {regime}',flush=True)
    df=pd.DataFrame(rows)
    # baseline records already contain anchor_scale=1.0
    df.to_csv(OUT/'anchor_sensitivity_raw.csv',index=False)
    sm=df.groupby(['domain','regime','anchor_scale','method']).agg(
        n=('reference_gap','size'),mean_gap=('reference_gap','mean'),median_gap=('reference_gap','median'),
        success_rate=('success','mean'),feasible_rate=('feasible','mean'),median_time=('time_s','median')).reset_index()
    leads=[]
    for keys,g in sm.groupby(['domain','regime','anchor_scale']):
        best=g.sort_values(['mean_gap','median_time']).iloc[0]
        domain,regime,scale=keys
        piv=df[(df.domain==domain)&(df.regime==regime)&(df.anchor_scale==scale)].pivot(index='seed',columns='method',values='reference_gap')
        trust_win=float((piv['trust-constr']<piv['SLSQP']).mean())
        leads.append({'domain':domain,'regime':regime,'anchor_scale':scale,'leading_method':best.method,
                      'leading_mean_gap':best.mean_gap,'trust_constr_seed_win_rate':trust_win,'n_seed':len(piv)})
    pd.DataFrame(leads).to_csv(OUT/'anchor_sensitivity_ranking.csv',index=False)
    sm.to_csv(OUT/'anchor_sensitivity_summary.csv',index=False)


def _portfolio_data_sized(seed,alpha,N,S):
    rng=np.random.default_rng(220000+seed)
    means=.004+.016*np.linspace(0,1,N)+rng.normal(0,.001,N)
    load=rng.normal(0,.01,(N,3));Y=means+rng.normal(0,1,(S,3))@load.T+rng.normal(0,.008,(S,N))
    Y=fuzzy(Y,.22,.0015,rng,alpha);mu=Y.mean(0);beta=.90;cap=max(.08,2/N)
    n=N+1+S;eta=N
    Aeq=np.zeros((1,n));Aeq[0,:N]=1;beq=np.array([1.])
    Aub=np.zeros((S,n));Aub[:,:N]=-Y;Aub[:,eta]=-1;Aub[:,N+1:]=-np.eye(S);bub=np.zeros(S)
    Aeq,beq=scale_linear_rows(Aeq,beq); Aub,bub=scale_linear_rows(Aub,bub)
    lb=np.r_[np.zeros(N),-np.inf,np.zeros(S)];ub=np.r_[np.full(N,cap),np.inf,np.full(S,np.inf)]
    w0=np.full(N,1/N);eta0=float(np.quantile(-Y@w0,beta));x0=np.r_[w0,eta0,np.maximum(0,-Y@w0-eta0)]
    retlo=-float(mu.max());rethi=-float(mu.min());divlo=1/N
    k=int(1/cap);rem=max(0.0,1-k*cap);divhi=k*cap**2+rem**2
    losses=-Y;cvlo=float(losses.min());cvhi=float(losses.max())
    return locals()


def make_portfolio_sized(seed,alpha,regime,N,S):
    d=_portfolio_data_sized(seed,alpha,N,S);w=REGIMES[regime];n=d['n'];eta=d['eta'];beta=d['beta']
    rr=d['rethi']-d['retlo'];dr=d['divhi']-d['divlo'];cr=d['cvhi']-d['cvlo']
    H=np.zeros((n,n));H[np.arange(N),np.arange(N)]=2*w[1]/dr
    c=np.zeros(n);c[:N]=w[0]*(-d['mu'])/rr;c[eta]=w[2]/cr;c[N+1:]=w[2]/(cr*(1-beta)*S)
    const=-w[0]*d['retlo']/rr-w[1]*d['divlo']/dr-w[2]*d['cvlo']/cr
    return QP('Portfolio',seed,alpha,regime,H,c,const,d['Aeq'],d['beq'],d['Aub'],d['bub'],d['lb'],d['ub'],d['x0'],{'N':N,'S':S,'n':n,'anchor_scale':1.0})


def make_export_sized(seed,alpha,regime,P,M):
    d=_export_data(seed,alpha,P=P,M=M);w=REGIMES[regime];n=P*M
    H=np.eye(n)*(2*.045/d['DT']**2)
    c=w[0]*(-d['margin'].ravel())/d['Uprofit']+w[1]*(-np.ones(n))/d['DT']+w[2]*d['em'].ravel()/d['Uem']
    const=w[0]+w[1]
    return QP('Export',seed,alpha,regime,H,c,const,None,None,d['A'],d['b'],d['lb'],d['ub'],d['x0'],{'P':P,'M':M,'n':n,'anchor_scale':1.0})


def _dispatch_data_sized(seed,alpha,G,T):
    rng=np.random.default_rng(330000+seed);h=np.arange(T);phase=h/max(T,1)
    pmax=np.linspace(80,135,G)+rng.normal(0,3,G);qa=np.linspace(.012,.035,G);qb=np.linspace(10,24,G);em=np.linspace(.85,.25,G)
    capacity=pmax.sum()
    demand=0.72*capacity+0.08*capacity*np.sin((phase-7/24)*2*np.pi)+0.04*capacity*np.sin((phase-17/24)*4*np.pi)
    renewable=0.08*capacity+0.10*capacity*np.maximum(0,np.sin((phase-6/24)*np.pi))+0.02*capacity*rng.random(T)
    demand=fuzzy(demand*(1+rng.normal(0,.018,T)),.08,3,rng,alpha)
    renewable=fuzzy(renewable*(1+rng.normal(0,.035,T)),.20,3,rng,alpha)
    qa=fuzzy(qa,.10,.001,rng,alpha);qb=fuzzy(qb,.10,.5,rng,alpha);em=fuzzy(em,.12,.02,rng,alpha)
    net=np.maximum(demand-renewable,0);n=G*T
    Aupper=np.zeros((T,n))
    for t in range(T):Aupper[t,[g*T+t for g in range(G)]]=1
    service_floor=.90;A=np.vstack([Aupper,-Aupper]);b=np.r_[net,-service_floor*net]
    A,b=scale_linear_rows(A,b)
    lb=np.zeros(n);ub=np.repeat(pmax,T)
    cost_cap=T*np.sum(qa*pmax**2+qb*pmax);em_cap=T*np.sum(em*pmax);shortage_target=(1-service_floor)*net.sum()
    c0=np.zeros(n)
    for g in range(G):
        idx=np.arange(g*T,(g+1)*T);c0[idx]=qb[g]/cost_cap-1/shortage_target+em[g]/em_cap
    lp=linprog(c0,A_ub=A,b_ub=b,bounds=list(zip(lb,ub)),method='highs');
    if not lp.success:
        raise RuntimeError(f'HiGHS initialization failed: status={lp.status}, message={lp.message}')
    x0=lp.x
    return locals()


def make_dispatch_sized(seed,alpha,regime,G,T):
    d=_dispatch_data_sized(seed,alpha,G,T);w=REGIMES[regime];n=d['n']
    H=np.zeros((n,n));c=np.zeros(n)
    for g in range(G):
        idx=np.arange(g*T,(g+1)*T);H[idx,idx]+=2*w[0]*d['qa'][g]/d['cost_cap']
        c[idx]+=w[0]*d['qb'][g]/d['cost_cap']-w[1]/d['shortage_target']+w[2]*d['em'][g]/d['em_cap']
        for t in range(1,T):
            i,j=idx[t],idx[t-1];v=2*.035/5000;H[i,i]+=v;H[j,j]+=v;H[i,j]-=v;H[j,i]-=v
    const=w[1]*d['net'].sum()/d['shortage_target']
    return QP('Dispatch',seed,alpha,regime,H,c,const,None,None,d['A'],d['b'],d['lb'],d['ub'],d['x0'],{'G':G,'T':T,'n':n,'anchor_scale':1.0})


def size_scaling_analysis():
    configs={
      'Export':[('Small','2x3',lambda seed:make_export_sized(seed,.5,'Balanced',2,3)),('Medium','5x6',lambda seed:make_export_sized(seed,.5,'Balanced',5,6)),('Large','10x12',lambda seed:make_export_sized(seed,.5,'Balanced',10,12))],
      'Portfolio':[('Small','5x12',lambda seed:make_portfolio_sized(seed,.5,'Balanced',5,12)),('Medium','20x25',lambda seed:make_portfolio_sized(seed,.5,'Balanced',20,25)),('Large','50x40',lambda seed:make_portfolio_sized(seed,.5,'Balanced',50,40))],
      'Dispatch':[('Small','3x4',lambda seed:make_dispatch_sized(seed,.5,'Balanced',3,4)),('Medium','5x12',lambda seed:make_dispatch_sized(seed,.5,'Balanced',5,12)),('Large','8x24',lambda seed:make_dispatch_sized(seed,.5,'Balanced',8,24))],
    }
    rows=[];refs=[];total=9*len(SEEDS);done=0
    for domain,items in configs.items():
      for level,label,maker in items:
       for seed in SEEDS:
        qp=maker(seed);xo,vo,so,to,io,diag,xc=solve_reference_pair(qp)
        refs.append({'domain':domain,'size_level':level,'size_label':label,'seed':seed,'nvar':len(qp.c),**diag})
        rows.append({**record(qp,'OSQP',xo,so=='optimal',so,to,io,vo),'size_level':level,'size_label':label})
        for meth in ['SLSQP','trust-constr']:
          r,t=scipy_solve(qp,meth);rows.append({**record(qp,meth,r.x,r.success,r.message,t,r.nit,vo),'size_level':level,'size_label':label})
        done+=1;print(f'SIZE {done}/{total} {domain} {level} seed={seed}',flush=True)
    df=pd.DataFrame(rows);df.to_csv(OUT/'size_scaling_raw.csv',index=False)
    pd.DataFrame(refs).to_csv(OUT/'size_reference_crosscheck.csv',index=False)
    ranked=df[df.method!='OSQP']
    sm=ranked.groupby(['domain','size_level','size_label','nvar','method']).agg(
        n=('reference_gap','size'),mean_gap=('reference_gap','mean'),median_gap=('reference_gap','median'),
        q90_gap=('reference_gap',lambda x:np.quantile(x,.9)),success_rate=('success','mean'),feasible_rate=('feasible','mean'),
        median_time=('time_s','median'),median_iterations=('iterations','median')).reset_index()
    order={'Small':0,'Medium':1,'Large':2};sm['_order']=sm.size_level.map(order);sm=sm.sort_values(['domain','_order','method']).drop(columns='_order')
    sm.to_csv(OUT/'size_scaling_summary.csv',index=False)
    effects=[]
    for (domain,level,label),g in ranked.groupby(['domain','size_level','size_label']):
        piv=g.pivot(index='seed',columns='method',values='reference_gap');diff=(piv['SLSQP']-piv['trust-constr']).to_numpy()
        try: Wstat,pval=wilcoxon(diff,zero_method='pratt',alternative='two-sided',method='exact',correction=False)
        except ValueError: Wstat,pval=0.0,1.0
        effects.append({'domain':domain,'size_level':level,'size_label':label,'n_seed':len(diff),'wilcoxon_W':Wstat,'p':pval,
                        'mean_difference':diff.mean(),'median_difference':np.median(diff),'hodges_lehmann':hodges_lehmann(diff),
                        'trust_constr_win_rate':float((diff>0).mean()),'rank_biserial':rb_effect(diff)})
    eff=pd.DataFrame(effects);eff['holm_p']=holm(eff.p.to_numpy());eff.to_csv(OUT/'size_scaling_effects.csv',index=False)
    # Three-panel scale figure for direct reviewer inspection.
    fig,axes=plt.subplots(1,3,figsize=(11.5,3.5),sharey=False)
    for ax,domain in zip(axes,['Export','Portfolio','Dispatch']):
        ss=sm[sm.domain==domain]
        for meth in ['SLSQP','trust-constr']:
            z=ss[ss.method==meth].copy();z['_order']=z.size_level.map(order);z=z.sort_values('_order')
            ax.plot(z.nvar,z.mean_gap,marker='o',label=meth)
        ax.set_yscale('log');ax.set_xlabel('Decision variables');ax.set_title(domain);ax.grid(True,which='both',alpha=.25)
    axes[0].set_ylabel('Mean independent-reference gap');axes[-1].legend();fig.tight_layout();fig.savefig(OUT/'size_scaling.png',dpi=240);plt.close(fig)


def polishing_summary(df):
    p=df[df.method.isin(['SLSQP','Hybrid-polish'])].pivot(index=['domain','seed','alpha','regime'],columns='method',values=['reference_gap','time_s','polish_only_time'])
    rows=[]
    for domain,g in p.groupby(level='domain'):
        base=g[('reference_gap','SLSQP')];pol=g[('reference_gap','Hybrid-polish')];reduction=base-pol
        added=g[('polish_only_time','Hybrid-polish')]
        rows.append({'domain':domain,'n':len(g),'improvement_rate':(reduction>0).mean(),'median_gap_reduction':reduction.median(),
                     'mean_gap_reduction':reduction.mean(),'median_added_time_s':added.median(),'mean_added_time_s':added.mean()})
    pd.DataFrame(rows).to_csv(OUT/'polishing_summary.csv',index=False)


def audit_outputs(df):
    issues=[];notes=[]
    key=['domain','seed','alpha','regime','method']
    dup=int(df.duplicated(key).sum())
    if dup:issues.append(f'Duplicate primary keys: {dup}')
    expected=3*30*3*3*4
    if len(df)!=expected:issues.append(f'Raw row count {len(df)} != {expected}')
    if int((df.method=='OSQP').sum())!=810:issues.append('OSQP row count is not 810')
    for col in ['objective','reference','reference_gap','violation','time_s']:
        if not np.isfinite(pd.to_numeric(df[col],errors='coerce')).all():issues.append(f'Non-finite values detected in {col}')
    refs=pd.read_csv(OUT/'reference_crosscheck.csv')
    max_obj=float(refs.objective_scaled_difference.max());max_pr=float(refs.osqp_prim_res.abs().max());max_du=float(refs.osqp_dual_res.abs().max())
    notes += [f'Max OSQP-CLARABEL scaled objective difference: {max_obj:.3e}',f'Max OSQP primal residual: {max_pr:.3e}',f'Max OSQP dual residual: {max_du:.3e}']
    if not refs.osqp_status.eq('optimal').all():issues.append('At least one OSQP reference status is not optimal')
    if not refs.clarabel_status.eq('optimal').all():issues.append('At least one CLARABEL cross-check status is not optimal')
    if not refs.osqp_feasible.all():issues.append('At least one OSQP reference failed feasibility')
    if not refs.clarabel_feasible.all():issues.append('At least one CLARABEL cross-check failed feasibility')
    if max_obj>1e-7:issues.append(f'OSQP-CLARABEL scaled objective difference exceeds 1e-7: {max_obj:.3e}')
    if max(max_pr,max_du)>1e-7:issues.append('OSQP primal/dual residual exceeds 1e-7')
    # Verify solution archive and one-to-one index mapping.
    idx=pd.read_csv(OUT/'solution_index.csv')
    if len(idx)!=expected:issues.append(f'Solution-index row count {len(idx)} != {expected}')
    if idx.duplicated(key).any():issues.append('Duplicate keys in solution index')
    for rel,g in idx.groupby('array_file'):
        fp=OUT/rel
        if not fp.exists():issues.append(f'Missing solution archive: {rel}');continue
        arr=np.load(fp)['x']
        if arr.shape[0]!=len(g):issues.append(f'Solution archive row mismatch for {rel}')
        if not np.isfinite(arr).all():issues.append(f'Non-finite decision entries in {rel}')
    # Recalculate principal summaries and compare.
    saved=pd.read_csv(OUT/'summary_domain_method.csv').sort_values(['domain','method']).reset_index(drop=True)
    calc=df[df.method!='OSQP'].groupby(['domain','method']).reference_gap.mean().reset_index(name='mean_gap').sort_values(['domain','method']).reset_index(drop=True)
    merged=saved.merge(calc,on=['domain','method'],suffixes=('_saved','_calc'))
    err=float((merged.mean_gap_saved-merged.mean_gap_calc).abs().max());notes.append(f'Max summary mean-gap reconciliation error: {err:.3e}')
    if err>1e-14:issues.append('Summary reconciliation error exceeds 1e-14')
    # Size-analysis references are checked independently.
    sr=pd.read_csv(OUT/'size_reference_crosscheck.csv')
    size_obj=float(sr.objective_scaled_difference.max());notes.append(f'Max size-analysis OSQP-CLARABEL scaled objective difference: {size_obj:.3e}')
    if not sr.osqp_status.eq('optimal').all() or not sr.clarabel_status.eq('optimal').all():issues.append('A size-analysis reference is not optimal')
    if not sr.osqp_feasible.all() or not sr.clarabel_feasible.all():issues.append('A size-analysis reference failed feasibility')
    if size_obj>1e-7:issues.append('Size-analysis reference disagreement exceeds 1e-7')
    report=['FINAL NUMERICAL AUDIT','=====================','Status: '+('PASS' if not issues else 'REVIEW REQUIRED'),'']+notes
    if issues:report+=['','Issues:']+['- '+x for x in issues]
    else:report+=['','No duplicate keys, count mismatches, non-finite values, feasibility failures, reference disagreements, archive mismatches, or summary inconsistencies were detected.']
    (OUT/'AUDIT_REPORT.txt').write_text('\n'.join(report)+'\n')
    return not issues


def manifest_v2():
    meta={'python':sys.version,'platform':platform.platform(),'scipy':scipy.__version__,'numpy':np.__version__,'pandas':pd.__version__,'cvxpy':cp.__version__,
          'seeds':SEEDS,'alphas':ALPHAS,'regimes':{k:v.tolist() for k,v in REGIMES.items()},'feas_tol':FEAS_TOL,
          'thread_limits':{v:os.environ.get(v) for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS')},
          'reference_solvers':['OSQP','CLARABEL']}
    (OUT/'environment.json').write_text(json.dumps(meta,indent=2))
    hashes={}
    for p in sorted(OUT.rglob('*')):
      if p.is_file() and p.name not in {'sha256_manifest.json'}:hashes[str(p.relative_to(OUT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    (OUT/'sha256_manifest.json').write_text(json.dumps(hashes,indent=2))


if __name__=='__main__':
    df=run_main_v2()
    summaries(df)
    polishing_summary(df)
    anchor_sensitivity_full(df)
    size_scaling_analysis()
    write_power()
    performance_profiles(df)
    audit_outputs(df)
    manifest_v2()
    print('DONE',OUT)
