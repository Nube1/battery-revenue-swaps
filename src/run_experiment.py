"""Independent reproducible synthetic implementation of the battery swap model.

Requires Python 3.10+, numpy, scipy, matplotlib, and a C++17 compiler.
Run: python src/run_experiment.py --quarters 600 --contracts 30000 --workers 6
Run from any working directory. The default figures/results are written beside src.
No proprietary or historical market data are used.
"""
from __future__ import annotations
import argparse, ctypes as ct, json, math, os, subprocess, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import binom
ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'src'
T=90*48; ETA=math.sqrt(.85); R=.05; DELTA=.25; YEARS=10; ALPHA=.95
REG=np.array([.5,.7,1.,1.35,1.8]); SHARES=np.array([0,.25,.5,.7,.8,.9,1.])
WEARS=[10,20,40]
EFF=sorted({round(c/(1-th),8) for c in WEARS for th in SHARES[:-1]})
QPROB=np.array([.55,.30,.12,.03],dtype=np.float64)
SP=np.array([300.,1000.,5000.,23200.])
HOURS=np.arange(48)/2
SHAPE=np.interp(HOURS,[0,4,7.5,10,12,14,16,18.5,21,24],[80,65,115,40,20,25,75,180,125,80])
X=np.linspace(-45*np.sqrt(10),45*np.sqrt(10),11)

def rouwenhorst(n=11,rho=.95):
    p=(1+rho)/2
    P=np.array([[p,1-p],[1-p,p]])
    for k in range(3,n+1):
        prev=P; P=np.zeros((k,k))
        P[:-1,:-1]+=p*prev;P[:-1,1:]+=(1-p)*prev
        P[1:,:-1]+=(1-p)*prev;P[1:,1:]+=p*prev
        P[1:-1]/=2
    assert np.allclose(P.sum(1),1) and np.all(P>=0)
    return np.ascontiguousarray(P)
P=rouwenhorst()
def spike_prob(y,mult=1.):
    return np.ascontiguousarray(np.minimum(1.,y*mult*np.where((HOURS>=16)&(HOURS<21),.012,.001)))
def price_table(y):
    p=np.empty((48,11,5))
    p[:,:,0]=np.clip(85+y*(SHAPE[:,None]-85+X[None,:]),-1000,23200)
    p[:,:,1:]=SP[None,None,:]
    return np.ascontiguousarray(p.reshape(48,55))
def make_states(y,q,seed,mult=1.):
    rng=np.random.default_rng(seed); pc=np.cumsum(P,axis=1); qc=np.cumsum(QPROB)
    d=np.full(q,5);s=np.zeros(q,dtype=int);states=np.empty((q,T),np.uint8);hp=spike_prob(y,mult)
    for t in range(T):
        states[:,t]=d*5+s
        if t==T-1: break
        d=np.sum(rng.random(q)[:,None]>pc[d,:],axis=1)
        active=np.where(s==0,rng.random(q)<hp[(t+1)%48],rng.random(q)>=.45)
        new_sp=np.sum(rng.random(q)[:,None]>qc[None,:],axis=1)+1
        s=np.where(active,new_sp,0)
    assert states.max()<55
    return np.ascontiguousarray(states)
def load_lib():
    so=SRC/'dispatch.so'
    if not so.exists() or so.stat().st_mtime<(SRC/'dispatch.cpp').stat().st_mtime:
        subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',str(SRC/'dispatch.cpp'),'-o',str(so)],check=True)
    lib=ct.CDLL(str(so)); D=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS');U=np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS');I=ct.c_int;F=ct.c_double
    lib.solve_policy.argtypes=[I,F,F,F,F,D,D,F,D,D,U,D];lib.solve_policy.restype=I
    lib.evaluate_policy.argtypes=[I,I,F,F,F,U,D,U,D];lib.evaluate_policy.restype=I
    lib.evaluate_pf.argtypes=[I,I,F,F,F,F,U,D,D];lib.evaluate_pf.restype=I
    lib.evaluate_clock.argtypes=[I,I,F,F,F,U,D,D];lib.evaluate_clock.restype=I
    return lib
LIB=load_lib()
def cap_at(age): return 4*.98**age
def ngrid(cap,step): return len(np.arange(0,cap-1e-9,step))+1
def policy_result(states,y,age,wear,step=.25,blind=False,mult=1.):
    cap=cap_at(age);n=ngrid(cap,step);p=price_table(y)
    npol=np.empty((T,n,55),np.uint8);iv=np.empty(55)
    hp=spike_prob(y,0 if blind else mult)
    assert LIB.solve_policy(T,cap,step,ETA,wear,P,hp,.45,QPROB,p,npol,iv)==n
    assert np.isfinite(iv).all()
    out=np.empty((states.shape[0],2))
    if LIB.evaluate_policy(T,states.shape[0],cap,step,ETA,states,p,npol,out):raise RuntimeError('Infeasible rollout')
    return out,iv[25]
def pf_result(states,y,age,wear,step=.25):
    out=np.empty(states.shape[0]); assert LIB.evaluate_pf(T,len(out),cap_at(age),step,ETA,wear,states,price_table(y),out)==0
    return out
def clock_result(states,y,age,step=.25):
    out=np.empty((states.shape[0],2));assert LIB.evaluate_clock(T,len(out),cap_at(age),step,ETA,states,price_table(y),out)==0
    return out

def es(loss,a=ALPHA,axis=0):
    """Empirical quantile-integral upper expected shortfall, including atoms."""
    loss=np.sort(np.asarray(loss),axis=axis)
    loss=np.moveaxis(loss,axis,0)
    n=len(loss);m=(1-a)*n;k=int(np.floor(m+1e-10));frac=m-k
    total=loss[n-k:].sum(axis=0) if k else np.zeros(loss.shape[1:])
    if frac>1e-10:total+=frac*loss[n-k-1]
    return total/m
def low(r,a=ALPHA,axis=0):return -es(-np.asarray(r),a,axis)
def annuity(r=R,years=YEARS):
    d=np.exp(-r*DELTA*np.arange(1,years*4+1));return d,DELTA*d.sum()
def regime_path(n,seed,stay=.5):
    rng=np.random.default_rng(seed);state=np.full(n,2);path=np.empty((n,YEARS),dtype=int)
    for i in range(YEARS):
        path[:,i]=state
        u=rng.random(n);p=(1-stay)/2
        state=np.clip(state+(u>=1-p).astype(int)-(u<p).astype(int),0,4)
    return path
def sample_index(n,q0,q1,seed):
    rng=np.random.default_rng(seed);return rng.integers(q0,q1,(n,YEARS*4))
def gather(table,reg,ix):
    ages=np.repeat(np.arange(YEARS),4)[None,:]
    rr=np.repeat(reg,4,axis=1)
    return table[ages,rr,ix]
def quantile_normal_bound(marg,discount,k,A):
    mean=marg.mean(0);sd=marg.std(0,ddof=0)
    return A*k-np.dot(discount,mean-sd*np.exp(-ndtri(ALPHA)**2/2)/np.sqrt(2*np.pi)/(1-ALPHA))
def bootstrap_es_ci(loss,seed=20261222,rep=200):
    rng=np.random.default_rng(seed); n=len(loss)
    bs=np.array([es(loss[rng.integers(0,n,n)]) for _ in range(rep)])
    return np.quantile(bs,[.025,.975]).tolist()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--quarters',type=int,default=600);ap.add_argument('--contracts',type=int,default=30000);ap.add_argument('--workers',type=int,default=6)
    ap.add_argument('--seed',type=int,default=20261222);ap.add_argument('--step',type=float,default=.25)
    ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
    q=args.quarters;n=args.contracts;seed=args.seed;step=args.step
    if args.smoke:
        s=make_states(1.,8,seed);start=time.perf_counter()
        for w in (20,100):
            r,v=policy_result(s,1.,0,w,step);print('policy',w,time.perf_counter()-start,r.mean(0),v,flush=True)
        pf=pf_result(s,1.,0,20,step)
        r,_=policy_result(s,1.,0,20,step)
        assert np.all(pf+1e-6>=r[:,0]-20*r[:,1])
        print('pf mean',pf.mean(),'ES tests',es([1,2,3,4],.625),flush=True)
        return
    if q<40 or n<1000:raise ValueError('Use at least 40 quarter paths and 1000 contracts')
    (ROOT/'results').mkdir(exist_ok=True);(ROOT/'figures').mkdir(exist_ok=True)
    states=[make_states(float(y),q,seed+100+j) for j,y in enumerate(REG)]
    price_summary={}
    for j,y in enumerate(REG):
        prices=price_table(y)[np.arange(T)[None,:]%48,states[j]]
        if j==2: price_summary={'mean':float(prices.mean()),'median':float(np.median(prices)),'negative_share':float((prices<0).mean()),'spike_share':float((prices>=300).mean())}
    # Each age/regime is independent of other cells conditional on common path library.
    mats=np.empty((len(EFF),YEARS,5,q,2));values=np.empty((len(EFF),YEARS,5))
    clock=np.empty((YEARS,5,q,2));pf=np.empty((YEARS,5,q));blind=np.empty((YEARS,5,q,2))
    def job(age,j):
        ss=states[j];y=float(REG[j]);xs=[];vs=[]
        for w in EFF:
            x,v=policy_result(ss,y,age,w,step);xs.append(x);vs.append(v)
        b,_=policy_result(ss,y,age,20,step,blind=True)
        return age,j,np.array(xs),np.array(vs),clock_result(ss,y,age,step),pf_result(ss,y,age,20,step),b
    start=time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        fs=[ex.submit(job,a,j) for a in range(YEARS) for j in range(5)]
        for count,f in enumerate(as_completed(fs),1):
            a,j,x,v,cl,p,b=f.result();mats[:,a,j]=x;values[:,a,j]=v;clock[a,j]=cl;pf[a,j]=p;blind[a,j]=b
            print(f'Completed {count}/50 age-regime cells; {time.perf_counter()-start:.1f}s',flush=True)
    np.savez_compressed(ROOT/'results'/'quarter_library.npz',mats=mats,values=values,clock=clock,pf=pf,blind=blind,eff=np.array(EFF),regimes=REG)
    # Exact pathwise checks of PF against every feasible policy at baseline cost.
    margin=mats[:,:,:,:,0]-20*mats[:,:,:,:,1]
    assert np.all(pf[None]+1e-5>=margin),float((pf[None]-margin).min())
    assert np.all(pf+1e-5>=clock[:,:,:,0]-20*clock[:,:,:,1])
    assert np.all(pf+1e-5>=blind[:,:,:,0]-20*blind[:,:,:,1])
    # Analytical expected objective monotonicity (at quarter starting state).
    assert np.all(np.diff(values,axis=0)<=1e-5), 'value must decrease with wear'
    # Grid sensitivity: exact starting DP value and PF on the same central paths.
    grid=[]
    for age in [0,9]:
        for st in [.5,.25,.125]:
            a,v=policy_result(states[2][:min(q,60)],1.,age,20,st)
            b=pf_result(states[2][:min(q,60)],1.,age,20,st)
            grid.append({'age':age,'step':st,'expected_dp_margin':float(v),'sample_mean_margin':float(np.mean(a[:,0]-20*a[:,1])),'sample_mean_pf':float(b.mean())})
    # Nested grid expected values and PF should not decrease.
    for age in [0,9]:
        z=[x for x in grid if x['age']==age]
        assert np.all(np.diff([x['expected_dp_margin'] for x in z])>=-1e-5)
        assert np.all(np.diff([x['sample_mean_pf'] for x in z])>=-1e-5)
    d,A=annuity(); years=regime_path(n,seed+900);qsplit=3*q//4;ix=sample_index(n,0,qsplit,seed+901)
    def pv(t,reg=years,idx=ix,discount=d):return gather(t,reg,idx)@discount
    def idx_eff(c,th):return EFF.index(round(c/(1-th),8))
    base=mats[idx_eff(20,0)]
    base_m=base[:,:,:,0]-20*base[:,:,:,1]
    bmargin=blind[:,:,:,0]-20*blind[:,:,:,1]
    cmargin=clock[:,:,:,0]-20*clock[:,:,:,1]
    pvpol={'optimal':pv(base_m),'perfect_foresight':pv(pf),'spike_blind':pv(bmargin),'clock':pv(cmargin)}
    rates={k:float(v.mean()/A) for k,v in pvpol.items()}
    data={'design':{'quarters_per_regime':q,'primary_quarters':qsplit,'holdout_quarters':q-qsplit,'contracts':n,'seed':seed,'grid_step':step,'annuity':A,'discount_rate':R,'years':YEARS,'interval_hours':.5,'quarter_days':90,'capacity_fade':.02,'terminal_SOC':0.,'price_summary':price_summary},'grid':grid,'rates':rates}
    pairs=[('optimal','optimal'),('perfect_foresight','optimal'),('optimal','spike_blind'),('optimal','clock'),('perfect_foresight','clock')]
    data['pair_outcomes']=[]
    for p,o in pairs:
        loss=rates[p]*A-pvpol[o]
        data['pair_outcomes'].append({'pricing':p,'operation':o,'mean_npv':float(-loss.mean()),'es':float(es(loss)),'var':float(np.quantile(loss,ALPHA,method='inverted_cdf')),'prob_loss':float((loss>0).mean())})
    marg=gather(base_m,years,ix);Y=marg@d;K0=rates['optimal'];loss=A*K0-Y
    rng=np.random.default_rng(seed+902);ind=marg.copy()
    for j in range(ind.shape[1]):rng.shuffle(ind[:,j])
    empirical_bound=float(A*K0-np.dot(d,low(marg,axis=0)))
    # Actual comonotonic couplings via sorting marginal sample columns.
    comono_loss=A*K0-np.sort(marg,axis=0)@d
    assert abs(es(comono_loss)-empirical_bound)<1e-6
    m=marg.mean(0);s=marg.std(0)
    # Moment matched unshifted lognormal is only a diagnostic, not a guaranteed bound
    # for the empirical distribution. Fit shifted LN using known physical floor
    # from max 1 MW cell charge/discharge and capped price; conservative floor.
    lognormal=float(A*K0-np.dot(d,m*ndtr(-ndtri(ALPHA)-np.sqrt(np.log1p((s/m)**2)))/(1-ALPHA))) if np.all(m>0) else None
    # Physical lower bound: per-interval loss cannot exceed max cost at either charge or discharge.
    low_floor=-T*max(.5*23200/ETA,.5*(1000*ETA+20))
    mp=m-low_floor;sig=np.sqrt(np.log1p((s/mp)**2))
    shifted=float(A*K0-np.dot(d,low_floor+mp*ndtr(-ndtri(ALPHA)-sig)/(1-ALPHA)))
    data['risk']={'matched_es':float(es(loss)),'matched_es_bootstrap_ci':bootstrap_es_ci(loss,seed+903),
      'independent_es':float(es(A*K0-ind@d)),'empirical_comonotonic_bound':empirical_bound,
      'normal_moment_fit':quantile_normal_bound(marg,d,K0,A),'unshifted_lognormal_moment_fit':lognormal,
      'shifted_lognormal_moment_fit':shifted,'physical_floor':low_floor,'min_sample_period_margin':float(marg.min()),
      'negative_period_margin_share':float((marg<0).mean()),'K0':K0,'Ktail':float(low(Y)/A),
      'capital_rates':{str(k):float((K0+k*low(Y)/A)/(1+k)) for k in [0,.1,.25]}}
    # Two independent quarter libraries, with common contract-regime draws; each
    # uses distinct physical quarter histories rather than merely new resamples.
    ix2=sample_index(n,qsplit,q,seed+904);Y2=pv(base_m,idx=ix2)
    data['holdout']={'K0':float(Y2.mean()/A),'matched_es':float(es(Y2.mean()-Y2))}
    # Exact expected margin from the DP initial state, integrated over the
    # known annual regime transition. Independent of quarter resampling.
    trans=np.zeros((5,5))
    for j in range(5):
        trans[j,j]=.5
        trans[j,max(0,j-1)]+=.25
        trans[j,min(4,j+1)]+=.25
    prob=np.array([0.,0.,1.,0.,0.]);exact=0.
    for age in range(YEARS):
        exact+=(prob@values[idx_eff(20,0),age])*d[4*age:4*age+4].sum()
        prob=prob@trans
    data['exact_dp_K0']=float(exact/A)
    # Quarter-library bootstrap propagates finite-library sampling uncertainty
    # only, preserving the common age/regime price-path panel.
    brng=np.random.default_rng(seed+906);bvals=[]
    ageix=np.repeat(np.arange(YEARS),4)[None,:]
    regix=np.repeat(years,4,axis=1)
    for b in range(100):
        remap=brng.integers(0,qsplit,(5,qsplit))
        by=base_m[ageix,regix,remap[regix,ix]]@d
        bvals.append([by.mean()/A,es(by.mean()-by)])
    data['library_bootstrap']={'replicates':100,'K0_percentile_interval':np.quantile(bvals,[.025,.975],axis=0)[:,0].tolist(),'ES_percentile_interval':np.quantile(bvals,[.025,.975],axis=0)[:,1].tolist()}
    # Dependence / discount / tenor sensitivity, matched policy with reused libraries.
    sens=[]
    for stay in [.2,.5,.8]:
        yr=regime_path(n,seed+905,stay=stay);my=pv(base_m,reg=yr)
        sens.append({'stay':stay,'K0':float(my.mean()/A),'es':float(es(my.mean()-my))})
    data['regime_sensitivity']=sens
    data['tenor_discount']=[]
    for yr in [5,10]:
        for rate in [.025,.05,.075]:
            ds,At=annuity(rate,yr);ys=marg[:,:4*yr]@ds
            data['tenor_discount'].append({'years':yr,'discount':rate,'annuity':At,'K0':float(ys.mean()/At),'es':float(es(ys.mean()-ys))})
    # Owner response and contract feasibility using physical, paired paths.
    # At theta=1 choose idle, one explicit tie selection; zero discharge alone
    # does not imply zero positive revenue for every feasible tied policy.
    response=[];owner_scenarios={}
    for c in WEARS:
        for th in SHARES:
            if th==1:g=np.zeros(n);x=np.zeros(n)
            else:
                z=mats[idx_eff(c,th)];g=pv(z[:,:,:,0]);x=pv(z[:,:,:,1])
            response.append({'wear':c,'theta':float(th),'gross_rate':float(g.mean()/A),'discharge_rate':float(x.mean()/A),'margin_rate':float((g-c*x).mean()/A),
                             'gross_swap_rate':float(th*g.mean()/A),'es_gross_receipt':float(es(th*g.mean()-th*g))})
            if c==20:owner_scenarios[float(th)]=(g,x)
    data['owner_response']=response
    g0,x0=owner_scenarios[0.];merchant=g0-20*x0
    def ce(v,lam):return (1-lam)*v.mean()+lam*low(v)
    # Market-risk-free fixed payment. Underwriter minimum expected-profit-risk charge.
    data['contract_grid']=[]
    for structure in ['gross','net_margin','clock_benchmark','pf_benchmark']:
        for th in SHARES:
            if structure=='gross':
                g,x=owner_scenarios[float(th)];total=g-20*x;B=th*g
            elif structure=='net_margin':
                total=merchant;B=th*merchant
            elif structure=='clock_benchmark':
                total=merchant;B=th*pvpol['clock']
            else: total=merchant;B=th*pvpol['perfect_foresight']
            for lam in [0,.25,.5,1.]:
                for kappa in [0,.1,.25]:
                    kmax=(B.mean()+kappa*low(B))/(A*(1+kappa))
                    minrate=(ce(merchant,lam)-ce(total-B,lam))/A
                    utilgain=(ce(total-B,lam)+A*kmax-ce(merchant,lam))/A
                    data['contract_grid'].append({'structure':structure,'theta':float(th),'lambda':lam,'kappa':kappa,'Kmin':float(minrate),'Kmax':float(kmax),
                      'feasible':bool(minrate<=kmax+1e-7),'owner_ce_gain_per_year':float(utilgain),'mean_welfare_loss_per_year':float((merchant.mean()-total.mean())/A),
                      'underwriter_es_at_Kmax':float(es(A*kmax-B))})
    data['benchmark_risk']=[]
    for key,B in [('none',np.zeros(n)),('clock',pvpol['clock']),('perfect_foresight',pvpol['perfect_foresight'])]:
        rr=merchant-B
        data['benchmark_risk'].append({'benchmark':key,'fixed_rate':float(B.mean()/A),'owner_basis_mean_rate':float(rr.mean()/A),'owner_basis_sd':float(rr.std(ddof=1)),
                                      'owner_basis_es':float(es(rr.mean()-rr)),'underwriter_es':float(es(B.mean()-B)),'underwriter_sd':float(B.std(ddof=1))})
    # Explicit numerical identities and no-trade check.
    assert abs(data['pair_outcomes'][1]['mean_npv']+A*(rates['perfect_foresight']-rates['optimal']))<1e-6
    for item in data['contract_grid']:
        if item['structure']=='gross' and item['lambda']==0 and item['kappa']==0:
            assert abs(item['owner_ce_gain_per_year']+item['mean_welfare_loss_per_year'])<1e-7
    # Save full paired contract scenarios for externally verifiable tables.
    np.savez_compressed(ROOT/'results'/'contract_scenarios.npz',**pvpol,discount=d,margin_periods=marg,
                         **{f'gross_theta_{th:g}':g for th,(g,x) in owner_scenarios.items()},
                         **{f'discharge_theta_{th:g}':x for th,(g,x) in owner_scenarios.items()})
    data['runtime_seconds']=time.perf_counter()-start
    (ROOT/'results'/'results.json').write_text(json.dumps(data,indent=2))
    print('RESULTS',json.dumps({k:data[k] for k in ['rates','risk','holdout','benchmark_risk']},indent=2),flush=True)
if __name__=='__main__':main()
