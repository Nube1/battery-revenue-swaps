"""Supplementary robustness analyses; run after run_experiment.py."""
from run_experiment import *
def main():
    data=json.loads((ROOT/'results'/'results.json').read_text());des=data['design']
    n=des['contracts'];q=des['primary_quarters'];seed=des['seed'];step=des['grid_step'];d,A=annuity()
    years=regime_path(n,seed+900);ix=sample_index(n,0,q,seed+901)
    z=np.load(ROOT/'results'/'quarter_library.npz');mats=z['mats'];pf=z['pf'];eff=z['eff'];clock=z['clock']
    def pv(tab):return gather(tab,years,ix)@d
    def summary(a,b,c,e):
        v={k:float(pv(t).mean()/A) for k,t in [('optimal',a),('perfect_foresight',b),('spike_blind',c),('clock',e)]}
        return {'rates':v,'pf_premium':v['perfect_foresight']/v['optimal']-1,'clock_gap':v['clock']/v['optimal']-1,'spike_blind_gap':v['spike_blind']/v['optimal']-1}
    # Alternative spike intensities, full 10-year contract, same seed design and
    # age/regime states, reoptimising both perfect foresight and adapted policy.
    out=[]
    for mult in [0.,.5,1.,2.]:
        if mult==1.:
            rates=data['rates'];row={'rates':rates,'pf_premium':rates['perfect_foresight']/rates['optimal']-1,'clock_gap':rates['clock']/rates['optimal']-1,'spike_blind_gap':rates['spike_blind']/rates['optimal']-1}
        else:
            states=[make_states(float(y),q,seed+100+j,mult) for j,y in enumerate(REG)]
            am=np.empty((YEARS,5,q));pa=am.copy();bl=am.copy();cl=am.copy()
            def job(a,j):
                y=float(REG[j]);s=states[j];rr,_=policy_result(s,y,a,20,step,mult=mult)
                bb,_=policy_result(s,y,a,20,step,blind=True,mult=mult)
                cc=clock_result(s,y,a,step);pp=pf_result(s,y,a,20,step)
                return a,j,rr[:,0]-20*rr[:,1],pp,bb[:,0]-20*bb[:,1],cc[:,0]-20*cc[:,1]
            with ThreadPoolExecutor(max_workers=6) as ex:
                for f in as_completed([ex.submit(job,a,j) for a in range(YEARS) for j in range(5)]):
                    a,j,am[a,j],pa[a,j],bl[a,j],cl[a,j]=f.result()
            assert np.all(pa+1e-5>=am) and np.all(pa+1e-5>=bl) and np.all(pa+1e-5>=cl)
            row=summary(am,pa,bl,cl)
        row['spike_multiplier']=mult;out.append(row);print('spike multiplier',mult,row,flush=True)
    # Integrated contracting and dispatch preference: exact optimiser within the
    # explicitly finite menu of the expectation-optimal policies generated for
    # EFF values plus idling; not an optimum over all risk-averse policies.
    gg=np.array([pv(tab[:,:,:,0]) for tab in mats]);xx=np.array([pv(tab[:,:,:,1]) for tab in mats])
    gg=np.vstack([gg,np.zeros(n)]);xx=np.vstack([xx,np.zeros(n)])
    mm=gg-20*xx;labels=[str(v) for v in eff]+['idle']
    bclock=pv(clock[:,:,:,0]-20*clock[:,:,:,1]);bpf=pv(pf)
    def ce(v,lam,axis=0):return (1-lam)*v.mean(axis=axis)+lam*low(v,axis=axis)
    result=[]
    for lam in [.25,.5,1.]:
        base_idx=int(np.argmax(ce(mm,lam,axis=1)));base=ce(mm[base_idx],lam)
        for form in ['gross','net_margin','clock_benchmark','pf_benchmark']:
            for kappa in [0.,.1,.25]:
                rows=[]
                for th in SHARES:
                    # Full net-margin transfer leaves all policies tied.
                    # Exclude it absent enforceable operating commitment.
                    if form=='net_margin' and th==1.:continue
                    if form=='gross':B=th*gg
                    elif form=='net_margin':B=th*mm
                    elif form=='clock_benchmark':B=np.broadcast_to(th*bclock,mm.shape)
                    else:B=np.broadcast_to(th*bpf,mm.shape)
                    value=ce(mm-B,lam,axis=1);i=int(np.argmax(value))
                    kmax=(B[i].mean()+kappa*low(B[i]))/(A*(1+kappa));kmin=(base-value[i])/A
                    rows.append({'theta':float(th),'policy_effective_wear':labels[i],'Kmin':float(kmin),'Kmax':float(kmax),'owner_gain_rate':float(kmax-kmin)})
                j=max(range(len(rows)),key=lambda i:rows[i]['owner_gain_rate']);best=rows[j]
                result.append({'structure':form,'lambda':lam,'kappa':kappa,'outside_policy_effective_wear':labels[base_idx],**best})
    # Fixed exogenous merchant dispatch: illustrative period floor and collar.
    s=np.load(ROOT/'results'/'contract_scenarios.npz');margin=s['margin_periods'];raw=margin@d
    floor=35000.;cap=85000.;fixed=[]
    for name,H in [('floor',np.maximum(floor-margin,0.)),('collar',np.maximum(floor-margin,0.)-np.maximum(margin-cap,0.))]:
        transfer=H@d;premium=transfer.mean();owner=raw+transfer-premium;uw=premium-transfer
        fixed.append({'structure':name,'quarterly_floor':floor,'quarterly_cap':cap if name=='collar' else None,'premium_rate_owner_pays':float(premium/A),'owner_es':float(es(owner.mean()-owner)),'underwriter_es':float(es(-uw)),'owner_sd':float(owner.std(ddof=1))})
    result={'spike_sensitivity':out,'integrated_owner_menu':result,'fixed_dispatch_floor_collar':fixed}
    (ROOT/'results'/'supplementary.json').write_text(json.dumps(result,indent=2))
    print('SUPPLEMENTARY COMPLETE',flush=True)
if __name__=='__main__': main()
