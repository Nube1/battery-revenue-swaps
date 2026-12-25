"""Build the LaTeX tables and figures directly from the saved result files."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
ROOT=Path(__file__).resolve().parents[1];T=ROOT/'tables';F=ROOT/'figures';T.mkdir(exist_ok=True);F.mkdir(exist_ok=True)
d=json.loads((ROOT/'results'/'results.json').read_text());supp=json.loads((ROOT/'results'/'supplementary.json').read_text());z=np.load(ROOT/'results'/'contract_scenarios.npz')
r=d['rates'];risk=d['risk'];des=d['design'];A=des['annuity'];pairs=d['pair_outcomes'];resp=d['owner_response']
q=lambda x: f'{x/1000:,.1f}'
m=lambda x: f'{x/1e6:,.3f}'
p=lambda x: f'{100*x:.1f}'
num=lambda x:f'{x:.1f}'
def respone(c,th):return next(x for x in resp if x['wear']==c and abs(x['theta']-th)<1e-9)
g0=respone(20,0)['gross_rate'];drop=1-respone(20,.8)['gross_rate']/g0
names={'optimal':'Adapted optimal','perfect_foresight':'Perfect foresight','spike_blind':'Spike-blind','clock':'Clock'}
forms={'gross':'Gross share','net_margin':'Net-margin share','clock_benchmark':'Clock benchmark','pf_benchmark':'Hindsight benchmark'}
macro={'PFpremium':p(r['perfect_foresight']/r['optimal']-1),'PFLoss':m(-pairs[1]['mean_npv']),
       'MatchedES':m(risk['matched_es']),'MismatchES':m(pairs[1]['es']),
       'GrossDrop':p(drop),'ClockDrop':p(1-r['clock']/r['optimal']),'ExactK':q(d['exact_dp_K0']),'KOpt':q(r['optimal']),
       'HoldK':q(d['holdout']['K0']),'HoldES':m(d['holdout']['matched_es']),'KLibLo':q(d['library_bootstrap']['K0_percentile_interval'][0]),'KLibHi':q(d['library_bootstrap']['K0_percentile_interval'][1]),
       'ESCondLo':m(risk['matched_es_bootstrap_ci'][0]),'ESCondHi':m(risk['matched_es_bootstrap_ci'][1]),
       'ESLibLo':m(d['library_bootstrap']['ES_percentile_interval'][0]),'ESLibHi':m(d['library_bootstrap']['ES_percentile_interval'][1]),
       'IndependentES':m(risk['independent_es']),'IndependentDrop':p(1-risk['independent_es']/risk['matched_es']),
       'EmpiricalBound':m(risk['empirical_comonotonic_bound']),'MinQuarter':q(risk['min_sample_period_margin']),'NegQuarter':p(risk['negative_period_margin_share']),
       'LogFit':m(risk['unshifted_lognormal_moment_fit']),'NormalFit':m(risk['normal_moment_fit']),'ShiftFit':m(risk['shifted_lognormal_moment_fit']),
       'KTail':q(risk['Ktail']),'KTen':q(risk['capital_rates']['0.1']),'KTwentyFive':q(risk['capital_rates']['0.25']),
       'Annuity':f'{A:.4f}','QuarterPool':f"{des['quarters_per_regime']:,}",'PrimaryPool':f"{des['primary_quarters']:,}",
       'HoldoutPool':f"{des['holdout_quarters']:,}",'ContractN':f"{des['contracts']:,}",
       'PriceMean':num(des['price_summary']['mean']),'PriceMedian':num(des['price_summary']['median']),
       'PriceNeg':p(des['price_summary']['negative_share']),'PriceSpike':p(des['price_summary']['spike_share'])}
for a,name in [(0,'GridZero'),(9,'GridNine')]:
  grid=[x for x in d['grid'] if x['age']==a]
  macro[name]=f"{100*(grid[2]['expected_dp_margin']/grid[1]['expected_dp_margin']-1):.2f}"
(T/'macros.tex').write_text('\n'.join('\\newcommand{\\'+k+'}{'+v+'}' for k,v in macro.items())+'\n')
def table(name,caption,label,cols,header,rows,note=None):
    content=[r'\begin{table}[htbp]',r'\centering',r'\caption{'+caption+'}',r'\label{'+label+'}',r'\small',r'\setlength{\tabcolsep}{4.4pt}',r'\begin{tabularx}{\linewidth}{@{}'+cols+r'@{}}',r'\toprule',header+r' \\',r'\midrule']
    content += [' & '.join(map(str,row))+r' \\' for row in rows]
    content += [r'\bottomrule',r'\end{tabularx}']
    if note:content += [r'\par\smallskip\begin{minipage}{\linewidth}\footnotesize '+note+r'\end{minipage}']
    content += [r'\end{table}']
    (T/f'{name}.tex').write_text('\n'.join(content)+'\n')
table('policy','Policy break-even rates and underwriting outcomes, net-margin settlement. Rates in A\\$ thousand/MW-year; NPV, VaR and ES in A\\$ million/MW.','tab:policies','Xrrrr',
      r'Policy / quote and operation & Rate & NPV & 95\% VaR & 95\% ES',
      [[names[k],q(v),'--','--','--'] for k,v in r.items()]+[[names[x['pricing']]+' / '+names[x['operation']],r'--',m(x['mean_npv']),m(x['var']),m(x['es'])] for x in pairs],
      r'Loss frequencies in the five quote/operation rows are '+', '.join(p(x['prob_loss'])+r'\%' for x in pairs)+r', respectively. A zero mean NPV does not imply a 50\% loss probability; the distribution can be skewed. These rates are estimated on the same simulated sample.')
table('spikes','Sensitivity to spike-start probability. Rates in A\\$ thousand/MW-year; other columns are percentage differences relative to adapted optimum.','tab:spikes','Xrrrr',
      r'Spike multiplier & Optimal $K_0$ & Hindsight & Spike-blind & Clock',
      [[f"{x['spike_multiplier']:g}",q(x['rates']['optimal']),p(x['pf_premium'])+r'\%',p(x['spike_blind_gap'])+r'\%',p(x['clock_gap'])+r'\%'] for x in supp['spike_sensitivity']],
      'For each multiplier the policies are recomputed and evaluated on the same corresponding path library.')
table('regime','Annual regime persistence sensitivity under the same clock and price-state conventions. The middle level is always the initial regime.','tab:regime','Xrr',
      r'Interior probability of staying & $K_0$ (A\$ thousand/MW-year) & ES (A\$ million/MW)',
      [[f"{x['stay']:.1f}",q(x['K0']),m(x['es'])] for x in d['regime_sensitivity']],
      'The residual transition probability is split equally between neighbours, with blocked moves added to the boundary stay probability. Different regime draws are used for this sensitivity, so its 0.5 row differs slightly from the baseline.')
table('gross_response','Reduction of expected gross margin relative to the unhedged policy at each true wear cost.','tab:gross','Xrrrrrr',
      r'Wear (A\$/MWh) & 0.25 & 0.50 & 0.70 & 0.80 & 0.90 & 1.00',
      [[c]+[p(1-respone(c,th)['gross_rate']/respone(c,0)['gross_rate'])+r'\%' for th in [.25,.5,.7,.8,.9,1.]] for c in [10,20,40]],
      r'Column headers are swapped shares $\theta$. At full share the idle policy is selected; zero discharge is necessary for all optimal policies.')
rows=[]
for th in [0,.25,.5,.7,.8,.9,1.]:
    x=respone(20,th);k0=x['gross_swap_rate'];knaive=th*g0;kc=k0-(.1/1.1)*x['es_gross_receipt']/A
    rows.append([f'{th:.2f}',q(x['gross_rate']),q(x['margin_rate']),q(k0),q(kc),q(knaive),m(-A*(knaive-k0))])
table('gross_quotes','Anticipatory gross-share quotes for a true wear cost of A\\$20/MWh. Rates and underlying margins in A\\$ thousand/MW-year; final column is A\\$ million/MW NPV.','tab:quotes','Xrrrrrr',
      r'$\theta$ & Gross & Net & $K_0^G$ & $K_{.1}^G$ & Na\"ive $K$ & Na\"ive profit',rows,
      'The final column is underwriter expected NPV if the rate is naively computed from merchant gross margin and the owner dispatches in response to the swap. The correctly anticipated quote breaks even before the risk hurdle.')
def selected(form,gamma,kappa):
    rows=[x for x in d['contract_grid'] if x['structure']==form and x['lambda']==gamma and x['kappa']==kappa and not(form=='net_margin' and x['theta']==1.)]
    return max(rows,key=lambda x:x['owner_ce_gain_per_year'])
rows=[]
for gamma in [0,.25,.5,1.]:
    for f in forms:
        v=selected(f,gamma,.1)
        rows.append([f'{gamma:.2f}',forms[f],f"{v['theta']:.2f}",q(v['Kmin']),q(v['Kmax']),q(v['owner_ce_gain_per_year'])])
table('selection','Competitive contract selection with delegated expected-margin dispatch, $\\kappa=0.10$. Owner certainty-equivalent gain and reservation rates are in A\\$ thousand/MW-year.','tab:selection','rXrrrr',
      r'$\gamma$ & Contract design & $\theta^\star$ & $K_{\min}$ & $K_{\max}$ & Gain',rows,
      r'Each row maximises the gain over tested shares including no trade; full net-margin transfer is excluded. At $\gamma=0$ no positive owner gain is possible from redistribution alone. For gross settlement, $\gamma=0.5$, varying $\kappa$ from 0 to 0.10 to 0.25 selects shares '+', '.join(f"{selected('gross',.5,k)['theta']:.2f}" for k in [0,.1,.25])+' and gains '+', '.join(q(selected('gross',.5,k)['owner_ce_gain_per_year']) for k in [0,.1,.25])+r' thousand/MW-year, respectively.')
rows=[]
for x in supp['integrated_owner_menu']:
    if x['kappa']==.1:
        rows.append([f"{x['lambda']:.2f}",forms[x['structure']],f"{x['theta']:.2f}",('Idle' if x['policy_effective_wear']=='idle' else f"{float(x['policy_effective_wear']):.1f}"),q(x['Kmax']),q(x['owner_gain_rate'])])
table('integrated','Risk-sensitive integrated owner: finite-menu optima at $\\kappa=0.10$. Effective wear identifies the selected candidate policy; it is not a derived risk-aversion-adjusted cost.','tab:integrated','rXrrrr',
      r'$\gamma$ & Contract design & Share & Policy cost$^a$ & Quote$^b$ & Gain$^b$',rows,
      r'$^a$A\$/MWh, $^b$A\$ thousand/MW-year. The tested outside-policy cost is A\$20/MWh for every displayed risk preference. The candidate-policy menu includes expectation-optimal policies generated at each effective wear cost and idling; the result is not an unrestricted dynamic solution.')
table('benchmark','Full benchmark settlement at its own expected-value fixed rate. Basis mean and fixed rates in A\\$ thousand/MW-year; standard deviations and centred ES in A\\$ million/MW.','tab:benchmark','Xrrrrr',
      r'Benchmark & Fixed $K$ & Basis mean & Owner SD & Owner ES & Writer ES',
      [[{'none':'No swap','clock':'Clock','perfect_foresight':'Hindsight'}[x['benchmark']],q(x['fixed_rate']),q(x['owner_basis_mean_rate']),m(x['owner_basis_sd']),m(x['owner_basis_es']),m(x['underwriter_es'])] for x in d['benchmark_risk']],
      'Centred ES is the upper-tail mean of the mean-minus-realisation loss; at the benchmark mean quote it equals ES of actual underwriter loss. The no-swap row reports merchant margin risk.')
table('collar','Illustrative floor and collar risk transfer under fixed merchant dispatch. Premium in A\\$ thousand/MW-year; all risk metrics are in A\\$ million/MW.','tab:collar','Xrrrr',
      r'Structure & Premium & Owner SD & Owner ES & Writer ES',
      [['No swap','0.0',m(d['benchmark_risk'][0]['owner_basis_sd']),m(d['benchmark_risk'][0]['owner_basis_es']),'0.000']]+[[x['structure'].title(),q(x['premium_rate_owner_pays']),m(x['owner_sd']),m(x['owner_es']),m(x['underwriter_es'])] for x in supp['fixed_dispatch_floor_collar']],
      'The owner pays a positive premium and receives a negative premium. Floor and cap are defined in the text. This table does not reoptimise dispatch under the nonlinear payoff.')
table('grid','Grid sensitivity at central spread level and two ages. Quarterly margins in A\\$ thousand; expected Bellman margin is independent of path-library sampling.','tab:grid','rXrrr',
      r'Age (years) & Grid step (MWh) & Exact adapted & Sample adapted & Sample hindsight',
      [[x['age'],f"{x['step']:.3f}",q(x['expected_dp_margin']),q(x['sample_mean_margin']),q(x['sample_mean_pf'])] for x in d['grid']],
      'Sample comparison uses the same first 60 quarter paths for each grid size. Capacity is exactly preserved at the upper endpoint; both policies have zero initial and terminal SOC.')
table('tenor','Discount and tenor sensitivities. Annualised rate in A\\$ thousand/MW-year and discounted ES in A\\$ million/MW.','tab:tenor','Xrrrr',
      r'Tenor (years) & Discount rate & Annuity & $K_0$ & ES',
      [[x['years'],p(x['discount'])+r'\%',f"{x['annuity']:.3f}",q(x['K0']),m(x['es'])] for x in d['tenor_discount']])
# Plot vector PDFs at print-friendly scale, with explicit units.
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':9,'axes.titlesize':10,'legend.fontsize':8,'pdf.fonttype':42,'axes.grid':True,'grid.alpha':.25})
colors=['#235589','#47857c','#b16a3e','#777777']
fig,ax=plt.subplots(1,2,figsize=(8.1,3.2),layout='constrained')
Y=z['optimal']
for color,lab,k in [(colors[0],'Adapted quote',r['optimal']),(colors[2],'Hindsight quote',r['perfect_foresight'])]:
    vals=np.sort((Y-A*k)/1e6); y=np.arange(1,len(vals)+1)/len(vals);ax[0].plot(vals,y,label=lab,color=color,lw=1.6)
ax[0].axvline(0,color='black',lw=.7,ls='--');ax[0].set(xlabel='Underwriter NPV (A$ million/MW)',ylabel='Empirical cumulative probability',title='(a) Identical dispatch, different quote');ax[0].yaxis.set_major_formatter(PercentFormatter(1));ax[0].legend(loc='lower right',frameon=False)
names2=['Dependent sample','Independent shuffle','Empirical-marginal bound','Unshifted log-normal fit','Shifted log-normal fit','Normal fit']
vals=np.array([risk['matched_es'],risk['independent_es'],risk['empirical_comonotonic_bound'],risk['unshifted_lognormal_moment_fit'],risk['shifted_lognormal_moment_fit'],risk['normal_moment_fit']])/1e6
ax[1].barh(np.arange(6),vals,color=[colors[0],colors[1],colors[2],colors[3],colors[3],colors[3]])
ax[1].set_yticks(np.arange(6),names2,fontsize=7.7);ax[1].invert_yaxis();ax[1].set(xlabel='95% ES (A$ million/MW)',title='(b) Dependence and marginal assumptions')
ax[1].set_xlim(0,max(vals)*1.23)
for i,v in enumerate(vals):ax[1].text(v+.025,i,f'{v:.3f}',va='center',fontsize=8)
fig.savefig(F/'pricing_tail.pdf');fig.savefig(F/'pricing_tail.png',dpi=200);plt.close(fig)
fig,ax=plt.subplots(1,2,figsize=(8,3.3),layout='constrained')
for c,col,mark in zip([10,20,40],colors,['o','s','^']):
    a=[x for x in resp if x['wear']==c];th=np.array([x['theta'] for x in a]);g=np.array([x['gross_rate'] for x in a])
    ax[0].plot(th,g/g[0],color=col,marker=mark,label=f'A$ {c}/MWh',lw=1.3,ms=4)
    ax[1].scatter(c/(1-th[:-1]),g[:-1]/1000,marker=mark,color=col,label=f'A$ {c}/MWh',s=23,alpha=.8)
ax[0].set(xlabel='Swapped share',ylabel='Gross margin / merchant gross margin',title='(a) Gross revenue erosion');ax[0].xaxis.set_major_formatter(PercentFormatter(1));ax[0].yaxis.set_major_formatter(PercentFormatter(1));ax[0].legend(frameon=False)
ax[1].set(xlabel='Effective wear (A$/MWh; log scale)',ylabel='Gross margin (A$ thousand/MW-year)',title='(b) Effective wear collapse',xscale='log');ax[1].legend(frameon=False)
fig.savefig(F/'owner_response.pdf');fig.savefig(F/'owner_response.png',dpi=200);plt.close(fig)
fig,ax=plt.subplots(figsize=(6.5,3.4),layout='constrained')
sub=[x for x in d['contract_grid'] if x['structure']=='gross' and x['lambda']==.5 and x['kappa']==.1]
th=np.array([x['theta'] for x in sub]);lo=np.array([x['Kmin'] for x in sub])/1000;hi=np.array([x['Kmax'] for x in sub])/1000
ax.plot(th,hi,'o-',color=colors[0],label='Underwriter maximum');ax.plot(th,lo,'s--',color=colors[2],label='Owner minimum')
ax.fill_between(th,lo,hi,where=hi>=lo,interpolate=True,color=colors[1],alpha=.2,label='Feasible interval (interpolated)')
best=int(np.argmax(hi-lo));ax.scatter(th[best],hi[best],s=80,facecolor='none',edgecolor='black',linewidth=1.2,zorder=5,label='Selected tested share')
ax.xaxis.set_major_formatter(PercentFormatter(1));ax.set(xlabel='Swapped gross-revenue share',ylabel='Fixed rate (A$ thousand/MW-year)');ax.legend(frameon=False,loc='upper left');fig.savefig(F/'participation.pdf');fig.savefig(F/'participation.png',dpi=200);plt.close(fig)
print('Wrote',len(list(T.glob('*.tex'))),'table/macro files and',len(list(F.glob('*.pdf'))),'vector figures')
