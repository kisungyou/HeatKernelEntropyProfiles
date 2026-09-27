"""Run fixed-design simulations and output machine-readable results and figures.

Usage: python code/reproduce_revision.py [--smoke] [--output runs/full]
Reproduction requires Python 3.11+, NumPy, SciPy, Matplotlib. No network/data download.
"""
import argparse,csv,json,time,platform,sys,math
from pathlib import Path
import numpy as np
import scipy
from scipy.special import eval_legendre, spherical_in
from scipy.integrate import quad
from scipy.stats import norm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from heat_profile import *

ANGLES=np.array([10.,20.,35.,55.,75.]);TIMES=time_grid(ANGLES)
DELTA=.05;EPS=np.log(1.5);SEED=20260916
LAWS=['uniform','near_uniform','vmf','mixture']


def serial(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,(np.integer,np.floating,np.bool_)):return x.item()
 raise TypeError(type(x).__name__)


def dump(path,x):path.write_text(json.dumps(x,default=serial,indent=2)+'\n')


def csvout(path,rows):
 with path.open('w',newline='') as f:
  out=csv.DictWriter(f,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)


def validation(out):
 rng=np.random.default_rng(7321);X=sample_vmf(8,2,rng);w=np.arange(1,9,dtype=float);w/=w.sum()
 K,c,e,L=pair_kernels(X,TIMES);ell=np.arange(L+1)
 p=profile(X,TIMES,w,np.arange(8),True);B=spectral_energies(X,w,L)
 spectral=np.exp(-2*TIMES[:,None]*ell*(ell+1))@B
 perm=rng.permutation(8);pp=profile(X[perm],TIMES,w[perm],perm,True)
 split=profile(np.repeat(X,3,axis=0),TIMES,np.repeat(w/3,3),np.repeat(np.arange(8),3),True)
 Q,_=np.linalg.qr(rng.normal(size=(3,3)));rot=profile(X@Q,TIMES,w,np.arange(8),True)
 errs={'pair_spectral_max':np.max(abs(p['raw']-spectral)),
       'permutation_max':np.max(abs(p['raw']-pp['raw'])),
       'duplicate_descriptive_max':np.max(abs(p['raw']-split['raw'])),
       'duplicate_inferential_max':np.max(abs(p['off']-split['off'])),
       'rotation_max':np.max(abs(p['raw']-rot['raw'])),
       'numerical_envelope_max':e.max(),'analytic_tail_max':max(tail_bound(float(t),L) for t in TIMES),'degree':L}
 assert max(v for k,v in errs.items() if k.endswith('_max'))<1e-8
 a=profile(X[:1],TIMES);assert np.max(abs(a['descriptive_number']-1))<1e-12
 U=np.array([[0,0,1.],[0,0,-1.]])
 two=profile(U,TIMES,[.4,.6],[0,1],True)
 cross=np.exp(-2*TIMES[:,None]*ell*(ell+1))@((2*ell+1)*(-1.)**ell)
 assert np.max(abs(two['raw']-(.52*c+.48*cross)))<1e-11
 assert np.max(abs(two['off']-cross))<1e-11
 checks=[]
 for kind,fn in [
  ('negative_weights',lambda:validate(X,np.array([-1]+[2/7]*7))),
  ('unnormalized_weights',lambda:validate(X,np.ones(8))),
  ('missing_units',lambda:independent_units(X,w,None,True)),
  ('informative_weights',lambda:independent_units(X,w,np.arange(8),False)),
  ('single_unit',lambda:profile(X[:1],TIMES,unit_ids=[1],deterministic_weights=True)),
  ('inconsistent_split',lambda:profile(X,TIMES,w,np.zeros(8),True))]:
  try:fn();raise AssertionError(kind+' not rejected')
  except ValueError:checks.append(kind)
 zero=profile(np.r_[X,X[:1]],TIMES,np.r_[w,0]);assert np.max(abs(zero['raw']-p['raw']))<1e-12
 # Coincident independent observations retain separate units.
 atom=profile(np.repeat(X[:1],4,axis=0),TIMES,unit_ids=np.arange(4),deterministic_weights=True)
 assert atom['units']==4 and np.max(abs(atom['off']-c))<1e-10
 # Exact enumeration verifies ordered-pair factor and deterministic-weight variance.
 wt=np.array([.1,.3,.6]);pi=.37;n=3;kw=pair_kernels(U,TIMES)[0]
 pops=pi*pi*kw[:,0,0]+2*pi*(1-pi)*kw[:,0,1]+(1-pi)**2*kw[:,1,1]
 a=pi*kw[:,:,0]+(1-pi)*kw[:,:,1];h=a-pops[:,None]
 z1=pi*h[:,0]**2+(1-pi)*h[:,1]**2
 R=kw-pops[:,None,None]-h[:,:,None]-h[:,None,:]
 prob=np.array([pi,1-pi]);z2=np.einsum('i,kij,j->k',prob,R**2,prob)
 S=wt@wt;q=1-S;H=np.sum(wt**2*(1-wt)**2);J=S*S-np.sum(wt**4)
 pred=(4*H*z1+2*J*z2)/(q*q)
 values=[];probs=[]
 for code in range(8):
  ix=np.array([(code>>j)&1 for j in range(3)]);pr=np.prod(prob[ix]);XX=U[ix]
  values.append(profile(XX,TIMES,wt,np.arange(3),True)['off']);probs.append(pr)
 values=np.array(values);probs=np.array(probs)
 actual=probs@(values-pops)**2
 errs['weighted_exact_enumeration_variance_error']=np.max(abs(actual-pred))
 assert np.allclose(actual,pred,rtol=2e-12,atol=1e-11)
 # Independent scipy Bessel evaluation validates the positive-series implementation.
 for kap in [.3,4,12]:
  mom=vmf_moments(kap,30);other=spherical_in(np.arange(31),kap)/spherical_in(0,kap)
  assert np.max(abs(mom-other))<1e-13
 # Same profile, nonisometric circle laws, differing Fourier phase.
 theta=np.arange(2048)*2*np.pi/2048
 cf=np.fft.rfft(1+.2*np.cos(theta)+.3*np.cos(2*theta))/2048
 cg=np.fft.rfft(1+.2*np.cos(theta)+.3*np.sin(2*theta))/2048
 ff=1+2*np.exp(-2*TIMES[:,None]*np.arange(1,20)**2)@abs(cf[1:20])**2
 gg=1+2*np.exp(-2*TIMES[:,None]*np.arange(1,20)**2)@abs(cg[1:20])**2
 circle_max=np.max(abs(ff-gg))
 assert circle_max<1e-14 and abs(cf[2]-cg[2])>.1
 errs['circle_equal_energy_profile_error']=circle_max
 dump(out/'unit_checks.json',{'passed':True,'rejected_cases':checks,'errors':errs})
 return errs


def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--reps',type=int,default=None,help='main repetitions (published: 500)')
 parser.add_argument('--paired-reps',type=int,default=None,help='n=1200 paired repetitions (published: 500)')
 parser.add_argument('--convergence-reps',type=int,default=None,help='full-U check repetitions (published: 50)')
 parser.add_argument('--weighted-reps',type=int,default=None,help='unequal-weight repetitions (published: 200)')
 parser.add_argument('--smoke',action='store_true',help='use two repetitions in every repeated study; not manuscript results')
 parser.add_argument('--output',type=Path,default=None,help='output root; defaults to runs/full or runs/smoke')
 args=parser.parse_args()
 for name,default in [('reps',500),('paired_reps',500),('convergence_reps',50),('weighted_reps',200)]:
  value=getattr(args,name)
  if value is None:value=2 if args.smoke else default
  if value<2:parser.error(name.replace('_','-')+' must be at least two')
  setattr(args,name,value)
 root=args.output or Path(__file__).resolve().parent.parent/'runs'/('smoke' if args.smoke else 'full')
 root.mkdir(parents=True,exist_ok=True)
 out=root/'results';fig=root/'figures';out.mkdir(exist_ok=True);fig.mkdir(exist_ok=True)
 start=time.perf_counter();rng=np.random.default_rng(SEED)
 dump(out/'run_status.json',{'complete':False,'status':'running'})
 # Frozen design is saved before the simulation draws.
 dump(out/'design.json',{'seed':SEED,'main_repetitions':args.reps,'n':[100,300],'laws':LAWS,'angles_degrees':ANGLES,'delta':DELTA,'multiplicative_tolerance':1.5,'heat_truncation_tolerance':1e-10,'arithmetic':'binary64 IEEE round-to-nearest; positive Decimal70 coefficient conversion; Chebyshev recurrence forward-error envelope','reference_tolerance':1e-12,'paired_n1200_repetitions':args.paired_reps,'full_u_convergence_repetitions':args.convergence_reps,'unequal_weight_repetitions':args.weighted_reps,'run_kind':'smoke' if args.smoke else 'full' if (args.reps,args.paired_reps,args.convergence_reps,args.weighted_reps)==(500,500,50,200) else 'custom','mixture_component_design':'iid Bernoulli(1/2), not fixed component counts','scope':'known unit sphere, iid observations, equal weights; deterministic unequal weights only for analytic and BD checks','python':sys.version,'platform':platform.platform(),'numpy':np.__version__,'scipy':scipy.__version__,'matplotlib':matplotlib.__version__})
 checks=validation(out);summary=[];by_scale=[];arrays={};timings=[]
 for n in [100,300]:
  for law in LAWS:
   ref,re=reference(law,TIMES);raws=[];offs=[];pcs=[];lo=[];hi=[];sels=[];reports=[];rads=[];bds=[];fs=[];walds=[]
   st=time.perf_counter()
   for b in range(args.reps):
    X=sample_law(law,n,rng);K,c,e,L=pair_kernels(X,TIMES)
    raw=K.mean(axis=(1,2));off=(n*raw-c)/(n-1)
    band=paired_band(K,c,e,DELTA,EPS)
    bd=intervals(off,bd_radius(np.ones(n)/n,c+e,DELTA,len(TIMES)),c,e)
    F={'uniform':1,'near_uniform':.3*np.exp(.3)/np.sinh(.3),'vmf':4*np.exp(4)/np.sinh(4),'mixture':4/np.tanh(4)}[law]
    ct2=pair_kernels(X[:1],2*TIMES)[1]
    vf=4*F*F/n+2*F*ct2/(n*(n-1));fb=intervals(off,np.sqrt(len(TIMES)*vf/DELTA),c,e)
    # Deliberately naive first-projection normal comparator. Not our inference.
    row=(K.sum(axis=2)-c[:,None])/(n-1)
    sd=2*row.std(axis=1,ddof=1)/np.sqrt(n)
    wr=norm.ppf(1-DELTA/(2*len(TIMES)))*sd
    wb=intervals(off,wr,c,e)
    raws.append(raw);offs.append(off);pcs.append(band['center']);lo.append(band['lower']);hi.append(band['upper']);sels.append(band['selected']);reports.append(band['N_report']);rads.append(band['radius'])
    bds.append(np.all((bd['lower']<=ref+re)&(bd['upper']>=ref-re)));fs.append(np.all((fb['lower']<=ref+re)&(fb['upper']>=ref-re)))
    walds.append(np.all((wb['lower']<=ref+re)&(wb['upper']>=ref-re)))
   raw=np.array(raws);off=np.array(offs);pc=np.array(pcs);low=np.array(lo);high=np.array(hi);sel=np.array(sels);rep=np.array(reports);rad=np.array(rads)
   cov=np.all((low<=ref+re)&(high>=ref-re),axis=1)
   false=np.any(sel&(np.abs(np.log(rep/(c/ref)))>EPS+1e-10),axis=1)
   row={'law':law,'n':n,'repetitions':args.reps,'paired_simultaneous_coverage':cov.mean(),'coverage_mcse':np.sqrt(cov.mean()*(1-cov.mean())/args.reps),'zero_failure_upper_95':1-.05**(1/args.reps) if cov.all() else None,'mean_certified_scales':sel.sum(axis=1).mean(),'false_certification_rate':false.mean(),'false_rate_mcse':np.sqrt(false.mean()*(1-false.mean())/args.reps),'bd_coverage':np.mean(bds),'known_F_coverage':np.mean(fs),'naive_wald_coverage':np.mean(walds),'mean_max_A_width':(high-low).max(axis=1).mean(),'seconds':time.perf_counter()-st}
   summary.append(row);print(row,flush=True)
   for j,angle in enumerate(ANGLES):
    by_scale.append({'law':law,'n':n,'angle':angle,'truth_A':ref[j],'reference_error':re[j],'c':c[j],'raw_bias':raw[:,j].mean()-ref[j],'raw_bias_exact':(c[j]-ref[j])/n,'raw_mse':np.mean((raw[:,j]-ref[j])**2),'off_bias':off[:,j].mean()-ref[j],'off_mse':np.mean((off[:,j]-ref[j])**2),'off_variance':off[:,j].var(ddof=1),'paired_mse':np.mean((pc[:,j]-ref[j])**2),'A_width_mean':np.mean(high[:,j]-low[:,j]),'certification_rate':sel[:,j].mean(),'paired_radius_mean':rad[:,j].mean()})
   arrays[f'{law}_{n}_raw']=raw;arrays[f'{law}_{n}_off']=off;arrays[f'{law}_{n}_paired']=pc
   arrays[f'{law}_{n}_lower']=low;arrays[f'{law}_{n}_upper']=high;arrays[f'{law}_{n}_selected']=sel
   timings.append({'component':'full_grid_and_intervals','n':n,'law':law,'repetitions':args.reps,'seconds':row['seconds']})
   csvout(out/'coverage.csv',summary);csvout(out/'scale_metrics.csv',by_scale)
 np.savez_compressed(out/'replicates.npz',**arrays)
 # n=1200 reporting uses disjoint pairs only; no fictitious full U rate claim.
 large=[]
 for law in LAWS:
  ref,re=reference(law,TIMES);covs=[];sels=[];false=[];reject=[];st=time.perf_counter()
  for b in range(args.paired_reps):
   X=sample_law(law,1200,rng);Y,c,e,L=paired_kernels(X,TIMES);bd=paired_values_band(Y,c,e)
   covs.append(np.all((bd['lower']<=ref+re)&(bd['upper']>=ref-re)));sels.append(bd['selected'])
   false.append(np.any(bd['selected']&(np.abs(np.log(bd['N_report']/(c/ref)))>EPS+1e-10)))
   reject.append((bd['lower']>1)&bd['selected'])
  large.append({'law':law,'n':1200,'repetitions':args.paired_reps,'coverage':np.mean(covs),'certification_rates':np.mean(sels,axis=0),'mean_certified_scales':np.array(sels).sum(axis=1).mean(),'false_certification_rate':np.mean(false),'certified_nonuniformity_rates':np.mean(reject,axis=0),'seconds':time.perf_counter()-st})
 dump(out/'n1200_reporting.json',large)
 # Full-U convergence is a separately labelled, smaller 50-rep check.
 conv=[]
 for law in ['uniform','vmf']:
  ref,_=reference(law,TIMES);values=[];st=time.perf_counter()
  for b in range(args.convergence_reps):
   X=sample_law(law,1200,rng);K,c,e,L=pair_kernels(X,TIMES);raw=K.mean(axis=(1,2));values.append((1200*raw-c)/1199)
  values=np.array(values)
  conv.append({'law':law,'n':1200,'repetitions':args.convergence_reps,'off_bias':values.mean(axis=0)-ref,'off_mse':np.mean((values-ref)**2,axis=0),'seconds':time.perf_counter()-st})
 dump(out/'convergence.json',conv)
 # Uniform exact moments across the entire grid, including canonical variance.
 uniform_checks=[]
 c2=pair_kernels(np.array([[0,0,1.]]),2*TIMES)[1]
 for n in [100,300]:
  raw=arrays[f'uniform_{n}_raw'];off=arrays[f'uniform_{n}_off'];exact=2*(c2-1)/(n*(n-1))
  for j,a in enumerate(ANGLES):
   uniform_checks.append({'n':n,'angle':a,'mean_off':off[:,j].mean(),'mean_standardized_error':(off[:,j].mean()-1)/np.sqrt(exact[j]/args.reps),'variance_empirical':off[:,j].var(ddof=1),'variance_exact':exact[j],'variance_ratio':off[:,j].var(ddof=1)/exact[j]})
 csvout(out/'uniform_moments.csv',uniform_checks)
 # Known-target particle reporting and isometry negative control.
 taskrng=np.random.default_rng(70017);target='mixture';target_ref,_=reference(target,TIMES)
 base=sample_law(target,300,taskrng);small=sample_law(target,30,taskrng);rot=base[:,[2,1,0]].copy()
 conditions=[('iid_target_30_ancestors',small,300,target),('iid_target_300',base,300,target),('iid_target_1200',sample_law(target,1200,taskrng),1200,target),('concentrated_correct_target',sample_law('concentrated',300,taskrng),300,'concentrated'),('missing_component',sample_law('vmf',300,taskrng),300,target),('rotated_target',rot,300,target)]
 tasks=[]
 for label,X,labels,intended in conditions:
  n=len(X);K,c,e,L=pair_kernels(X,TIMES);raw=K.mean(axis=(1,2));off=(n*raw-c)/(n-1);band=paired_band(K,c,e)
  actual='vmf' if label=='missing_component' else ('concentrated' if intended=='concentrated' else target)
  truth,_=reference(actual,TIMES);ref,_=reference(intended,TIMES)
  embed=target_embedding(X,intended,TIMES)
  mmd=raw+ref-2*embed.mean(axis=1)
  tasks.append({'condition':label,'independent_units':n,'labels':labels,'label_weight_ess':labels,'label_entropy_perplexity':labels,'raw_A':raw,'off_A':off,'descriptive_N':c/raw,'population_N':c/truth,'selected_angles':ANGLES[band['selected']],'N_lower':band['N_lower'],'N_upper':band['N_upper'],'N_report':band['N_report'],'max_target_profile_error':np.max(abs(truth-ref)),'target_MMD2_empirical':mmd,'mean_vector_length':np.linalg.norm(X.mean(axis=0)),'B2':7.5*np.sum((X.T@X/n-np.eye(3)/3)**2)})
 dump(out/'particle_task.json',tasks)
 # Heat and matched geodesic-Gaussian similarity, both with paired EB.
 # Uniform-normalized Gaussian power has range [0,1/z] and diagonal 1/z.
 baseline=[];X=base;n=len(X);dist=np.arccos(np.clip(X@X.T,-1,1));KH,c,e,L=pair_kernels(X,TIMES)
 for j,angle in enumerate(ANGLES):
  alpha=np.deg2rad(angle);Z=np.exp(-(dist/alpha)**2)
  z,zerr=quad(lambda th:.5*np.exp(-(th/alpha)**2)*np.sin(th),0,np.pi,epsabs=1e-13,epsrel=1e-13)
  KG=Z/z;cg=1/z
  heat_raw=KH[j].mean();heat_off=(n*heat_raw-c[j])/(n-1)
  gauss_raw=KG.mean();gauss_off=(n*gauss_raw-cg)/(n-1)
  heatband=paired_band(KH,c,e)
  # Same K=5 multiplicity allocation for each comparison profile.
  Y=KG[np.arange(0,n,2),np.arange(1,n,2)][None,:];M=n//2;logq=np.log(4*len(ANGLES)/DELTA)
  rg=np.sqrt(2*Y.var(ddof=1)*logq/M)+7*cg*logq/(3*(M-1))
  gerr=zerr/z**2+1e-12
  gl=max(0,Y.mean()-rg-gerr);gu=min(cg+gerr,Y.mean()+rg+gerr)
  if gl>gu:gl=0;gu=cg+gerr
  gnlo=max(0,cg-gerr)/gu;gnhi=(cg+gerr)/gl if gl>0 else float('inf')
  gb={'selected':[np.log(gnhi/gnlo)<=2*EPS],'N_lower':[gnlo],'N_upper':[gnhi]}
  S=KH[j]/c[j]
  baseline.append({'angle':angle,'heat_raw_N':c[j]/heat_raw,'heat_off_N':c[j]/max(1,heat_off),'gaussian_raw_N':1/Z.mean(),'gaussian_off_N':cg/gauss_off if gauss_off>0 else float('inf'),'heat_certified':heatband['selected'][j],'gaussian_certified':gb['selected'][0],'heat_vendi2':1/np.mean(S*S),'gaussian_normalization':z,'gaussian_quadrature_error':zerr,'heat_N_lower':heatband['N_lower'][j],'heat_N_upper':heatband['N_upper'][j],'gaussian_N_lower':gb['N_lower'][0],'gaussian_N_upper':gb['N_upper'][0]})
 csvout(out/'baselines.csv',baseline)
 # Deterministic unequal-weight moment/BD sensitivity; no paired claim for weights.
 unequal=[];n=100;w=np.arange(1,n+1,dtype=float);w/=w.sum();S=w@w;q=1-S;H=np.sum(w*w*(1-w)**2);J=S*S-np.sum(w**4)
 vals=[];covers=[]
 for b in range(args.weighted_reps):
  X=sample_law('uniform',n,rng);K,c,e,L=pair_kernels(X,TIMES);raw=np.einsum('i,kij,j->k',w,K,w);off=(raw-S*c)/q
  band=intervals(off,bd_radius(w,c+e,DELTA,len(TIMES)),c,e);covers.append(np.all((band['lower']<=1)&(band['upper']>=1)));vals.append(off)
 vals=np.array(vals);exact=2*J*(c2-1)/(q*q)
 dump(out/'unequal_weights.json',{'n':n,'repetitions':args.weighted_reps,'weights':'w_i = 2 i/[n(n+1)]','S':S,'H':H,'J':J,'off_mean':vals.mean(axis=0),'variance_empirical':vals.var(axis=0,ddof=1),'variance_exact':exact,'bd_simultaneous_coverage':np.mean(covers)})
 # Separate runtime accounting on representative n=300, no null simulation needed by the confidence method.
 X=base;w=np.ones(300)/300;stats={}
 for component,fun in [('dot_products',lambda:X@X.T),('spectral_energies',lambda:spectral_energies(X,w,L)),('full_pair_grid',lambda:pair_kernels(X,TIMES)),('paired_grid',lambda:paired_kernels(X,TIMES)),('paired_confidence_given_kernels',lambda:paired_band(KH,c,e))]:
  ts=[]
  for _ in range(9):
   t0=time.perf_counter();fun();ts.append(time.perf_counter()-t0)
  stats[component]={'median_seconds':np.median(ts),'min_seconds':min(ts)}
 stats['null_simulation']='not used by confidence procedure';stats['degree']=L;stats['grid_size']=len(TIMES);stats['numerical_envelope_max']=float(e.max());stats['analytic_tail_max']=max(tail_bound(float(t),L) for t in TIMES)
 dump(out/'timings.json',stats)
 make_figures(root,summary,by_scale,tasks,large,baseline)
 dump(out/'run_status.json',{'complete':True,'total_seconds':time.perf_counter()-start,'unit_checks_passed':True})
 print('COMPLETE',time.perf_counter()-start,flush=True)


def make_figures(root,summary,metrics,tasks,large,baseline,sampling_only=False):
 plt.rcParams.update({'font.family':'serif','font.size':9,'axes.titlesize':9,'axes.labelsize':9,'legend.fontsize':8,'xtick.labelsize':8,'ytick.labelsize':8,'pdf.fonttype':42,'ps.fonttype':42})
 # A separate legend row keeps every entry below its own panel and x-label.
 fig,panels=plt.subplots(2,3,figsize=(7.0,2.95),gridspec_kw={'height_ratios':[1,.25]},constrained_layout=True)
 ax=panels[0];legend_ax=panels[1]
 for panel in legend_ax:panel.set_axis_off()
 legends=[]
 for n,color in [(100,'#bf5b17'),(300,'#2166ac')]:
  rows=[r for r in metrics if r['n']==n and r['law']=='uniform'];ang=np.array([r['angle'] for r in rows])
  ax[0].plot(ang,[r['raw_bias'] for r in rows],'o-',c=color,label=f'raw, n={n}')
  ax[0].plot(ang,[r['off_bias'] for r in rows],'x--',c=color,label=f'off, n={n}')
 ax[0].axhline(0,c='.7',lw=.7);ax[0].set(xlabel='Angular parameter (degrees)',ylabel='Bias in population power',title='Self-pairs dominate fine scales')
 legends.append(legend_ax[0].legend(*ax[0].get_legend_handles_labels(),loc='upper center',frameon=False,fontsize=8,ncols=2,handlelength=2.0,columnspacing=.8,handletextpad=.5,borderaxespad=0,labelspacing=.35))
 for law,color in [('uniform','#2166ac'),('vmf','#bf5b17'),('mixture','#5b8c45')]:
  rows=[r for r in metrics if r['n']==300 and r['law']==law]
  ax[1].plot(ang,[r['off_mse'] for r in rows],'o-',c=color,label={'uniform':'uniform','vmf':'vMF','mixture':'mixture'}[law])
 ax[1].set(yscale='log',xlabel='Angular parameter (degrees)',ylabel='Mean squared error',title='Full off-diagonal estimate')
 legends.append(legend_ax[1].legend(*ax[1].get_legend_handles_labels(),loc='upper center',frameon=False,fontsize=8,handlelength=2.5,borderaxespad=0,labelspacing=.35))
 for n,style,color in [(100,'o:','#bf5b17'),(300,'o-','#2166ac')]:
  rows=[r for r in metrics if r['n']==n and r['law']=='vmf']
  ax[2].plot(ang,[r['certification_rate'] for r in rows],style,c=color,label=f'n={n}')
 row=next(r for r in large if r['law']=='vmf');ax[2].plot(ang,row['certification_rates'],'o-',c='#5b8c45',label='n=1200')
 ax[2].set(ylim=(-.04,1.04),xlabel='Angular parameter (degrees)',ylabel='Certified fraction',title='Factor-1.5 reporting')
 legends.append(legend_ax[2].legend(*ax[2].get_legend_handles_labels(),loc='upper center',frameon=False,fontsize=8,handlelength=2.5,borderaxespad=0,labelspacing=.35))
 for a in ax:a.spines[['top','right']].set_visible(False)
 fig.canvas.draw()
 renderer=fig.canvas.get_renderer()
 legend_gaps=[]
 for panel,legend in zip(ax,legends):
  gap=panel.xaxis.label.get_window_extent(renderer).y0-legend.get_window_extent(renderer).y1
  if gap<4:raise RuntimeError('sampling-figure legend overlaps its panel x-label')
  legend_gaps.append(gap)
 fig.savefig(root/'figures/sampling_resolution.pdf',bbox_inches='tight');fig.savefig(root/'figures/sampling_resolution.png',dpi=220,bbox_inches='tight');plt.close(fig)
 if sampling_only:return {'figure_inches':[7.0,2.95],'legend_font_points':8,'legend_x_label_gaps_pixels':legend_gaps,'legend_entries':[[t.get_text() for t in legend.get_texts()] for legend in legends]}
 make_particle_figure(root,tasks)


def make_particle_figure(root,tasks):
 """Regenerate Figure 2 from saved task results without touching Figure 1."""
 plt.rcParams.update({'font.family':'serif','font.size':9,'axes.titlesize':9,'axes.labelsize':9,'legend.fontsize':8,'xtick.labelsize':8,'ytick.labelsize':8,'pdf.fonttype':42,'ps.fonttype':42})
 fig,ax=plt.subplots(1,3,figsize=(7.0,2.3),constrained_layout=True)
 colors=['#bf5b17','#2166ac','#5b8c45'];names=['iid_target_30_ancestors','iid_target_300','iid_target_1200']
 for name,color in zip(names,colors):
  row=next(r for r in tasks if r['condition']==name);N=np.asarray(row['descriptive_N'])
  ax[0].plot(ANGLES,N,'o-',c=color,label=f"{row['independent_units']} units")
  j=2;lo=np.asarray(row['N_lower'])[j];hi=np.asarray(row['N_upper'])[j]
  ix=names.index(name);ax[1].plot([lo,hi],[ix,ix],c=color,lw=2);ax[1].plot(np.sqrt(lo*hi),ix,'o',c=color,mfc=color if 35. in row['selected_angles'] else 'white')
 ax[0].set(xlabel='Angular parameter (degrees)',ylabel='Observed geometric number',title='Observed geometry');ax[0].legend(frameon=False,fontsize=7)
 ax[1].set(yticks=[0,1,2],yticklabels=['30 units','300 units','1200 units'],xlabel='Population geometric number',title='Population intervals at 35 degrees')
 ref=next(r for r in tasks if r['condition']=='iid_target_300')['population_N'][2];ax[1].axvline(ref,c='.4',ls='--',lw=1)
 for name,color in [('iid_target_300','#2166ac'),('rotated_target','#a23b72'),('missing_component','#bf5b17')]:
  row=next(r for r in tasks if r['condition']==name)
  ax[2].plot(ANGLES,row['target_MMD2_empirical'],'o-',c=color,label={'iid_target_300':'target sample','rotated_target':'reoriented target','missing_component':'missing component'}[name])
 ax[2].set(xlabel='Angular parameter (degrees)',ylabel='Squared MMD to target',title='Target fidelity')
 ax[2].legend(frameon=False,fontsize=6.5)
 for a in ax:a.spines[['top','right']].set_visible(False)
 fig.savefig(root/'figures/particle_reporting.pdf',bbox_inches='tight');fig.savefig(root/'figures/particle_reporting.png',dpi=220,bbox_inches='tight');plt.close(fig)

if __name__=='__main__':main()
