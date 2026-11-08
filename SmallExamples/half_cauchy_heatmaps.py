#!/usr/bin/env python3
"""Variance-prior ESS heatmaps: Reimherr, Jones, CP. No Wiesenfarth panels.

Model: X|mu,theta ~ Normal(mu,theta), mu|theta ~ Normal(mu0,tau0^2*theta).
Target: IG(a,b), density proportional to theta^(-a-1)*exp(-b/theta).
Baseline: sqrt(theta)~Half-Cauchy(A), induced theta density
          A/[pi*sqrt(theta)*(A^2+theta)]. The conditional mu prior is shared.
mu is analytically integrated out before posterior comparisons on theta.

Defaults: N=20, a=3, mu0=0, tau0=1; b=geomspace(.01,100,30),
A=geomspace(.1,50,20); obs_reps=20, ess_reps=100; data Normal(0,1).
Reimherr inner samp_reps=100 is terminal-controlled for this MCMC-intensive
model. Increase it for final results (e.g. --samp-reps 10000).
All Monte Carlo estimates have sampling error. L=1000, burn-in=250.

Reimherr: minimize |U_target(N)-U_base(N+m)|, -N<m<N, with loss
posterior variance+(posterior mean-reference)^2. The reference is the observed
baseline posterior mean. Average loss over inner datasets BEFORE minimizing.
Target moments are analytic. Baseline moments use actual auxiliary Gibbs MCMC.
The baseline variance is infinite for n<=3: those candidates are NA.

Jones: observed target versus baseline augmented by m; observed baseline
versus target augmented by m; 0<=m<N. Each branch uses a separate latent pair
(mu*,theta*) from its own observed posterior, shared over a nested Y path.
W2 uses sorted actual MCMC draws, with a positive sign for baseline augmentation.
The positive branch wins equal branch minima; within-branch ties use the middle
rank, averaging the middle two candidates when even.

CP: fixed observed baseline P versus target Q on nested Y^(N-m), -N<m<N.
For two-sided truncation A=HPD(P) intersection HPD(Q), r1=P(A), r2=Q(A).
For one-sided truncation A=HPD(Q), r1=P(A), r2=1-alpha.
Loss 1: (1-alpha-min(r1,r2))^2+(r1-r2)^2.
Loss 2: (1-alpha-min(1-alpha,r1))^2+(1-alpha-min(1-alpha,r2))^2.
HPD thresholds use the alpha quantile of posterior log densities evaluated on
MCMC draws ON THE THETA SCALE. Coverage uses density-membership counts.
If every candidate has zero estimated overlap, CP is NA.

--sampling controls Reimherr and CP (default: bootstrap). For predictive, one baseline posterior
pair is drawn per ESS replicate; Reimherr's inner datasets share that pair.
bootstrap resamples X; plugin samples at (mu_b_hat,theta_b_hat).
Jones retains the two branch-specific predictive distributions described above.
The observed datasets and derived random streams are shared across the grid.

Run full sweep: python3 half_cauchy_heatmaps.py --n-jobs 4
Small check: python3 half_cauchy_heatmaps.py --b-grid 2 --A-grid 2 \
  --obs-reps 1 --ess-reps 1 --samp-reps 8 --L 256 --burn-in 64 \
  --n-jobs 1 --output-dir results/check
Replot: python3 half_cauchy_heatmaps.py --plot-only
Checkpoints save after each (A, observed-dataset) task. Rerunning the same
configuration resumes. Use another output folder for a different configuration.
Missing cells are grey; averaging omits NA. Saved results include raw ESS,
minimum losses, observed datasets, configuration, and completion masks.
Only task-complete results are plotted. PNG/PDF saved, no viewer opened.
Requires Python 3.10+, numpy, scipy, matplotlib.
"""
from pathlib import Path
import argparse
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, SymLogNorm
from matplotlib.ticker import LogLocator, LogFormatterMathtext

METHODS = ('Reimherr', 'Jones', 'CP')
PREFIX = 'half_cauchy_RH_Jones_CP'


def rng_for(c, o, e, stream):
    # Deliberately omit b and A: pair grid comparisons using common streams.
    return np.random.default_rng(np.random.SeedSequence([c['sampling_seed'], o, e, stream]))


def statistics(y, c):
    """Prefix likelihoods after integrating mu: theta^(-n/2)*exp(-t/theta)."""
    y = np.asarray(y)
    n = np.arange(1, y.shape[-1]+1)
    sums = np.cumsum(y, axis=-1)
    squares = np.cumsum(y*y, axis=-1)
    means = sums/n
    scatter = np.maximum(0, squares-sums*means)
    m0 = 1/c['tau0']**2
    t = .5*(scatter + m0*n/(m0+n)*(means-c['mu0'])**2)
    return n, sums, t


def base_chain(n, t, A, c, rng, store=True):
    """Collapsed auxiliary Gibbs; theta|xi~IG((n+1)/2,t+1/xi).

    Half-Cauchy hierarchy: theta|xi~IG(1/2,1/xi), xi~IG(1/2,1/A^2).
    xi|theta~IG(1,1/A^2+1/theta). No independence sampling or quadrature.
    """
    n, t = np.broadcast_arrays(np.asarray(n, float), np.asarray(t, float))
    proper = (t > 0) | (n < 1)
    t = np.where(proper, t, 1.)  # Mask improper zero-scatter likelihoods after sampling.
    theta = np.maximum((t + .5*A*A)/(.5*n+1.5), np.finfo(float).tiny)
    inv_xi = 1/(1/A**2+1/theta)
    draws = np.empty((c['L'],)+n.shape) if store else None
    mean = np.zeros(n.shape)
    m2 = np.zeros(n.shape)
    for i in range(c['burn_in']+c['L']):
        theta = (t+inv_xi)/rng.gamma((n+1)/2)
        inv_xi = rng.gamma(1.0, size=n.shape)/(1/A**2+1/theta)
        if not np.all(np.isfinite(theta)) or np.any(theta <= 0):
            raise FloatingPointError('Invalid baseline Gibbs draw; inspect parameter scales.')
        if i >= c['burn_in']:
            j = i-c['burn_in']
            if store:
                draws[j] = theta
            else:
                delta = theta-mean
                mean += delta/(j+1)
                m2 += delta*(theta-mean)
    if store:
        return np.where(proper[None, ...], draws, np.nan)
    # Population variance of the empirical posterior draw distribution.
    # Analytic existence conditions, rather than a finite but misleading sample value.
    return np.where(proper & (n>1), mean, np.nan), np.where(proper & (n>3), m2/c['L'], np.nan)


def target_chain(n, t, b, c, rng):
    """Actual Gibbs chain using the latent conditional normal mean.

    With alpha=a+n/2 and beta=b+t, auxiliary standardized mean draw Z~N(0,1)
    gives theta_new | theta,Z ~ IG(alpha+1/2,beta+theta*Z^2/2).
    Its stationary marginal is exactly IG(alpha,beta).
    """
    alpha, beta = np.broadcast_arrays(c['a']+np.asarray(n)/2, np.asarray(b)+t)
    theta = beta/(alpha+1)
    draws = np.empty((c['L'],)+alpha.shape)
    for i in range(c['burn_in']+c['L']):
        z = rng.normal(size=alpha.shape)
        theta = (beta+.5*theta*z*z)/rng.gamma(alpha+.5)
        if not np.all(np.isfinite(theta)) or np.any(theta <= 0):
            raise FloatingPointError('Invalid target Gibbs draw; inspect parameter scales.')
        if i >= c['burn_in']:
            draws[i-c['burn_in']] = theta
    return draws


def logbase(theta, n, t, A):
    return -(.5*n+.5)*np.log(theta)-t/theta-np.log(A*A+theta)


def logtarget(theta, n, t, b, c):
    return -(c['a']+.5*n+1)*np.log(theta)-(b+t)/theta


def choose(loss, candidates):
    good = np.isfinite(loss)
    if not good.any():
        return np.nan, np.nan
    best = np.min(loss[good])
    tied = np.asarray(candidates)[good & (loss == best)]
    tied = np.sort(tied)
    return float(np.median(tied)), float(best)


def latent(c, sums, draws, rng):
    theta = float(draws[rng.integers(len(draws))])
    m0 = 1/c['tau0']**2
    mu_hat = (m0*c['mu0']+sums)/(m0+c['N'])
    return mu_hat+np.sqrt(theta/(m0+c['N']))*rng.normal(), theta


def pseudo(c, X, pair, reference, size, rng):
    if c['sampling'] == 'bootstrap':
        return rng.choice(X, size=size, replace=True)
    if c['sampling'] == 'plugin':
        m0 = 1/c['tau0']**2
        mu = (m0*c['mu0']+X.sum())/(m0+c['N'])
        theta = reference
    else:
        mu, theta = pair
    return rng.normal(mu, np.sqrt(theta), size=size)


def reimherr(c, X, A, b, reference, pair, o, e):
    N = c['N']
    K = 2*N-1
    n = np.arange(1, K+1)
    valid = n > 3  # Half-Cauchy baseline posterior variance exists only for n>3.
    ub = np.zeros(valid.sum())
    up = np.zeros(len(b))
    data_rng, chain_rng = rng_for(c,o,e,20), rng_for(c,o,e,21)
    alpha = c['a']+N/2
    for begin in range(0,c['samp_reps'],c['inner_batch']):
        count = min(c['inner_batch'], c['samp_reps']-begin)
        y = pseudo(c,X,pair,reference,(count,K),data_rng)
        _, _, t = statistics(y,c)
        means, variances = base_chain(n[valid][None,:],t[:,valid],A,c,chain_rng,store=False)
        ub += np.sum(variances+(means-reference)**2,axis=0)
        rates = b[:,None]+t[:,N-1][None,:]
        if alpha > 2:
            up += np.sum(rates**2/((alpha-1)**2*(alpha-2))
                         +(rates/(alpha-1)-reference)**2,axis=1)
        else:
            up[:] = np.nan
    up /= c['samp_reps']
    ub /= c['samp_reps']
    return np.array([choose(np.abs(u-ub),n[valid]-N) for u in up])


def w2(p, q):
    # Exact distance between empirical distributions; finite posterior MCMC estimate.
    return np.sqrt(np.mean((np.sort(p,axis=0)-np.sort(q,axis=0))**2,axis=0))


def jones(c, X, A, b, observed_base, observed_t, observed_sum, o, e):
    N = c['N']
    B = len(b)
    n_extra = np.arange(1,N)
    m0 = 1/c['tau0']**2
    mean_n = (m0*c['mu0']+observed_sum)/(m0+N)
    pr, br = rng_for(c,o,e,30), rng_for(c,o,e,31)
    theta_plus = (b+observed_t)/pr.gamma(c['a']+N/2)
    mu_plus = mean_n+np.sqrt(theta_plus/(m0+N))*pr.normal()
    yp = mu_plus[:,None]+np.sqrt(theta_plus[:,None])*pr.normal(size=(1,N-1))
    mu_minus, theta_minus = latent(c,observed_sum,observed_base,br)
    ym = br.normal(mu_minus,np.sqrt(theta_minus),size=N-1)
    plus_data = np.concatenate((np.broadcast_to(X,(B,N)),yp),axis=1)
    minus_data = np.concatenate((X,ym))
    _, _, tp = statistics(plus_data,c)
    _, _, tm = statistics(minus_data,c)
    P = target_chain(N,observed_t,b,c,rng_for(c,o,e,32))
    plus = base_chain(N+n_extra[None,:],tp[:,N:],A,c,rng_for(c,o,e,33))
    minus = target_chain(N+n_extra[None,:],tm[None,N:],b[:,None],c,rng_for(c,o,e,34))
    d0 = w2(P,observed_base[:,None])
    dp = np.column_stack((d0,w2(P[:,:,None],plus)))
    dm = np.column_stack((d0,w2(observed_base[:,None,None],minus)))
    out = []
    for j in range(B):
        mp, lp = choose(dp[j],np.arange(N))
        mm, lm = choose(dm[j],np.arange(N))
        out.append((mp,lp) if lp <= lm else (-mm,lm))
    return np.asarray(out)


def cp(c, X, A, b, observed_base, observed_t, reference, pair, o, e):
    N = c['N']
    n = np.arange(1,2*N)
    y = pseudo(c,X,pair,reference,2*N-1,rng_for(c,o,e,40))
    _, _, t = statistics(y,c)
    q = target_chain(n[None,:],t[None,:],b[:,None],c,rng_for(c,o,e,41))
    p = observed_base[:,None,None]
    logpp = logbase(p,N,observed_t,A)
    logqq = logtarget(q,n[None,:],t[None,:],b[:,None],c)
    threshold_p = np.quantile(logpp,c['alpha'],axis=0)
    threshold_q = np.quantile(logqq,c['alpha'],axis=0)
    q_at_p = logtarget(p,n[None,:],t[None,:],b[:,None],c) >= threshold_q
    cap = 1-c['alpha']
    if c['cp_truncation'] == 'two-sided':
        r1 = np.mean((logpp>=threshold_p)&q_at_p,axis=0)
        r2 = np.mean((logqq>=threshold_q)&(logbase(q,N,observed_t,A)>=threshold_p),axis=0)
        r1, r2 = np.minimum(r1,cap), np.minimum(r2,cap)
    else:
        r1 = np.mean(q_at_p,axis=0)
        r2 = np.full(r1.shape,cap)
    if c['cp_loss'] == 1:
        loss = (cap-np.minimum(r1,r2))**2+(r1-r2)**2
    else:
        loss = (cap-np.minimum(cap,r1))**2+(cap-np.minimum(cap,r2))**2
    # No overlap at every candidate: report unidentifiable ESS instead of a midpoint.
    identified = np.any(r1>0,axis=1) if c['cp_truncation']=='one-sided' else np.any((r1+r2)>0,axis=1)
    return np.array([choose(row,N-n) if ok else (np.nan,np.nan)
                     for row,ok in zip(loss,identified)])


def task(payload):
    c, ia, o, A, b, X = payload
    _, sums, t = statistics(X,c)
    observed_t, observed_sum = float(t[-1]),float(sums[-1])
    base = base_chain(c['N'],observed_t,A,c,rng_for(c,o,0,10))
    raw = np.full((c['ess_reps'],len(b),3,2),np.nan)
    if not np.all(np.isfinite(base)):
        return ia,o,raw
    reference = float(base.mean())
    for e in range(c['ess_reps']):
        pair = latent(c,observed_sum,base,rng_for(c,o,e,11))
        raw[e,:,0] = reimherr(c,X,A,b,reference,pair,o,e)
        raw[e,:,1] = jones(c,X,A,b,base,observed_t,observed_sum,o,e)
        raw[e,:,2] = cp(c,X,A,b,base,observed_t,reference,pair,o,e)
    return ia,o,raw


def log_edges(values):
    z = np.log10(values)
    middle = (z[:-1]+z[1:])/2
    return 10**np.r_[z[0]-(middle[0]-z[0]),middle,z[-1]+(z[-1]-middle[-1])]


def summarize(raw):
    values = raw[...,0]
    count = np.sum(np.isfinite(values),axis=(1,2))
    total = np.nansum(values,axis=(1,2))
    means = np.divide(total,count,out=np.full(total.shape,np.nan),where=count>0)
    return means,count


def plot(c,raw,done,b,A,output_dir):
    means,count = summarize(raw)
    N=c['N']
    norm=SymLogNorm(linthresh=1.0,linscale=.25,base=10,vmin=-N,vmax=N)
    anchors=[(-N,'#8b0000'),(-.75*N,'#d95f0e'),(-.5*N,'#ef8a62'),
             (0,'white'),(.5*N,'#2166ac'),(N,'#084594')]
    cmap=LinearSegmentedColormap.from_list('ess_signed',[(float(norm(x)),v) for x,v in anchors])
    cmap.set_bad('#dddddd')
    with plt.rc_context({'font.size':12,'axes.titlesize':15,'axes.labelsize':13}):
        fig,axes=plt.subplots(1,3,figsize=(15,4.5),constrained_layout=True,sharey=True)
        for k,(ax,name) in enumerate(zip(axes,METHODS)):
            image=ax.pcolormesh(log_edges(b),log_edges(A),np.ma.masked_invalid(means[:,:,k]),
                                cmap=cmap,norm=norm,shading='flat')
            ax.set_xscale('log');ax.set_yscale('log')
            ax.set_title(f'ESS ({name})')
            ax.set_xlabel(r'$b$')
            ax.xaxis.set_major_locator(LogLocator(base=10))
            ax.yaxis.set_major_locator(LogLocator(base=10))
            ax.xaxis.set_major_formatter(LogFormatterMathtext(base=10))
            ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10))
            ax.tick_params(axis='y',labelleft=True)
            ax.grid(False)
        axes[0].set_ylabel(r'$A$')
        ticks=[-N,-N/2,0,N]
        fig.colorbar(image,ax=axes,ticks=ticks,label='Mean effective sample size')
        for extension in ('png','pdf'):
            path=output_dir/f'{PREFIX}.{extension}'
            fig.savefig(path,dpi=300,bbox_inches='tight')
            print(f'Saved {path}',flush=True)
        plt.close(fig)
    with (output_dir/f'{PREFIX}_summary.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['a','b','A','method','mean_ess','valid_estimates','completed_observed_datasets'])
        for ia,av in enumerate(A):
            for ib,bv in enumerate(b):
                for k,name in enumerate(METHODS):
                    val=means[ia,ib,k]
                    writer.writerow([c['a'],bv,av,name,val if np.isfinite(val) else 'NA',
                                     count[ia,ib,k],int(done[ia].sum())])
    print(f'Completed {done.sum()}/{done.size} (A, observation) tasks. '
          'Grey cells have no completed estimate.',flush=True)


def save(path,c,raw,done,b,A,X):
    temp=path.with_suffix('.tmp')
    with temp.open('wb') as f:
        np.savez_compressed(f,metadata=json.dumps(c,sort_keys=True),raw=raw,done=done,b=b,A=A,X=X)
    os.replace(temp,path)


def read(path):
    with np.load(path,allow_pickle=False) as f:
        return json.loads(str(f['metadata'])),f['raw'].copy(),f['done'].copy(),f['b'].copy(),f['A'].copy(),f['X'].copy()


def arguments():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    for name,default in [('N',20),('obs-reps',20),('ess-reps',100),('samp-reps',100),
                         ('L',1000),('burn-in',250),('b-grid',30),('A-grid',20),('inner-batch',32),
                         ('data-seed',20261015),('sampling-seed',20261031),('progress-messages',20)]:
        p.add_argument('--'+name,type=int,default=default)
    for name,default in [('a',3.),('mu0',0.),('tau0',1.),('b-min',.01),('b-max',100.),
                         ('A-min',.1),('A-max',50.),('alpha',.05),('true-mean',0.),('true-sd',1.)]:
        p.add_argument('--'+name,type=float,default=default)
    p.add_argument('--cp-loss',type=int,choices=(1,2),default=1)
    p.add_argument('--cp-truncation',choices=('two-sided','one-sided'),default='two-sided')
    p.add_argument('--sampling',choices=('predictive','bootstrap','plugin'),default='bootstrap')
    p.add_argument('--n-jobs',type=int,default=max(1,min(4,int(os.environ.get('SLURM_CPUS_PER_TASK',os.cpu_count() or 1)))))
    p.add_argument('--max-tasks',type=int,default=0,help='0 means all unfinished tasks; useful for bounded runs.')
    p.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parent/'results')
    p.add_argument('--plot-only',action='store_true')
    args=p.parse_args()
    c=vars(args).copy()
    for key in ('output_dir','plot_only','n_jobs','max_tasks','progress_messages'):
        c.pop(key)
    c['format_version']=1
    if min(c['obs_reps'],c['ess_reps'],c['samp_reps'],c['inner_batch'],args.n_jobs,args.progress_messages)<1:
        p.error('Replication, batch, worker and progress counts must be positive.')
    if c['N']<4 or c['L']<20 or c['burn_in']<0 or min(c['b_grid'],c['A_grid'])<2:
        p.error('Require N>=4, L>=20, burn-in>=0 and each grid dimension>=2.')
    if any(not np.isfinite(c[k]) for k in ('a','mu0','tau0','b_min','b_max','A_min','A_max','alpha','true_mean','true_sd')):
        p.error('All scalar parameters must be finite.')
    if not (0<c['b_min']<c['b_max'] and 0<c['A_min']<c['A_max'] and 0<c['alpha']<1
            and c['a']>0 and c['tau0']>0 and c['true_sd']>0):
        p.error('Invalid prior parameters, grid ranges, alpha or data SD.')
    if min(c['data_seed'],c['sampling_seed'],args.max_tasks)<0:
        p.error('Seeds and max-tasks must be nonnegative.')
    return args,c


def main():
    args,c=arguments()
    out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    path=out/f'{PREFIX}.npz'
    if args.plot_only:
        stored,raw,done,b,A,X=read(path)
        plot(stored,raw,done,b,A,out)
        return
    b=np.geomspace(c['b_min'],c['b_max'],c['b_grid'])
    A=np.geomspace(c['A_min'],c['A_max'],c['A_grid'])
    X=np.random.default_rng(c['data_seed']).normal(c['true_mean'],c['true_sd'],(c['obs_reps'],c['N']))
    raw=np.full((len(A),c['obs_reps'],c['ess_reps'],len(b),3,2),np.nan)
    done=np.zeros((len(A),c['obs_reps']),dtype=bool)
    if path.exists():
        stored,raw,done,b,A,X=read(path)
        if stored!=c:
            raise ValueError('Checkpoint configuration differs. Use a new --output-dir, or --plot-only.')
    pending=[(c,ia,o,float(A[ia]),b,X[o]) for ia in range(len(A)) for o in range(c['obs_reps']) if not done[ia,o]]
    if args.max_tasks:
        pending=pending[:args.max_tasks]
    print(f'Target IG({c["a"]},b); baseline sigma~Half-Cauchy(A); mu|theta~N({c["mu0"]},{c["tau0"]**2}*theta).',flush=True)
    print(f'N={c["N"]}; grid={len(b)} x {len(A)}; obs_reps={c["obs_reps"]}; ess_reps={c["ess_reps"]}; '
          f'samp_reps={c["samp_reps"]}; L={c["L"]}; burn-in={c["burn_in"]}.',flush=True)
    print(f'RH/CP sampling={c["sampling"]}; CP loss={c["cp_loss"]}, {c["cp_truncation"]}; '
          f'{len(pending)} unfinished tasks scheduled.',flush=True)
    start=time.monotonic();completed=0;checkpoint=1
    def accept(result):
        nonlocal completed,checkpoint
        ia,o,values=result
        raw[ia,o]=values;done[ia,o]=True
        save(path,c,raw,done,b,A,X)
        completed+=1
        while checkpoint<=args.progress_messages and completed*args.progress_messages>=checkpoint*len(pending):
            elapsed=time.monotonic()-start
            remaining=elapsed*(len(pending)-completed)/completed
            print(f'Progress {100*checkpoint/args.progress_messages:.0f}%; elapsed {elapsed/60:.2f} min; '
                  f'estimated remaining {remaining/60:.2f} min',flush=True)
            checkpoint+=1
    if args.n_jobs==1:
        for payload in pending: accept(task(payload))
    elif pending:
        with ProcessPoolExecutor(max_workers=args.n_jobs) as pool:
            futures=[pool.submit(task,payload) for payload in pending]
            for future in as_completed(futures): accept(future.result())
    save(path,c,raw,done,b,A,X)
    plot(c,raw,done,b,A,out)
    print(f'Total elapsed: {(time.monotonic()-start)/60:.2f} min',flush=True)


if __name__=='__main__':
    main()
