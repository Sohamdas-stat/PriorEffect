/*
No-conflict Gaussian, Bernoulli-Beta, and Poisson-Gamma comparison, standard C++17; no MCMC.
Build: c++ -O3 -std=c++17 -pthread Sufficiency_comparison.cpp -o Sufficiency_comparison
Run: ./Sufficiency_comparison --help
Native PDF renderer adapted from Sufficiency_RHWF.cpp.

Defaults N=20, ESS search -19..19; sample size, search cap and counts are configurable. Gaussian data N(0,1), model
N(mu,1), target N(0,tau0^2), Jeffreys flat baseline. Uniform ln(tau0) grid,
default [-1.5,.5]. Beta data Ber(.3), model Ber(p), target Beta(.3*kappa,.7*kappa),
Jeffreys Beta(.5,.5) baseline; kappa=a0+b0 ranges from 3 to 20 by default (integer terminal bounds).
No conflict refers to population/prior means; observed means vary naturally.

Reimherr: finite empirical bootstrap of fixed X; match U_pi(N) to U_b(N+m).
U is posterior variance plus squared error about observed baseline posterior
mean (Xbar for Gaussian; (S+.5)/(N+1) for Beta). Average samp_reps losses before
minimizing. Bootstrap prefix-sum moments reproduce the finite-sample averages.
Morita: Gaussian continuous curvature solution 1/tau0^2 capped at 19. Beta
curvature evaluated at p0=.3; exact expected baseline curvature has E[S_m]=m*.3.
Solve the curvature equality continuously: kappa-.5*(.7/.3+.3/.7), clipped
to [0,19] without integer rounding. No inner Monte Carlo needed for either curvature curve.
Defaults obs_reps=10, ess_reps=100, samp_reps=1000; all configurable. samp_reps is ONLY used by
Reimherr bootstrap averaging, never Jones, Lin, CP, or Morita. All available
logical cores are used by default. Parallel tasks split observed datasets and
contiguous grid blocks; worker-local RNGs/caches and ordered reduction preserve
results independently of scheduling and worker count.
Lin: KL(q_b(theta|X_N) || q_pi(theta|Y_{N-m})); one nested replacement path
per ESS replicate. Default Y are iid draws from the baseline marginal posterior
predictive. The posterior option uses one shared latent per ESS replicate;
resampling and plugin options are also available.
CP: W2(q_pi(theta|X_N), q_b(theta|Y_{N+m})); minimize squared W2,
which has the same minimizer. Gaussian W2 is analytic; Beta CP uses the same
quantile quadrature as Jones. One nested replacement path
from the TARGET posterior predictive, with ONE latent parameter per ESS replicate
and grid point, fixed across the entire path and every candidate N+m.
Gaussian: mu* ~ target posterior, then Y_j|mu* ~ N(mu*,sigma^2).
Beta: p* ~ target posterior, then Y_j|p* ~ Ber(p*). Prefixes are nested across N+m. This is
independent of --lin-sampling. Y replaces X completely on the baseline side.

Jones is now based on the supplied Quantifying Observed Prior Impact paper,
Jones, Trangucci and Chen (2022), Sections 3.2-3.3, eqs. (3.3)-(3.4), Algorithms
1-2 (PDF pp. 10-12), DOI 10.1214/21-BA1271. One TARGET observed-posterior latent
is shared by BOTH directions and ALL candidate sizes within each ESS replicate.
Conditional on that latent, generate independent augmentation datasets for each
size and direction (NOT nested prefixes). Original X is retained in both
augmented posteriors. Minimize W2^2 separately by direction and negate the
second branch's optimum only if its loss is strictly smaller. Average replicate
minimizers (mOPESS), not losses. The paper does NOT guarantee nominal agreement.
Gaussian augmentation sums use exact N(m*latent,m) draws; Beta augmentation
counts use exact Binomial(m,latent) draws. Beta W2 uses midpoint quantile
integration at --w2-points nodes. Inverse beta CDF: continued fraction + bisection,
absolute p-coordinate tolerance 2e-14. Increase w2-points to assess numerical
resolution; near-tied minima may change. Quantiles and distances are cached.

Nominal reference: Gaussian 1/tau0^2; Beta kappa-1 relative to the requested
Jeffreys baseline (concentration 1). The paper's kappa-2 is relative to its
uniform Beta(1,1) baseline (Section 5.2, PDF p. 19). Beta Morita need not match
this concentration-based reference. Theoretical nominal values are not capped.
For Bernoulli, posterior concentration is a_b+b_b+n. Matching it to alpha0+beta0
therefore gives n=alpha0+beta0-(a_b+b_b). Jeffreys has a_b+b_b=1, hence nominal
ESS=alpha0+beta0-1. The absolute prior-concentration convention would instead
call alpha0+beta0 the ESS; subtracting 2 corresponds to a uniform baseline.
See Morita et al. (2008), Introduction, https://pmc.ncbi.nlm.nih.gov/articles/PMC3081791/ .

All five method estimates lie in [-ess_max,ess_max]. Common data/random numbers pair grid
points. Integer ties: lower median; Jones branch ties favor positive. Signed estimates remain
in memory. Plot clips to [0,20], with integer y ticks 0,5,10,15,20; no
negative-to-zero replacement in estimates. Gaussian default ticks -1.5,-1,-.5,0,.5. Endpoints always included.
One combined 1x3 PDF PREFIX.pdf (Gaussian/Poisson/Bernoulli by default) with square plotting boxes, no title/footnote,
five method curves and a thin black dashed nominal reference. Poisson data
Poi(4), target Gamma(alpha0,beta0) in SHAPE/RATE form; alpha0=4*beta0 throughout.
Jeffreys baseline is formal Gamma(.5,0), posterior Gamma(.5+S,N). Sweep beta0
linearly, nominal ESS=beta0. Gamma KL and posterior moments are analytic;
Gamma W2 uses cached unit-rate quantiles and midpoint integration. No MCMC.
Poisson Reimherr reference is (S+.5)/N, empirical bootstrap losses averaged
before minimization. Poisson Morita evaluates curvature at lambda=4 and solves
(4*beta0-1)/16=(4*m-.5)/16, hence m=beta0-1/8, clipped continuously to the cap.
Poisson Lin marginal draws a fresh baseline-posterior Gamma latent for EACH Y;
CP draws ONE target-posterior Gamma latent per ESS replicate and holds it fixed.
Jones uses one TARGET latent and independent Poisson(m*latent) sums for each
candidate augmentation size and direction. No samp_reps used by Jones.
Only the PDF is
saved; no CSV or settings exports. An existing PDF of the same name is replaced.
*/
#include <algorithm>
#include <array>
#include <atomic>
#include <exception>
#include <mutex>
#include <thread>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <utility>
namespace fs=std::filesystem;
struct Config {
    int N=20,grid=101,obs_reps=10,ess_reps=100,samp_reps=1000,ess_max=-1;
    int jobs=std::max(1u,std::thread::hardware_concurrency());
    double log_tau_min=-1.5,log_tau_max=.5;
    double beta_kappa_min=3,beta_kappa_max=20;
    double poisson_beta_min=1,poisson_beta_max=20;
    int w2_points=128;
    std::string models="all";
    static constexpr double sigma=1,data_sd=1;
    uint64_t data_seed=20261015,sampling_seed=20261031;
    std::string lin_sampling="marginal",prefix="Sufficiency_comparison";
    fs::path output_dir=fs::absolute(fs::path(__FILE__)).parent_path()/"output_dir";
};
void usage(){std::cout<<R"HELP(No-conflict ESS comparison: Reimherr, Morita, Lin, Jones, CP
--N 20                    Observed sample size, >=2
--ess-max 19              Integer search cap, 1 <= ess-max < N; default min(19,N-1)
--models all|both|gaussian|poisson|bernoulli
                         Default all: Gaussian/Poisson/Bernoulli in a 1x3 PDF
                         both: Gaussian/Bernoulli only (1x2); beta is an alias for bernoulli
--log-tau-min -1.5 --log-tau-max 0.5  Gaussian ln(tau0) bounds, uniform grid
--beta-kappa-min 3 --beta-kappa-max 20  Beta concentration bounds, linear grid
--poisson-beta-min 1 --poisson-beta-max 20  Gamma rate bounds, linear grid
--grid 101
--obs-reps 10 --ess-reps 100 --samp-reps 1000  Positive configurable counts
                         samp-reps is Reimherr only, never Jones
--n-jobs all              Default all detected logical cores; or positive INT
--lin-sampling marginal|posterior|resampling|plugin  Default marginal (iid predictive draws)
--w2-points 128            Beta/Gamma W2 midpoint quantiles, [16,65536]
--data-seed 20261015 --sampling-seed 20261031
--output-dir PATH          Default output_dir beside source
--prefix Sufficiency_comparison
--help
Gaussian: N(0,1) data, N(mu,1) model, N(0,tau0^2) prior, Jeffreys baseline.
Bernoulli: Ber(.3) data, Beta(.3*kappa,.7*kappa) prior, Beta(.5,.5) baseline.
Poisson: Poi(4) data, Gamma(4*beta0,beta0) target in shape/rate form; Jeffreys.
Nominal: Gaussian 1/tau0^2; Beta kappa-1; Poisson beta0.
Poisson baseline posterior: Gamma(S+.5,N). X-axis beta0, alpha0/beta0=4.
Morita: continuous curvature matches clipped to [0,ess-max].
Poisson Morita=beta0-1/8 before clipping; Beta Morita=kappa-29/21.
Jones: shared TARGET posterior latent, independent datasets for each size/direction.
CP: W2(target observed posterior, baseline Y posterior); ONE target-posterior
latent per ESS replicate/grid point, then nested conditional Y prefixes across N+m.
Lin marginal uses iid predictive draws; CP/Jones retain one shared latent per ESS replicate.
No samp-reps averaging for KL/W2: each ESS replicate minimizes one loss curve.
Minimize squared W2 (same minimizer); Beta/Gamma CP use --w2-points quadrature too.
CP searches -ess-max..ess-max with N+m replacement observations; independent of lin-sampling.
All methods bounded [-ess-max,ess-max]; signed averages are retained in memory.
Changing ess-max does not change the requested display range [0,20].
Square panels: y=0..20, ticks 0,5,10,15,20; Beta x ticks are integers.
Gaussian candidates uniformly spaced in ln(tau0); default ticks -1.5,-1,-.5,0,.5.
No titles or footnotes. Only PREFIX.pdf is saved; no CSV or settings output.
Beta/Gamma W2 use numerical quantile integration; no MCMC or external libraries.
)HELP";}
Config parse(int argc,char** argv){
    Config c;bool max_set=false;
    for(int i=1;i<argc;++i){
        std::string key=argv[i];if(key=="--help"){usage();std::exit(0);}
        if(++i==argc)throw std::runtime_error("Missing value for "+key);
        const std::string v=argv[i];std::size_t used=0;
        auto integer=[&](){int n=std::stoi(v,&used);if(used!=v.size())throw std::runtime_error("Invalid integer: "+key);return n;};
        auto real=[&](){double n=std::stod(v,&used);if(used!=v.size()||!std::isfinite(n))throw std::runtime_error("Invalid real: "+key);return n;};
        auto seed=[&](){if(v.empty()||v[0]=='-')throw std::runtime_error("Invalid seed");auto n=std::stoull(v,&used);if(used!=v.size())throw std::runtime_error("Invalid seed");return n;};
        if(key=="--N")c.N=integer();else if(key=="--grid")c.grid=integer();
        else if(key=="--obs-reps")c.obs_reps=integer();else if(key=="--ess-reps")c.ess_reps=integer();
        else if(key=="--samp-reps")c.samp_reps=integer();
        else if(key=="--n-jobs")c.jobs=v=="all"?int(std::max(1u,std::thread::hardware_concurrency())):integer();
        else if(key=="--ess-max"){c.ess_max=integer();max_set=true;}
        else if(key=="--log-tau-min")c.log_tau_min=real();else if(key=="--log-tau-max")c.log_tau_max=real();
        else if(key=="--beta-kappa-min")c.beta_kappa_min=real();else if(key=="--beta-kappa-max")c.beta_kappa_max=real();
        else if(key=="--poisson-beta-min")c.poisson_beta_min=real();else if(key=="--poisson-beta-max")c.poisson_beta_max=real();
        else if(key=="--w2-points")c.w2_points=integer();else if(key=="--models")c.models=v;
        else if(key=="--data-seed")c.data_seed=seed();else if(key=="--sampling-seed")c.sampling_seed=seed();
        else if(key=="--lin-sampling")c.lin_sampling=v;
        else if(key=="--output-dir")c.output_dir=v;else if(key=="--prefix")c.prefix=v;
        else throw std::runtime_error("Unknown option: "+key);
    }
    if(c.models=="bernoulli")c.models="beta"; // Preserve existing beta command compatibility.
    if(c.N<2||c.N>1000000)throw std::runtime_error("N must be in [2,1000000]");
    if(!max_set)c.ess_max=std::min(19,c.N-1);
    if(c.jobs<1)throw std::runtime_error("n-jobs must be all or a positive integer");
    if(c.grid<2||c.obs_reps<1||c.ess_reps<1||c.samp_reps<1||c.ess_max<1||c.ess_max>=c.N)
        throw std::runtime_error("Invalid simulation dimensions; see --help");
    if(c.log_tau_min>=c.log_tau_max||c.log_tau_min < -20||c.log_tau_max > 20)
        throw std::runtime_error("Require -20 <= log-tau-min < log-tau-max <= 20");
    if(c.beta_kappa_min<.1||c.beta_kappa_max>10000||c.beta_kappa_min>=c.beta_kappa_max)
        throw std::runtime_error("Require 0.1 <= beta-kappa-min < beta-kappa-max <= 10000");
    if(std::floor(c.beta_kappa_min)!=c.beta_kappa_min||std::floor(c.beta_kappa_max)!=c.beta_kappa_max)
        throw std::runtime_error("Beta concentration bounds must be integers for endpoint ticks");
    if(c.poisson_beta_min<=0||c.poisson_beta_max>10000||c.poisson_beta_min>=c.poisson_beta_max)
        throw std::runtime_error("Require 0 < poisson-beta-min < poisson-beta-max <= 10000");
    if(c.w2_points<16||c.w2_points>65536)throw std::runtime_error("w2-points must be in [16,65536]");
    if(c.models!="all"&&c.models!="both"&&c.models!="gaussian"&&c.models!="beta"&&c.models!="poisson")
        throw std::runtime_error("models must be all, both, gaussian, poisson, or bernoulli (beta alias)");
    if(c.lin_sampling!="marginal"&&c.lin_sampling!="posterior"&&c.lin_sampling!="resampling"&&c.lin_sampling!="plugin")
        throw std::runtime_error("lin-sampling must be marginal, posterior, resampling, or plugin");
    if(c.prefix.empty()||c.prefix=="."||c.prefix==".."||fs::path(c.prefix).filename()!=c.prefix)
        throw std::runtime_error("prefix must be a filename stem");
    return c;
}
uint64_t mix(uint64_t x){x+=0x9e3779b97f4a7c15ULL;x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;x=(x^(x>>27))*0x94d049bb133111ebULL;return x^(x>>31);}
uint64_t seed(const Config& c,int o,int e,int stream){return mix(c.sampling_seed^mix(o+1)^mix(uint64_t(e+1)<<32)^mix(stream+100));}
struct Normal{double mean,var;};
Normal posterior(const Config& c,double precision,int k,double sum){
    const double v=1/(precision+k/(c.sigma*c.sigma));
    return {sum/(c.sigma*c.sigma)*v,v};
}
double kl(Normal q,Normal p){double r=q.var/p.var,d=q.mean-p.mean;return .5*(r-1-std::log(r)+d*d/p.var);}
double w2sq(Normal p,Normal q){double d=p.mean-q.mean,s=std::sqrt(p.var)-std::sqrt(q.var);return d*d+s*s;}
int minimum(const std::vector<double>& losses,int offset){
    double best=std::numeric_limits<double>::infinity();std::vector<int> ties;
    for(int j=0;j<int(losses.size());++j){
        if(!std::isfinite(losses[j]))throw std::runtime_error("Nonfinite loss; use less extreme scales");
        if(losses[j]<best){best=losses[j];ties.clear();}if(losses[j]==best)ties.push_back(j+offset);
    }
    return ties[(ties.size()-1)/2];
}
struct Moment {
    double mean=0,m2=0;int n=0;
    void add(double x){++n;double d=x-mean;mean+=d/n;m2+=d*(x-mean);}
};
constexpr int METHODS=5;
using Row=std::array<double,METHODS>;
// Internal CP calculation is retained; only its presentation name changes.
const std::array<std::string,METHODS> names={
    "Reimherr / resampling + MSE", "Morita",
    "Lin / baseline posterior predictive + KL",
    "Jones / target posterior predictive + 2-Wasserstein",
    "Lin / target posterior predictive + 2-Wasserstein"};
std::vector<double> grid(const Config& c){
    std::vector<double> x(c.grid);
    for(int g=0;g<c.grid;++g){double f=double(g)/(c.grid-1);x[g]=std::exp(2*((1-f)*c.log_tau_min+f*c.log_tau_max));}
    x.front()=std::exp(2*c.log_tau_min);x.back()=std::exp(2*c.log_tau_max);return x;
}
std::vector<Row> simulate(const Config& c,const std::vector<double>& tau2,int observed){
    std::vector<std::array<Moment,METHODS>> across(c.grid);
    
    const int L=c.N+c.ess_max;
    for(int o=observed;o<observed+1;++o){
        std::mt19937_64 data_rng(mix(c.data_seed^mix(o+1)));
        std::normal_distribution<double> generating(0,c.data_sd);
        std::vector<double> x(c.N);double sum=0;
        for(int i=0;i<c.N;++i){x[i]=generating(data_rng);sum+=x[i];}
        const Normal qb=posterior(c,0,c.N,sum);const double ref=qb.mean;
        std::vector<Row> dataset(c.grid,Row{});
        for(int e=0;e<c.ess_reps;++e){
            // Cache bootstrap prefix moments ONCE, reused across the entire tau2 grid.
            std::mt19937_64 boot_rng(seed(c,o,e,0));std::uniform_int_distribution<int> index(0,c.N-1);
            std::vector<Moment> moments(L+1);
            for(int s=0;s<c.samp_reps;++s){double centered=0;for(int k=1;k<=L;++k){centered+=x[index(boot_rng)]-ref;moments[k].add(centered);}}
            std::mt19937_64 lin_rng(seed(c,o,e,1));std::normal_distribution<double> z(0,1);
            const double latent=c.lin_sampling=="posterior"?ref+std::sqrt(qb.var)*z(lin_rng):ref;
            std::vector<double> lin_sum(L+1,0);
            for(int k=1;k<=L;++k){
                double y=c.lin_sampling=="resampling"?x[index(lin_rng)]:
                    latent+std::sqrt(c.sigma*c.sigma+(c.lin_sampling=="marginal"?qb.var:0))*z(lin_rng);
                lin_sum[k]=lin_sum[k-1]+y;
            }
            // Jones Algorithm 2: ONE target-posterior latent for both directions.
            // Given that latent, fresh independent datasets for each candidate size.
            // Gaussian sums can be sampled directly as m*theta + sqrt(m)*sigma*Z_m.
            std::mt19937_64 jlatent(seed(c,o,e,2)),j1(seed(c,o,e,3)),j2(seed(c,o,e,4));
            std::normal_distribution<double> zl(0,1),z1(0,1),z2(0,1);
            const double a=zl(jlatent);
            std::vector<double> noise1(c.ess_max+1,0),noise2(c.ess_max+1,0);
            for(int m=1;m<=c.ess_max;++m){noise1[m]=c.sigma*std::sqrt(double(m))*z1(j1);noise2[m]=c.sigma*std::sqrt(double(m))*z2(j2);}
            // CP: one target-posterior latent per ESS replicate/grid point, shared by
            // every candidate size. Reuse standardized latent/noise draws across the grid.
            std::mt19937_64 cp_rng(seed(c,o,e,5));std::normal_distribution<double> cp_z(0,1);
            const double cp_latent_z=cp_z(cp_rng);
            std::vector<double> cp_noise(L+1,0);
            for(int k=1;k<=L;++k)cp_noise[k]=cp_noise[k-1]+cp_z(cp_rng);
            for(int g=0;g<c.grid;++g){
                const double lambda=1/tau2[g],precision=lambda/(c.sigma*c.sigma);
                auto loss=[&](double pseudo,int k){
                    // E[(S_k/(k+pseudo)-Xbar)^2], using centered bootstrap sums.
                    double d=moments[k].mean-pseudo*ref,den=k+pseudo;
                    return c.sigma*c.sigma/den+(moments[k].m2/c.samp_reps+d*d)/(den*den);
                };
                const double upi=loss(lambda,c.N);
                std::vector<double> rh(2*c.ess_max+1),lin(rh.size());
                for(int m=-c.ess_max;m<=c.ess_max;++m){
                    rh[m+c.ess_max]=std::abs(upi-loss(0,c.N+m));
                    lin[m+c.ess_max]=kl(qb,posterior(c,precision,c.N-m,lin_sum[c.N-m]));
                }
                const Normal qp=posterior(c,precision,c.N,sum);
                const double theta1=qp.mean+std::sqrt(qp.var)*a,theta2=theta1;
                const double cp_theta=qp.mean+std::sqrt(qp.var)*cp_latent_z;
                std::vector<double> cp(2*c.ess_max+1);
                for(int m=-c.ess_max;m<=c.ess_max;++m){const int k=c.N+m;cp[m+c.ess_max]=w2sq(qp,posterior(c,0,k,k*cp_theta+c.sigma*cp_noise[k]));}
                std::vector<double> d1(c.ess_max+1),d2(d1.size());
                for(int m=0;m<=c.ess_max;++m){
                    d1[m]=w2sq(qp,posterior(c,0,c.N+m,sum+m*theta1+noise1[m]));
                    d2[m]=w2sq(qb,posterior(c,precision,c.N+m,sum+m*theta2+noise2[m]));
                }
                const int m1=minimum(d1,0),m2=minimum(d2,0);
                Row r={double(minimum(rh,-c.ess_max)),std::min(lambda,double(c.ess_max)),double(minimum(lin,-c.ess_max)),double(d1[m1]>d2[m2]?-m2:m1),double(minimum(cp,-c.ess_max))};
                for(int j=0;j<METHODS;++j){
                    if(!std::isfinite(r[j]))throw std::runtime_error("Nonfinite ESS");
                    dataset[g][j]+=r[j]/c.ess_reps;

                }
            }
        }
        for(int g=0;g<c.grid;++g)for(int j=0;j<METHODS;++j)across[g][j].add(dataset[g][j]);
    }
    std::vector<Row> curves(c.grid);
    for(int g=0;g<c.grid;++g)for(int j=0;j<METHODS;++j)
        curves[g][j]=j==1?std::min(1/tau2[g],double(c.ess_max)):across[g][j].mean;
    return curves;
}
// Beta computations are analytic except W2's deterministic quantile quadrature.
// Curvature is evaluated at the target mean p0=.3, as in Morita's definition:
// https://pmc.ncbi.nlm.nih.gov/articles/PMC3081791/ . The user's Jeffreys
// baseline is used here instead of the paper's epsilon-information prior.
struct Beta {double a,b;};
constexpr double beta_p0=.3;
Beta beta_posterior(Beta prior,int k,int successes){return {prior.a+successes,prior.b+k-successes};}
double beta_mean(Beta q){return q.a/(q.a+q.b);}
double digamma(double x){
    double value=0;while(x<10){value-=1/x;x+=1;}
    const double z=1/(x*x);
    return value+std::log(x)-.5/x-z*(1./12-z*(1./120-z*(1./252-z*(1./240-z/132))));
}
double beta_kl(Beta q,Beta p){
    double value=std::lgamma(p.a)+std::lgamma(p.b)-std::lgamma(p.a+p.b)
        -std::lgamma(q.a)-std::lgamma(q.b)+std::lgamma(q.a+q.b)
        +(q.a-p.a)*digamma(q.a)+(q.b-p.b)*digamma(q.b)
        +(p.a+p.b-q.a-q.b)*digamma(q.a+q.b);
    if(!std::isfinite(value)||value < -1e-8)throw std::runtime_error("Invalid Beta KL");
    return std::max(0.,value);
}
// Regularized incomplete beta: symmetry plus a modified-Lentz continued fraction.
// No sampling or MCMC is used by the CDF or inverse CDF.
double beta_fraction(double a,double b,double x){
    constexpr double tiny=1e-300;
    auto protect=[=](double y){return std::abs(y)<tiny?std::copysign(tiny,y):y;};
    const double qab=a+b,qap=a+1,qam=a-1;
    double c=1,d=1/protect(1-qab*x/qap),h=d;
    for(int m=1;m<=1000;++m){
        const double m2=2.*m;
        double aa=m*(b-m)*x/((qam+m2)*(a+m2));
        d=1/protect(1+aa*d);c=protect(1+aa/c);h*=d*c;
        aa=-(a+m)*(qab+m)*x/((a+m2)*(qap+m2));
        d=1/protect(1+aa*d);c=protect(1+aa/c);
        const double delta=d*c;h*=delta;
        if(std::abs(delta-1)<3e-14)return h;
    }
    throw std::runtime_error("Incomplete beta continued fraction did not converge");
}
double beta_cdf(Beta q,double x){
    if(x<=0)return 0;if(x>=1)return 1;
    const double scale=std::exp(std::lgamma(q.a+q.b)-std::lgamma(q.a)-std::lgamma(q.b)
                                +q.a*std::log(x)+q.b*std::log1p(-x));
    const double value=x<(q.a+1)/(q.a+q.b+2)?scale*beta_fraction(q.a,q.b,x)/q.a:
        1-scale*beta_fraction(q.b,q.a,1-x)/q.b;
    if(!std::isfinite(value))throw std::runtime_error("Nonfinite Beta CDF");
    return std::clamp(value,0.,1.);
}
double beta_quantile(Beta q,double u){
    double lo=0,hi=1;
    for(int i=0;i<60&&hi-lo>2e-14;++i){double mid=(lo+hi)/2;if(beta_cdf(q,mid)<u)lo=mid;else hi=mid;}
    return (lo+hi)/2;
}
double beta_draw(Beta q,std::mt19937_64& rng){
    const double a=std::gamma_distribution<double>(q.a,1)(rng),b=std::gamma_distribution<double>(q.b,1)(rng);
    if(!(a+b>0)||!std::isfinite(a+b))throw std::runtime_error("Beta gamma draw underflow/overflow");
    return a/(a+b);
}
struct BetaQuantiles {
    int points;
    std::map<std::pair<double,double>,std::vector<double>> cache;
    explicit BetaQuantiles(int n):points(n){}
    const std::vector<double>& get(Beta q){
        const auto key=std::make_pair(q.a,q.b);auto found=cache.find(key);
        if(found!=cache.end())return found->second;
        std::vector<double> values(points);
        for(int i=0;i<points;++i)values[i]=beta_quantile(q,(i+.5)/points);
        return cache.emplace(key,std::move(values)).first->second;
    }

};
double beta_loss(Beta prior,int k,const Moment& sums,double ref){
    const double den=prior.a+prior.b+k,mean=(prior.a+sums.mean)/den;
    const double vs=sums.m2/sums.n;
    const double expected_var=((prior.a+sums.mean)*(prior.b+k-sums.mean)-vs)/(den*den*(den+1));
    return std::max(0.,expected_var)+vs/(den*den)+(mean-ref)*(mean-ref);
}
double beta_morita(const Config& c,Beta pi){
    // Solve the expected-curvature equality at the no-conflict mean p0.
    // D_pi=(a-1)/p0^2+(b-1)/(1-p0)^2.
    // E D_b(m)=(m*p0-.5)/p0^2+(m*(1-p0)-.5)/(1-p0)^2.
    // Continuous solution: a+b - .5*((1-p0)/p0+p0/(1-p0)).
    // At p0=.3 this is a+b-29/21. No integer rounding or Monte Carlo.
    const double p=beta_p0,q=1-p;
    return std::clamp(pi.a+pi.b-.5*(q/p+p/q),0.,double(c.ess_max));
}
std::vector<double> beta_grid(const Config& c){
    std::vector<double> values(c.grid);
    for(int g=0;g<c.grid;++g){double f=double(g)/(c.grid-1);values[g]=(1-f)*c.beta_kappa_min+f*c.beta_kappa_max;}
    values.front()=c.beta_kappa_min;values.back()=c.beta_kappa_max;return values;
}
std::vector<Row> simulate_beta(const Config& c,const std::vector<double>& kappa,int observed){
    std::vector<std::array<Moment,METHODS>> across(c.grid);
    const Beta base{.5,.5};const int L=c.N+c.ess_max;
    std::vector<double> morita(c.grid);
    for(int g=0;g<c.grid;++g)morita[g]=beta_morita(c,{beta_p0*kappa[g],(1-beta_p0)*kappa[g]});
    for(int o=observed;o<observed+1;++o){
        std::mt19937_64 data_rng(mix(c.data_seed^mix(o+1)^mix(900)));
        std::bernoulli_distribution generating(beta_p0);std::vector<int> x(c.N);int sum=0;
        for(int i=0;i<c.N;++i){x[i]=generating(data_rng);sum+=x[i];}
        const Beta qb=beta_posterior(base,c.N,sum);const double ref=beta_mean(qb);
        std::vector<Row> dataset(c.grid,Row{});
        // Cache numerical distances by (m, added successes) for each direction.
        // Quantile caches are local to a grid point/dataset; distances survive ESS replicates.
        std::vector<std::map<std::pair<int,int>,double>> d1cache(c.grid),d2cache(c.grid),cp_cache(c.grid);
        BetaQuantiles base_quantiles(c.w2_points);
        std::vector<BetaQuantiles> target_quantiles;target_quantiles.reserve(c.grid);
        for(int g=0;g<c.grid;++g)target_quantiles.emplace_back(c.w2_points);
        for(int e=0;e<c.ess_reps;++e){
            std::mt19937_64 boot_rng(seed(c,o,e,10));std::uniform_int_distribution<int> index(0,c.N-1);
            std::vector<Moment> sums(L+1);
            for(int s=0;s<c.samp_reps;++s){int total=0;for(int k=1;k<=L;++k){total+=x[index(boot_rng)];sums[k].add(total);}}
            std::mt19937_64 lin_rng(seed(c,o,e,11));
            // Bernoulli marginal predictive is Ber(E[p|X]); no shared latent.
            const double p=c.lin_sampling=="posterior"?beta_draw(qb,lin_rng):ref;
            std::bernoulli_distribution lin_draw(p);std::vector<int> lin_sum(L+1,0);
            for(int k=1;k<=L;++k)lin_sum[k]=lin_sum[k-1]+(c.lin_sampling=="resampling"?x[index(lin_rng)]:int(lin_draw(lin_rng)));
            std::mt19937_64 latent_rng(seed(c,o,e,12));std::uniform_real_distribution<double> uniform(0,1);
            const double latent_u=std::clamp(uniform(latent_rng),1e-15,1-1e-15);
            std::mt19937_64 cp_rng(seed(c,o,e,15));
            const double cp_latent_u=std::clamp(uniform(cp_rng),1e-15,1-1e-15);
            std::vector<double> cp_uniforms(L+1);
            for(int k=1;k<=L;++k)cp_uniforms[k]=uniform(cp_rng);
            for(int g=0;g<c.grid;++g){
                const Beta pi{beta_p0*kappa[g],(1-beta_p0)*kappa[g]},qp=beta_posterior(pi,c.N,sum);
                std::vector<double> rh(2*c.ess_max+1),lin(rh.size());
                const double upi=beta_loss(pi,c.N,sums[c.N],ref);
                for(int m=-c.ess_max;m<=c.ess_max;++m){
                    rh[m+c.ess_max]=std::abs(upi-beta_loss(base,c.N+m,sums[c.N+m],ref));
                    lin[m+c.ess_max]=beta_kl(qb,beta_posterior(pi,c.N-m,lin_sum[c.N-m]));
                }
                const double theta1=beta_quantile(qp,latent_u);
                // Independent candidate datasets and directions, conditional on theta1.
                std::mt19937_64 j1(seed(c,o,e,13)),j2(seed(c,o,e,14));
                // ONE target-posterior Beta draw, held fixed over the replacement path.
                const double cp_probability=beta_quantile(qp,cp_latent_u);
                std::vector<int> cp_sum(L+1,0);std::vector<double> cp(2*c.ess_max+1);
                for(int k=1;k<=L;++k)cp_sum[k]=cp_sum[k-1]+(cp_uniforms[k]<cp_probability);
                // Same quantile W2 integration as Jones; cache by replacement-data state.
                for(int m=-c.ess_max;m<=c.ess_max;++m){
                    const int k=c.N+m;const auto key=std::make_pair(k,cp_sum[k]);
                    auto found=cp_cache[g].find(key);
                    if(found==cp_cache[g].end()){
                        const auto& a=target_quantiles[g].get(qp);
                        const auto& b=base_quantiles.get(beta_posterior(base,k,cp_sum[k]));
                        double value=0;
                        for(int j=0;j<c.w2_points;++j){double diff=a[j]-b[j];value+=diff*diff;}
                        found=cp_cache[g].emplace(key,value/c.w2_points).first;
                    }
                    cp[m+c.ess_max]=found->second;
                }
                std::vector<double> d1(c.ess_max+1),d2(d1.size());
                for(int m=0;m<=c.ess_max;++m){
                    const int aug1=m?std::binomial_distribution<int>(m,theta1)(j1):0;
                    const int aug2=m?std::binomial_distribution<int>(m,theta1)(j2):0;
                    const auto key1=std::make_pair(m,aug1),key2=std::make_pair(m,aug2);
                    auto i1=d1cache[g].find(key1),i2=d2cache[g].find(key2);
                    if(i1==d1cache[g].end()){
                        const auto& a=target_quantiles[g].get(qp);
                        const auto& b=base_quantiles.get(beta_posterior(base,c.N+m,sum+aug1));
                        double value=0;for(int j=0;j<c.w2_points;++j){double diff=a[j]-b[j];value+=diff*diff;}
                        i1=d1cache[g].emplace(key1,value/c.w2_points).first;
                    }
                    if(i2==d2cache[g].end()){
                        const auto& a=base_quantiles.get(qb);
                        const auto& b=target_quantiles[g].get(beta_posterior(pi,c.N+m,sum+aug2));
                        double value=0;for(int j=0;j<c.w2_points;++j){double diff=a[j]-b[j];value+=diff*diff;}
                        i2=d2cache[g].emplace(key2,value/c.w2_points).first;
                    }
                    d1[m]=i1->second;d2[m]=i2->second;
                }
                const int m1=minimum(d1,0),m2=minimum(d2,0);
                const Row r={double(minimum(rh,-c.ess_max)),double(morita[g]),double(minimum(lin,-c.ess_max)),double(d1[m1]>d2[m2]?-m2:m1),double(minimum(cp,-c.ess_max))};
                for(int j=0;j<METHODS;++j)dataset[g][j]+=r[j]/c.ess_reps;
            }
        }
        for(int g=0;g<c.grid;++g)for(int j=0;j<METHODS;++j)across[g][j].add(dataset[g][j]);
    }
    std::vector<Row> curves(c.grid);
    for(int g=0;g<c.grid;++g)for(int j=0;j<METHODS;++j)
        curves[g][j]=j==1?double(morita[g]):across[g][j].mean;
    return curves;
}

// Poisson-Gamma: all Gamma parameters are shape/rate. Jeffreys prior is
// proportional to lambda^(-1/2), formally Gamma(.5,0); only its proper
// positive-sample-size posteriors are passed to KL, quantiles, or samplers.
struct Gamma {double shape,rate;};
constexpr double poisson_true_rate=4;
Gamma gamma_posterior(Gamma prior,int k,int sum){return {prior.shape+sum,prior.rate+k};}
double gamma_mean(Gamma q){return q.shape/q.rate;}
double gamma_kl(Gamma q,Gamma p){
    const double value=(q.shape-p.shape)*digamma(q.shape)-std::lgamma(q.shape)+std::lgamma(p.shape)
        +p.shape*std::log(q.rate/p.rate)+q.shape*(p.rate/q.rate-1);
    if(!std::isfinite(value)||value < -1e-8)throw std::runtime_error("Invalid Gamma KL");
    return std::max(0.,value);
}
// Regularized gamma CDF: convergent lower-tail series (DLMF 8.11.4) and
// upper-tail continued fraction (DLMF 8.9). Adapted from the local
// Poisson_Distance_comparison.cpp, with explicit convergence failures.
// https://dlmf.nist.gov/8.11.E4 ; https://dlmf.nist.gov/8.9
void gamma_pq(double a,double log_gamma,double x,double& p,double& q){
    if(x<=0){p=0;q=1;return;}
    const double prefactor=std::exp(-x+a*std::log(x)-log_gamma);
    if(x<a+1){
        double term=1/a,total=term;
        for(int i=1;i<=10000;++i){
            term*=x/(a+i);total+=term;
            if(std::abs(term)<std::abs(total)*3e-14){p=std::clamp(total*prefactor,0.,1.);q=1-p;return;}
        }
    }else{
        constexpr double tiny=1e-300;
        auto protect=[=](double v){return std::abs(v)<tiny?std::copysign(tiny,v):v;};
        double b=x+1-a,c=1/tiny,d=1/protect(b),h=d;
        for(int i=1;i<=10000;++i){
            const double an=-double(i)*(i-a);b+=2;
            d=1/protect(an*d+b);c=protect(b+an/c);
            const double delta=d*c;h*=delta;
            if(std::abs(delta-1)<3e-14){q=std::clamp(prefactor*h,0.,1.);p=1-q;return;}
        }
    }
    throw std::runtime_error("Gamma CDF did not converge");
}
double unit_gamma_quantile(double shape,double u){
    const double lg=std::lgamma(shape);double lo=0,hi=std::max(1.,shape),p,q;
    // Compare the upper tail directly for u>.5, avoiding cancellation in 1-Q.
    auto below=[&](double x){gamma_pq(shape,lg,x,p,q);return u<=.5?p<u:q>1-u;};
    for(int i=0;below(hi);++i){if(i==100||!std::isfinite(hi*2))throw std::runtime_error("Gamma quantile not bracketed");hi*=2;}
    for(int i=0;i<100;++i){
        const double mid=(lo+hi)/2;
        if(below(mid))lo=mid;else hi=mid;
        if(hi-lo<2e-12*std::max(1.,hi))return (lo+hi)/2;
    }
    throw std::runtime_error("Gamma quantile did not converge");
}
struct GammaQuantiles {
    int points;
    // A unit-rate quantile depends only on shape; divide by the actual rate.
    std::map<double,std::vector<double>> cache;
    explicit GammaQuantiles(int n):points(n){}
    const std::vector<double>& get(double shape){
        auto found=cache.find(shape);if(found!=cache.end())return found->second;
        std::vector<double> values(points);
        for(int i=0;i<points;++i)values[i]=unit_gamma_quantile(shape,(i+.5)/points);
        return cache.emplace(shape,std::move(values)).first->second;
    }
    double w2sq(Gamma p,Gamma q){
        if(p.shape==q.shape&&p.rate==q.rate)return 0;
        const auto& a=get(p.shape);const auto& b=get(q.shape);double sum=0;
        for(int i=0;i<points;++i){double d=a[i]/p.rate-b[i]/q.rate;sum+=d*d;}
        if(!std::isfinite(sum))throw std::runtime_error("Nonfinite Gamma W2");
        return sum/points;
    }
};
double gamma_draw(Gamma q,std::mt19937_64& rng){
    return std::gamma_distribution<double>(q.shape,1/q.rate)(rng);
}
int poisson_draw(double rate,std::mt19937_64& rng){
    if(!std::isfinite(rate)||rate<0||rate>1e8)throw std::runtime_error("Poisson rate outside supported numerical range");
    return rate==0?0:std::poisson_distribution<int>(rate)(rng);
}
int add_count(int sum,int count){
    if(count<0||sum>std::numeric_limits<int>::max()-count)throw std::runtime_error("Poisson count overflow");
    return sum+count;
}
double gamma_loss(Gamma prior,int k,const Moment& sums,double ref){
    const double den=prior.rate+k,shape=prior.shape+sums.mean;
    const double vs=sums.m2/sums.n,bias=shape/den-ref;
    return (shape+vs)/(den*den)+bias*bias;
}
double poisson_morita(const Config& c,double beta0){
    // D_pi(4)=(4*beta0-1)/16, E D_b(m;4)=(4*m-.5)/16.
    // Equality gives m=beta0-1/8, continuously, for the Jeffreys baseline.
    return std::clamp(beta0-.125,0.,double(c.ess_max));
}
std::vector<double> poisson_grid(const Config& c){
    std::vector<double> values(c.grid);
    for(int g=0;g<c.grid;++g){double f=double(g)/(c.grid-1);values[g]=(1-f)*c.poisson_beta_min+f*c.poisson_beta_max;}
    values.front()=c.poisson_beta_min;values.back()=c.poisson_beta_max;return values;
}
std::vector<Row> simulate_poisson(const Config& c,const std::vector<double>& beta0,int observed){
    const int o=observed,L=c.N+c.ess_max;const Gamma base{.5,0};
    std::mt19937_64 data_rng(mix(c.data_seed^mix(o+1)^mix(901)));
    std::vector<int> x(c.N);int sum=0;
    for(int i=0;i<c.N;++i){x[i]=poisson_draw(poisson_true_rate,data_rng);sum=add_count(sum,x[i]);}
    const Gamma qb=gamma_posterior(base,c.N,sum);const double ref=gamma_mean(qb);
    std::vector<Row> curves(c.grid,Row{});
    GammaQuantiles quantiles(c.w2_points);
    std::vector<std::map<std::pair<int,int>,double>> d1cache(c.grid),d2cache(c.grid),cp_cache(c.grid);
    for(int e=0;e<c.ess_reps;++e){
        // The only samp_reps loop: empirical bootstrap loss averaging for RH.
        std::mt19937_64 boot_rng(seed(c,o,e,20));std::uniform_int_distribution<int> index(0,c.N-1);
        std::vector<Moment> sums(L+1);
        for(int s=0;s<c.samp_reps;++s){int total=0;for(int k=1;k<=L;++k){total=add_count(total,x[index(boot_rng)]);sums[k].add(total);}}
        std::mt19937_64 lin_rng(seed(c,o,e,21));
        const double latent=c.lin_sampling=="posterior"?gamma_draw(qb,lin_rng):ref;
        std::vector<int> lin_sum(L+1,0);
        for(int k=1;k<=L;++k){
            const int y=c.lin_sampling=="resampling"?x[index(lin_rng)]:
                poisson_draw(c.lin_sampling=="marginal"?gamma_draw(qb,lin_rng):latent,lin_rng);
            lin_sum[k]=add_count(lin_sum[k-1],y);
        }
        std::mt19937_64 latent_rng(seed(c,o,e,22));std::uniform_real_distribution<double> uniform(0,1);
        const double latent_u=std::clamp(uniform(latent_rng),1e-15,1-1e-15);
        for(int g=0;g<c.grid;++g){
            const Gamma pi{poisson_true_rate*beta0[g],beta0[g]},qp=gamma_posterior(pi,c.N,sum);
            const double upi=gamma_loss(pi,c.N,sums[c.N],ref);
            std::vector<double> rh(2*c.ess_max+1),lin(rh.size()),cp(rh.size());
            for(int m=-c.ess_max;m<=c.ess_max;++m){
                rh[m+c.ess_max]=std::abs(upi-gamma_loss(base,c.N+m,sums[c.N+m],ref));
                lin[m+c.ess_max]=gamma_kl(qb,gamma_posterior(pi,c.N-m,lin_sum[c.N-m]));
            }
            // CP: ONE target-posterior Gamma draw per ESS replicate/grid point.
            // Hold this latent fixed for the complete nested replacement path; no MCMC.
            std::mt19937_64 cp_rng(seed(c,o,e,25));std::vector<int> cp_sum(L+1,0);
            const double cp_theta=gamma_draw(qp,cp_rng);
            for(int k=1;k<=L;++k)cp_sum[k]=add_count(cp_sum[k-1],poisson_draw(cp_theta,cp_rng));
            for(int m=-c.ess_max;m<=c.ess_max;++m){
                const int k=c.N+m;const auto key=std::make_pair(k,cp_sum[k]);auto it=cp_cache[g].find(key);
                if(it==cp_cache[g].end())it=cp_cache[g].emplace(key,quantiles.w2sq(qp,gamma_posterior(base,k,cp_sum[k]))).first;
                cp[m+c.ess_max]=it->second;
            }
            // Jones: one target latent, fresh independent datasets for each size/direction.
            const double theta=unit_gamma_quantile(qp.shape,latent_u)/qp.rate;
            std::mt19937_64 j1(seed(c,o,e,23)),j2(seed(c,o,e,24));
            std::vector<double> d1(c.ess_max+1),d2(d1.size());
            for(int m=0;m<=c.ess_max;++m){
                const int a=m?poisson_draw(m*theta,j1):0,b=m?poisson_draw(m*theta,j2):0;
                const auto key1=std::make_pair(m,a),key2=std::make_pair(m,b);
                auto i1=d1cache[g].find(key1),i2=d2cache[g].find(key2);
                if(i1==d1cache[g].end())i1=d1cache[g].emplace(key1,quantiles.w2sq(qp,gamma_posterior(base,c.N+m,add_count(sum,a)))).first;
                if(i2==d2cache[g].end())i2=d2cache[g].emplace(key2,quantiles.w2sq(qb,gamma_posterior(pi,c.N+m,add_count(sum,b)))).first;
                d1[m]=i1->second;d2[m]=i2->second;
            }
            const int m1=minimum(d1,0),m2=minimum(d2,0);
            const Row r={double(minimum(rh,-c.ess_max)),poisson_morita(c,beta0[g]),double(minimum(lin,-c.ess_max)),double(d1[m1]>d2[m2]?-m2:m1),double(minimum(cp,-c.ess_max))};
            for(int j=0;j<METHODS;++j){if(!std::isfinite(r[j]))throw std::runtime_error("Nonfinite Poisson ESS");curves[g][j]+=r[j]/c.ess_reps;}
        }
    }
    for(int g=0;g<c.grid;++g)curves[g][1]=poisson_morita(c,beta0[g]);
    return curves;
}

// Split by observed dataset first, then grid blocks so more than ten cores can
// contribute. Bootstrap paths are reused throughout each block. RNG seeds use
// observed/ESS indices, not task IDs; grid blocks regenerate identical paths.
// Each task owns all mutable state, including quantile caches. Only the job
// queue, completion messages, and first exception are shared between threads.
enum Model {GAUSSIAN,BETA_MODEL,POISSON};
std::vector<Row> simulate_parallel(const Config& c,const std::vector<double>& parameters,Model model_id){
    const int blocks=std::min(c.grid,1+(c.jobs-1)/c.obs_reps);
    const int tasks=c.obs_reps*blocks,workers=std::min(c.jobs,tasks);
    std::vector<std::vector<Row>> results(tasks);
    std::atomic<int> next{0};std::atomic<bool> failed{false};
    std::mutex lock;std::exception_ptr error;int completed=0;
    const std::string model=model_id==POISSON?"Poisson":model_id==BETA_MODEL?"Bernoulli":"Gaussian";
    std::cout<<model<<": using "<<workers<<" workers for "<<tasks<<" tasks\n"<<std::flush;
    auto worker=[&](){
        try{
            while(!failed.load()){
                const int task=next.fetch_add(1);if(task>=tasks)break;
                const int observed=task/blocks,block=task%blocks;
                const int begin=int(int64_t(c.grid)*block/blocks),end=int(int64_t(c.grid)*(block+1)/blocks);
                Config local=c;local.grid=end-begin;
                const std::vector<double> slice(parameters.begin()+begin,parameters.begin()+end);
                results[task]=model_id==POISSON?simulate_poisson(local,slice,observed):
                    model_id==BETA_MODEL?simulate_beta(local,slice,observed):simulate(local,slice,observed);
                std::lock_guard<std::mutex> guard(lock);++completed;
                std::cout<<model<<": completed "<<completed<<'/'<<tasks<<" tasks\n"<<std::flush;
            }
        }catch(...){
            std::lock_guard<std::mutex> guard(lock);
            if(!error)error=std::current_exception();failed=true;
        }
    };
    std::vector<std::thread> threads;threads.reserve(workers);
    try{for(int j=0;j<workers;++j)threads.emplace_back(worker);}
    catch(...){failed=true;for(auto& t:threads)t.join();throw;}
    for(auto& t:threads)t.join();if(error)std::rethrow_exception(error);
    std::vector<Row> curves(c.grid,Row{});
    // Fixed observation order: floating-point reduction is scheduling-independent.
    for(int observed=0;observed<c.obs_reps;++observed)for(int block=0;block<blocks;++block){
        const int begin=int(int64_t(c.grid)*block/blocks);
        const auto& result=results[observed*blocks+block];
        for(int g=0;g<int(result.size());++g)for(int j=0;j<METHODS;++j)
            curves[begin+g][j]+=result[g][j]/c.obs_reps;
    }
    // Keep deterministic Morita curves at their exact continuous values.
    for(int g=0;g<c.grid;++g)curves[g][1]=model_id==POISSON?poisson_morita(c,parameters[g]):model_id==BETA_MODEL?
        beta_morita(c,{beta_p0*parameters[g],(1-beta_p0)*parameters[g]}):
        std::min(1/parameters[g],double(c.ess_max));
    return curves;
}

class PdfCanvas {
    double w_=0,h_=0;
    std::ostringstream s_;
    void rgb(const std::string& c,bool stroke) {
        unsigned rgb=c=="white"?0xffffff:0;
        if(c.size()==7 && c[0]=='#') rgb=std::stoul(c.substr(1),nullptr,16);
        s_<<((rgb>>16)&255)/255.0<<' '<<((rgb>>8)&255)/255.0<<' '<<(rgb&255)/255.0<<(stroke?" RG\n":" rg\n");
    }
    void pen(const std::string& c,double width,std::string dash) {
        rgb(c,true);std::replace(dash.begin(),dash.end(),',',' ');
        s_<<width<<" w ["<<dash<<"] 0 d\n";
    }
public:
    void clip(double x,double y,double w,double h){s_<<"q "<<x<<' '<<h_-y-h<<' '<<w<<' '<<h<<" re W n\n";}
    void unclip(){s_<<"Q\n";}
    void begin(double w,double h){
        w_=w;h_=h;s_.str("");s_.clear();s_.imbue(std::locale::classic());
        // PDF numeric syntax forbids exponent notation, including near-zero trig values.
        s_<<std::fixed<<std::setprecision(8);
    }
    void rect(double x,double y,double w,double h,const std::string& c){rgb(c,false);s_<<x<<' '<<h_-y-h<<' '<<w<<' '<<h<<" re f\n";}
    void line(double x,double y,double xx,double yy,const std::string& c,double width,const std::string& dash){
        pen(c,width,dash);s_<<x<<' '<<h_-y<<" m "<<xx<<' '<<h_-yy<<" l S\n";
    }
    void dotted_line(double x,double y,double xx,double yy,double width){
        s_<<"q 1 J\n"; // Round caps make zero-length dashes circular dots.
        line(x,y,xx,yy,"black",width,"0 6");
        s_<<"Q\n";
    }
    void path(const std::string& d,const std::string& c,double width,const std::string& dash){
        if(d.empty())return;
        pen(c,width,dash);std::istringstream in(d);char op;double x,y;
        while(in>>op>>x>>y)s_<<x<<' '<<h_-y<<(op=='M'?" m\n":" l\n");
        s_<<"S\n";
    }
    // Helvetica advance widths (per 1000 em) for ASCII 32..126.
    static double helvetica_width(unsigned char ch){
        static const int w[95]={278,278,355,556,556,889,667,191,333,333,389,584,278,333,278,278,
            556,556,556,556,556,556,556,556,556,556,278,278,584,584,584,556,
            1015,667,667,722,722,667,611,778,722,278,500,667,556,833,722,778,
            667,778,722,667,611,722,667,944,667,667,611,278,278,278,469,556,
            333,556,556,500,556,556,278,556,556,222,222,500,222,833,556,556,
            556,556,333,500,278,556,500,722,500,500,500,334,260,334,584};
        if(ch>=32&&ch<=126)return w[ch-32]/1000.;
        if(ch==151)return 1;
        return .556;
    }
    void text(double x,double y,const std::string& text,double size,const std::string& anchor,bool rotated,double angle=0){
        struct Glyph{unsigned char ch;bool symbol;bool sub;bool hat=false;bool nested=false;};std::vector<Glyph> glyphs;
        const std::string theta_pi=R"(\hat{\theta}_{\pi})",theta_qb=R"(\hat{\theta}_{q_b})",theta_qpi=R"(\hat{\theta}_{q_\pi})";
        for(size_t i=0;i<text.size();){
            if(text.compare(i,theta_pi.size(),theta_pi)==0){
                glyphs.push_back({'q',true,false,true});glyphs.push_back({'p',true,true});i+=theta_pi.size();
            }
            else if(text.compare(i,theta_qb.size(),theta_qb)==0){
                glyphs.push_back({'q',true,false,true});glyphs.push_back({'q',false,true});
                glyphs.push_back({'b',false,true,false,true});i+=theta_qb.size();
            }
            else if(text.compare(i,theta_qpi.size(),theta_qpi)==0){
                glyphs.push_back({'q',true,false,true});glyphs.push_back({'q',false,true});
                glyphs.push_back({'p',true,true,false,true});i+=theta_qpi.size();
            }
            else if(text.compare(i,2,"θ")==0){glyphs.push_back({'q',true,false});i+=2;}
            else if(text.compare(i,3,"ₛ")==0){glyphs.push_back({'s',false,true});i+=3;}
            else if(text.compare(i,2,"μ")==0){glyphs.push_back({'m',true,false});i+=2;}
            else if(text.compare(i,2,"τ")==0){glyphs.push_back({'t',true,false});i+=2;}
            else if(text.compare(i,2,"α")==0){glyphs.push_back({'a',true,false});i+=2;}
            else if(text.compare(i,2,"β")==0){glyphs.push_back({'b',true,false});i+=2;}
            else if(text.compare(i,3,"₀")==0){glyphs.push_back({'0',false,true});i+=3;}
            else if(text.compare(i,3,"—")==0){glyphs.push_back({151,false,false});i+=3;}
            else if(text.compare(i,3,"–")==0){glyphs.push_back({150,false,false});i+=3;}
            else {glyphs.push_back({static_cast<unsigned char>(text[i]),false,false});++i;}
        }
        auto advance=[](const Glyph& g){
            double u=helvetica_width(g.ch);
            if(g.symbol)u=g.ch=='a'?.631:g.ch=='b'?.549:g.ch=='t'?.439:g.ch=='q'?.521:g.ch=='p'?.549:.576;
            return u*(g.nested?.49:g.sub?.7:1);
        };
        double total=0;for(auto g:glyphs)total+=advance(g)*size;
        double offset=anchor=="middle"?-total/2:anchor=="end"?-total:0;
        const double phi=rotated?std::acos(-1.)/2:angle;
        const double cosine=rotated?0.:std::cos(phi),sine=rotated?1.:std::sin(phi);
        s_<<"q "<<cosine<<' '<<sine<<' '<<-sine<<' '<<cosine<<' '<<x<<' '<<h_-y<<" cm 0 0 0 rg\n";
        // Consecutive glyphs of one font and size go out as a single string, so the
        // viewer applies the font's own spacing instead of per-glyph placement.
        for(size_t i=0;i<glyphs.size();){
            size_t j=i;double run_width=0;
            while(j<glyphs.size()&&glyphs[j].symbol==glyphs[i].symbol&&glyphs[j].sub==glyphs[i].sub&&glyphs[j].hat==glyphs[i].hat&&glyphs[j].nested==glyphs[i].nested){
                run_width+=advance(glyphs[j])*size;++j;
            }
            const bool sub=glyphs[i].sub;
            s_<<"BT 0 Tc 0 Tw 100 Tz /"<<(glyphs[i].symbol?"F2":"F1")<<' '<<size*(glyphs[i].nested?.49:sub?.7:1)<<" Tf 1 0 0 1 "<<offset<<' '<<(glyphs[i].nested?-size*.35:sub?-size*.2:0)<<" Tm (";
            for(size_t k=i;k<j;++k){
                const unsigned char ch=glyphs[k].ch;
                if(ch=='('||ch==')'||ch=='\\')s_<<'\\';
                s_<<static_cast<char>(ch);
            }
            s_<<") Tj ET\n";
            if(glyphs[i].hat)s_<<"0 0 0 RG 0.6 w [] 0 d "<<offset+size*.08<<' '<<size*.77
                <<" m "<<offset+size*.26<<' '<<size*.90<<" l "<<offset+size*.44<<' '<<size*.77<<" l S\n";
            offset+=run_width;i=j;
        }
        s_<<"Q\n";
    }
    void save(const fs::path& path){
        std::ofstream out(path,std::ios::binary);out.exceptions(std::ios::failbit|std::ios::badbit);
        const std::string content=s_.str();std::ostringstream box;box.imbue(std::locale::classic());box<<std::fixed<<std::setprecision(8)<<w_<<' '<<h_;
        std::vector<std::string> objects={
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 "+box.str()+"] /Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >>",
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
            "<< /Type /Font /Subtype /Type1 /BaseFont /Symbol >>",
            "<< /Length "+std::to_string(content.size())+" >>\nstream\n"+content+"endstream"};
        out<<"%PDF-1.4\n%\342\343\317\323\n";std::vector<std::streamoff> positions;
        for(size_t i=0;i<objects.size();++i){positions.push_back(out.tellp());out<<i+1<<" 0 obj\n"<<objects[i]<<"\nendobj\n";}
        const std::streamoff xref=out.tellp();out<<"xref\n0 7\n0000000000 65535 f \n";
        for(auto pos:positions)out<<std::setw(10)<<std::setfill('0')<<pos<<" 00000 n \n";
        out<<"trailer\n<< /Size 7 /Root 1 0 R >>\nstartxref\n"<<xref<<"\n%%EOF\n";out.close();
    }
};
std::string number(double value){std::ostringstream s;s<<std::setprecision(4)<<value;return s.str();}
// Fixed decimal labels, with no negative zero or unnecessary trailing .0.
std::string tick_label(double value){
    double rounded=std::round(value*10)/10;
    if(rounded==0)rounded=0;
    std::ostringstream out;out.imbue(std::locale::classic());
    out<<std::fixed<<std::setprecision(1)<<rounded;
    std::string label=out.str();
    if(label.size()>2&&label.substr(label.size()-2)==".0")label.resize(label.size()-2);
    return label;
}
void plot(const Config& c,const std::vector<double>& tau2,const std::vector<Row>& gaussian,
          const std::vector<double>& kappa,const std::vector<Row>& beta_curves,
          const std::vector<double>& beta0,const std::vector<Row>& poisson_curves){
    std::vector<Model> selected;
    if(!gaussian.empty())selected.push_back(GAUSSIAN);
    if(!poisson_curves.empty())selected.push_back(POISSON);
    if(!beta_curves.empty())selected.push_back(BETA_MODEL);
    const int panels=int(selected.size());
    // Match Sufficiency_RHWF_Distances.pdf's 1500x650 canvas for three panels:
    // equal displayed width then preserves its 16pt ticks, 22pt axes, 17pt legend.
    // Square panels remain a requirement (reference panels are 410x390).
    const double top=30,w=panels==3?410:545,h=w,gap=panels==3?85:100;
    const double width=panels==3?1500:675+(panels-1)*(w+gap);
    const std::array<std::string,METHODS> colors={"#0072B2","#CC79A7","#D55E00","#009E73","#6A3D9A"};
    const std::array<std::string,METHODS> dashes={"","","3 3","9 3 2 3","7 3"};
    const double height=panels==3?650:panels==1?870:780;
    PdfCanvas pdf;pdf.begin(width,height);pdf.rect(0,0,width,height,"white");
    for(int panel=0;panel<panels;++panel){
        const Model model=selected[panel];
        const bool beta=model==BETA_MODEL,poisson=model==POISSON;
        const auto& values=poisson?beta0:beta?kappa:tau2;
        const auto& curves=poisson?poisson_curves:beta?beta_curves:gaussian;
        const double left=85+panel*(w+gap),ymax=20;
        auto coordinate=[&](double v){return model==GAUSSIAN?.5*std::log(v):v;};
        const double xmin=model==GAUSSIAN?c.log_tau_min:values.front(),xmax=model==GAUSSIAN?c.log_tau_max:values.back();
        auto px=[&](double x){return left+(x-xmin)/(xmax-xmin)*w;};
        auto py=[&](double y){return top+h-y/ymax*h;};
        std::vector<double> xticks{xmin,xmax};
        if(model!=GAUSSIAN){for(int t=1;t<5;++t){double x=std::round(xmin+(xmax-xmin)*t/5);if(x>xmin&&x<xmax)xticks.push_back(x);}}
        else for(double x:{-1.5,-1.,-.5,0.,.5})if(x>=xmin&&x<=xmax)xticks.push_back(x);
        std::sort(xticks.begin(),xticks.end());xticks.erase(std::unique(xticks.begin(),xticks.end()),xticks.end());
        for(double x:xticks){
            pdf.line(px(x),top+h,px(x),top+h+5,"black",1,"");
            pdf.text(px(x),top+h+28,tick_label(x),16,"middle",false);
        }
        for(int y:{0,5,10,15,20}){
            pdf.line(left,py(y),left+w,py(y),"#DDDDDD",.6,"");
            pdf.line(left-4,py(y),left,py(y),"black",1,"");
            pdf.text(left-10,py(y)+5,std::to_string(y),16,"end",false);
        }
        pdf.line(left,top,left,top+h,"black",1,"");pdf.line(left,top+h,left+w,top+h,"black",1,"");
        // Display restriction only: retain signed ESS in memory and clip paths at
        // the panel edges. Do not replace negative estimates by zero.
        pdf.clip(left,top,w,h);
        for(int j=0;j<METHODS;++j){
            std::ostringstream path;path.imbue(std::locale::classic());path<<std::setprecision(12);
            for(int g=0;g<c.grid;++g)path<<(g?'L':'M')<<' '<<px(coordinate(values[g]))<<' '<<py(curves[g][j])<<' ';
            pdf.path(path.str(),colors[j],2.2,dashes[j]);
        }
        // Nominal is an uncapped theoretical reference, clipped only for display.
        std::ostringstream nominal;nominal.imbue(std::locale::classic());nominal<<std::setprecision(12);
        for(int g=0;g<c.grid;++g)nominal<<(g?'L':'M')<<' '<<px(coordinate(values[g]))<<' '<<py(poisson?values[g]:beta?values[g]-1:1/values[g])<<' ';
        pdf.path(nominal.str(),"black",.9,"8 4");pdf.unclip();
        pdf.text(left+w/2,top+h+65,poisson?"β₀":beta?"α₀ + β₀":"ln(τ₀)",22,"middle",false);
        if(panel==0)pdf.text(25,top+h/2,"Mean estimated ESS",22,"middle",true);
    }
    // Row-major requested order: nominal, Morita, Lin KL, Lin W2, RH, Jones.
    // Long descriptive entries get two columns for three panels, one for a single
    // panel. Keep the same 17pt legend font as Sufficiency_RHWF.cpp.
    const int legend_columns=panels==1?1:2;
    const double column=width/legend_columns;
    const std::array<int,6> legend_order={5,1,2,4,0,3};
    for(int entry=0;entry<6;++entry){
        const int j=legend_order[entry];
        const double x=35+(entry%legend_columns)*column,y=(panels==3?550:680)+(entry/legend_columns)*32;
        pdf.line(x,y-5,x+45,y-5,j==5?"black":colors[j],j==5?.9:2.2,j==5?"8 4":dashes[j]);
        std::string label=j==5?"Nominal ESS":names[j];
        // Optional non-predictive Lin schemes must be labelled honestly too.
        if(j==2&&c.lin_sampling=="marginal")label="Lin / baseline marginal predictive + KL";
        if(j==2&&c.lin_sampling=="resampling")label="Lin / resampling + KL";
        if(j==2&&c.lin_sampling=="plugin")label="Lin / baseline posterior mean plug-in + KL";
        pdf.text(x+60,y,label,17,"start",false);
    }
    pdf.save(c.output_dir/(c.prefix+".pdf"));
}
int main(int argc,char** argv){
    try{
        const Config c=parse(argc,argv);const auto start=std::chrono::steady_clock::now();
        fs::create_directories(c.output_dir);
        std::cout<<"No-conflict comparison; models="<<(c.models=="beta"?"bernoulli":c.models)<<"; no MCMC\n"
                 <<"N="<<c.N<<"; grid="<<c.grid<<"; observed datasets="<<c.obs_reps
                 <<"; worker threads="<<c.jobs<<"; ESS replicates="<<c.ess_reps<<"; bootstrap datasets="<<c.samp_reps<<'\n';
        std::vector<double> tau2,kappa,beta0;std::vector<Row> gaussian,beta_curves,poisson_curves;
        if(c.models=="all"||c.models=="both"||c.models=="gaussian"){
            const Config& run=c;
            if(std::exp(-2*c.log_tau_min)>c.ess_max)
                std::cout<<"Gaussian nominal exceeds ess-max near the lower bound; reported Morita is capped at ess-max.\n";
            tau2=grid(run);gaussian=simulate_parallel(run,tau2,GAUSSIAN);
        }
        if(c.models=="all"||c.models=="poisson"){
            if(c.poisson_beta_max>c.ess_max)
                std::cout<<"Poisson nominal reference exceeds ess-max; estimates use the finite search.\n";
            beta0=poisson_grid(c);poisson_curves=simulate_parallel(c,beta0,POISSON);
        }
        if(c.models=="all"||c.models=="both"||c.models=="beta"){
            const Config& run=c;
            if(c.beta_kappa_max-1>c.ess_max)
                std::cout<<"Bernoulli nominal reference exceeds ess-max; all Bernoulli methods use the finite search.\n";
            kappa=beta_grid(run);beta_curves=simulate_parallel(run,kappa,BETA_MODEL);
        }
        plot(c,tau2,gaussian,kappa,beta_curves,beta0,poisson_curves);
        std::cout<<"Saved PDF to "<<fs::absolute(c.output_dir/(c.prefix+".pdf")).string()<<'\n'
                 <<"Elapsed seconds: "<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<'\n';
        return 0;
    }catch(const std::exception& e){std::cerr<<"Error: "<<e.what()<<'\n';return 1;}
}
