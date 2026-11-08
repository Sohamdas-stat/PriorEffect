/*
Mixture_CP_compare: comparison of CP variants for the two-component Gaussian mixture
    X_i ~ 1/2 N(0,1) + 1/2 N(theta,1),   theta unknown (one component is known).
Data X_N (N=20 by default) are drawn with theta = true_theta (default 3); obs_reps fixed datasets are reused everywhere.

Priors on theta (both proper):
  target   theta ~ N(mu0, tau0^2)                      (heatmap axes mu0 x tau0; line plots fix tau0^2 = line_tau2)
  baseline theta ~ N(base_mu, base_sd^2)   default N(0,10^2): weakly informative. A FLAT baseline is impossible: as
           |theta| -> infinity the likelihood tends to a nonzero constant, so the flat-prior posterior is improper.
The posterior is a mixture of 2^n normals (one per subset of observations assigned to the N(theta,1) component), which
is not usable for n = 20..39; every posterior is therefore handled by MCMC, never by quadrature:
  * draws: Metropolis-Hastings on theta with the exact marginal likelihood prod_i [phi(y_i)+phi(y_i-theta)]/2
    (labels integrated out). Each iteration is, with equal probability, a random-walk step or an independence step from
    a mixture of Gaussians centred at the prior (mu0,tau0) and at a Gaussian fit of the baseline posterior; the
    independence steps let the chain jump between the prior-driven mode and the data-driven mode when the posterior is
    bimodal (prior-data conflict). Chains for consecutive m are warm-started from each other.
  * HPD regions are never assumed to be intervals: the (1-alpha) HPD region of a posterior is {theta: log p(theta) >= t}
    with t the alpha-quantile of log p over its own draws (unnormalised log p is enough).
  * r1 = P(A), r2 = Q(A) are fractions of the P draws / Q draws lying in A, with the density of the other posterior
    evaluated at those draws.

Pseudo-data: 2N-1 observations Y^(2N-1) from ONE theta_star ~ q_b(.|X_N) (predictive: Y_j ~ mixture(theta_star)) or from
resampling X_N; Y^(N-m) is the prefix of length N-m, m=-(N-1)..N-1 (sequential deletion).
Compared posteriors: q_b(.|X_N) versus q_pi(.|Y^(N-m)); estimated ESS = argmin_m loss.

Coverage probabilities (alpha excluded, cap=c=1-alpha), P=q_b, Q=q_pi(.|Y^(N-m)):
  two-sided: A=HPD_P ∩ HPD_Q,  r1=P(A), r2=Q(A)
  one-sided: A=HPD_Q (the moving pseudo-posterior truncates), r1=P(A), r2=1-alpha
Loss1 = (c-min(r1,r2))^2 + (r1-r2)^2
Loss2 = max(0,c-r1)^2 + max(0,c-r2)^2        [= (c-min(c,r1))^2 + (c-min(c,r2))^2]
Exact ties pick the middle tied candidate (lower middle if even). A cell is NA when no m yields an overlapping
region; NAs are omitted from all averages. Every grid point is averaged over obs_reps x ess_reps estimates.
MCMC defaults: keep every post-burn-in draw (thin=1); optional --thin k keeps every kth draw.
Burn-in defaults to ceil(0.1*draws), and baseline burn-in to ceil(0.1*base_draws), unless explicitly overridden.
Monte Carlo noise depends on effective sample size, not just the number of retained draws; correlated draws
can have substantially larger errors than independent draws. Thinning does not cure poor mixing.

Sections (each with its own progress messages): 2 heatmap sections (resampling, predictive; grid x grid over
mu0 in [-1,7], tau0 in [0.4,0.8]) and 2 line-plot sections (resampling, predictive; line_grid points over mu0 at
tau0^2 = 0.2). Output: a 2x5 PDF (4 heatmaps + 1 line plot per row; each row's line plot shows loss1/loss2 (red/blue)
with two-sided (solid) and one-sided (dashed) truncation for that row's sampler), plus CSV tables.
Line-plot reference line (no text): a vertical dashed line at true theta. There is no horizontal nominal-ESS line: for
this mixture the prior N(mu0,tau0^2) has no exact "number of observations" equivalent to compare against.

Build: c++ -std=c++17 -O3 -pthread Mixture_CP_compare.cpp -o Mixture_CP_compare
Run:   ./Mixture_CP_compare --obs-reps 10 --ess-reps 10 --grid 21 --line-grid 51 --draws 3000
Under Slurm the worker count defaults to SLURM_CPUS_PER_TASK; override with --n-jobs.
Use --help for options. Monte Carlo estimates are reproducible (fixed seeds, independent of the thread count).
*/
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <sys/resource.h>
namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;
constexpr double NA=std::numeric_limits<double>::quiet_NaN();
constexpr double INF=std::numeric_limits<double>::infinity();
constexpr double INV_SQRT_2PI=0.3989422804014327;
constexpr const char* PREFIX="Mixture_CP_compare";
constexpr int SCHEMES=2,LOSSES=2,DEFS=2,COLS=LOSSES*DEFS; // column = loss*DEFS+definition
enum Scheme {RESAMPLING=0,PREDICTIVE=1};
enum Definition {TWO_SIDED=0,ONE_SIDED=1};
constexpr std::array<const char*,SCHEMES> SCHEME_NAMES={"resampling","predictive"};
constexpr std::array<const char*,DEFS> DEF_NAMES={"two-sided","one-sided"};
struct Config {
    int N=20,obs_reps=10,ess_reps=10,grid=21,line_grid=51,n_jobs=0,progress_messages=10;
    int draws=3000,burn_in=300,thin=1,base_draws=20000,base_burn=2000;
    bool burn_in_explicit=false,base_burn_explicit=false;
    double mu_min=-1,mu_max=7,tau_min=0.4,tau_max=0.8,line_tau2=0.2;
    double true_theta=3,base_mu=0,base_sd=10,alpha=0.05;
    uint64_t data_seed=20261015ULL,sampling_seed=20261031ULL;
    fs::path output_dir=fs::path("output_dir");
};
uint64_t mix(uint64_t x){x+=0x9e3779b97f4a7c15ULL;x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;x=(x^(x>>27))*0x94d049bb133111ebULL;return x^(x>>31);}
double lin(double a,double b,int i,int n){return n>1?a+(b-a)*i/(n-1):a;}
fs::path named(const Config& c,const std::string& suffix){return c.output_dir/(std::string(PREFIX)+suffix);}
std::string fmt_time(double s){
    std::ostringstream o;o<<std::fixed;
    if(s<60)o<<std::setprecision(1)<<s<<" s";else if(s<3600)o<<std::setprecision(2)<<s/60<<" mins";else o<<std::setprecision(2)<<s/3600<<" hrs";
    return o.str();
}

// ---------- posterior of theta: unnormalised log density and MCMC ----------
// Observations y[0..n), a[i]=phi(y[i]); prior theta ~ N(mu, 1/nu).
struct Dens {const double* y;const double* a;int n;double mu,nu;};
inline double logp(const Dens& d,double th){
    double prod=1,ls=0;
    for(int i=0;i<d.n;++i){
        const double r=d.y[i]-th;prod*=d.a[i]+INV_SQRT_2PI*std::exp(-.5*r*r);
        if(prod<1e-200){ls+=std::log(prod);prod=1;}
    }
    ls+=std::log(prod);
    const double u=th-d.mu;return ls-.5*d.nu*u*u;
}
struct Prop {std::vector<std::pair<double,double>> gauss;double p_rw,h;}; // independence proposals N(mean,sd) + random-walk step h
inline double normal_pdf(double x,double m,double s){const double z=(x-m)/s;return INV_SQRT_2PI/s*std::exp(-.5*z*z);}
inline double q_ind(const Prop& p,double x){double q=0;for(const auto& g:p.gauss)q+=normal_pdf(x,g.first,g.second);return q/p.gauss.size();}
// Metropolis-Hastings: random-walk and independence (mixture-of-Gaussians) steps; keeps `draws` draws after `burn`
// iterations, every `thin`-th. Returns the final state (for warm starts).
double mh_chain(const Dens& d,const Prop& pr,int burn,int draws,int thin,double theta0,std::mt19937_64& rng,double* out){
    std::uniform_real_distribution<double> unif(0,1);std::normal_distribution<double> nrm(0,1);
    double th=theta0,lp=logp(d,th);int kept=0;
    const long long total=burn+(long long)draws*thin;
    for(long long it=0;it<total;++it){
        double prop,lpp,log_ratio;
        if(unif(rng)<pr.p_rw){
            prop=th+pr.h*nrm(rng);lpp=logp(d,prop);log_ratio=lpp-lp;
        }else{
            const auto& g=pr.gauss[size_t(unif(rng)*pr.gauss.size())%pr.gauss.size()];
            prop=g.first+g.second*nrm(rng);
            const double qn=q_ind(pr,prop),qo=q_ind(pr,th);
            if(!(qn>0)||!(qo>0)){goto record;}
            lpp=logp(d,prop);log_ratio=lpp-lp+std::log(qo)-std::log(qn);
        }
        if(std::log(unif(rng))<log_ratio){th=prop;lp=lpp;}
        record:
        if(it>=burn&&(it-burn)%thin==thin-1)out[kept++]=th;
    }
    return th;
}
// ---------- data, baseline posterior and pseudo-data ----------
struct Series {std::vector<double> y,a;}; // observations and phi(y)
Series make_series(const std::vector<double>& y){
    Series s;s.y=y;s.a.resize(y.size());for(size_t i=0;i<y.size();++i)s.a[i]=INV_SQRT_2PI*std::exp(-.5*y[i]*y[i]);return s;
}
std::vector<Series> observations(const Config& c){
    std::vector<Series> data;
    for(int o=0;o<c.obs_reps;++o){
        std::mt19937_64 rng(mix(c.data_seed^mix(o+1)));std::normal_distribution<double> nrm(0,1);std::bernoulli_distribution coin(.5);
        std::vector<double> y(c.N);for(double& v:y)v=(coin(rng)?c.true_theta:0.)+nrm(rng);
        data.push_back(make_series(y));
    }
    return data;
}
struct Baseline {
    Series x;std::vector<double> pool,th,lp;std::vector<char> in;double t=NA,mean=NA,sd=NA; // pool: all draws; th: subset used to cap coverage evaluation cost at L draws
};
Baseline make_baseline(const Config& c,const Series& x,int o){
    Baseline b;b.x=x;const Dens d{b.x.y.data(),b.x.a.data(),c.N,c.base_mu,1/(c.base_sd*c.base_sd)};
    double ybar=0;for(double v:x.y)ybar+=v;ybar/=c.N;
    Prop pr{{{2*ybar,1.0},{c.base_mu,c.base_sd}},0.7,2/std::sqrt(d.nu+.5*c.N)};
    std::mt19937_64 rng(mix(c.sampling_seed^mix(o+1)^mix(99)));
    b.pool.resize(c.base_draws);mh_chain(d,pr,c.base_burn,c.base_draws,1,2*ybar,rng,b.pool.data());
    const int stride=std::max(1,c.base_draws/c.draws);b.th.resize(c.draws);b.lp.resize(c.draws);
    for(int j=0;j<c.draws;++j){b.th[j]=b.pool[size_t(j)*stride];b.lp[j]=logp(d,b.th[j]);}
    std::vector<double> tmp=b.lp;const size_t idx=size_t(std::floor(c.alpha*c.draws+1e-9));
    std::nth_element(tmp.begin(),tmp.begin()+idx,tmp.end());b.t=tmp[idx];
    b.in.resize(c.draws);for(int j=0;j<c.draws;++j)b.in[j]=b.lp[j]>=b.t;
    double m=0,m2=0;for(double v:b.pool){m+=v;m2+=v*v;}m/=b.pool.size();b.mean=m;b.sd=std::sqrt(std::max(1e-12,m2/b.pool.size()-m*m));
    return b;
}
using PathSet=std::array<std::vector<Series>,SCHEMES>; // [scheme][o*ess_reps+e]; each series has 2N-1 observations
PathSet build_paths(const Config& c,const std::vector<Series>& data,const std::vector<Baseline>& base){
    PathSet paths;
    for(int s=0;s<SCHEMES;++s)paths[s].resize(size_t(c.obs_reps)*c.ess_reps);
    for(int o=0;o<c.obs_reps;++o)for(int e=0;e<c.ess_reps;++e){
        const size_t id=size_t(o)*c.ess_reps+e;const uint64_t seed=c.sampling_seed^mix(uint64_t(o)+1)^mix((uint64_t(e)+1)<<20);
        std::mt19937_64 rr(mix(seed^mix(11))),pr(mix(seed^mix(12)));
        std::uniform_int_distribution<int> index(0,c.N-1);std::vector<double> y(2*c.N-1);
        for(double& v:y)v=data[o].y[index(rr)];
        paths[RESAMPLING][id]=make_series(y);
        std::uniform_int_distribution<size_t> pick(0,base[o].pool.size()-1);std::normal_distribution<double> nrm(0,1);std::bernoulli_distribution coin(.5);
        const double theta_star=base[o].pool[pick(pr)]; // ONE theta_star ~ q_b(.|X_N) generates the whole path
        for(double& v:y)v=(coin(pr)?theta_star:0.)+nrm(pr);
        paths[PREDICTIVE][id]=make_series(y);
    }
    return paths;
}

// ---------- coverage probabilities, losses, argmin ----------
double loss1(double r1,double r2,double cap){const double a=cap-std::min(r1,r2),b=r1-r2;return a*a+b*b;}
double loss2(double r1,double r2,double cap){const double a=cap-std::min(cap,r1),b=cap-std::min(cap,r2);return a*a+b*b;}
// Minimizing m (index k -> m=k-M); exact ties select the middle tied candidate (lower middle if even). NA if none finite.
double middle_argmin(const double* gap,int len,int M){
    double best=INF;
    for(int k=0;k<len;++k)if(std::isfinite(gap[k])&&gap[k]<best)best=gap[k];
    int n=0;
    for(int k=0;k<len;++k)if(std::isfinite(gap[k])&&gap[k]==best)++n;
    if(!n)return NA;
    const int want=(n-1)/2;int seen=0;
    for(int k=0;k<len;++k)if(std::isfinite(gap[k])&&gap[k]==best){if(seen==want)return k-M;++seen;}
    return NA;
}

// ---------- simulation sections ----------
struct Section {std::string name;std::vector<int> schemes;std::vector<double> mus,taus;};
size_t index_of(const Config& c,const Section& sec,int si,int col,int i,int j,int o,int e){
    return (((((size_t(si)*COLS+col)*sec.mus.size()+i)*sec.taus.size()+j)*c.obs_reps+o)*c.ess_reps)+e;
}
struct Buffers {std::vector<double> thq,lq,lqp,lpq,tmp,gap;};
// One task = (dataset o, prior mean index i): all tau0, all ESS replicates, all schemes of the section.
void run_task(const Config& c,const Section& sec,const std::vector<Baseline>& base,const PathSet& paths,int o,int i,std::vector<double>& R){
    const int N=c.N,M=N-1,len=2*M+1,n=c.draws;const double cap=1-c.alpha;const Baseline& B=base[o];
    const Dens dp{B.x.y.data(),B.x.a.data(),N,c.base_mu,1/(c.base_sd*c.base_sd)};
    Buffers buf;buf.thq.resize(n);buf.lq.resize(n);buf.lqp.resize(n);buf.lpq.resize(n);buf.tmp.resize(n);buf.gap.resize(size_t(COLS)*len);
    const size_t cut=size_t(std::floor(c.alpha*n+1e-9));
    for(int e=0;e<c.ess_reps;++e)for(size_t si=0;si<sec.schemes.size();++si){
        const Series& path=paths[sec.schemes[si]][size_t(o)*c.ess_reps+e];
        for(size_t j=0;j<sec.taus.size();++j){
            const double mu0=sec.mus[i],tau0=sec.taus[j],nu0=1/(tau0*tau0);
            std::mt19937_64 rng(mix(c.sampling_seed^mix(o+1)^mix((uint64_t(e)+1)<<20)^mix(1000003ULL*(i+1)+7919ULL*(j+1)+sec.schemes[si]+17)));
            std::fill(buf.gap.begin(),buf.gap.end(),NA);bool any[DEFS]={false,false};double prev=B.mean;
            for(int m=-M;m<=M;++m){
                const int k=N-m;const Dens dq{path.y.data(),path.a.data(),k,mu0,nu0};
                const Prop pr{{{mu0,tau0},{B.mean,1.5*B.sd}},0.5,2/std::sqrt(nu0+.5*k)};
                prev=mh_chain(dq,pr,c.burn_in,n,c.thin,prev,rng,buf.thq.data());
                for(int t=0;t<n;++t){buf.lq[t]=logp(dq,buf.thq[t]);buf.lqp[t]=logp(dq,B.th[t]);buf.lpq[t]=logp(dp,buf.thq[t]);}
                buf.tmp=buf.lq;std::nth_element(buf.tmp.begin(),buf.tmp.begin()+cut,buf.tmp.end());const double tq=buf.tmp[cut];
                int c1=0,c2=0,c3=0;
                for(int t=0;t<n;++t){
                    if(buf.lqp[t]>=tq){++c3;if(B.in[t])++c1;}   // P draws in HPD_Q (and in HPD_P)
                    if(buf.lq[t]>=tq&&buf.lpq[t]>=B.t)++c2;     // Q draws in HPD_P and HPD_Q
                }
                const double r1[DEFS]={std::min(cap,double(c1)/n),std::min(1.,double(c3)/n)},r2[DEFS]={std::min(cap,double(c2)/n),cap};
                for(int def=0;def<DEFS;++def){
                    buf.gap[size_t(0*DEFS+def)*len+m+M]=loss1(r1[def],r2[def],cap);
                    buf.gap[size_t(1*DEFS+def)*len+m+M]=loss2(r1[def],r2[def],cap);
                    any[def]|=(def==TWO_SIDED)?(r1[def]>0||r2[def]>0):(r1[def]>0);
                }
            }
            for(int col=0;col<COLS;++col)
                R[index_of(c,sec,int(si),col,i,int(j),o,e)]=any[col%DEFS]?middle_argmin(&buf.gap[size_t(col)*len],len,M):NA;
        }
    }
}
unsigned worker_count(const Config& c,int jobs){
    unsigned w;
    if(c.n_jobs>0)w=c.n_jobs;
    else if(const char* s=std::getenv("SLURM_CPUS_PER_TASK"))w=std::max(1,std::atoi(s));
    else if(const char* s2=std::getenv("SLURM_CPUS_ON_NODE"))w=std::max(1,std::atoi(s2));
    else{unsigned cores=std::thread::hardware_concurrency();w=cores>1?cores-1:1;}
    return std::min<unsigned>(std::max(1u,w),unsigned(jobs));
}
std::vector<double> run_section(const Config& c,const Section& sec,int index,int total,const std::vector<Baseline>& base,const PathSet& paths){
    const int nmu=int(sec.mus.size()),jobs=c.obs_reps*nmu;const unsigned workers=worker_count(c,jobs);
    std::cout<<"\n=== Section "<<index<<"/"<<total<<": "<<sec.name<<" ===\n"
        <<"  mu0 points: "<<nmu<<", tau0 points: "<<sec.taus.size()<<", schemes: "<<sec.schemes.size()<<", tasks: "<<jobs<<", workers: "<<workers<<'\n'<<std::flush;
    std::vector<double> R(size_t(sec.schemes.size())*COLS*nmu*sec.taus.size()*c.obs_reps*c.ess_reps,NA);
    std::atomic<int> next{0};std::atomic<bool> failed{false};std::mutex mutex;std::exception_ptr error;int done=0,checkpoint=1;const auto start=Clock::now();
    auto worker=[&](){try{while(!failed){
        const int task=next.fetch_add(1);if(task>=jobs)break;
        run_task(c,sec,base,paths,task/nmu,task%nmu,R);
        std::lock_guard<std::mutex> lock(mutex);++done;
        while(checkpoint<=c.progress_messages&&int64_t(done)*c.progress_messages>=int64_t(checkpoint)*jobs){
            const double s=std::chrono::duration<double>(Clock::now()-start).count();
            std::cout<<"  ["<<index<<"/"<<total<<"] Progress: "<<std::lround(100.0*checkpoint/c.progress_messages)<<"%, time elapsed: "<<fmt_time(s)
                <<", estimated time left: "<<fmt_time(s*(jobs-done)/done)<<'\n'<<std::flush;++checkpoint;}
    }}catch(...){std::lock_guard<std::mutex> lock(mutex);if(!error)error=std::current_exception();failed=true;}};
    std::vector<std::thread> threads;
    try{for(unsigned t=0;t<workers;++t)threads.emplace_back(worker);}catch(...){failed=true;for(auto& t:threads)t.join();throw;}
    for(auto& t:threads)t.join();if(error)std::rethrow_exception(error);
    return R;
}
// NA-omitted average over all obs_reps x ess_reps estimates at each grid point: [col][i*ntau+j].
std::array<std::vector<double>,COLS> aggregate(const Config& c,const Section& sec,const std::vector<double>& R,int si,size_t& valid,size_t& total){
    std::array<std::vector<double>,COLS> out;const size_t nmu=sec.mus.size(),ntau=sec.taus.size();
    for(int col=0;col<COLS;++col){
        out[col].assign(nmu*ntau,NA);
        for(size_t i=0;i<nmu;++i)for(size_t j=0;j<ntau;++j){
            double sum=0;int n=0;
            for(int o=0;o<c.obs_reps;++o)for(int e=0;e<c.ess_reps;++e){const double v=R[index_of(c,sec,si,col,int(i),int(j),o,e)];if(std::isfinite(v)){sum+=v;++n;}}
            valid+=n;total+=size_t(c.obs_reps)*c.ess_reps;out[col][i*ntau+j]=n?sum/n:NA;
        }
    }
    return out;
}

// ---------- vector PDF ----------
class PdfCanvas {
    double w_=0,h_=0;
    std::ostringstream s_;
    void rgb(const std::string& c,bool stroke) {
        unsigned v=c=="white"?0xffffff:0;
        if(c.size()==7 && c[0]=='#') v=std::stoul(c.substr(1),nullptr,16);
        s_<<((v>>16)&255)/255.0<<' '<<((v>>8)&255)/255.0<<' '<<(v&255)/255.0<<(stroke?" RG\n":" rg\n");
    }
    void pen(const std::string& c,double width,std::string dash,bool round) {
        rgb(c,true);std::replace(dash.begin(),dash.end(),',',' ');
        s_<<width<<" w "<<(round?1:0)<<" J "<<(round?1:0)<<" j ["<<dash<<"] 0 d\n";
    }
public:
    void begin(double w,double h){w_=w;h_=h;s_.str("");s_.clear();s_<<std::setprecision(8);}
    void rect(double x,double y,double w,double h,const std::string& fill,const std::string& stroke=""){
        rgb(fill,false);s_<<x<<' '<<h_-y-h<<' '<<w<<' '<<h<<" re f\n";
        if(!stroke.empty()){pen(stroke,1,"",false);s_<<x<<' '<<h_-y-h<<' '<<w<<' '<<h<<" re S\n";}
    }
    void clip(double x,double y,double w,double h){s_<<"q "<<x<<' '<<h_-y-h<<' '<<w<<' '<<h<<" re W n\n";}
    void unclip(){s_<<"Q\n";}
    void polyline(const std::vector<std::pair<double,double>>& p,const std::string& c,double width,const std::string& dash="",bool round=false){
        if(p.size()<2)return;pen(c,width,dash,round);
        for(size_t i=0;i<p.size();++i)s_<<p[i].first<<' '<<h_-p[i].second<<(i?" l\n":" m\n");
        s_<<"S\n";
    }
    void line(double x1,double y1,double x2,double y2,const std::string& c="black",double width=1,const std::string& dash=""){
        polyline({{x1,y1},{x2,y2}},c,width,dash,false);
    }
    void text(double x,double y,const std::string& text,double size,const std::string& anchor="middle",bool rotated=false){
        struct Glyph{unsigned char ch;bool symbol;bool sub;bool sup=false;};std::vector<Glyph> glyphs;
        for(size_t i=0;i<text.size();){
            if(text.compare(i,2,"μ")==0){glyphs.push_back({'m',true,false});i+=2;}
            else if(text.compare(i,2,"τ")==0){glyphs.push_back({'t',true,false});i+=2;}
            else if(text.compare(i,2,"α")==0){glyphs.push_back({'a',true,false});i+=2;}
            else if(text.compare(i,3,"₀")==0){glyphs.push_back({'0',false,true});i+=3;}
            else if(text.compare(i,3,"₁")==0){glyphs.push_back({'1',false,true});i+=3;}
            else if(text.compare(i,3,"₂")==0){glyphs.push_back({'2',false,true});i+=3;}
            else if(text.compare(i,3,"−")==0){glyphs.push_back({'-',false,false});i+=3;}
            else if(text.compare(i,2,"²")==0){glyphs.push_back({'2',false,false,true});i+=2;}
            else if(text[i]=='_'&&i+1<text.size()){glyphs.push_back({static_cast<unsigned char>(text[i+1]),false,true});i+=2;}
            else {glyphs.push_back({static_cast<unsigned char>(text[i]),false,false});++i;}
        }
        // Adobe Helvetica AFM widths (ASCII 32..126), in thousandths of an em.
        auto advance=[](const Glyph& g){
            static constexpr int widths[]={
                278,278,355,556,556,889,667,191,333,333,389,584,278,333,278,278,
                556,556,556,556,556,556,556,556,556,556,278,278,584,584,584,556,
                1015,667,667,722,722,667,611,778,722,278,500,667,556,833,722,778,
                667,778,722,667,611,722,667,944,667,667,611,278,278,278,469,556,
                333,556,556,500,556,556,278,556,556,222,222,500,222,833,556,556,
                556,556,333,500,278,556,500,722,500,500,500,334,260,334,584};
            const double u=g.symbol?(g.ch=='a'?.631:g.ch=='m'?.576:g.ch=='t'?.439:.549):
                (g.ch>=32&&g.ch<=126?widths[g.ch-32]/1000.:.556);
            return u*((g.sub||g.sup)?.7:1);
        };
        double total=0;for(auto g:glyphs)total+=advance(g)*size;
        double offset=anchor=="middle"?-total/2:anchor=="end"?-total:0;
        s_<<"q "<<(rotated?"0 1 -1 0 ":"1 0 0 1 ")<<x<<' '<<h_-y<<" cm 0 0 0 rg\n";
        for(auto g:glyphs){
            s_<<"BT /"<<(g.symbol?"F2":"F1")<<' '<<size*((g.sub||g.sup)?.7:1)<<" Tf 1 0 0 1 "<<offset<<' '<<(g.sub?-size*.2:g.sup?size*.4:0)<<" Tm (";
            if(g.ch=='('||g.ch==')'||g.ch=='\\')s_<<'\\';
            s_<<static_cast<char>(g.ch)<<") Tj ET\n";offset+=advance(g)*size;
        }
        s_<<"Q\n";
    }
    void save(const fs::path& path){
        std::ofstream out(path,std::ios::binary);out.exceptions(std::ios::failbit|std::ios::badbit);
        const std::string content=s_.str();std::ostringstream box;box<<w_<<' '<<h_;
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
std::string tick_label(double v){
    if(std::abs(v)<1e-9)v=0;std::ostringstream o;o<<std::fixed<<std::setprecision(1)<<v;std::string s=o.str();
    while(s.back()=='0')s.pop_back();if(s.back()=='.')s.pop_back();if(s[0]=='-')s="−"+s.substr(1);return s;
}
std::vector<double> nice_ticks(double lo,double hi,int target,bool integer=false){
    const double raw=(hi-lo)/target,p=std::pow(10,std::floor(std::log10(raw)));double step=p;
    for(double f:{1.0,2.0,5.0,10.0})if(f*p>=raw){step=f*p;break;}
    if(integer)step=std::max(1.0,std::round(step));
    std::vector<double> t;for(double v=std::ceil(lo/step-1e-9)*step;v<=hi+1e-9*step;v+=step)t.push_back(v);return t;
}
std::string viridis(double t){ // sequential colour map (5-stop viridis)
    static const int stops[5][3]={{68,1,84},{59,82,139},{33,145,140},{94,201,98},{253,231,37}};
    t=std::clamp(t,0.,1.);const double p=t*4;const int k=std::min(3,int(p));const double f=p-k;int rgb[3];
    for(int q=0;q<3;++q)rgb[q]=int(std::lround(stops[k][q]+(stops[k+1][q]-stops[k][q])*f));
    char buf[8];std::snprintf(buf,sizeof buf,"#%02x%02x%02x",rgb[0],rgb[1],rgb[2]);return buf;
}
using Surface=std::array<std::array<std::vector<double>,COLS>,SCHEMES>; // [scheme][col][grid]
const char* LOSS_NAMES[LOSSES]={"loss1","loss2"};
void plot(const Config& c,const Surface& heat,const Surface& line){
    const int nmu=c.grid,ntau=c.grid,nl=c.line_grid;
    const double left=120,pw=250,ph=220,gapx=16,gapline=100,right=30,top=76,gapy=44;
    const double xline=left+4*pw+3*gapx+gapline,W=xline+pw+right;
    const double ybot=top+SCHEMES*ph+(SCHEMES-1)*gapy,H=ybot+165;
    const double tick=11,lab=13,heading=15;
    const std::string red="#d62728",blue="#1f77b4";
    // Shared colour limits over all 8 heatmaps; shared y-limits over both line plots.
    double hlo=INF,hhi=-INF;
    for(int s=0;s<SCHEMES;++s)for(int col=0;col<COLS;++col)for(double x:heat[s][col])if(std::isfinite(x)){hlo=std::min(hlo,x);hhi=std::max(hhi,x);}
    if(!(hhi>hlo)){hlo=std::isfinite(hlo)?hlo-1:0;hhi=hlo+2;}
    double ylo=INF,yhi=-INF;
    for(int s=0;s<SCHEMES;++s)for(int col=0;col<COLS;++col)for(double x:line[s][col])if(std::isfinite(x)){ylo=std::min(ylo,x);yhi=std::max(yhi,x);}
    if(!(yhi>ylo)){ylo=std::isfinite(ylo)?ylo-1:0;yhi=ylo+2;}
    {const double pad=std::max(.5,.06*(yhi-ylo));ylo-=pad;yhi+=pad;}
    const auto xticks=nice_ticks(c.mu_min,c.mu_max,4),tauticks=nice_ticks(c.tau_min,c.tau_max,4),yticks=nice_ticks(ylo,yhi,6,true);
    PdfCanvas pdf;pdf.begin(W,H);pdf.rect(0,0,W,H,"white");
    // c = 1-alpha; both losses are written exactly as they are computed (loss2 term: c-min(c,r) = max(0,c-r)).
    const std::array<std::string,LOSSES> loss_formula={"(c−min(r₁,r₂))²+(r₁−r₂)²","max(0,c−r₁)²+max(0,c−r₂)²"};
    for(int r=0;r<SCHEMES;++r){
        const int s=r;const double y0=top+r*(ph+gapy);
        pdf.text(14,y0+ph/2,"Gaussian mixture",13,"middle",true); // two-line row label
        pdf.text(31,y0+ph/2,SCHEME_NAMES[s],13,"middle",true);
        pdf.text(70,y0+ph/2,"τ₀",lab,"middle",true);
        for(int col=0;col<COLS;++col){
            const double x0=left+col*(pw+gapx);
            auto X=[&](double a){return x0+pw*(a-c.mu_min)/(c.mu_max-c.mu_min);};
            auto Y=[&](double t){return y0+ph*(c.tau_max-t)/(c.tau_max-c.tau_min);};
            if(r==0){pdf.text(x0+pw/2,y0-30,loss_formula[col/DEFS],13);pdf.text(x0+pw/2,y0-11,DEF_NAMES[col%DEFS],heading);}
            const double cw=pw/std::max(1,nmu-1),ch=ph/std::max(1,ntau-1);
            pdf.clip(x0,y0,pw,ph);
            for(int i=0;i<nmu;++i)for(int j=0;j<ntau;++j){
                const double val=heat[s][col][size_t(i)*ntau+j];
                const std::string fill=std::isfinite(val)?viridis((val-hlo)/(hhi-hlo)):"#d9d9d9";
                pdf.rect(X(lin(c.mu_min,c.mu_max,i,nmu))-cw/2-.3,Y(lin(c.tau_min,c.tau_max,j,ntau))-ch/2-.3,cw+.6,ch+.6,fill);
            }
            pdf.unclip();
            pdf.line(x0,y0,x0+pw,y0,"#374151",1);pdf.line(x0,y0+ph,x0+pw,y0+ph,"#374151",1);
            pdf.line(x0,y0,x0,y0+ph,"#374151",1);pdf.line(x0+pw,y0,x0+pw,y0+ph,"#374151",1);
            for(double a:xticks){pdf.line(X(a),y0+ph,X(a),y0+ph+4,"#444444");if(r==SCHEMES-1)pdf.text(X(a),y0+ph+16,tick_label(a),tick);}
            if(col==0)for(double t:tauticks){pdf.line(x0-4,Y(t),x0,Y(t),"#444444");pdf.text(x0-8,Y(t)+tick*.35,tick_label(t),tick,"end");}
        }
        // Line plot of the SAME sampler as this row: loss (red/blue) x truncation (solid/dashed).
        const double x0=xline,y0l=y0;
        auto X=[&](double a){return x0+pw*(a-c.mu_min)/(c.mu_max-c.mu_min);};
        auto Y=[&](double t){return y0l+ph*(yhi-t)/(yhi-ylo);};
        if(r==0)pdf.text(x0+pw/2,y0l-10,"Line plot at τ₀² = "+tick_label(c.line_tau2),heading);
        for(double t:yticks){pdf.line(x0-4,Y(t),x0,Y(t),"#444444");pdf.text(x0-8,Y(t)+tick*.35,tick_label(t),tick,"end");}
        for(double a:xticks){pdf.line(X(a),y0l+ph,X(a),y0l+ph+4,"#444444");pdf.text(X(a),y0l+ph+16,tick_label(a),tick);}
        pdf.clip(x0,y0l,pw,ph);
        if(c.true_theta>=c.mu_min&&c.true_theta<=c.mu_max)pdf.line(X(c.true_theta),y0l,X(c.true_theta),y0l+ph,"black",1,"5,4"); // true theta
        for(int L=0;L<LOSSES;++L)for(int def=0;def<DEFS;++def){
            std::vector<std::pair<double,double>> seg;
            auto flush=[&](){pdf.polyline(seg,L==0?red:blue,2.2,def==ONE_SIDED?"8,4":"");seg.clear();};
            for(int i=0;i<nl;++i){const double val=line[s][L*DEFS+def][i];if(std::isfinite(val))seg.push_back({X(lin(c.mu_min,c.mu_max,i,nl)),Y(val)});else flush();}
            flush();
        }
        pdf.unclip();
        pdf.line(x0,y0l,x0,y0l+ph,"#374151",1.1);pdf.line(x0,y0l+ph,x0+pw,y0l+ph,"#374151",1.1);
        pdf.text(x0-48,y0l+ph/2,"Estimated ESS",lab,"middle",true);
    }
    const double heat_w=4*pw+3*gapx;
    pdf.text(left+heat_w/2,ybot+34,"Prior mean μ₀",lab);
    pdf.text(xline+pw/2,ybot+34,"Prior mean μ₀",lab);
    // Horizontal colour bar for the heatmaps.
    const double cby=ybot+58,cbh=14;const int steps=240;
    for(int k=0;k<steps;++k)pdf.rect(left+heat_w*k/steps-.2,cby,heat_w/steps+.4,cbh,viridis((k+.5)/steps));
    pdf.line(left,cby,left+heat_w,cby,"#374151",.8);pdf.line(left,cby+cbh,left+heat_w,cby+cbh,"#374151",.8);
    pdf.line(left,cby,left,cby+cbh,"#374151",.8);pdf.line(left+heat_w,cby,left+heat_w,cby+cbh,"#374151",.8);
    for(double t:nice_ticks(hlo,hhi,8,true)){
        const double xx=left+heat_w*(t-hlo)/(hhi-hlo);
        pdf.line(xx,cby+cbh,xx,cby+cbh+4,"#444444");pdf.text(xx,cby+cbh+17,tick_label(t),tick);
    }
    pdf.text(left+heat_w/2,cby+cbh+37,"Estimated ESS (heatmaps)",lab);
    {std::ostringstream cs;cs<<(1-c.alpha);
     pdf.text(left+heat_w/2,cby+cbh+60,"c = 1 − α = "+cs.str()+";  r₁, r₂ = coverage probabilities of the baseline and target posteriors",lab);}
    // Single legend for the line plots, under the line column: "<loss function>: <truncation>"; colour = loss, dashed = one-sided.
    for(int k=0;k<4;++k){
        const int L=k/DEFS,def=k%DEFS;const double ly=cby+8+k*17;
        pdf.polyline({{xline-8,ly},{xline+20,ly}},L==0?red:blue,2.2,def==ONE_SIDED?"8,4":"");
        pdf.text(xline+28,ly+tick*.35,loss_formula[L]+": "+DEF_NAMES[def],tick,"start");
    }
    fs::create_directories(c.output_dir);pdf.save(named(c,".pdf"));
    std::cout<<"Saved vector PDF: "<<fs::absolute(named(c,".pdf"))<<'\n'<<std::flush;
}
void write_csv(const Config& c,const Surface& heat,const Surface& line){
    {std::ofstream out(named(c,"_heatmaps.csv"));out<<"sampling,loss,truncation,mu0,tau0,ess\n"<<std::setprecision(10);
     for(int s=0;s<SCHEMES;++s)for(int col=0;col<COLS;++col)
        for(int i=0;i<c.grid;++i)for(int j=0;j<c.grid;++j)
            out<<SCHEME_NAMES[s]<<','<<LOSS_NAMES[col/DEFS]<<','<<DEF_NAMES[col%DEFS]<<','<<lin(c.mu_min,c.mu_max,i,c.grid)<<','<<lin(c.tau_min,c.tau_max,j,c.grid)<<','<<heat[s][col][size_t(i)*c.grid+j]<<'\n';}
    {std::ofstream out(named(c,"_lines.csv"));out<<"sampling,loss,truncation,mu0,tau0,ess\n"<<std::setprecision(10);
     for(int s=0;s<SCHEMES;++s)for(int col=0;col<COLS;++col)
        for(int i=0;i<c.line_grid;++i)
            out<<SCHEME_NAMES[s]<<','<<LOSS_NAMES[col/DEFS]<<','<<DEF_NAMES[col%DEFS]<<','<<lin(c.mu_min,c.mu_max,i,c.line_grid)<<','<<std::sqrt(c.line_tau2)<<','<<line[s][col][i]<<'\n';}
    std::cout<<"Saved CSV tables: "<<fs::absolute(named(c,"_heatmaps.csv"))<<", "<<fs::absolute(named(c,"_lines.csv"))<<'\n';
}

// ---------- command line ----------
int integer(const std::string& s){size_t pos=0;int v=std::stoi(s,&pos);if(pos!=s.size())throw std::runtime_error("Invalid integer option: "+s);return v;}
double real(const std::string& s){size_t pos=0;double v=std::stod(s,&pos);if(pos!=s.size())throw std::runtime_error("Invalid numeric option: "+s);return v;}
double memory_mb(){rusage r{};if(getrusage(RUSAGE_SELF,&r))return NA;
#ifdef __APPLE__
return r.ru_maxrss/(1024.0*1024.0);
#else
return r.ru_maxrss/1024.0;
#endif
}
void validate(Config& c){
    if(c.N<2||c.obs_reps<1||c.ess_reps<1||c.grid<2||c.line_grid<2||c.n_jobs<0||c.progress_messages<1)throw std::runtime_error("Invalid dimensions; need N>=2, grids>=2, positive replicates");
    c.base_draws=std::max(c.base_draws,c.draws);
    // Resolve after all options, including L and any baseline size adjustment.
    if(!c.burn_in_explicit)c.burn_in=c.draws/10+(c.draws%10!=0);
    if(!c.base_burn_explicit)c.base_burn=c.base_draws/10+(c.base_draws%10!=0);
    if(c.draws<100||c.burn_in<0||c.thin<1||c.base_burn<0)throw std::runtime_error("Need draws>=100, burn_in>=0, thin>=1, base_burn>=0");
    for(double v:{c.mu_min,c.mu_max,c.tau_min,c.tau_max,c.line_tau2,c.true_theta,c.base_mu,c.base_sd})if(!std::isfinite(v))throw std::runtime_error("Nonfinite setting");
    if(!(c.mu_max>c.mu_min&&c.tau_max>c.tau_min&&c.tau_min>0&&c.line_tau2>0&&c.base_sd>0))throw std::runtime_error("Invalid ranges or scales");
    if(!(c.alpha>0&&c.alpha<1))throw std::runtime_error("alpha must lie in (0,1)");
}
void usage(){std::cout<<"Mixture_CP_compare: CP variants (2 losses x 2 truncations x 2 samplers), data 1/2 N(0,1)+1/2 N(theta,1), MCMC posteriors\n"
    <<"Options (key=value, --key value or --key=value; dashes and underscores are interchangeable):\n"
    <<"  obs_reps=10  ess_reps=10  N=20  alpha=0.05 (excluded HPD probability)\n"
    <<"  grid=21 (heatmap points per axis)  line_grid=51 (line-plot points)\n"
    <<"  draws=3000 or L=3000 (L = kept MCMC draws per posterior)  burn_in=ceil(0.1*L) by default  thin=1 (no thinning; optional --thin k)\n"
    <<"  base_draws=20000 base_burn=ceil(0.1*base_draws) by default (baseline size is at least L)\n"
    <<"  --burn-in and --base-burn override automatic burn-in; warm starts across m; baseline coverage uses L subsampled draws\n"
    <<"  mu_min=-1 mu_max=7  tau_min=0.4 tau_max=0.8  line_tau2=0.2 (tau0^2 for line plots)\n"
    <<"  true_theta=3 (data)  base_mu=0 base_sd=10 (weakly informative proper baseline)\n"
    <<"  n_jobs=SLURM_CPUS_PER_TASK or cores-1  progress_messages=10 (per section)\n"
    <<"  data_seed=20261015 sampling_seed=20261031  output_dir=output_dir\n"
    <<"Example: ./Mixture_CP_compare --obs-reps 10 --ess-reps 10 --grid 21 --line-grid 51 --draws 3000\n";}
int main(int argc,char** argv){try{
    Config c;
    for(int i=1;i<argc;++i){
        std::string arg=argv[i],key,v;arg.erase(0,arg.find_first_not_of('-'));
        if(arg=="help"||arg=="h"){usage();return 0;}
        const auto eq=arg.find('=');if(eq!=std::string::npos){key=arg.substr(0,eq);v=arg.substr(eq+1);}
        else{key=arg;if(i+1>=argc)throw std::runtime_error("Missing value for "+key);v=argv[++i];}
        std::replace(key.begin(),key.end(),'-','_');std::transform(key.begin(),key.end(),key.begin(),::tolower);
        if(key=="obs_rep"||key=="obs_reps")c.obs_reps=integer(v);
        else if(key=="ess_rep"||key=="ess_reps")c.ess_reps=integer(v);
        else if(key=="alpha")c.alpha=real(v);
        else if(key=="grid")c.grid=integer(v);else if(key=="line_grid")c.line_grid=integer(v);
        else if(key=="n")c.N=integer(v);else if(key=="n_jobs"||key=="threads"||key=="jobs")c.n_jobs=integer(v);
        else if(key=="progress_messages")c.progress_messages=integer(v);
        else if(key=="draws"||key=="l")c.draws=integer(v); // L = number of kept MCMC draws per posterior
        else if(key=="burn_in"){c.burn_in=integer(v);c.burn_in_explicit=true;}
        else if(key=="thin")c.thin=integer(v);
        else if(key=="base_draws")c.base_draws=integer(v);else if(key=="base_burn"){c.base_burn=integer(v);c.base_burn_explicit=true;}
        else if(key=="mu_min")c.mu_min=real(v);else if(key=="mu_max")c.mu_max=real(v);
        else if(key=="tau_min")c.tau_min=real(v);else if(key=="tau_max")c.tau_max=real(v);
        else if(key=="line_tau2")c.line_tau2=real(v);
        else if(key=="true_theta")c.true_theta=real(v);
        else if(key=="base_mu")c.base_mu=real(v);else if(key=="base_sd")c.base_sd=real(v);
        else if(key=="data_seed")c.data_seed=std::stoull(v);else if(key=="sampling_seed")c.sampling_seed=std::stoull(v);
        else if(key=="output_dir")c.output_dir=v;
        else throw std::runtime_error("Unknown option: "+key+" (see --help)");
    }
    validate(c);
    std::cout<<"Gaussian-mixture CP comparison: N="<<c.N<<", obs_reps="<<c.obs_reps<<", ess_reps="<<c.ess_reps<<", alpha="<<c.alpha
        <<"\nHeatmap grid "<<c.grid<<"x"<<c.grid<<" (mu0 in ["<<c.mu_min<<","<<c.mu_max<<"], tau0 in ["<<c.tau_min<<","<<c.tau_max<<"]); line grid "<<c.line_grid<<" (tau0^2="<<c.line_tau2<<")"
        <<"\nData 1/2 N(0,1)+1/2 N("<<c.true_theta<<",1); target theta~N(mu0,tau0^2); baseline theta~N("<<c.base_mu<<","<<c.base_sd<<"^2)"
        <<"\nMCMC: "<<c.draws<<" draws/posterior (burn "<<c.burn_in<<", thin "<<c.thin<<"), baseline "<<c.base_draws<<" draws (burn "<<c.base_burn<<")"
        <<"\nSeeds: data="<<c.data_seed<<", sampling="<<c.sampling_seed<<"; NA omitted over all obs_reps x ess_reps estimates per grid point\n"<<std::flush;
    const auto program_start=Clock::now();
    const auto data=observations(c);
    std::vector<Baseline> base;for(int o=0;o<c.obs_reps;++o)base.push_back(make_baseline(c,data[o],o));
    const PathSet paths=build_paths(c,data,base);
    std::cout<<"Baseline chains and pseudo-data paths ready in "<<fmt_time(std::chrono::duration<double>(Clock::now()-program_start).count())<<'\n'<<std::flush;
    std::vector<double> mu_heat(c.grid),tau_heat(c.grid),mu_line(c.line_grid);
    for(int i=0;i<c.grid;++i){mu_heat[i]=lin(c.mu_min,c.mu_max,i,c.grid);tau_heat[i]=lin(c.tau_min,c.tau_max,i,c.grid);}
    for(int i=0;i<c.line_grid;++i)mu_line[i]=lin(c.mu_min,c.mu_max,i,c.line_grid);
    std::vector<Section> sections;
    for(int s=0;s<SCHEMES;++s)sections.push_back({std::string("heatmap, ")+SCHEME_NAMES[s],{s},mu_heat,tau_heat});
    for(int s=0;s<SCHEMES;++s)sections.push_back({std::string("line plot, ")+SCHEME_NAMES[s],{s},mu_line,{std::sqrt(c.line_tau2)}});
    Surface heat,line;
    for(size_t k=0;k<sections.size();++k){
        const auto sec_start=Clock::now();const Section& sec=sections[k];
        const auto R=run_section(c,sec,int(k)+1,int(sections.size()),base,paths);
        size_t valid=0,total=0;auto agg=aggregate(c,sec,R,0,valid,total);
        Surface& dst=k<SCHEMES?heat:line;dst[sec.schemes[0]]=agg;
        std::cout<<"  "<<SCHEME_NAMES[sec.schemes[0]]<<": valid="<<valid<<", NA="<<total-valid<<" (of "<<total<<" estimates, all 4 loss/truncation columns)\n";
        std::cout<<"  Section "<<k+1<<"/"<<sections.size()<<" finished in "<<fmt_time(std::chrono::duration<double>(Clock::now()-sec_start).count())
            <<"; total time so far: "<<fmt_time(std::chrono::duration<double>(Clock::now()-program_start).count())<<'\n'<<std::flush;
    }
    plot(c,heat,line);write_csv(c,heat,line);
    std::cout<<"\nTotal time: "<<fmt_time(std::chrono::duration<double>(Clock::now()-program_start).count())<<"; peak memory: "<<std::fixed<<std::setprecision(1)<<memory_mb()<<" MiB\n"
        <<"Output in "<<fs::absolute(c.output_dir)<<'\n';return 0;
}catch(const std::exception& e){std::cerr<<"Error: "<<e.what()<<'\n';return 1;}}
