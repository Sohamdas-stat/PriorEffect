/*
Midge_Gaussian_CP: CP-based prior ESS for the Midge wing lengths (real data), Gaussian mean with UNKNOWN variance.
Same method as Gaussian_CP_compare.cpp (unknown-variance case), applied to ONE observed dataset.

Data (Af midges, N = 9, mm): 1.64 1.70 1.72 1.74 1.82 1.82 1.82 1.90 2.08  (override with --data "a,b,c,...").
Model X_i ~ N(mu, sigma^2), both unknown. Normal/inverse-gamma priors (IG shape-rate), the SAME sigma^2 prior in both:
  target   mu | sigma^2 ~ N(mu0, tau0^2 sigma^2),  sigma^2 ~ IG(ig_a, ig_b)      (nominal ESS m0 = 1/tau0^2)
  baseline mu | sigma^2 ~ N(base_mu, base_tau2 sigma^2), sigma^2 ~ IG(ig_a, ig_b) (weakly informative, proper)
Defaults ig_a=ig_b=0.5, base_mu=0, base_tau2=1e4. After n observations
  mu | y^n ~ t_{2a_n}(mu_n, s_n^2),  a_n = a + n/2,  s_n^2 = b_n/(a_n (n+m0)),
  b_n = b + SS_n/2 + n m0 (ybar-mu0)^2 / (2(n+m0)),  mu_n = (m0 mu0 + n ybar)/(n+m0).
All HPD regions/ratios use the marginal t posterior of mu, which is a closed-form symmetric interval, so no
MCMC is needed.

Pseudo-data: 2N-1 observations Y^(2N-1) from ONE theta_star=(mu*,sigma*^2) ~ q_b(.|X_N) (predictive) or from
resampling X_N; Y^(N-m) is the prefix of length N-m, m=-(N-1)..N-1 (sequential deletion).
Compared posteriors: q_b(.|X_N) versus q_pi(.|Y^(N-m)); estimated ESS = argmin_m loss, averaged over ess_reps
replicates (the data are fixed, so there is no observed-data replication).

Coverage probabilities (alpha excluded, cap=c=1-alpha), P=q_b, Q=q_pi(.|Y^(N-m)):
  two-sided: A=HPD_P ∩ HPD_Q,  r1=P(A), r2=Q(A)
  one-sided: A=HPD_Q (the moving pseudo-posterior truncates), r1=P(A), r2=1-alpha
Loss1 = (c-min(r1,r2))^2 + (r1-r2)^2
Loss2 = max(0,c-r1)^2 + max(0,c-r2)^2        [= (c-min(c,r1))^2 + (c-min(c,r2))^2]
Exact ties pick the middle tied candidate (lower middle if even). A cell is NA when no m yields an overlapping
region; NAs are omitted from all averages.

Sections (each with its own progress messages): 2 heatmap sections (resampling, predictive; grid x grid over
mu0 in [0.2,3.4], tau0 in [0.4,0.8]) and 2 line-plot sections (resampling, predictive; line_grid points over mu0,
tau0^2 fixed at 0.2). Output: a 2x5 PDF (4 heatmaps + 1 line plot per row; each row's line plot shows loss1/loss2
(red/blue) with two-sided (solid) and one-sided (dashed) truncation for that row's sampler), plus CSV tables. In the
line plots the horizontal dashed line is the nominal ESS 1/tau0^2 and the vertical one is the sample mean.

Build: c++ -std=c++17 -O3 -pthread Midge_Gaussian_CP.cpp -o Midge_Gaussian_CP
Run:   ./Midge_Gaussian_CP --ess-reps 100 --grid 31 --line-grid 51
Under Slurm the worker count defaults to SLURM_CPUS_PER_TASK; override with --n-jobs.
Use --help for options. Monte Carlo estimates are reproducible, not exact expectations.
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
constexpr const char* PREFIX="Midge_Gaussian_CP";
constexpr int SCHEMES=2,LOSSES=2,DEFS=2,COLS=LOSSES*DEFS; // column = loss*DEFS+definition
enum Scheme {RESAMPLING=0,PREDICTIVE=1};
enum Definition {TWO_SIDED=0,ONE_SIDED=1};
constexpr std::array<const char*,SCHEMES> SCHEME_NAMES={"resampling","predictive"};
constexpr std::array<const char*,DEFS> DEF_NAMES={"two-sided","one-sided"};
struct Config {
    std::vector<double> data={1.64,1.70,1.72,1.74,1.82,1.82,1.82,1.90,2.08}; // Af midge wing lengths (mm)
    int ess_reps=100,grid=31,line_grid=51,n_jobs=0,progress_messages=10,blocks=0; // blocks: replicate blocks per prior-mean point (0 = automatic)
    double mu_min=0.2,mu_max=3.4,tau_min=0.4,tau_max=0.8,line_tau2=0.2;
    double alpha=0.05,z=1.959963984540054;
    double base_mu=0,base_tau2=1e4,ig_a=0.5,ig_b=0.5; // sigma^2 ~ IG(ig_a,ig_b) in baseline AND target
    uint64_t sampling_seed=20261031ULL;
    fs::path output_dir=fs::path("output_dir");
    int N()const{return int(data.size());}
};
struct Stats {double sum=0,mean=0,ss=0;};
Stats data_stats(const std::vector<double>& x){
    Stats s;for(double v:x)s.sum+=v;s.mean=s.sum/x.size();for(double v:x)s.ss+=(v-s.mean)*(v-s.mean);return s;
}
// Student-t marginal posterior of mu: loc + scale*T_nu. c is the half-width multiplier of the (1-alpha) HPD
// interval; lnc caches lgamma((nu+1)/2)-lgamma(nu/2)-lgamma(1/2).
struct Post {double loc=NA,scale=NA,nu=INF,lnc=0,c=NA;};
bool proper(const Post& p){return std::isfinite(p.loc)&&std::isfinite(p.scale)&&p.scale>0&&p.nu>0&&std::isfinite(p.c);}
uint64_t mix(uint64_t x){x+=0x9e3779b97f4a7c15ULL;x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;x=(x^(x>>27))*0x94d049bb133111ebULL;return x^(x>>31);}
double lin(double a,double b,int i,int n){return n>1?a+(b-a)*i/(n-1):a;}
fs::path named(const Config& c,const std::string& suffix){return c.output_dir/(std::string(PREFIX)+suffix);}
std::string fmt_time(double s){
    std::ostringstream o;o<<std::fixed;
    if(s<60)o<<std::setprecision(1)<<s<<" s";else if(s<3600)o<<std::setprecision(2)<<s/60<<" mins";else o<<std::setprecision(2)<<s/3600<<" hrs";
    return o.str();
}

// ---------- Student-t machinery ----------
double betacf(double a,double b,double x){ // continued fraction for the incomplete beta (modified Lentz)
    const double tiny=1e-300;const double qab=a+b,qap=a+1,qam=a-1;
    double cc=1,d=1-qab*x/qap;if(std::fabs(d)<tiny)d=tiny;d=1/d;double h=d;
    for(int m=1;m<=1000;++m){
        const int m2=2*m;
        double aa=m*(b-m)*x/((qam+m2)*(a+m2));
        d=1+aa*d;if(std::fabs(d)<tiny)d=tiny;cc=1+aa/cc;if(std::fabs(cc)<tiny)cc=tiny;d=1/d;h*=d*cc;
        aa=-(a+m)*(qab+m)*x/((a+m2)*(qap+m2));
        d=1+aa*d;if(std::fabs(d)<tiny)d=tiny;cc=1+aa/cc;if(std::fabs(cc)<tiny)cc=tiny;d=1/d;
        const double del=d*cc;h*=del;if(std::fabs(del-1)<1e-15)break;
    }
    return h;
}
double inc_beta(double a,double b,double x,double lnc){ // I_x(a,b); lnc=lgamma(a+b)-lgamma(a)-lgamma(b)
    if(x<=0)return 0;if(x>=1)return 1;
    const double bt=std::exp(lnc+a*std::log(x)+b*std::log1p(-x));
    if(x<(a+1)/(a+b+2))return bt*betacf(a,b,x)/a;
    return 1-bt*betacf(b,a,1-x)/b;
}
double t_lnc(double nu){return std::lgamma((nu+1)/2)-std::lgamma(nu/2)-std::lgamma(.5);}
double two_tail(double nu,double lnc,double u){return inc_beta(nu/2,.5,nu/(nu+u*u),lnc);} // P(|T_nu|>u), u>=0
double t_two_tail_quantile(double nu,double lnc,double alpha){ // c with P(|T_nu|>c)=alpha
    double lo=0,hi=1;
    while(two_tail(nu,lnc,hi)>alpha&&hi<1e12)hi*=2;
    for(int i=0;i<200;++i){const double mid=(lo+hi)/2;if(two_tail(nu,lnc,mid)>alpha)lo=mid;else hi=mid;}
    return (lo+hi)/2;
}
double std_interval_probability(const Post& p,double a,double b){ // P(a<T<b) in standardized units
    if(!(b>a))return 0;
    double m;
    if(a>=0)m=.5*(two_tail(p.nu,p.lnc,a)-two_tail(p.nu,p.lnc,b));
    else if(b<=0)m=.5*(two_tail(p.nu,p.lnc,-b)-two_tail(p.nu,p.lnc,-a));
    else m=1-.5*two_tail(p.nu,p.lnc,-a)-.5*two_tail(p.nu,p.lnc,b);
    return std::clamp(m,0.,1.);
}
double interval_probability(const Post& p,double lo,double hi){return std_interval_probability(p,(lo-p.loc)/p.scale,(hi-p.loc)/p.scale);}
Post make_t(double loc,double scale,double nu,double alpha){
    Post p;p.loc=loc;p.scale=scale;p.nu=nu;p.lnc=t_lnc(nu);p.c=t_two_tail_quantile(nu,p.lnc,alpha);return p;
}
// Degrees-of-freedom table for the target posterior (nu=k+2a), k=1..2N-1.
struct TTable {std::vector<double> lnc,c;};
TTable build_table(const Config& c){
    TTable t;const int K=2*c.N()-1;t.lnc.assign(K+1,NA);t.c.assign(K+1,NA);
    for(int k=1;k<=K;++k){const double nu=k+2*c.ig_a;t.lnc[k]=t_lnc(nu);t.c[k]=t_two_tail_quantile(nu,t.lnc[k],c.alpha);}
    return t;
}

// ---------- posteriors ----------
struct Base {Post post;double mu=NA,kappa=NA,a=NA,b=NA;}; // NIG parameters kept for the predictive sampler
Base baseline(const Config& c,const Stats& x){
    Base b;const int N=c.N();
    const double m0=1/c.base_tau2,kap=N+m0;
    b.mu=(N*x.mean+m0*c.base_mu)/kap;b.kappa=kap;b.a=c.ig_a+N/2.;
    b.b=c.ig_b+.5*x.ss+.5*N*m0/kap*(x.mean-c.base_mu)*(x.mean-c.base_mu);
    b.post=make_t(b.mu,std::sqrt(b.b/(b.a*kap)),2*b.a,c.alpha);return b;
}
// Target posterior of mu after k pseudo-observations with sum `sum` and centred sum of squares m2.
Post target(const Config& c,const TTable& tab,double mu0,double m0,int k,double sum,double m2){
    const double kap=k+m0,loc=(m0*mu0+sum)/kap;
    const double ybar=sum/k,a=c.ig_a+k/2.,b=c.ig_b+.5*m2+.5*k*m0/kap*(ybar-mu0)*(ybar-mu0);
    Post p;p.loc=loc;p.nu=2*a;p.lnc=tab.lnc[k];p.c=tab.c[k];
    p.scale=b>0?std::sqrt(b/(a*kap)):NA; // b<=0 => improper => NA
    return p;
}

// ---------- coverage probabilities, losses, argmin ----------
struct Coverage {double r1=NA,r2=NA;bool identified=false;};
Coverage coverage(const Post& p,const Post& q,double alpha,Definition def){
    if(!proper(p)||!proper(q))return {};
    const double cap=1-alpha;
    const double plo=p.loc-p.c*p.scale,phi=p.loc+p.c*p.scale,qlo=q.loc-q.c*q.scale,qhi=q.loc+q.c*q.scale;
    Coverage out;
    if(def==TWO_SIDED){
        const double lo=std::max(plo,qlo),hi=std::min(phi,qhi);double r1=0,r2=0;
        if(hi>lo){r1=interval_probability(p,lo,hi);r2=interval_probability(q,lo,hi);}
        out.r1=std::clamp(r1,0.,cap);out.r2=std::clamp(r2,0.,cap);out.identified=hi>lo&&(out.r1>0||out.r2>0);
    }else{
        out.r2=cap;out.r1=std::clamp(interval_probability(p,qlo,qhi),0.,1.);out.identified=out.r1>0;
    }
    return out;
}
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

// ---------- pseudo-data paths ----------
// Prefix statistics of one pseudo-data path: sum_k and centred sum of squares m2_k of Y^k, k=0..2N-1.
struct Path {std::vector<double> sum,m2;};
Path make_path(const std::vector<double>& y){
    Path p;p.sum.assign(y.size()+1,0);p.m2.assign(y.size()+1,0);double mean=0,m2=0,sum=0;
    for(size_t k=1;k<=y.size();++k){
        const double v=y[k-1],d=v-mean;sum+=v;mean+=d/k;m2+=d*(v-mean);p.sum[k]=sum;p.m2[k]=m2;
    }
    return p;
}
Path resampling_path(const Config& c,std::mt19937_64& rng){
    std::uniform_int_distribution<int> index(0,c.N()-1);std::vector<double> y(2*c.N()-1);
    for(double& v:y)v=c.data[index(rng)];
    return make_path(y);
}
// ONE theta_star=(mu*,sigma*^2) ~ q_b(.|X_N) generates all 2N-1 pseudo-observations Y_j ~ N(mu*,sigma*^2).
Path predictive_path(const Config& c,const Base& b,std::mt19937_64& rng){
    std::vector<double> y(2*c.N()-1);std::normal_distribution<double> noise(0,1);
    std::gamma_distribution<double> gamma(b.a,1.);
    const double sig2=b.b/gamma(rng),mu_star=b.mu+std::sqrt(sig2/b.kappa)*noise(rng),s=std::sqrt(sig2);
    for(double& v:y)v=mu_star+s*noise(rng);
    return make_path(y);
}
using PathSet=std::array<std::vector<Path>,SCHEMES>; // [scheme][e]
PathSet build_paths(const Config& c,const Base& base){
    PathSet paths;
    for(int s=0;s<SCHEMES;++s)paths[s].resize(c.ess_reps);
    for(int e=0;e<c.ess_reps;++e){
        const uint64_t seed=c.sampling_seed^mix(1)^mix((uint64_t(e)+1)<<20);
        std::mt19937_64 rr(mix(seed^mix(11))),pr(mix(seed^mix(13)));
        paths[RESAMPLING][e]=resampling_path(c,rr);
        paths[PREDICTIVE][e]=predictive_path(c,base,pr);
    }
    return paths;
}

// ---------- simulation sections ----------
struct Section {std::string name;std::vector<int> schemes;std::vector<double> mus,taus;};
size_t index_of(const Config& c,const Section& sec,int si,int col,int i,int j,int e){
    return ((((size_t(si)*COLS+col)*sec.mus.size()+i)*sec.taus.size()+j)*c.ess_reps)+e;
}
// One task = one prior-mean index i and one block [e0,e1) of ESS replicates: all tau0 and all schemes of the section.
// The computation is deterministic (paths are precomputed), so the result does not depend on how tasks are split.
void run_task(const Config& c,const Section& sec,const PathSet& paths,const TTable& tab,const Base& base,int i,int e0,int e1,std::vector<double>& R){
    const int N=c.N(),M=N-1,len=2*M+1;const double cap=1-c.alpha;
    std::vector<double> gap(size_t(COLS)*len);
    for(int e=e0;e<e1;++e)for(size_t si=0;si<sec.schemes.size();++si){
        const Path& path=paths[sec.schemes[si]][e];
        for(size_t j=0;j<sec.taus.size();++j){
            const double mu0=sec.mus[i],m0=1/(sec.taus[j]*sec.taus[j]);
            std::fill(gap.begin(),gap.end(),NA);bool any[DEFS]={false,false};
            for(int m=-M;m<=M;++m){
                const int k=N-m;const Post q=target(c,tab,mu0,m0,k,path.sum[k],path.m2[k]);
                for(int def=0;def<DEFS;++def){
                    const Coverage cov=coverage(base.post,q,c.alpha,Definition(def));
                    if(!std::isfinite(cov.r1)||!std::isfinite(cov.r2))continue;
                    gap[size_t(0*DEFS+def)*len+m+M]=loss1(cov.r1,cov.r2,cap);
                    gap[size_t(1*DEFS+def)*len+m+M]=loss2(cov.r1,cov.r2,cap);
                    any[def]|=cov.identified;
                }
            }
            for(int col=0;col<COLS;++col)
                R[index_of(c,sec,int(si),col,i,int(j),e)]=any[col%DEFS]?middle_argmin(&gap[size_t(col)*len],len,M):NA;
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
std::vector<double> run_section(const Config& c,const Section& sec,int index,int total,const PathSet& paths,const TTable& tab,const Base& base){
    const int nmu=int(sec.mus.size());
    const unsigned workers=worker_count(c,nmu*c.ess_reps); // cores available, up to one per (prior-mean point, replicate)
    // Split the replicates of every prior-mean point into blocks so that there are several tasks per worker (load balance).
    const int blocks=c.blocks>0?std::min(c.blocks,c.ess_reps):std::min(c.ess_reps,std::max(1,int((8u*workers+nmu-1)/nmu)));
    const int jobs=nmu*blocks;
    std::cout<<"\n=== Section "<<index<<"/"<<total<<": "<<sec.name<<" ===\n"
        <<"  mu0 points: "<<nmu<<", tau0 points: "<<sec.taus.size()<<", schemes: "<<sec.schemes.size()<<", tasks: "<<jobs<<" ("<<nmu<<" prior means x "<<blocks<<" replicate blocks), workers: "<<workers<<'\n'<<std::flush;
    std::vector<double> R(size_t(sec.schemes.size())*COLS*nmu*sec.taus.size()*c.ess_reps,NA);
    std::atomic<int> next{0};std::atomic<bool> failed{false};std::mutex mutex;std::exception_ptr error;int done=0,checkpoint=1;const auto start=Clock::now();
    auto worker=[&](){try{while(!failed){
        const int task=next.fetch_add(1);if(task>=jobs)break;
        const int i=task%nmu,blk=task/nmu;
        run_task(c,sec,paths,tab,base,i,int(int64_t(blk)*c.ess_reps/blocks),int(int64_t(blk+1)*c.ess_reps/blocks),R);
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
// NA-omitted average over the ess_reps estimates at each grid point: [col][i*ntau+j].
std::array<std::vector<double>,COLS> aggregate(const Config& c,const Section& sec,const std::vector<double>& R,int si,size_t& valid,size_t& total){
    std::array<std::vector<double>,COLS> out;const size_t nmu=sec.mus.size(),ntau=sec.taus.size();
    for(int col=0;col<COLS;++col){
        out[col].assign(nmu*ntau,NA);
        for(size_t i=0;i<nmu;++i)for(size_t j=0;j<ntau;++j){
            double sum=0;int n=0;
            for(int e=0;e<c.ess_reps;++e){const double v=R[index_of(c,sec,si,col,int(i),int(j),e)];if(std::isfinite(v)){sum+=v;++n;}}
            valid+=n;total+=size_t(c.ess_reps);out[col][i*ntau+j]=n?sum/n:NA;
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
void plot(const Config& c,const Stats& xs,const Surface& heat,const Surface& line){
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
    const double nominal=1/c.line_tau2;double ylo=nominal,yhi=nominal;
    for(int s=0;s<SCHEMES;++s)for(int col=0;col<COLS;++col)for(double x:line[s][col])if(std::isfinite(x)){ylo=std::min(ylo,x);yhi=std::max(yhi,x);}
    {const double pad=std::max(.5,.06*(yhi-ylo));ylo-=pad;yhi+=pad;}
    const auto xticks=nice_ticks(c.mu_min,c.mu_max,6),tauticks=nice_ticks(c.tau_min,c.tau_max,4),yticks=nice_ticks(ylo,yhi,6,true);
    std::vector<double> heat_xticks; // heatmap x labels: skip the panel edges, where neighbouring panels' labels would touch
    for(double a:xticks)if(a>c.mu_min+.04*(c.mu_max-c.mu_min)&&a<c.mu_max-.04*(c.mu_max-c.mu_min))heat_xticks.push_back(a);
    PdfCanvas pdf;pdf.begin(W,H);pdf.rect(0,0,W,H,"white");
    // c = 1-alpha; both losses are written exactly as they are computed (loss2 term: c-min(c,r) = max(0,c-r)).
    const std::array<std::string,LOSSES> loss_formula={"(c−min(r₁,r₂))²+(r₁−r₂)²","max(0,c−r₁)²+max(0,c−r₂)²"};
    for(int r=0;r<SCHEMES;++r){
        const int s=r;const double y0=top+r*(ph+gapy);
        pdf.text(14,y0+ph/2,"Unknown variance",13,"middle",true); // two-line row label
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
            for(double a:heat_xticks){pdf.line(X(a),y0+ph,X(a),y0+ph+4,"#444444");if(r==SCHEMES-1)pdf.text(X(a),y0+ph+16,tick_label(a),tick);}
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
        if(xs.mean>=c.mu_min&&xs.mean<=c.mu_max)pdf.line(X(xs.mean),y0l,X(xs.mean),y0l+ph,"black",1,"5,4"); // sample mean
        pdf.line(x0,Y(nominal),x0+pw,Y(nominal),"black",1,"5,4");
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
std::vector<double> real_list(const std::string& s){
    std::vector<double> out;std::stringstream ss(s);std::string item;
    while(std::getline(ss,item,','))if(!item.empty())out.push_back(real(item));
    return out;
}
double memory_mb(){rusage r{};if(getrusage(RUSAGE_SELF,&r))return NA;
#ifdef __APPLE__
return r.ru_maxrss/(1024.0*1024.0);
#else
return r.ru_maxrss/1024.0;
#endif
}
void validate(const Config& c){
    if(c.N()<2||c.ess_reps<1||c.grid<2||c.line_grid<2||c.n_jobs<0||c.progress_messages<1||c.blocks<0)throw std::runtime_error("Invalid dimensions; need at least 2 data values, grids>=2, positive replicates");
    for(double v:c.data)if(!std::isfinite(v))throw std::runtime_error("Nonfinite data value");
    for(double v:{c.mu_min,c.mu_max,c.tau_min,c.tau_max,c.line_tau2,c.base_mu,c.base_tau2,c.ig_a,c.ig_b})if(!std::isfinite(v))throw std::runtime_error("Nonfinite setting");
    if(!(c.mu_max>c.mu_min&&c.tau_max>c.tau_min&&c.tau_min>0&&c.line_tau2>0))throw std::runtime_error("Invalid ranges or scales");
    if(!(c.base_tau2>0&&c.ig_a>0&&c.ig_b>0))throw std::runtime_error("Normal-IG priors must be proper: base_tau2, ig_a, ig_b > 0");
    if(!(c.alpha>0&&c.alpha<1))throw std::runtime_error("alpha must lie in (0,1)");
}
void usage(){std::cout<<"Midge_Gaussian_CP: CP prior ESS for the Midge wing lengths (Gaussian mean, unknown variance)\n"
    <<"Options (key=value, --key value or --key=value; dashes and underscores are interchangeable):\n"
    <<"  ess_reps=100 (the data are fixed, so there is no obs_reps)  alpha=0.05 (excluded HPD probability)\n"
    <<"  grid=31 (heatmap points per axis)  line_grid=51 (line-plot points)\n"
    <<"  mu_min=0.2 mu_max=3.4  tau_min=0.4 tau_max=0.8  line_tau2=0.2 (tau0^2 for line plots)\n"
    <<"  ig_a=0.5 ig_b=0.5   sigma^2 ~ IG(ig_a,ig_b) in both baseline and target\n"
    <<"  base_mu=0 base_tau2=10000   weakly informative baseline prior for mu given sigma^2\n"
    <<"  data=1.64,1.70,1.72,1.74,1.82,1.82,1.82,1.90,2.08   comma-separated observed data (default: Af midges)\n"
    <<"  n_jobs=SLURM_CPUS_PER_TASK or cores-1  progress_messages=10 (per section)\n"
    <<"  blocks=0 (replicate blocks per prior-mean point; 0 = automatic, about 8 tasks per worker; results do not depend on it)\n"
    <<"  sampling_seed=20261031  output_dir=output_dir\n"
    <<"Example: ./Midge_Gaussian_CP --ess-reps 100 --grid 31 --line-grid 51\n";}
int main(int argc,char** argv){try{
    Config c;
    for(int i=1;i<argc;++i){
        std::string arg=argv[i],key,v;arg.erase(0,arg.find_first_not_of('-'));
        if(arg=="help"||arg=="h"){usage();return 0;}
        const auto eq=arg.find('=');if(eq!=std::string::npos){key=arg.substr(0,eq);v=arg.substr(eq+1);}
        else{key=arg;if(i+1>=argc)throw std::runtime_error("Missing value for "+key);v=argv[++i];}
        std::replace(key.begin(),key.end(),'-','_');std::transform(key.begin(),key.end(),key.begin(),::tolower);
        if(key=="ess_rep"||key=="ess_reps")c.ess_reps=integer(v);
        else if(key=="alpha")c.alpha=real(v);
        else if(key=="grid")c.grid=integer(v);else if(key=="line_grid")c.line_grid=integer(v);
        else if(key=="n_jobs"||key=="threads"||key=="jobs")c.n_jobs=integer(v);
        else if(key=="progress_messages")c.progress_messages=integer(v);
        else if(key=="blocks")c.blocks=integer(v);
        else if(key=="mu_min")c.mu_min=real(v);else if(key=="mu_max")c.mu_max=real(v);
        else if(key=="tau_min")c.tau_min=real(v);else if(key=="tau_max")c.tau_max=real(v);
        else if(key=="line_tau2")c.line_tau2=real(v);
        else if(key=="base_mu")c.base_mu=real(v);else if(key=="base_tau2")c.base_tau2=real(v);
        else if(key=="ig_a")c.ig_a=real(v);else if(key=="ig_b")c.ig_b=real(v);
        else if(key=="data")c.data=real_list(v);
        else if(key=="sampling_seed")c.sampling_seed=std::stoull(v);
        else if(key=="output_dir")c.output_dir=v;
        else throw std::runtime_error("Unknown option: "+key+" (see --help)");
    }
    validate(c);c.z=0; // normal quantile unused (all posteriors are t)
    const Stats xs=data_stats(c.data);
    std::cout<<"Midge wing lengths CP comparison: N="<<c.N()<<", mean="<<xs.mean<<", sd="<<std::sqrt(xs.ss/(c.N()-1))<<", ess_reps="<<c.ess_reps<<", alpha="<<c.alpha
        <<"\nHeatmap grid "<<c.grid<<"x"<<c.grid<<" (mu0 in ["<<c.mu_min<<","<<c.mu_max<<"], tau0 in ["<<c.tau_min<<","<<c.tau_max<<"]); line grid "<<c.line_grid<<" (tau0^2="<<c.line_tau2<<")"
        <<"\nUnknown variance: sigma^2 ~ IG("<<c.ig_a<<","<<c.ig_b<<") in baseline and target; baseline mu|sigma^2 ~ N("<<c.base_mu<<", "<<c.base_tau2<<" sigma^2)"
        <<"\nSeed: sampling="<<c.sampling_seed<<"; exact Student-t HPD regions (no MCMC); NA omitted over the ess_reps estimates per grid point\n"<<std::flush;
    const auto program_start=Clock::now();
    const TTable tab=build_table(c);const Base base=baseline(c,xs);const PathSet paths=build_paths(c,base);
    std::vector<double> mu_heat(c.grid),tau_heat(c.grid),mu_line(c.line_grid);
    for(int i=0;i<c.grid;++i){mu_heat[i]=lin(c.mu_min,c.mu_max,i,c.grid);tau_heat[i]=lin(c.tau_min,c.tau_max,i,c.grid);}
    for(int i=0;i<c.line_grid;++i)mu_line[i]=lin(c.mu_min,c.mu_max,i,c.line_grid);
    std::vector<Section> sections;
    for(int s=0;s<SCHEMES;++s)sections.push_back({std::string("heatmap, ")+SCHEME_NAMES[s],{s},mu_heat,tau_heat});
    for(int s=0;s<SCHEMES;++s)sections.push_back({std::string("line plot, ")+SCHEME_NAMES[s],{s},mu_line,{std::sqrt(c.line_tau2)}});
    Surface heat,line;
    for(size_t k=0;k<sections.size();++k){
        const auto sec_start=Clock::now();const Section& sec=sections[k];
        const auto R=run_section(c,sec,int(k)+1,int(sections.size()),paths,tab,base);
        size_t valid=0,total=0;auto agg=aggregate(c,sec,R,0,valid,total);
        Surface& dst=k<SCHEMES?heat:line;dst[sec.schemes[0]]=agg;
        std::cout<<"  "<<SCHEME_NAMES[sec.schemes[0]]<<": valid="<<valid<<", NA="<<total-valid<<" (of "<<total<<" estimates, all 4 loss/truncation columns)\n";
        std::cout<<"  Section "<<k+1<<"/"<<sections.size()<<" finished in "<<fmt_time(std::chrono::duration<double>(Clock::now()-sec_start).count())
            <<"; total time so far: "<<fmt_time(std::chrono::duration<double>(Clock::now()-program_start).count())<<'\n'<<std::flush;
    }
    plot(c,xs,heat,line);write_csv(c,heat,line);
    std::cout<<"\nTotal time: "<<fmt_time(std::chrono::duration<double>(Clock::now()-program_start).count())<<"; peak memory: "<<std::fixed<<std::setprecision(1)<<memory_mb()<<" MiB\n"
        <<"Output in "<<fs::absolute(c.output_dir)<<'\n';return 0;
}catch(const std::exception& e){std::cerr<<"Error: "<<e.what()<<'\n';return 1;}}
