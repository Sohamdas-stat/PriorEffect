/*
Poisson_CP_compare: comparison of CP variants for a Poisson rate (Poisson-Gamma model).
Data X_N ~ Poisson(true_mean), N=20 (one fixed set of obs_reps datasets for the whole run).

Model Poisson(lambda). Target prior lambda ~ Ga(alpha0,beta0) (shape/rate); beta0 is the prior sample size
(nominal ESS) and alpha0/beta0 the prior mean. Baseline prior Ga(1,0), so
q_b(.|X_N)=Ga(1+S_N,N) and q_pi(.|Y^k)=Ga(alpha0+S_k,beta0+k).
Everything is closed form: gamma masses are regularised incomplete gamma functions and the (1-alpha) HPD
interval of a gamma is found by solving the equal-density condition on the exact density (no quadrature,
no MCMC). [0,quantile] is the HPD interval when the shape is <= 1.

Pseudo-data: 2N-1 observations Y^(2N-1) from ONE lambda_star ~ q_b (predictive) or from resampling X_N;
Y^(N-m) is the prefix of length N-m, m=-(N-1)..N-1 (sequential deletion).
Compared posteriors: q_b(.|X_N) versus q_pi(.|Y^(N-m)); estimated ESS = argmin_m loss.

Coverage probabilities (alpha excluded, cap=c=1-alpha), P=q_b, Q=q_pi(.|Y^(N-m)):
  two-sided: A=HPD_P ∩ HPD_Q,  r1=P(A), r2=Q(A)
  one-sided: A=HPD_Q (the moving pseudo-posterior truncates), r1=P(A), r2=1-alpha
Loss1 = (c-min(r1,r2))^2 + (r1-r2)^2
Loss2 = max(0,c-r1)^2 + max(0,c-r2)^2        [= (c-min(c,r1))^2 + (c-min(c,r2))^2]
Exact ties pick the middle tied candidate (lower middle if even). A cell is NA when no m yields an
overlapping region; NAs are omitted from all averages.
Every grid point is averaged over obs_reps x ess_reps estimates.

Sections (each with its own progress messages): 2 heatmap sections (resampling, predictive; 31x31 over
alpha0 in [1,40], beta0 in [1,10]) and 2 line-plot sections (resampling, predictive; beta0 fixed at 5,
51 points over alpha0). Output: a 2x5 PDF (4 heatmaps + 1 line plot per row; each row's line plot shows
loss1/loss2 (red/blue) with two-sided (solid) and one-sided (dashed) truncation for that row's sampler),
plus CSV tables. The horizontal dashed line in the line plots is the nominal ESS beta0; the vertical one
is where the prior mean alpha0/beta0 equals the true mean (alpha0 = true_mean*beta0).

Build: c++ -std=c++17 -O3 -pthread Poisson_CP_compare.cpp -o Poisson_CP_compare
Run:   ./Poisson_CP_compare --obs-reps 10 --ess-reps 10 --grid 31 --line-grid 51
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
constexpr const char* PREFIX="Poisson_CP_compare";
constexpr int SCHEMES=2,LOSSES=2,DEFS=2,COLS=LOSSES*DEFS; // column = loss*DEFS+definition
enum Scheme {RESAMPLING=0,PREDICTIVE=1};
enum Definition {TWO_SIDED=0,ONE_SIDED=1};
constexpr std::array<const char*,SCHEMES> SCHEME_NAMES={"resampling","predictive"};
constexpr std::array<const char*,DEFS> DEF_NAMES={"two-sided","one-sided"};
struct Config {
    int N=20,obs_reps=10,ess_reps=10,grid=31,line_grid=51,n_jobs=0,progress_messages=10;
    double alpha_min=1,alpha_max=40,beta_min=1,beta_max=10,line_beta0=5; // target Ga(alpha0,beta0): shape alpha0, rate beta0
    double true_mean=4,alpha=0.05;
    uint64_t data_seed=20261015ULL,sampling_seed=20261031ULL;
    fs::path output_dir=fs::path("output_dir");
};
struct Data {std::vector<int> x;long long sum=0;};
struct Gamma {double shape=NA,rate=NA,lga=NA;}; // lga=lgamma(shape), cached
bool proper(const Gamma& g){return std::isfinite(g.shape)&&std::isfinite(g.rate)&&g.rate>0&&g.shape>0;}
Gamma make_gamma(double shape,double rate){Gamma g;g.shape=shape;g.rate=rate;g.lga=std::lgamma(shape);return g;}
uint64_t mix(uint64_t x){x+=0x9e3779b97f4a7c15ULL;x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;x=(x^(x>>27))*0x94d049bb133111ebULL;return x^(x>>31);}
double lin(double a,double b,int i,int n){return n>1?a+(b-a)*i/(n-1):a;}
fs::path named(const Config& c,const std::string& suffix){return c.output_dir/(std::string(PREFIX)+suffix);}
std::string fmt_time(double s){
    std::ostringstream o;o<<std::fixed;
    if(s<60)o<<std::setprecision(1)<<s<<" s";else if(s<3600)o<<std::setprecision(2)<<s/60<<" mins";else o<<std::setprecision(2)<<s/3600<<" hrs";
    return o.str();
}

// ---------- exact gamma machinery ----------
// Regularised incomplete gamma P(a,x) and Q(a,x)=1-P, each on its accurate side
// (series for x<a+1, Lentz continued fraction otherwise). lga=lgamma(a).
void gamma_pq(double a,double lga,double x,double& p,double& q) {
    if(x<=0){p=0;q=1;return;}
    const double log_prefactor=-x+a*std::log(x)-lga;
    if(x<a+1.0) {
        double term=1.0/a,total=term;
        for(int i=1;i<5000;++i){term*=x/(a+i);total+=term;if(std::fabs(term)<std::fabs(total)*1e-17)break;}
        p=std::min(1.0,total*std::exp(log_prefactor));q=1-p;
    } else {
        const double tiny=1e-300;
        double b=x+1.0-a,c=1.0/tiny,d=1.0/b,h=d;
        for(int i=1;i<5000;++i){
            const double an=-i*(i-a);b+=2.0;
            d=an*d+b;if(std::fabs(d)<tiny)d=tiny;
            c=b+an/c;if(std::fabs(c)<tiny)c=tiny;
            d=1.0/d;const double delta=d*c;h*=delta;if(std::fabs(delta-1.0)<1e-16)break;
        }
        q=std::min(1.0,std::exp(log_prefactor)*h);p=1-q;
    }
}
// Unit-rate Gamma(a) probability of (lo,hi), using the upper tail when lo is beyond the shape.
double mass_unit(double a,double lga,double lo,double hi) {
    if(hi<=lo)return 0;
    double plo,qlo,phi,qhi;gamma_pq(a,lga,lo,plo,qlo);gamma_pq(a,lga,hi,phi,qhi);
    return std::clamp(lo>a?qlo-qhi:phi-plo,0.0,1.0);
}
struct Interval {double lo=NA,hi=NA;};
// 100(1-alpha)% highest-density interval of a unit-rate Gamma(a): [0,quantile] when a<=1; otherwise
// the equal-density endpoints hi=(a-1)t/(1-exp(-t)), lo=hi*exp(-t) with t solved by bisection on the exact mass.
Interval unit_hdr(double a,double lga,double alpha) {
    const double retained=1-alpha;
    if(a<=1) {
        double lo=0,hi=std::max(1.0,a),p,q;gamma_pq(a,lga,hi,p,q);
        while(p<retained){hi*=2;gamma_pq(a,lga,hi,p,q);}
        for(int i=0;i<60;++i){const double mid=(lo+hi)/2;gamma_pq(a,lga,mid,p,q);if(p<retained)lo=mid;else hi=mid;}
        return {0,(lo+hi)/2};
    }
    auto ends=[&](double t){const double hi=(a-1)*t/(-std::expm1(-t));return Interval{hi*std::exp(-t),hi};};
    double lo=0,hi=1;
    while(true){const auto z=ends(hi);if(mass_unit(a,lga,z.lo,z.hi)>=retained)break;hi*=2;if(hi>1e6)throw std::runtime_error("HDR bracketing failed");}
    for(int i=0;i<56;++i){const double t=(lo+hi)/2;const auto z=ends(t);if(mass_unit(a,lga,z.lo,z.hi)<retained)lo=t;else hi=t;}
    return ends((lo+hi)/2);
}
Interval hdr(const Gamma& g,double alpha){if(!proper(g))return {};const auto u=unit_hdr(g.shape,g.lga,alpha);return {u.lo/g.rate,u.hi/g.rate};}
double mass(const Gamma& g,double lo,double hi){return mass_unit(g.shape,g.lga,lo*g.rate,hi*g.rate);}

// Posteriors after k observations with sum S; the baseline prior is Ga(1,0).
Gamma target(double alpha0,double beta0,int k,double sum){return make_gamma(alpha0+sum,beta0+k);}
Gamma baseline(int N,double sum){return make_gamma(1+sum,double(N));}

// ---------- coverage probabilities, losses, argmin ----------
struct Coverage {double r1=NA,r2=NA;bool identified=false;};
Coverage coverage(const Gamma& p,const Interval& hp,const Gamma& q,const Interval& hq,double alpha,Definition def){
    if(!proper(p)||!proper(q))return {};
    const double cap=1-alpha;Coverage out;
    if(def==TWO_SIDED){
        const double lo=std::max(hp.lo,hq.lo),hi=std::min(hp.hi,hq.hi);double r1=0,r2=0;
        if(hi>lo){r1=mass(p,lo,hi);r2=mass(q,lo,hi);}
        out.r1=std::clamp(r1,0.,cap);out.r2=std::clamp(r2,0.,cap);out.identified=hi>lo&&(out.r1>0||out.r2>0);
    }else{
        out.r2=cap;out.r1=std::clamp(mass(p,hq.lo,hq.hi),0.,1.);out.identified=out.r1>0;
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

// ---------- data and pseudo-data paths ----------
std::vector<Data> observations(const Config& c){
    std::vector<Data> data(c.obs_reps);
    for(int o=0;o<c.obs_reps;++o){
        std::mt19937_64 rng(mix(c.data_seed^mix(o+1)));std::poisson_distribution<int> draw(c.true_mean);
        data[o].x.resize(c.N);for(int& v:data[o].x){v=draw(rng);data[o].sum+=v;}
    }
    return data;
}
// Cumulative sums S_0..S_(2N-1) of one path of 2N-1 draws; Y^k is the prefix of length k.
using Path=std::vector<double>;
Path resampling_path(const Config& c,const Data& x,std::mt19937_64& rng){
    std::uniform_int_distribution<int> index(0,c.N-1);Path sums(2*c.N,0);
    for(int k=1;k<2*c.N;++k)sums[k]=sums[k-1]+x.x[index(rng)];
    return sums;
}
// ONE lambda_star ~ q_b generates all 2N-1 pseudo-observations Y_j ~ Poisson(lambda_star).
Path predictive_path(const Config& c,const Gamma& qb,std::mt19937_64& rng){
    std::gamma_distribution<double> latent(qb.shape,1/qb.rate);
    const double lambda_star=latent(rng);
    if(!std::isfinite(lambda_star)||lambda_star<=0)throw std::runtime_error("Invalid sampled rate");
    std::poisson_distribution<int> draw(lambda_star);Path sums(2*c.N,0);
    for(int k=1;k<2*c.N;++k)sums[k]=sums[k-1]+draw(rng);
    return sums;
}
using PathSet=std::array<std::vector<Path>,SCHEMES>; // [scheme][o*ess_reps+e]
PathSet build_paths(const Config& c,const std::vector<Data>& data){
    PathSet paths;
    for(int s=0;s<SCHEMES;++s)paths[s].resize(size_t(c.obs_reps)*c.ess_reps);
    for(int o=0;o<c.obs_reps;++o){
        const Gamma qb=baseline(c.N,double(data[o].sum));
        for(int e=0;e<c.ess_reps;++e){
            const size_t id=size_t(o)*c.ess_reps+e;const uint64_t seed=c.sampling_seed^mix(uint64_t(o)+1)^mix((uint64_t(e)+1)<<20);
            std::mt19937_64 rr(mix(seed^mix(11))),pr(mix(seed^mix(12)));
            paths[RESAMPLING][id]=resampling_path(c,data[o],rr);
            paths[PREDICTIVE][id]=predictive_path(c,qb,pr);
        }
    }
    return paths;
}

// ---------- simulation sections ----------
struct Section {std::string name;std::vector<int> schemes;std::vector<double> alphas,betas;};
size_t index_of(const Config& c,const Section& sec,int si,int col,int i,int j,int o,int e){
    return (((((size_t(si)*COLS+col)*sec.alphas.size()+i)*sec.betas.size()+j)*c.obs_reps+o)*c.ess_reps)+e;
}
// One task = (dataset o, prior mean index i): all beta0, all ESS replicates, all schemes of the section.
void run_task(const Config& c,const Section& sec,const std::vector<Data>& data,const PathSet& paths,int o,int i,std::vector<double>& R){
    const int N=c.N,M=N-1,len=2*M+1;const double cap=1-c.alpha;
    const Gamma qb=baseline(N,double(data[o].sum));const Interval hp=hdr(qb,c.alpha);
    std::vector<double> gap(size_t(COLS)*len);
    for(int e=0;e<c.ess_reps;++e)for(size_t si=0;si<sec.schemes.size();++si){
        const Path& path=paths[sec.schemes[si]][size_t(o)*c.ess_reps+e];
        for(size_t j=0;j<sec.betas.size();++j){
            const double alpha0=sec.alphas[i],beta0=sec.betas[j];
            std::fill(gap.begin(),gap.end(),NA);bool any[DEFS]={false,false};
            for(int m=-M;m<=M;++m){
                const int k=N-m;const Gamma q=target(alpha0,beta0,k,path[k]);const Interval hq=hdr(q,c.alpha);
                for(int def=0;def<DEFS;++def){
                    const Coverage cov=coverage(qb,hp,q,hq,c.alpha,Definition(def));
                    if(!std::isfinite(cov.r1)||!std::isfinite(cov.r2))continue;
                    gap[size_t(0*DEFS+def)*len+m+M]=loss1(cov.r1,cov.r2,cap);
                    gap[size_t(1*DEFS+def)*len+m+M]=loss2(cov.r1,cov.r2,cap);
                    any[def]|=cov.identified;
                }
            }
            for(int col=0;col<COLS;++col)
                R[index_of(c,sec,int(si),col,i,int(j),o,e)]=any[col%DEFS]?middle_argmin(&gap[size_t(col)*len],len,M):NA;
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
std::vector<double> run_section(const Config& c,const Section& sec,int index,int total,const std::vector<Data>& data,const PathSet& paths){
    const int nalpha=int(sec.alphas.size()),jobs=c.obs_reps*nalpha;const unsigned workers=worker_count(c,jobs);
    std::cout<<"\n=== Section "<<index<<"/"<<total<<": "<<sec.name<<" ===\n"
        <<"  alpha0 points: "<<nalpha<<", beta0 points: "<<sec.betas.size()<<", schemes: "<<sec.schemes.size()<<", tasks: "<<jobs<<", workers: "<<workers<<'\n'<<std::flush;
    std::vector<double> R(size_t(sec.schemes.size())*COLS*nalpha*sec.betas.size()*c.obs_reps*c.ess_reps,NA);
    std::atomic<int> next{0};std::atomic<bool> failed{false};std::mutex mutex;std::exception_ptr error;int done=0,checkpoint=1;const auto start=Clock::now();
    auto worker=[&](){try{while(!failed){
        const int task=next.fetch_add(1);if(task>=jobs)break;
        run_task(c,sec,data,paths,task/nalpha,task%nalpha,R);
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
// NA-omitted average over all obs_reps x ess_reps estimates at each grid point: [col][i*nbeta+j].
std::array<std::vector<double>,COLS> aggregate(const Config& c,const Section& sec,const std::vector<double>& R,int si,size_t& valid,size_t& total){
    std::array<std::vector<double>,COLS> out;const size_t nalpha=sec.alphas.size(),nb=sec.betas.size();
    for(int col=0;col<COLS;++col){
        out[col].assign(nalpha*nb,NA);
        for(size_t i=0;i<nalpha;++i)for(size_t j=0;j<nb;++j){
            double sum=0;int n=0;
            for(int o=0;o<c.obs_reps;++o)for(int e=0;e<c.ess_reps;++e){const double v=R[index_of(c,sec,si,col,int(i),int(j),o,e)];if(std::isfinite(v)){sum+=v;++n;}}
            valid+=n;total+=size_t(c.obs_reps)*c.ess_reps;out[col][i*nb+j]=n?sum/n:NA;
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
            else if(text.compare(i,2,"β")==0){glyphs.push_back({'b',true,false});i+=2;}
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
            const double u=g.symbol?(g.ch=='a'?.631:g.ch=='m'?.576:g.ch=='b'?.549:.549):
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
    const int nalpha=c.grid,nbeta=c.grid,nl=c.line_grid;
    const double left=120,pw=250,ph=220,gapx=16,gapline=100,right=30,top=76,gapy=44;
    const double xline=left+4*pw+3*gapx+gapline,W=xline+pw+right;
    const double ybot=top+SCHEMES*ph+(SCHEMES-1)*gapy,H=ybot+165;
    const double tick=11,lab=13,heading=15;
    const std::string red="#d62728",blue="#1f77b4";
    // Shared colour limits over all 8 heatmaps; shared y-limits over both line plots.
    double hlo=INF,hhi=-INF;
    for(int s=0;s<SCHEMES;++s)for(int col=0;col<COLS;++col)for(double x:heat[s][col])if(std::isfinite(x)){hlo=std::min(hlo,x);hhi=std::max(hhi,x);}
    if(!(hhi>hlo)){hlo=std::isfinite(hlo)?hlo-1:0;hhi=hlo+2;}
    const double nominal=c.line_beta0;double ylo=nominal,yhi=nominal;
    for(int s=0;s<SCHEMES;++s)for(int col=0;col<COLS;++col)for(double x:line[s][col])if(std::isfinite(x)){ylo=std::min(ylo,x);yhi=std::max(yhi,x);}
    {const double pad=std::max(.5,.06*(yhi-ylo));ylo-=pad;yhi+=pad;}
    const auto xticks=nice_ticks(c.alpha_min,c.alpha_max,4),btticks=nice_ticks(c.beta_min,c.beta_max,5),yticks=nice_ticks(ylo,yhi,6,true);
    PdfCanvas pdf;pdf.begin(W,H);pdf.rect(0,0,W,H,"white");
    // c = 1-alpha; both losses are written exactly as they are computed (loss2 term: c-min(c,r) = max(0,c-r)).
    const std::array<std::string,LOSSES> loss_formula={"(c−min(r₁,r₂))²+(r₁−r₂)²","max(0,c−r₁)²+max(0,c−r₂)²"};
    for(int r=0;r<SCHEMES;++r){
        const int s=r;const double y0=top+r*(ph+gapy);
        pdf.text(14,y0+ph/2,"Poisson-Gamma",13,"middle",true); // two-line row label
        pdf.text(31,y0+ph/2,SCHEME_NAMES[s],13,"middle",true);
        pdf.text(70,y0+ph/2,"β₀",lab,"middle",true);
        for(int col=0;col<COLS;++col){
            const double x0=left+col*(pw+gapx);
            auto X=[&](double a){return x0+pw*(a-c.alpha_min)/(c.alpha_max-c.alpha_min);};
            auto Y=[&](double t){return y0+ph*(c.beta_max-t)/(c.beta_max-c.beta_min);};
            if(r==0){pdf.text(x0+pw/2,y0-30,loss_formula[col/DEFS],13);pdf.text(x0+pw/2,y0-11,DEF_NAMES[col%DEFS],heading);}
            const double cw=pw/std::max(1,nalpha-1),ch=ph/std::max(1,nbeta-1);
            pdf.clip(x0,y0,pw,ph);
            for(int i=0;i<nalpha;++i)for(int j=0;j<nbeta;++j){
                const double val=heat[s][col][size_t(i)*nbeta+j];
                const std::string fill=std::isfinite(val)?viridis((val-hlo)/(hhi-hlo)):"#d9d9d9";
                pdf.rect(X(lin(c.alpha_min,c.alpha_max,i,nalpha))-cw/2-.3,Y(lin(c.beta_min,c.beta_max,j,nbeta))-ch/2-.3,cw+.6,ch+.6,fill);
            }
            pdf.unclip();
            pdf.line(x0,y0,x0+pw,y0,"#374151",1);pdf.line(x0,y0+ph,x0+pw,y0+ph,"#374151",1);
            pdf.line(x0,y0,x0,y0+ph,"#374151",1);pdf.line(x0+pw,y0,x0+pw,y0+ph,"#374151",1);
            for(double a:xticks){pdf.line(X(a),y0+ph,X(a),y0+ph+4,"#444444");if(r==SCHEMES-1)pdf.text(X(a),y0+ph+16,tick_label(a),tick);}
            if(col==0)for(double t:btticks){pdf.line(x0-4,Y(t),x0,Y(t),"#444444");pdf.text(x0-8,Y(t)+tick*.35,tick_label(t),tick,"end");}
        }
        // Line plot of the SAME sampler as this row: loss (red/blue) x truncation (solid/dashed).
        const double x0=xline,y0l=y0;
        auto X=[&](double a){return x0+pw*(a-c.alpha_min)/(c.alpha_max-c.alpha_min);};
        auto Y=[&](double t){return y0l+ph*(yhi-t)/(yhi-ylo);};
        if(r==0)pdf.text(x0+pw/2,y0l-10,"Line plot at β₀ = "+tick_label(c.line_beta0),heading);
        for(double t:yticks){pdf.line(x0-4,Y(t),x0,Y(t),"#444444");pdf.text(x0-8,Y(t)+tick*.35,tick_label(t),tick,"end");}
        for(double a:xticks){pdf.line(X(a),y0l+ph,X(a),y0l+ph+4,"#444444");pdf.text(X(a),y0l+ph+16,tick_label(a),tick);}
        pdf.clip(x0,y0l,pw,ph);
        {const double a_true=c.true_mean*c.line_beta0; // prior mean alpha0/beta0 equals the true mean
         if(a_true>=c.alpha_min&&a_true<=c.alpha_max)pdf.line(X(a_true),y0l,X(a_true),y0l+ph,"black",1,"5,4");}
        pdf.line(x0,Y(nominal),x0+pw,Y(nominal),"black",1,"5,4");
        for(int L=0;L<LOSSES;++L)for(int def=0;def<DEFS;++def){
            std::vector<std::pair<double,double>> seg;
            auto flush=[&](){pdf.polyline(seg,L==0?red:blue,2.2,def==ONE_SIDED?"8,4":"");seg.clear();};
            for(int i=0;i<nl;++i){const double val=line[s][L*DEFS+def][i];if(std::isfinite(val))seg.push_back({X(lin(c.alpha_min,c.alpha_max,i,nl)),Y(val)});else flush();}
            flush();
        }
        pdf.unclip();
        pdf.line(x0,y0l,x0,y0l+ph,"#374151",1.1);pdf.line(x0,y0l+ph,x0+pw,y0l+ph,"#374151",1.1);
        pdf.text(x0-48,y0l+ph/2,"Estimated ESS",lab,"middle",true);
    }
    const double heat_w=4*pw+3*gapx;
    pdf.text(left+heat_w/2,ybot+34,"Prior shape α₀",lab);
    pdf.text(xline+pw/2,ybot+34,"Prior shape α₀",lab);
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
    {std::ofstream out(named(c,"_heatmaps.csv"));out<<"sampling,loss,truncation,alpha0,beta0,ess\n"<<std::setprecision(10);
     for(int s=0;s<SCHEMES;++s)for(int col=0;col<COLS;++col)
        for(int i=0;i<c.grid;++i)for(int j=0;j<c.grid;++j)
            out<<SCHEME_NAMES[s]<<','<<LOSS_NAMES[col/DEFS]<<','<<DEF_NAMES[col%DEFS]<<','<<lin(c.alpha_min,c.alpha_max,i,c.grid)<<','<<lin(c.beta_min,c.beta_max,j,c.grid)<<','<<heat[s][col][size_t(i)*c.grid+j]<<'\n';}
    {std::ofstream out(named(c,"_lines.csv"));out<<"sampling,loss,truncation,alpha0,beta0,ess\n"<<std::setprecision(10);
     for(int s=0;s<SCHEMES;++s)for(int col=0;col<COLS;++col)
        for(int i=0;i<c.line_grid;++i)
            out<<SCHEME_NAMES[s]<<','<<LOSS_NAMES[col/DEFS]<<','<<DEF_NAMES[col%DEFS]<<','<<lin(c.alpha_min,c.alpha_max,i,c.line_grid)<<','<<c.line_beta0<<','<<line[s][col][i]<<'\n';}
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
void validate(const Config& c){
    if(c.N<2||c.obs_reps<1||c.ess_reps<1||c.grid<2||c.line_grid<2||c.n_jobs<0||c.progress_messages<1)throw std::runtime_error("Invalid dimensions; need N>=2, grids>=2, positive replicates");
    for(double v:{c.alpha_min,c.alpha_max,c.beta_min,c.beta_max,c.line_beta0,c.true_mean})if(!std::isfinite(v))throw std::runtime_error("Nonfinite setting");
    if(!(c.alpha_min>0&&c.alpha_max>c.alpha_min&&c.beta_min>0&&c.beta_max>c.beta_min&&c.line_beta0>0&&c.true_mean>0))throw std::runtime_error("Invalid prior or data setting: need 0<alpha_min<alpha_max, 0<beta_min<beta_max, beta0>0, true_mean>0");
    if(!(c.alpha>0&&c.alpha<1))throw std::runtime_error("alpha must lie in (0,1)");
}
void usage(){std::cout<<"Poisson_CP_compare: CP variants (2 losses x 2 truncations x 2 samplers), Poisson data, Gamma(alpha0,beta0) target (shape/rate), Ga(1,0) baseline\n"
    <<"Options (key=value, --key value or --key=value; dashes and underscores are interchangeable):\n"
    <<"  obs_reps=10  ess_reps=10  N=20  alpha=0.05\n"
    <<"  grid=31 (heatmap points per axis)  line_grid=51 (line-plot points)\n"
    <<"  alpha_min=1 alpha_max=40 (prior shape alpha0)  beta_min=1 beta_max=10 (prior rate = nominal ESS)  line_beta0=5\n"
    <<"  true_mean=4 (Poisson data mean)\n"
    <<"  n_jobs=SLURM_CPUS_PER_TASK or cores-1  progress_messages=10 (per section)\n"
    <<"  data_seed=20261015 sampling_seed=20261031  output_dir=output_dir\n"
    <<"Example: ./Poisson_CP_compare --obs-reps 10 --ess-reps 10 --grid 31 --line-grid 51\n";}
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
        else if(key=="alpha_min")c.alpha_min=real(v);else if(key=="alpha_max")c.alpha_max=real(v);
        else if(key=="beta_min")c.beta_min=real(v);else if(key=="beta_max")c.beta_max=real(v);
        else if(key=="line_beta0"||key=="beta0")c.line_beta0=real(v);
        else if(key=="true_mean")c.true_mean=real(v);
        else if(key=="data_seed")c.data_seed=std::stoull(v);else if(key=="sampling_seed")c.sampling_seed=std::stoull(v);
        else if(key=="output_dir")c.output_dir=v;
        else throw std::runtime_error("Unknown option: "+key+" (see --help)");
    }
    validate(c);
    std::cout<<"Poisson-Gamma CP comparison: N="<<c.N<<", obs_reps="<<c.obs_reps<<", ess_reps="<<c.ess_reps<<", alpha="<<c.alpha
        <<"\nHeatmap grid "<<c.grid<<"x"<<c.grid<<" (alpha0 in ["<<c.alpha_min<<","<<c.alpha_max<<"], beta0 in ["<<c.beta_min<<","<<c.beta_max<<"]); line grid "<<c.line_grid<<" (beta0="<<c.line_beta0<<")"
        <<"\nPoisson("<<c.true_mean<<") data; target Ga(alpha0, beta0) (shape/rate); baseline Ga(1,0)"
        <<"\nSeeds: data="<<c.data_seed<<", sampling="<<c.sampling_seed
        <<"\nExact gamma masses/HPD regions (no MCMC); NA omitted over all obs_reps x ess_reps estimates per grid point\n"<<std::flush;
    const auto program_start=Clock::now();
    const auto data=observations(c);const PathSet paths=build_paths(c,data);
    std::vector<double> alpha_heat(c.grid),beta_heat(c.grid),alpha_line(c.line_grid);
    for(int i=0;i<c.grid;++i){alpha_heat[i]=lin(c.alpha_min,c.alpha_max,i,c.grid);beta_heat[i]=lin(c.beta_min,c.beta_max,i,c.grid);}
    for(int i=0;i<c.line_grid;++i)alpha_line[i]=lin(c.alpha_min,c.alpha_max,i,c.line_grid);
    std::vector<Section> sections;
    for(int s=0;s<SCHEMES;++s)sections.push_back({std::string("heatmap, ")+SCHEME_NAMES[s],{s},alpha_heat,beta_heat});
    for(int s=0;s<SCHEMES;++s)sections.push_back({std::string("line plot, ")+SCHEME_NAMES[s],{s},alpha_line,{c.line_beta0}});
    Surface heat,line;
    for(size_t k=0;k<sections.size();++k){
        const auto sec_start=Clock::now();const Section& sec=sections[k];
        const auto R=run_section(c,sec,int(k)+1,int(sections.size()),data,paths);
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
