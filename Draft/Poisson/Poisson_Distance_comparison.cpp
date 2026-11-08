/*
Poisson-Gamma comparison: W2, KL(observed||simulated), CovProb with both HPD intervals.
Build: c++ -O3 -std=c++17 -pthread -I/path/to/boost/include Poisson_Distance_comparison.cpp -o /tmp/Poisson_Distance_comparison
Run: /tmp/Poisson_Distance_comparison --python /path/to/python-with-matplotlib
No results/figures saved. Requires Boost headers and Python matplotlib for interactive display.
One fixed X_N~Poisson(4), N=20; obs_reps=1; ess_reps=1000; alpha0 grid [1,40].
Target Gamma(alpha0,5), SHAPE/RATE. Jeffreys prior proportional to lambda^(-1/2).
Baseline posterior Gamma(.5+sum(X),N); target Gamma(alpha0+sum(X),5+N).
Direction 1 compares observed baseline with target on Y^(N-m).
Direction 2 compares observed target with baseline on Y^(N+m).
Each replicate draws 2N observations with replacement from fixed empirical X_N.
Both directions and all losses use the same nested bootstrap prefixes.
Integer -N<m<N, exact ties use lower median; fixed seeds pair grid points.
Eight in-memory arrays [grid,ess,obs=1].
W2=sqrt(integral_0^1 (F_P^-1(u)-F_Q^-1(u))^2 du), approximated by 64-node Gauss-Legendre.
KL analytic. CP uses Gamma HPD intersection A; r1=P(A), r2=Q(A), no renormalization.
CP loss=(r1-r2)^2+w*(1-alpha-min(r1,r2))^2, w in {1,0.5} with alpha=.05.
Gamma CDFs and HPD intervals computed numerically; no MCMC or normal approximation.
*/
#include <algorithm>
#include <array>
#include <map>
#include <mutex>
#include <boost/math/distributions/gamma.hpp>
#include <boost/math/special_functions/digamma.hpp>
#include <boost/math/quadrature/gauss.hpp>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
namespace fs=std::filesystem;
struct Config {
    int N=20, grid=201, obs_reps=1, ess_reps=1000;
    int jobs=std::max(1,int(std::thread::hardware_concurrency())-1);
    double rate=5, shape_min=1, shape_max=40, alpha=.05;
    uint64_t data_seed=20261015, sampling_seed=20261031;
    std::string python="python3";
};
uint64_t mix(uint64_t x) {
    x+=0x9e3779b97f4a7c15ULL; x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x=(x^(x>>27))*0x94d049bb133111ebULL; return x^(x>>31);
}
Config parse(int argc,char** argv) {
    Config c;
    for(int i=1;i<argc;++i) {
        std::string k=argv[i];
        if(k=="--help") {
            std::cout<<"Poisson W2 / KL(P||Q) / coverage probability comparison\n"
              <<"--N 20 --grid 201 --shape-min 1 --shape-max 40 --rate 5\n"
              <<"--obs-reps 1 --ess-reps 1000 --alpha 0.05 --n-jobs INT\n"
              <<"--data-seed 20261015 --sampling-seed 20261031 --python PATH\n"
              <<"Displays an interactive plot; saves no results or figures. Requires Python with matplotlib.\n";
            std::exit(0);
        }
        if(++i==argc) throw std::runtime_error("Missing value for "+k);
        const std::string v=argv[i]; std::size_t used=0;
        auto integer=[&](){int n=std::stoi(v,&used);if(used!=v.size())throw std::runtime_error("Invalid integer");return n;};
        auto real=[&](){double x=std::stod(v,&used);if(used!=v.size()||!std::isfinite(x))throw std::runtime_error("Invalid number");return x;};
        auto seed=[&](){if(v.empty()||v[0]=='-')throw std::runtime_error("Invalid seed");auto n=std::stoull(v,&used);if(used!=v.size())throw std::runtime_error("Invalid seed");return n;};
        if(k=="--N")c.N=integer();
        else if(k=="--grid")c.grid=integer();
        else if(k=="--obs-reps")c.obs_reps=integer();
        else if(k=="--ess-reps")c.ess_reps=integer();
        else if(k=="--alpha")c.alpha=real();
        else if(k=="--n-jobs")c.jobs=integer();
        else if(k=="--rate")c.rate=real();
        else if(k=="--shape-min")c.shape_min=real();
        else if(k=="--shape-max")c.shape_max=real();
        else if(k=="--data-seed")c.data_seed=seed();
        else if(k=="--sampling-seed")c.sampling_seed=seed();
        else if(k=="--python")c.python=v;
        else throw std::runtime_error("Unknown option: "+k);
    }
    if(c.N<2||c.N>100000||c.grid<2||c.obs_reps!=1||c.ess_reps<1||c.jobs<1
       ||c.shape_min<=0||c.shape_max<=c.shape_min||c.rate<=0||!(c.alpha>0&&c.alpha<1))
        throw std::runtime_error("Invalid configuration: require positive shapes/rate, obs-reps=1, N>=2 and 0<alpha<1");
    return c;
}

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
struct Interval {double lo=0,hi=0;};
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

struct Feature {double shape,lgamma,digamma;Interval hpd;std::array<double,64> quantiles;};
struct Rule {std::array<double,64> u,w;};
Rule rule(){
    Rule r;const auto& x=boost::math::quadrature::gauss<double,64>::abscissa();
    const auto& w=boost::math::quadrature::gauss<double,64>::weights();
    for(int i=0;i<32;++i){r.u[2*i]=(1-x[i])/2;r.u[2*i+1]=(1+x[i])/2;r.w[2*i]=r.w[2*i+1]=w[i]/2;}
    return r;
}
struct Cache {
    const Config& c;const Rule& r;std::map<double,Feature> values;
    const Feature& get(double shape){
        auto found=values.find(shape);if(found!=values.end())return found->second;
        Feature f;f.shape=shape;f.lgamma=std::lgamma(shape);f.digamma=boost::math::digamma(shape);
        f.hpd=unit_hdr(shape,f.lgamma,c.alpha);
        boost::math::gamma_distribution<double> dist(shape,1);
        for(int i=0;i<64;++i)f.quantiles[i]=boost::math::quantile(dist,r.u[i]);
        return values.emplace(shape,f).first->second;
    }
};
struct Gamma {const Feature* f;double rate;};
Gamma posterior(Cache& cache,double shape,double rate){return {&cache.get(shape),rate};}
double w2(const Gamma& p,const Gamma& q,const Rule& rule){
    double sum=0;for(int i=0;i<64;++i){double delta=p.f->quantiles[i]/p.rate-q.f->quantiles[i]/q.rate;sum+=rule.w[i]*delta*delta;}
    return std::sqrt(sum);
}
double kl(const Gamma& p,const Gamma& q){
    double a=p.f->shape,b=q.f->shape;
    return std::max(0.,(a-b)*p.f->digamma-p.f->lgamma+q.f->lgamma
        +b*std::log(p.rate/q.rate)+a*(q.rate/p.rate-1));
}
double coverage(const Gamma& p,const Gamma& q,const Config& c,double weight=1){
    double lo=std::max(p.f->hpd.lo/p.rate,q.f->hpd.lo/q.rate);
    double hi=std::min(p.f->hpd.hi/p.rate,q.f->hpd.hi/q.rate);
    double r1=mass_unit(p.f->shape,p.f->lgamma,lo*p.rate,hi*p.rate);
    double r2=mass_unit(q.f->shape,q.f->lgamma,lo*q.rate,hi*q.rate);
    const double deficit=1-c.alpha-std::min(r1,r2);
    return (r1-r2)*(r1-r2)+weight*deficit*deficit;
}
constexpr int METHODS=8;
using Arrays=std::array<std::vector<double>,METHODS>;
const std::array<const char*,METHODS> labels={"Observed baseline: W2","Observed baseline: KL","Observed baseline: CP weight 1","Observed baseline: CP weight 0.5","Observed target: W2","Observed target: KL","Observed target: CP weight 1","Observed target: CP weight 0.5"};
int minimum(const std::vector<double>& losses,int N){
    double best=std::numeric_limits<double>::infinity();std::vector<int> ties;
    for(int m=1-N;m<N;++m){double loss=losses[m+N-1];
        if(!std::isfinite(loss))throw std::runtime_error("Nonfinite distance");
        if(loss<best){best=loss;ties.clear();}if(loss==best)ties.push_back(m);
    }return ties[(ties.size()-1)/2];
}
std::vector<int> path(const Config& c,const std::vector<int>& observed,uint64_t seed){
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> index(0,c.N-1);
    std::vector<int> sums(2*c.N+1,0);
    for(int k=1;k<=2*c.N;++k)sums[k]=sums[k-1]+observed[index(rng)];
    return sums;
}
void estimate_grid(const Config& c,int observed_sum,const std::vector<int>& observed,int g,const Rule& r,Arrays& results){
    Cache cache{c,r,{}};
    const double a0=c.shape_min+(c.shape_max-c.shape_min)*g/(c.grid-1);
    const Gamma bo=posterior(cache,.5+observed_sum,c.N);
    const Gamma to=posterior(cache,a0+observed_sum,c.rate+c.N);
    Arrays losses;for(auto& v:losses)v.resize(2*c.N-1);
    for(int e=0;e<c.ess_reps;++e){
        const auto seed=mix(c.sampling_seed^mix(uint64_t(e+1)));
        // One common bootstrap path for all grid points, directions and losses.
        const auto y=path(c,observed,seed);
        for(int m=1-c.N;m<c.N;++m){
            int kt=c.N-m,kb=c.N+m,j=m+c.N-1;
            const Gamma ts=posterior(cache,a0+y[kt],c.rate+kt);
            const Gamma bs=posterior(cache,.5+y[kb],kb);
            std::array<Gamma,2> obs={bo,to},sim={ts,bs};
            for(int d=0;d<2;++d){losses[4*d][j]=w2(obs[d],sim[d],r);
                losses[4*d+1][j]=kl(obs[d],sim[d]);losses[4*d+2][j]=coverage(obs[d],sim[d],c);
                losses[4*d+3][j]=coverage(obs[d],sim[d],c,.5);}
        }
        for(int method=0;method<METHODS;++method)
            results[method][std::size_t(g)*c.ess_reps+e]=minimum(losses[method],c.N);
    }
}
// Higher-order quadrature checks against exact same-shape W2 and order-128 integration.
void checks(const Config& c,const Rule& r){
    Cache cache{c,r,{}};auto p=posterior(cache,80.5,20),q=posterior(cache,100,25);
    if(w2(p,p,r)!=0||kl(p,p)>1e-12||coverage(p,p,c)>1e-18||coverage(p,p,c,.5)>1e-18)
        throw std::runtime_error("Identity check failed");
    double worst=0;
    for(auto shapes:std::array<std::array<double,2>,3>{{{.5,1.},{5.,30.},{80.5,100.}}}){
        auto a=posterior(cache,shapes[0],20),b=posterior(cache,shapes[1],25);
        const auto& x=boost::math::quadrature::gauss<double,128>::abscissa();
        const auto& w=boost::math::quadrature::gauss<double,128>::weights();double sum=0;
        boost::math::gamma_distribution<double> da(shapes[0],1./20),db(shapes[1],1./25);
        for(int i=0;i<64;++i)for(int sign:{-1,1}){
            double u=(1+sign*x[i])/2,delta=boost::math::quantile(da,u)-boost::math::quantile(db,u);
            sum+=w[i]/2*delta*delta;
        }
        worst=std::max(worst,std::abs(w2(a,b,r)-std::sqrt(sum)));
    }
    auto same=posterior(cache,80.5,25);
    const double exact=std::sqrt(80.5*81.5)*std::abs(1./20-1./25);
    if(std::abs(w2(p,same,r)-exact)>1e-4||worst>1e-4)
        throw std::runtime_error("W2 quadrature check failed");
    if(std::abs(kl(p,same)-80.5*(std::log(20./25)+25./20-1))>1e-10)
        throw std::runtime_error("Gamma KL check failed");
    for(double shape:{.5,1.,5.,80.5}){
        const auto& f=cache.get(shape);
        if(std::abs(mass_unit(shape,f.lgamma,f.hpd.lo,f.hpd.hi)-(1-c.alpha))>1e-10)
            throw std::runtime_error("Gamma HPD coverage check failed");
    }
    std::cout<<"Gamma checks passed; largest checked W2 difference (64 vs 128 nodes): "<<worst<<'\n';
}
std::string shell_quote(const std::string& value) {
    std::string out="'";for(char ch:value)out+=ch=='\''?"'\\''":std::string(1,ch);return out+"'";
}

void show_plot(const Config& c,const Arrays& means){
    std::ostringstream script;script<<std::setprecision(17);
    script<<"import matplotlib.pyplot as plt\nx=[";
    for(int g=0;g<c.grid;++g)script<<(g?",":"")<<c.shape_min+(c.shape_max-c.shape_min)*g/(c.grid-1);
    script<<"]\ny=[";
    for(int method=0;method<METHODS;++method){
        script<<(method?",[":"[");
        for(int g=0;g<c.grid;++g)script<<(g?",":"")<<means[method][g];
        script<<"]";
    }
    script<<"]\nlabels=['2-Wasserstein',r'KL($P\\|Q$)','CovProb: weight 1','CovProb: weight 0.5']\n"
          <<"colors=['#0072B2','#D55E00','#009E73','#CC79A7']\n"
          <<"plt.rcParams.update({'font.size':12,'axes.labelsize':16})\n"
          <<"fig,axes=plt.subplots(1,2,figsize=(14,6),sharey=True,layout='constrained')\nfig.suptitle('Poisson: bootstrap resampling')\n"
          <<"titles=[r'$P=q_b(\\theta\\mid X_N),\\quad Q=q_\\pi(\\theta\\mid Y^{N-m})',r'$P=q_\\pi(\\theta\\mid X_N),\\quad Q=q_b(\\theta\\mid Y^{N+m})']\n"
          <<"for direction,ax in enumerate(axes):\n"
          <<"    for method,(label,color) in enumerate(zip(labels,colors)):\n"
          <<"        ax.plot(x,y[4*direction+method],color=color,ls='--' if method==3 else '-',lw=2,label=label)\n"
          <<"    ax.axhline("<<c.rate<<",color='0.45',ls=':',lw=1.5,label='Prior rate (nominal ESS)')\n"
          <<"    ax.set(xlabel=r'Prior shape $\\alpha_0$',title=titles[direction],xlim=(x[0],x[-1]),ylim=("
          <<-c.N<<","<<c.N<<"))\n"
          <<"    ax.spines[['top','right']].set_visible(False)\n"
          <<"    ax.legend(frameon=False)\n"
          <<"axes[0].set_ylabel('Mean estimated ESS')\nplt.show()\n";
    FILE* pipe=popen((shell_quote(c.python)+" -u -").c_str(),"w");
    if(!pipe)throw std::runtime_error("Cannot launch plot interpreter");
    const auto code=script.str();const bool written=fwrite(code.data(),1,code.size(),pipe)==code.size();
    const int status=pclose(pipe);
    if(!written||status!=0)throw std::runtime_error("Plot failed; use --python with matplotlib and a GUI backend");
}

int main(int argc,char** argv){
    try{
        const Config c=parse(argc,argv);const Rule r=rule();checks(c,r);
        std::mt19937_64 rng(mix(c.data_seed));std::poisson_distribution<int> draw(4);
        std::vector<int> observed(c.N);int observed_sum=0;
        for(int& x:observed){x=draw(rng);observed_sum+=x;}
        std::cout<<"Poisson(4), N="<<c.N<<", fixed observed sum="<<observed_sum
          <<", obs_reps=1, ess_reps="<<c.ess_reps<<"\nTarget Gamma(alpha0,"<<c.rate
          <<") shape/rate; Jeffreys baseline lambda^(-1/2).\n"
          <<"Both directions resample from fixed X; nested bootstrap paths shared across all losses and grid points.\n"<<std::flush;
        Arrays results;for(auto& v:results)v.resize(std::size_t(c.grid)*c.ess_reps);
        std::atomic<int> next{0},done{0};std::atomic<bool> failed{false};std::mutex lock;
        std::exception_ptr error;std::vector<std::thread> threads;
        auto work=[&](){try{for(;;){int g=next.fetch_add(1);if(g>=c.grid||failed.load())break;
            estimate_grid(c,observed_sum,observed,g,r,results);int completed=++done;
            if(completed%20==0||completed==c.grid){std::lock_guard<std::mutex> guard(lock);
                std::cout<<"Completed "<<completed<<" / "<<c.grid<<" shape values\n"<<std::flush;}
        }}catch(...){std::lock_guard<std::mutex> guard(lock);if(!error)error=std::current_exception();failed=true;}};
        try{for(int j=0;j<std::min(c.jobs,c.grid);++j)threads.emplace_back(work);}
        catch(...){failed=true;for(auto& t:threads)t.join();throw;}
        for(auto& t:threads)t.join();if(error)std::rethrow_exception(error);
        Arrays means;
        for(int method=0;method<METHODS;++method){means[method].resize(c.grid);
            for(int g=0;g<c.grid;++g){auto start=results[method].begin()+std::size_t(g)*c.ess_reps;
                means[method][g]=std::accumulate(start,start+c.ess_reps,0.)/c.ess_reps;}
            auto range=std::minmax_element(means[method].begin(),means[method].end());
            std::cout<<labels[method]<<": mean ESS range "<<*range.first<<" to "<<*range.second<<'\n';
        }
        std::cout<<"Opening interactive plot. No results or figures saved.\n"<<std::flush;
        show_plot(c,means);return 0;
    }catch(const std::exception& e){std::cerr<<"Error: "<<e.what()<<'\n';return 1;}
}
