/*
Gaussian coverage comparison, separate from the Wiesenfarth squared-error method.
Build: c++ -O3 -std=c++17 -pthread Gaussian_CP.cpp -o /tmp/Gaussian_CP
Run: /tmp/Gaussian_CP --python /path/to/python-with-matplotlib
Display only: no results or figures saved.

One fixed observed X_20~N(0,1); target N(mu0,0.2), baseline N(mu0,10).
At each mu0, P=q_b(theta|X) is fixed across ESS replicates and candidate m.
Each ESS replicate draws theta_star~P ONCE and then 2N iid Y|theta_star~N(theta_star,1).
Q=q_pi(theta|Y^(N-m)) uses nested prefixes, integer -N<m<N.
This theta_star is sampled from P, not the hyperparameter ratio.
Both truncations: A=C_P intersect C_Q; r1=P(A), r2=Q(A).
Target-only truncation: A=C_Q; r1=P(A), r2=Q(A)=1-alpha.
C_P and C_Q are central (equivalently HPD) Gaussian credible intervals.
Coverage uses original posterior probabilities, without renormalizing truncations.
Loss exactly (r1-r2)^2+(1-alpha-min(r1,r2))^2. Disjoint intervals retain their finite loss.
Normal CDF integration is analytic; no MCMC and no inner sampling repetitions.
Exact ties choose the lower median minimizing integer, including full ties.
Common standard normal draws pair the mu0 grid and truncation choices.
Two in-memory result arrays, each [hyper_grid, ess_replicates, obs_replicates=1].
Defaults: N=20, obs_reps=1, ess_reps=1000, alpha=.05, mu0 in [-4,4].
*/
#include <algorithm>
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
    double tau2=.2, baseline_precision=.1, data_sd=1, mu_min=-4, mu_max=4, alpha=.05, z=1.959963984540054;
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
            std::cout<<"Gaussian coverage probability comparison\n"
              <<"--N 20 --grid 201 --mu-min -4 --mu-max 4 --tau2 0.2\n"
              <<"--baseline-precision 0.1 --data-sd 1\n"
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
        else if(k=="--tau2")c.tau2=real();
        else if(k=="--baseline-precision")c.baseline_precision=real();
        else if(k=="--data-sd")c.data_sd=real();
        else if(k=="--mu-min")c.mu_min=real();
        else if(k=="--mu-max")c.mu_max=real();
        else if(k=="--data-seed")c.data_seed=seed();
        else if(k=="--sampling-seed")c.sampling_seed=seed();
        else if(k=="--python")c.python=v;
        else throw std::runtime_error("Unknown option: "+k);
    }
    if(c.N<2||c.N>1000000||c.grid<2||c.obs_reps!=1||c.ess_reps<1||c.jobs<1
       ||c.mu_min>=c.mu_max||c.tau2!=.2||c.data_sd!=1||c.tau2<=0||!std::isfinite(1/c.tau2)||c.baseline_precision<=0||c.data_sd<=0)
        throw std::runtime_error("Require obs-reps=1, tau2=0.2, data-sd=1 and positive sample sizes/replicates/scales");
    if(!(c.alpha>0 && c.alpha<1))throw std::runtime_error("Require 0<alpha<1");
    // Find the central-normal interval half-width using a monotone tail function.
    double lo=0,hi=40;
    for(int i=0;i<100;++i){double mid=(lo+hi)/2;
        if(std::erfc(mid/std::sqrt(2.))>c.alpha)lo=mid;else hi=mid;}
    c.z=(lo+hi)/2;
    return c;
}

struct Normal {double mean,sd;};
// Tail-oriented differences avoid subtracting nearly equal CDFs near one.
double interval_probability(const Normal& p,double lo,double hi) {
    if(hi<=lo)return 0;
    const double a=(lo-p.mean)/p.sd,b=(hi-p.mean)/p.sd,root2=std::sqrt(2.);
    double value;
    if(a>=0)value=.5*(std::erfc(a/root2)-std::erfc(b/root2));
    else if(b<=0)value=.5*(std::erfc(-b/root2)-std::erfc(-a/root2));
    else value=1-.5*std::erfc(b/root2)-.5*std::erfc(-a/root2);
    return std::clamp(value,0.,1.);
}
double coverage_loss(const Normal& p,const Normal& q,const Config& c,bool both) {
    const double cap=1-c.alpha;
    double lo=q.mean-c.z*q.sd,hi=q.mean+c.z*q.sd;
    if(both){lo=std::max(lo,p.mean-c.z*p.sd);hi=std::min(hi,p.mean+c.z*p.sd);}
    const double r1=interval_probability(p,lo,hi);
    const double r2=both?interval_probability(q,lo,hi):cap;
    const double deficit=cap-std::min(r1,r2);
    return (r1-r2)*(r1-r2)+deficit*deficit;
}
int minimum(const std::vector<double>& losses,int N) {
    double best=std::numeric_limits<double>::infinity();std::vector<int> ties;
    for(int m=1-N;m<N;++m){double loss=losses[m+N-1];
        if(!std::isfinite(loss))throw std::runtime_error("Nonfinite coverage loss");
        if(loss<best){best=loss;ties.clear();}if(loss==best)ties.push_back(m);
    }
    return ties[(ties.size()-1)/2];
}
void estimate(const Config& c,double observed_sum,int e,
              std::vector<double>& both_results,std::vector<double>& target_results) {
    std::mt19937_64 rng(mix(c.sampling_seed^mix(uint64_t(e+1))));
    std::normal_distribution<double> noise(0,1);
    const double latent_z=noise(rng);
    std::vector<double> prefix(2*c.N+1,0),both_losses(2*c.N-1),target_losses(2*c.N-1);
    for(int k=1;k<=2*c.N;++k)prefix[k]=prefix[k-1]+noise(rng);
    for(int g=0;g<c.grid;++g){
        const double mu0=c.mu_min+(c.mu_max-c.mu_min)*g/(c.grid-1);
        const double bp=c.N+c.baseline_precision;
        const Normal p{(observed_sum+c.baseline_precision*mu0)/bp,1/std::sqrt(bp)};
        const double theta_star=p.mean+p.sd*latent_z;
        for(int m=1-c.N;m<c.N;++m){
            const int k=c.N-m;
            const double den=k+1/c.tau2,sum=k*theta_star+prefix[k];
            const Normal q{(mu0/c.tau2+sum)/den,1/std::sqrt(den)};
            both_losses[m+c.N-1]=coverage_loss(p,q,c,true);
            target_losses[m+c.N-1]=coverage_loss(p,q,c,false);
        }
        const auto index=std::size_t(g)*c.ess_reps+e;
        both_results[index]=minimum(both_losses,c.N);
        target_results[index]=minimum(target_losses,c.N);
    }
}
void check_coverage(const Config& c){
    const Normal p{0,1},far{100,1};
    for(bool both:{true,false}){
        if(std::abs(coverage_loss(p,p,c,both))>1e-20)
            throw std::runtime_error("Identical-posterior coverage check failed");
    }
    const double cap=1-c.alpha;
    if(std::abs(coverage_loss(p,far,c,true)-cap*cap)>1e-12
       ||std::abs(coverage_loss(p,far,c,false)-2*cap*cap)>1e-12)
        throw std::runtime_error("Disjoint-interval coverage check failed");
}
std::string shell_quote(const std::string& value) {
    std::string out="'";for(char ch:value)out+=ch=='\''?"'\\''":std::string(1,ch);return out+"'";
}
void show_plot(const Config& c,const std::vector<double>& both,const std::vector<double>& target) {
    std::ostringstream script;script<<std::setprecision(17);
    script<<"import matplotlib.pyplot as plt\nx=[";
    for(int g=0;g<c.grid;++g)script<<(g?",":"")<<c.mu_min+(c.mu_max-c.mu_min)*g/(c.grid-1);
    script<<"]\nboth=[";for(int g=0;g<c.grid;++g)script<<(g?",":"")<<both[g];
    script<<"]\ntarget=[";for(int g=0;g<c.grid;++g)script<<(g?",":"")<<target[g];
    script<<"]\nplt.rcParams.update({'font.size':14,'axes.labelsize':18})\n"
          <<"fig,ax=plt.subplots(figsize=(9,6),layout='constrained')\n"
          <<"ax.plot(x,both,color='#0072B2',lw=2,label='Truncate both posteriors')\n"
          <<"ax.plot(x,target,color='#E69F00',lw=2,ls='--',label='Truncate target only')\n"
          <<"ax.axhline(5,color='0.45',ls=':',lw=1.5,label='Nominal ESS = 5')\n"
          <<"ax.set(xlabel=r'Prior mean $\\mu_0$',ylabel='Mean estimated ESS',xlim=(x[0],x[-1]),ylim=("
          <<-c.N<<","<<c.N<<"))\n"
          <<"ax.spines[['top','right']].set_visible(False)\nax.legend(frameon=False)\nplt.show()\n";
    FILE* pipe=popen((shell_quote(c.python)+" -u -").c_str(),"w");
    if(!pipe)throw std::runtime_error("Cannot launch plot interpreter");
    const auto code=script.str();const bool written=fwrite(code.data(),1,code.size(),pipe)==code.size();
    const int status=pclose(pipe);
    if(!written||status!=0)throw std::runtime_error("Plot failed; use --python with matplotlib and a GUI backend");
}
int main(int argc,char** argv){
    try {
        const Config c=parse(argc,argv);check_coverage(c);
        std::mt19937_64 data_rng(mix(c.data_seed));std::normal_distribution<double> draw(0,1);
        std::vector<double> observed(c.N);double observed_sum=0;
        for(double& x:observed){x=draw(data_rng);observed_sum+=x;}
        std::cout<<"Coverage comparison: N="<<c.N<<", obs_reps=1, ess_reps="<<c.ess_reps
          <<", alpha="<<c.alpha<<"\nOne fixed X~N(0,1), observed mean="<<observed_sum/c.N
          <<"\nTarget N(mu0,0.2); baseline N(mu0,"<<1/c.baseline_precision
          <<"). One latent draw from observed baseline posterior per replicate.\n"
          <<"Loss=(r1-r2)^2+(1-alpha-min(r1,r2))^2; comparing both truncations.\n"<<std::flush;
        std::vector<double> both(std::size_t(c.grid)*c.ess_reps),target(both.size());
        std::atomic<int> next{0};std::atomic<bool> failed{false};std::vector<std::thread> threads;
        auto work=[&](){try{for(;;){int e=next.fetch_add(1);if(e>=c.ess_reps||failed.load())break;
            estimate(c,observed_sum,e,both,target);
        }}catch(...){failed=true;}};
        try{for(int j=0;j<std::min(c.jobs,c.ess_reps);++j)threads.emplace_back(work);}
        catch(...){failed=true;for(auto& t:threads)t.join();throw;}
        for(auto& t:threads)t.join();if(failed)throw std::runtime_error("Simulation worker failed");
        std::vector<double> mean_both(c.grid),mean_target(c.grid);
        for(int g=0;g<c.grid;++g){
            auto i=std::size_t(g)*c.ess_reps;
            mean_both[g]=std::accumulate(both.begin()+i,both.begin()+i+c.ess_reps,0.)/c.ess_reps;
            mean_target[g]=std::accumulate(target.begin()+i,target.begin()+i+c.ess_reps,0.)/c.ess_reps;
        }
        for(const auto& values:{mean_both,mean_target}){
            auto range=std::minmax_element(values.begin(),values.end());
            std::cout<<"Mean ESS range: "<<*range.first<<" to "<<*range.second<<'\n';
        }
        std::cout<<"Coverage checks passed. Opening interactive plot; no outputs saved.\n"<<std::flush;
        show_plot(c,mean_both,mean_target);return 0;
    }catch(const std::exception& e){std::cerr<<"Error: "<<e.what()<<'\n';return 1;}
}
