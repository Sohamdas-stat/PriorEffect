/*
Sufficiency_RHWF.cpp -- Reimherr / Wiesenfarth comparison in three conjugate models.
Build: c++ -O3 -std=c++17 -pthread Sufficiency_RHWF.cpp -o Sufficiency_RHWF
Run: ./Sufficiency_RHWF --help
All Gamma parameters use shape/rate. PDF only; standard C++17, no external libraries.

RH: U_pi(N) versus U_b(N+m), loss = posterior variance + squared posterior-mean error.
WF: U_pi(N-m) versus U_b(N), loss = squared posterior-mean error.
Both use the same reference theta_star and Y law within each comparison.
(a) target prior predictive; theta_star=target prior mean.
(b) observed baseline posterior predictive; theta_star=observed baseline posterior mean.
(c) empirical resampling of fixed X; theta_star=observed baseline posterior mean.
Default predictive coupling uses one shared latent parameter per ess_rep in (a)/(b),
held fixed across every samp_rep dataset and all candidate sample sizes.
--predictive-mode iid is an optional marginal-predictive alternative. Resampling is iid empirical.
Conditional mode (default, shared) samples one latent parameter per ess_rep,
integrates Y conditional on that parameter, and then minimizes. Predictive samp_reps
are integrated analytically in this mode; only bootstrap datasets are sampled. Resampling uses
actual bootstrap datasets in conditional mode. Exact mode integrates all randomness
in Y, including latent parameters, before minimization.
MC mode averages samp_reps losses before minimizing, repeats ess_reps times, then
averages ESS within each observed dataset and across obs_reps observed datasets.
Exact mode has no inner randomness and does not repeat identical ESS replicates.
Observations are fixed across hyperparameter values, methods, and sampling schemes.
Finite search: integer -ess_max <= m <= ess_max, ess_max<N. Ties: lower median integer.
Gaussian baseline flat Jeffreys; Poisson baseline Gamma(.5,0) formal improper prior;
Bernoulli Jeffreys Beta(.5,.5). All candidate posteriors are proper because k>=1.
--baseline epsilon selects N(0,100), Gamma(.5,.1), Beta(1,1.1), configurable below.
Exact U expressions are in expected_losses(); simulation moments in sum_moments().
The native PDF renderer follows Gaussian_comparison.cpp. No Python or MCMC required.
*/
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;
constexpr int MODELS=3,METHODS=2,SCHEMES=3,CURVES=METHODS*SCHEMES;
enum Model {GAUSSIAN,POISSON,BERNOULLI};
enum Scheme {TARGET_PRIOR,BASELINE_POSTERIOR,RESAMPLING};
const std::array<std::string,3> model_names={"Gaussian","Poisson","Bernoulli"};
const std::array<std::string,2> method_names={"Reimherr","Wiesenfarth"};
struct Config {
    int N=20,grid=201,obs_reps=1,ess_reps=1000,samp_reps=1000,ess_max=-1;
    int jobs=std::max(1,int(std::thread::hardware_concurrency())-1),progress_messages=10;
    std::string engine="conditional",predictive_mode="shared";
    std::array<std::string,3> baseline={"jeffreys","jeffreys","jeffreys"};
    std::array<double,3> xmin={-4,1,.5},xmax={4,40,8};
    double gaussian_true_mean=0,gaussian_data_sd=1,gaussian_model_variance=1,gaussian_prior_variance=.2;
    double poisson_true_rate=4,poisson_prior_rate=5,bernoulli_true_p=.3,bernoulli_prior_b=5;
    double gaussian_baseline_mean=0,gaussian_baseline_variance=100;
    double poisson_baseline_shape=.5,poisson_baseline_rate=.1;
    double bernoulli_baseline_a=1,bernoulli_baseline_b=1.1;
    uint64_t data_seed=20261015,sampling_seed=20261031;
    fs::path output_dir=fs::absolute(fs::path(__FILE__)).parent_path()/"output_dir";
    std::string pdf_name="Sufficiency_RHWF.pdf";
};
void usage(){std::cout<<R"HELP(Sufficiency_RHWF -- all three models, two methods, three sampling schemes
Build: c++ -O3 -std=c++17 -pthread Sufficiency_RHWF.cpp -o Sufficiency_RHWF

--N 20                    Observations per fixed dataset (>=2)
--grid 201                Points per grid (>=3); includes endpoints and in-range no-conflict point
--obs-reps 1              Independent observed datasets, reused across each grid
--engine conditional|exact|mc  Default conditional: sample latent, integrate Y|latent
--predictive-mode shared|iid  Default shared latent across all samp_reps within each ess_rep
--ess-reps 1000           Conditional/MC: independent ESS estimates per observed dataset/grid/scheme
--samp-reps 1000          MC Y datasets / conditional bootstrap datasets per loss (predictive Y integrated)
--ess-max INT             Default N-1; require 1<=ess-max<N
--n-jobs INT              Default available cores minus one
--progress-messages 10    Percentage checkpoints per model/method
--data-seed 20261015 --sampling-seed 20261031
--baseline jeffreys|epsilon   Set all baselines (default jeffreys)
--gaussian-baseline jeffreys|epsilon
--poisson-baseline jeffreys|epsilon
--bernoulli-baseline jeffreys|epsilon

--gaussian-mu-min -4 --gaussian-mu-max 4
--gaussian-true-mean 0 --gaussian-data-sd 1 --gaussian-model-variance 1
--gaussian-prior-variance 0.2
--gaussian-baseline-mean 0 --gaussian-baseline-variance 100  (epsilon)
--poisson-alpha-min 1 --poisson-alpha-max 40
--poisson-true-rate 4 --poisson-prior-rate 5
--poisson-baseline-shape 0.5 --poisson-baseline-rate 0.1    (epsilon)
--bernoulli-a-min 0.5 --bernoulli-a-max 8
--bernoulli-true-p 0.3 --bernoulli-prior-b 5
--bernoulli-baseline-a 1 --bernoulli-baseline-b 1.1        (epsilon)

--output-dir PATH         Default: output_dir beside this source file
--pdf-name Sufficiency_RHWF.pdf
--help

(a) target prior predictive, loss reference theta_star=target prior mean
(b) observed baseline posterior predictive, theta_star=baseline posterior mean
(c) resampling fixed observations, theta_star=baseline posterior mean
Reimherr matches U_pi(N) with U_b(N+m); Wiesenfarth matches U_pi(N-m) with U_b(N).
Exact mode ignores ess-reps/samp-reps and sampling-seed (no Y Monte Carlo).
)HELP";}
Config parse(int argc,char** argv){
    Config c;
    for(int i=1;i<argc;++i){
        std::string k=argv[i];if(k=="--help"){usage();std::exit(0);}
        if(++i==argc)throw std::runtime_error("Missing value for "+k);
        std::string v=argv[i];std::size_t used=0;
        auto integer=[&](){int n=std::stoi(v,&used);if(used!=v.size())throw std::runtime_error("Invalid integer for "+k);return n;};
        auto real=[&](){double n=std::stod(v,&used);if(used!=v.size()||!std::isfinite(n))throw std::runtime_error("Invalid number for "+k);return n;};
        auto seed=[&](){if(v.empty()||v[0]=='-')throw std::runtime_error("Invalid seed");auto n=std::stoull(v,&used);if(used!=v.size())throw std::runtime_error("Invalid seed");return n;};
        if(k=="--N")c.N=integer();else if(k=="--grid")c.grid=integer();
        else if(k=="--obs-reps")c.obs_reps=integer();else if(k=="--ess-reps")c.ess_reps=integer();
        else if(k=="--samp-reps")c.samp_reps=integer();else if(k=="--ess-max")c.ess_max=integer();
        else if(k=="--n-jobs")c.jobs=integer();else if(k=="--progress-messages")c.progress_messages=integer();
        else if(k=="--engine")c.engine=v;else if(k=="--predictive-mode")c.predictive_mode=v;
        else if(k=="--baseline")c.baseline.fill(v);
        else if(k=="--gaussian-baseline")c.baseline[0]=v;else if(k=="--poisson-baseline")c.baseline[1]=v;
        else if(k=="--bernoulli-baseline")c.baseline[2]=v;
        else if(k=="--gaussian-mu-min")c.xmin[0]=real();else if(k=="--gaussian-mu-max")c.xmax[0]=real();
        else if(k=="--poisson-alpha-min")c.xmin[1]=real();else if(k=="--poisson-alpha-max")c.xmax[1]=real();
        else if(k=="--bernoulli-a-min")c.xmin[2]=real();else if(k=="--bernoulli-a-max")c.xmax[2]=real();
        else if(k=="--gaussian-true-mean")c.gaussian_true_mean=real();
        else if(k=="--gaussian-data-sd")c.gaussian_data_sd=real();
        else if(k=="--gaussian-model-variance")c.gaussian_model_variance=real();
        else if(k=="--gaussian-prior-variance")c.gaussian_prior_variance=real();
        else if(k=="--gaussian-baseline-mean")c.gaussian_baseline_mean=real();
        else if(k=="--gaussian-baseline-variance")c.gaussian_baseline_variance=real();
        else if(k=="--poisson-true-rate")c.poisson_true_rate=real();
        else if(k=="--poisson-prior-rate")c.poisson_prior_rate=real();
        else if(k=="--poisson-baseline-shape")c.poisson_baseline_shape=real();
        else if(k=="--poisson-baseline-rate")c.poisson_baseline_rate=real();
        else if(k=="--bernoulli-true-p")c.bernoulli_true_p=real();
        else if(k=="--bernoulli-prior-b")c.bernoulli_prior_b=real();
        else if(k=="--bernoulli-baseline-a")c.bernoulli_baseline_a=real();
        else if(k=="--bernoulli-baseline-b")c.bernoulli_baseline_b=real();
        else if(k=="--data-seed")c.data_seed=seed();else if(k=="--sampling-seed")c.sampling_seed=seed();
        else if(k=="--output-dir")c.output_dir=v;else if(k=="--pdf-name")c.pdf_name=v;
        else throw std::runtime_error("Unknown option "+k);
    }
    if(c.ess_max==-1)c.ess_max=c.N-1;
    if(c.N<2||c.N>1000000||c.grid<3||c.obs_reps<1||c.ess_reps<1||c.samp_reps<1||c.jobs<1
       ||c.progress_messages<1||c.ess_max<1||c.ess_max>=c.N)throw std::runtime_error("Invalid dimensions; see --help");
    if(c.engine!="exact"&&c.engine!="mc"&&c.engine!="conditional")throw std::runtime_error("engine must be conditional, exact or mc");
    if(c.predictive_mode!="iid"&&c.predictive_mode!="shared")throw std::runtime_error("predictive-mode must be iid or shared");
    for(int m=0;m<3;++m){
        if(c.baseline[m]!="jeffreys"&&c.baseline[m]!="epsilon")throw std::runtime_error("baseline must be jeffreys or epsilon");
        if(c.xmax[m]<=c.xmin[m]||(m>0&&c.xmin[m]<=0))throw std::runtime_error("Invalid grid bounds");
    }
    for(double v:{c.gaussian_data_sd,c.gaussian_model_variance,c.gaussian_prior_variance,c.gaussian_baseline_variance,
                  c.poisson_prior_rate,c.poisson_baseline_shape,c.poisson_baseline_rate,c.bernoulli_prior_b,
                  c.bernoulli_baseline_a,c.bernoulli_baseline_b})
        if(!(v>0)||!std::isfinite(1/v))throw std::runtime_error("Scales and proper prior parameters must be positive");
    if(c.poisson_true_rate<0||c.bernoulli_true_p<0||c.bernoulli_true_p>1)throw std::runtime_error("Invalid generating rate/probability");
    if(c.pdf_name.empty()||fs::path(c.pdf_name).filename()!=c.pdf_name||fs::path(c.pdf_name).extension()!=".pdf")
        throw std::runtime_error("pdf-name must be a filename ending in .pdf");
    return c;
}
uint64_t mix(uint64_t x){x+=0x9e3779b97f4a7c15ULL;x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;x=(x^(x>>27))*0x94d049bb133111ebULL;return x^(x>>31);}
struct Data {std::vector<double> x;double sum=0,mean=0,variance=0;};
// Posterior mean (a+S)/(b+k). Gaussian a,b are pseudo-sum/sample size;
// Poisson a,b are shape/rate; Bernoulli a,b are alpha/total concentration.
struct Prior {double a,b;};
struct Moments {double mean,variance;};
struct Law {double mean,within,between;}; // E Var(Y|theta), Var E(Y|theta)
using Losses=std::array<double,2>; // [Reimherr, Wiesenfarth]
using Curves=std::array<std::vector<double>,CURVES>;
using Figure=std::array<Curves,MODELS>;
double no_conflict_at(const Config& c,int model){
    if(model==GAUSSIAN)return c.gaussian_true_mean;
    if(model==POISSON)return c.poisson_true_rate*c.poisson_prior_rate;
    return c.bernoulli_true_p==1?std::numeric_limits<double>::infinity():
        c.bernoulli_prior_b*c.bernoulli_true_p/(1-c.bernoulli_true_p);
}
double x_at(const Config& c,int model,int g){
    const double lo=c.xmin[model],hi=c.xmax[model];
    // Preserve exact endpoints; replace only the closest interior grid point by the anchor.
    if(g==0)return lo;
    if(g==c.grid-1)return hi;
    const double anchor=no_conflict_at(c,model);
    if(std::isfinite(anchor)&&anchor>lo&&anchor<hi){
        const int index=std::clamp(int(std::lround((anchor-lo)/(hi-lo)*(c.grid-1))),1,c.grid-2);
        if(g==index)return anchor;
    }
    return lo+(hi-lo)*g/(c.grid-1);
}
Prior baseline(const Config& c,int model){
    if(c.baseline[model]=="jeffreys")return model==GAUSSIAN?Prior{0,0}:model==POISSON?Prior{.5,0}:Prior{.5,1};
    if(model==GAUSSIAN){double b=c.gaussian_model_variance/c.gaussian_baseline_variance;return {c.gaussian_baseline_mean*b,b};}
    if(model==POISSON)return {c.poisson_baseline_shape,c.poisson_baseline_rate};
    return {c.bernoulli_baseline_a,c.bernoulli_baseline_a+c.bernoulli_baseline_b};
}
Prior target(const Config& c,int model,double hyper){
    if(model==GAUSSIAN){double b=c.gaussian_model_variance/c.gaussian_prior_variance;return {hyper*b,b};}
    return {hyper,model==POISSON?c.poisson_prior_rate:hyper+c.bernoulli_prior_b};
}
Prior posterior(Prior p,int k,double sum){return {p.a+sum,p.b+k};}
Moments parameter_moments(const Config& c,int model,Prior p){
    if(!(p.b>0))throw std::runtime_error("Improper sampling distribution");
    double mean=p.a/p.b,var;
    if(model==GAUSSIAN)var=c.gaussian_model_variance/p.b;
    else if(model==POISSON)var=p.a/(p.b*p.b);
    else var=mean*(1-mean)/(p.b+1);
    return {mean,var};
}
Law predictive(const Config& c,int model,Prior p){
    auto theta=parameter_moments(c,model,p);
    double within=model==GAUSSIAN?c.gaussian_model_variance:model==POISSON?theta.mean:theta.mean*(1-theta.mean)-theta.variance;
    return {theta.mean,std::max(0.,within),theta.variance};
}
Moments sum_moments(const Config& c,const Law& s,int k){
    return {k*s.mean,k*s.within+(c.predictive_mode=="shared"?double(k)*k:k)*s.between};
}
Losses expected_losses(const Config& c,int model,Prior prior,int k,Moments sum,double reference){
    const double den=prior.b+k,mean=(prior.a+sum.mean)/den;
    if(!(den>0))throw std::runtime_error("Improper candidate posterior");
    const double squared_error=sum.variance/(den*den)+(mean-reference)*(mean-reference);
    double ev;
    if(model==GAUSSIAN)ev=c.gaussian_model_variance/den;
    else if(model==POISSON)ev=(prior.a+sum.mean)/(den*den);
    else ev=(mean*(1-mean)-sum.variance/(den*den))/(den+1);
    if(!std::isfinite(squared_error)||!std::isfinite(ev)||ev < -1e-10)
        throw std::runtime_error("Invalid expected posterior moments");
    return {squared_error+std::max(0.,ev),squared_error};
}
int minimum(const std::vector<double>& gaps,int M){
    double best=std::numeric_limits<double>::infinity();std::vector<int> ties;
    for(int j=0;j<int(gaps.size());++j){
        if(!std::isfinite(gaps[j]))throw std::runtime_error("Nonfinite loss gap");
        if(gaps[j]<best){best=gaps[j];ties.clear();}if(gaps[j]==best)ties.push_back(j-M);
    }
    return ties[(ties.size()-1)/2];
}
std::vector<Data> observations(const Config& c,int model){
    std::vector<Data> all(c.obs_reps);
    for(int o=0;o<c.obs_reps;++o){
        std::mt19937_64 rng(mix(c.data_seed^mix(model+1)^mix(uint64_t(o+1)<<16)));
        std::normal_distribution<double> normal(c.gaussian_true_mean,c.gaussian_data_sd);
        std::poisson_distribution<int> poisson(c.poisson_true_rate);
        std::bernoulli_distribution bernoulli(c.bernoulli_true_p);
        auto& d=all[o];d.x.resize(c.N);
        for(double& x:d.x){x=model==GAUSSIAN?normal(rng):model==POISSON?double(poisson(rng)):double(bernoulli(rng));d.sum+=x;}
        d.mean=d.sum/c.N;for(double x:d.x)d.variance+=(x-d.mean)*(x-d.mean);d.variance/=c.N;
    }return all;
}
double draw_parameter(const Config& c,int model,Prior p,std::mt19937_64& rng){
    if(model==GAUSSIAN)return std::normal_distribution<double>(p.a/p.b,std::sqrt(c.gaussian_model_variance/p.b))(rng);
    if(model==POISSON)return std::gamma_distribution<double>(p.a,1/p.b)(rng);
    double a=std::gamma_distribution<double>(p.a,1)(rng),b=std::gamma_distribution<double>(p.b-p.a,1)(rng);
    if(a+b==0)throw std::runtime_error("Beta sampling underflow; increase shape parameters");
    return a/(a+b);
}
double draw_y(const Config& c,int model,double theta,std::mt19937_64& rng){
    if(model==GAUSSIAN)return std::normal_distribution<double>(theta,std::sqrt(c.gaussian_model_variance))(rng);
    if(model==POISSON)return std::poisson_distribution<int>(theta)(rng);
    return std::bernoulli_distribution(theta)(rng);
}
std::vector<Moments> sampled_sums(const Config& c,int model,int scheme,const Data& d,Prior generating,uint64_t seed){
    const int length=c.N+c.ess_max;
    std::vector<double> means(length+1,0),m2(length+1,0);
    std::mt19937_64 rng(seed);std::uniform_int_distribution<int> resample(0,c.N-1);
    Law law{};if(scheme!=RESAMPLING)law=predictive(c,model,generating);
    // This function is called once per ESS replicate. Reuse its latent in every dataset.
    double latent=0;
    if(scheme!=RESAMPLING&&c.predictive_mode=="shared")latent=draw_parameter(c,model,generating,rng);
    for(int s=1;s<=c.samp_reps;++s){
        double sum=0;
        for(int k=1;k<=length;++k){
            double y;
            if(scheme==RESAMPLING)y=d.x[resample(rng)];
            else if(c.predictive_mode=="shared")y=draw_y(c,model,latent,rng);
            else if(model==GAUSSIAN)y=std::normal_distribution<double>(law.mean,std::sqrt(law.within+law.between))(rng);
            else if(model==BERNOULLI)y=std::bernoulli_distribution(law.mean)(rng);
            else y=draw_y(c,model,draw_parameter(c,model,generating,rng),rng);
            sum+=y;double delta=sum-means[k];means[k]+=delta/s;m2[k]+=delta*(sum-means[k]);
        }
    }
    std::vector<Moments> out(length+1);
    for(int k=1;k<=length;++k)out[k]={means[k],std::max(0.,m2[k]/c.samp_reps)};
    return out;
}

uint64_t sampling_seed(const Config& c,int model,int scheme,int o,int e){
    return mix(c.sampling_seed^mix(model+1)^mix(uint64_t(o+1)<<12)^mix(uint64_t(e+1)<<32)^mix(scheme+100));
}
Law sampled_parameter_law(const Config& c,int model,Prior generating,uint64_t seed){
    std::mt19937_64 rng(seed);
    if(c.predictive_mode=="shared"){
        // One latent for this ESS replicate, not a mixture over samp_reps latents.
        // Var(S_k | latent)=k*Var(Y | latent); between-latent variance is zero here.
        const double theta=draw_parameter(c,model,generating,rng);
        const double within=model==GAUSSIAN?c.gaussian_model_variance:
            model==POISSON?theta:theta*(1-theta);
        return {theta,std::max(0.,within),0};
    }
    // Optional iid-marginal mode retains its empirical mixture approximation.
    double mean=0,m2=0,within=0;
    for(int s=1;s<=c.samp_reps;++s){
        double theta=draw_parameter(c,model,generating,rng),delta=theta-mean;
        mean+=delta/s;m2+=delta*(theta-mean);
        double v=model==GAUSSIAN?c.gaussian_model_variance:model==POISSON?theta:theta*(1-theta);
        within+=(v-within)/s;
    }
    return {mean,std::max(0.,within),std::max(0.,m2/c.samp_reps)};
}
std::vector<Moments> all_sums(const Config& c,const Law& law){
    std::vector<Moments> sums(c.N+c.ess_max+1);
    for(int k=1;k<int(sums.size());++k)sums[k]=sum_moments(c,law,k);
    return sums;
}
Losses estimate_pair(const Config& c,int model,Prior pi,Prior base,double reference,const std::vector<Moments>& sums){
    const int length=c.N+c.ess_max;
    std::vector<Losses> target_u(length+1),base_u(length+1);
    for(int k=1;k<=length;++k){
        target_u[k]=expected_losses(c,model,pi,k,sums[k],reference);
        base_u[k]=expected_losses(c,model,base,k,sums[k],reference);
    }
    std::vector<double> rh(2*c.ess_max+1),wf(rh.size());
    for(int m=-c.ess_max;m<=c.ess_max;++m){
        const int baseline_size=c.N+m; // RH: m = baseline_size - N.
        const int target_size=c.N-m;   // WF: m = N - target_size.
        // Example: N=20, target_size=15 => WF ESS=+5, not -5.
        // The target-side sample-size change is target_size-N=-m;
        // it is not the ESS reported by this program.
        rh[m+c.ess_max]=std::abs(target_u[c.N][0]-base_u[baseline_size][0]);
        wf[m+c.ess_max]=std::abs(target_u[target_size][1]-base_u[c.N][1]);
    }
    return {double(minimum(rh,c.ess_max)),double(minimum(wf,c.ess_max))};
}
Curves simulate(const Config& c,int model,const std::vector<Data>& data){
    Curves curves;for(auto& v:curves)v.resize(c.grid);
    const int repetitions=c.engine=="exact"?1:c.ess_reps;
    const Prior base=baseline(c,model);
    // Baseline posterior and empirical Y laws do not depend on target hyperparameters.
    // Cache their sampled sufficient-statistic moments once, pairing the entire grid.
    using SumBank=std::vector<std::vector<Moments>>;
    SumBank baseline_bank(std::size_t(c.obs_reps)*repetitions),resample_bank(baseline_bank.size());
    std::vector<Law> gaussian_standard(repetitions);
    std::cout<<"\n"<<model_names[model]<<": preparing shared sampling moments...\n"<<std::flush;
    for(int o=0;o<c.obs_reps;++o)for(int e=0;e<repetitions;++e){
        const auto id=std::size_t(o)*repetitions+e;const auto& d=data[o];
        const Prior qb=posterior(base,c.N,d.sum);
        if(c.engine=="exact"){
            baseline_bank[id]=all_sums(c,predictive(c,model,qb));
            resample_bank[id]=all_sums(c,Law{d.mean,d.variance,0});
        }else{
            if(c.engine=="conditional")baseline_bank[id]=all_sums(c,sampled_parameter_law(c,model,qb,sampling_seed(c,model,BASELINE_POSTERIOR,o,e)));
            else baseline_bank[id]=sampled_sums(c,model,BASELINE_POSTERIOR,d,qb,sampling_seed(c,model,BASELINE_POSTERIOR,o,e));
            resample_bank[id]=sampled_sums(c,model,RESAMPLING,d,qb,sampling_seed(c,model,RESAMPLING,o,e));
        }
    }
    // Target-prior sampling is independent of X. Use common draws across observed datasets.
    // Gaussian location/scale reparameterization avoids re-drawing normals across the grid.
    if(model==GAUSSIAN&&c.engine=="conditional")for(int e=0;e<repetitions;++e)
        gaussian_standard[e]=sampled_parameter_law(c,model,Prior{0,c.gaussian_model_variance},sampling_seed(c,model,TARGET_PRIOR,0,e));
    const std::string label=model_names[model]+" / RH + WF";
    std::cout<<"\n"<<label<<" method progression:\n\n"<<std::flush;
    const auto start=Clock::now();std::atomic<int> next{0};std::atomic<bool> failed{false};
    std::mutex lock;std::exception_ptr error;int completed=0,checkpoint=1;
    const int checkpoints=std::min(c.grid,c.progress_messages),jobs=std::min(c.grid,c.jobs);
    auto worker=[&](){try{while(!failed){
        int g=next.fetch_add(1);if(g>=c.grid)break;
        Prior pi=target(c,model,x_at(c,model,g));
        std::array<double,CURVES> totals{};
        // Calculate prior-sampling ESS once per replicate: it never depends on observed X.
        const double prior_reference=parameter_moments(c,model,pi).mean;
        for(int e=0;e<repetitions;++e){
            std::vector<Moments> sums;
            if(c.engine=="exact")sums=all_sums(c,predictive(c,model,pi));
            else if(c.engine=="conditional"){
                Law law;
                if(model==GAUSSIAN){const auto& z=gaussian_standard[e];auto prior=parameter_moments(c,model,pi);
                    law={prior.mean+std::sqrt(prior.variance)*z.mean,c.gaussian_model_variance,prior.variance*z.between};}
                else law=sampled_parameter_law(c,model,pi,sampling_seed(c,model,TARGET_PRIOR,0,e));
                sums=all_sums(c,law);
            }else sums=sampled_sums(c,model,TARGET_PRIOR,data[0],pi,sampling_seed(c,model,TARGET_PRIOR,0,e));
            // Target-prior predictive audit:
            // one latent draw per e is held fixed in sums; the loss reference is the target prior mean.
            // WF compares target at N-m with baseline at N, using squared posterior-mean
            // error only, and minimizes here BEFORE averaging ESS across replicates.
            auto ess=estimate_pair(c,model,pi,base,prior_reference,sums);
            for(int method=0;method<METHODS;++method)totals[method*SCHEMES+TARGET_PRIOR]+=ess[method]/repetitions;
        }
        for(int o=0;o<c.obs_reps;++o){
            // Loss reference is E_b[theta | observed X_N], not a simulated-Y posterior mean.
            auto qb=posterior(base,c.N,data[o].sum);const double reference=qb.a/qb.b;
            for(int e=0;e<repetitions;++e){
                auto id=std::size_t(o)*repetitions+e;
                for(int scheme:{BASELINE_POSTERIOR,RESAMPLING}){
                    const auto& sums=scheme==BASELINE_POSTERIOR?baseline_bank[id]:resample_bank[id];
                    auto ess=estimate_pair(c,model,pi,base,reference,sums);
                    for(int method=0;method<METHODS;++method)totals[method*SCHEMES+scheme]+=ess[method]/(double(repetitions)*c.obs_reps);
                }

            }
        }
        for(int curve=0;curve<CURVES;++curve)curves[curve][g]=totals[curve];
        std::lock_guard<std::mutex> guard(lock);++completed;
        while(checkpoint<checkpoints&&completed>=(c.grid*checkpoint+checkpoints-1)/checkpoints){
            double elapsed=std::chrono::duration<double>(Clock::now()-start).count()/60;
            std::cout<<"Progress ["<<label<<"]: "<<std::lround(100.*checkpoint/checkpoints)
              <<"%, time elapsed: "<<std::fixed<<std::setprecision(2)<<elapsed
              <<" mins, estimated time left: "<<elapsed*(c.grid-completed)/completed<<" mins\n"<<std::flush;
            ++checkpoint;
        }
    }}catch(...){std::lock_guard<std::mutex> guard(lock);if(!error)error=std::current_exception();failed=true;}};
    std::vector<std::thread> threads;
    try{for(int j=0;j<jobs;++j)threads.emplace_back(worker);}catch(...){failed=true;for(auto& t:threads)t.join();throw;}
    for(auto& t:threads)t.join();if(error)std::rethrow_exception(error);
    double elapsed=std::chrono::duration<double>(Clock::now()-start).count()/60;
    std::cout<<"Progress ["<<label<<"]: 100%, time elapsed: "<<std::fixed<<std::setprecision(2)<<elapsed
      <<" mins, estimated time left: 0.00 mins\nTotal time taken: "<<elapsed<<" mins, workers launched: "<<jobs<<"\n"<<std::flush;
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
        struct Glyph{unsigned char ch;bool symbol;bool sub;bool hat=false;bool nested=false;bool superscript=false;};std::vector<Glyph> glyphs;
        const std::string theta_star=R"(\theta^\star)",theta_pi=R"(\theta_{\pi})",theta_b=R"(\widehat{\theta}_{b})";
        for(size_t i=0;i<text.size();){
            if(text.compare(i,theta_star.size(),theta_star)==0){
                glyphs.push_back({'q',true,false});
                glyphs.push_back({'*',false,false,false,false,true});i+=theta_star.size();
            }
            else if(text.compare(i,theta_pi.size(),theta_pi)==0){
                glyphs.push_back({'q',true,false});glyphs.push_back({'p',true,true});
                i+=theta_pi.size();
            }
            else if(text.compare(i,theta_b.size(),theta_b)==0){
                glyphs.push_back({'q',true,false,true});glyphs.push_back({'b',false,true});i+=theta_b.size();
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
            return u*(g.nested?.49:(g.sub||g.superscript)?.7:1);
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
            while(j<glyphs.size()&&glyphs[j].symbol==glyphs[i].symbol&&glyphs[j].sub==glyphs[i].sub&&glyphs[j].hat==glyphs[i].hat&&glyphs[j].nested==glyphs[i].nested&&glyphs[j].superscript==glyphs[i].superscript){
                run_width+=advance(glyphs[j])*size;++j;
            }
            const bool sub=glyphs[i].sub;
            s_<<"BT 0 Tc 0 Tw 100 Tz /"<<(glyphs[i].symbol?"F2":"F1")<<' '<<size*(glyphs[i].nested?.49:(sub||glyphs[i].superscript)?.7:1)<<" Tf 1 0 0 1 "<<offset<<' '<<(glyphs[i].superscript?size*.45:glyphs[i].nested?-size*.35:sub?-size*.2:0)<<" Tm (";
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
void plot(const Config& c,const Figure& curves){
    const double width=1500,height=650,left=85,top=30,panel_width=410,panel_height=390,gap=85;
    const std::array<std::string,2> colors={"#0072B2","#D55E00"};
    const std::array<std::string,SCHEMES> dashes={"","9 5","2 4"};
    const std::array<std::string,3> xlabels={"Prior mean μ₀","Prior shape α₀","Prior shape a₀"};
    const std::array<std::string,SCHEMES> schemes={R"(target prior predictive; \theta^\star = \theta_{\pi})",
        R"(baseline posterior predictive; \theta^\star = \widehat{\theta}_{b})",
        R"(resampling; \theta^\star = \widehat{\theta}_{b})"};
    PdfCanvas pdf;pdf.begin(width,height);pdf.rect(0,0,width,height,"white");
    for(int model=0;model<MODELS;++model){
        const double x0=left+model*(panel_width+gap),limit=c.ess_max+1;
        auto px=[&](double x){return x0+(x-c.xmin[model])/(c.xmax[model]-c.xmin[model])*panel_width;};
        auto py=[&](double y){return top+(limit-y)/(2*limit)*panel_height;};
        pdf.line(x0,top,x0,top+panel_height,"black",1.1,"");
        pdf.line(x0,top+panel_height,x0+panel_width,top+panel_height,"black",1.1,"");
        for(int t=0;t<=4;++t){
            const double y=-limit+2*limit*t/4;
            pdf.line(x0-4,py(y),x0,py(y),"black",1,"");pdf.text(x0-10,py(y)+5,number(y),16,"end",false);
        }
        // No-conflict beta shape: a0/(a0+b0)=true_p.
        const double true_a0=no_conflict_at(c,BERNOULLI);
        std::vector<double> xticks;
        if(model==POISSON)xticks={1,10,20,30,40};
        else if(model==BERNOULLI)xticks={c.xmin[model],1,true_a0,5,7,c.xmax[model]};
        else for(int t=0;t<=4;++t)xticks.push_back(c.xmin[model]+(c.xmax[model]-c.xmin[model])*t/4);
        std::sort(xticks.begin(),xticks.end());
        xticks.erase(std::unique(xticks.begin(),xticks.end()),xticks.end());
        for(double x:xticks){
            if(!std::isfinite(x)||x<c.xmin[model]||x>c.xmax[model])continue;
            pdf.line(px(x),top+panel_height,px(x),top+panel_height+4,"black",1,"");
            // Round only the true-a0 tick label; preserve the exact no-conflict coordinate.
            const std::string tick_label=model==BERNOULLI&&x==true_a0?
                number(std::round(true_a0)):number(x);
            pdf.text(px(x),top+panel_height+28,tick_label,16,"middle",false);
        }
        for(int method=0;method<METHODS;++method)for(int scheme=0;scheme<SCHEMES;++scheme){
            std::ostringstream path;path<<std::setprecision(12);
            for(int g=0;g<c.grid;++g)path<<(g?'L':'M')<<' '<<px(x_at(c,model,g))<<' '<<py(curves[model][method*SCHEMES+scheme][g])<<' ';
            pdf.path(path.str(),colors[method],2.2,dashes[scheme]);
        }
        // Regular-weight nominal ESS label and thin dashed reference; Beta uses a0+b0-2.
        const double nominal_left=model==GAUSSIAN?c.gaussian_model_variance/c.gaussian_prior_variance:
            model==POISSON?c.poisson_prior_rate:c.xmin[model]+c.bernoulli_prior_b-2;
        const double nominal_right=model==BERNOULLI?c.xmax[model]+c.bernoulli_prior_b-2:nominal_left;
        // Clip the nominal reference segment to the plotting range.
        if(model==BERNOULLI){
            const double lo=std::max(c.xmin[model],-limit-c.bernoulli_prior_b+2);
            const double hi=std::min(c.xmax[model],limit-c.bernoulli_prior_b+2);
            if(lo<=hi){
                const double x1=px(hi),y1=py(hi+c.bernoulli_prior_b-2);
                pdf.line(px(lo),py(lo+c.bernoulli_prior_b-2),x1,y1,"black",1.2,"8 5");
                const double angle=std::atan((panel_height/(2*limit))/(panel_width/(c.xmax[model]-c.xmin[model])));
                pdf.text(x1-8*std::cos(angle)-8*std::sin(angle),
                    y1+8*std::sin(angle)-8*std::cos(angle),"Nominal ESS",16,"end",false,angle);
            }
        }else if(nominal_left>=-limit&&nominal_right<=limit){
            pdf.line(x0,py(nominal_left),x0+panel_width,py(nominal_right),"black",1.2,"8 5");
            pdf.text(x0+panel_width-8,py(nominal_right)-8,"Nominal ESS",16,"end",false);
        }
        // Prior mean equals the true data-generating parameter at these x values.
        const double conflict_free=no_conflict_at(c,model);
        if(conflict_free>=c.xmin[model]&&conflict_free<=c.xmax[model])
            pdf.dotted_line(px(conflict_free),top,px(conflict_free),top+panel_height,2.6);
        pdf.text(x0+panel_width/2,top+panel_height+65,xlabels[model],22,"middle",false);
        if(model==0)pdf.text(25,top+panel_height/2,"Mean estimated ESS",22,"middle",true);
    }
    // Two columns: Reimherr left, Wiesenfarth right; three sampling rows each.
    for(int method=0;method<METHODS;++method)for(int scheme=0;scheme<SCHEMES;++scheme){
        const double x=120+method*700,y=535+scheme*34;
        pdf.line(x,y-4,x+55,y-4,colors[method],2.2,dashes[scheme]);
        pdf.text(x+70,y,method_names[method]+": "+schemes[scheme],17,"start",false);
    }
    fs::create_directories(c.output_dir);pdf.save(c.output_dir/c.pdf_name);
}
int main(int argc,char** argv){
    try{
        const Config c=parse(argc,argv);const auto start=Clock::now();
        const std::string separator="===============================================";
        std::cout<<separator<<"\nSufficiency: Reimherr / Wiesenfarth comparison\n"<<separator
          <<"\nData: Gaussian N("<<c.gaussian_true_mean<<","<<c.gaussian_data_sd*c.gaussian_data_sd<<"); Poisson("
          <<c.poisson_true_rate<<"); Bernoulli("<<c.bernoulli_true_p<<")"
          <<"\nTarget priors: N(mu0,"<<c.gaussian_prior_variance<<"); Gamma(alpha0,"<<c.poisson_prior_rate
          <<") shape/rate; Beta(a0,"<<c.bernoulli_prior_b<<")"
          <<"\nBaselines: "<<c.baseline[0]<<" / "<<c.baseline[1]<<" / "<<c.baseline[2]
          <<"\nEngine: "<<c.engine<<"; predictive coupling: "<<c.predictive_mode
          <<"\nSample size: N = "<<c.N<<"\nPrior grid: "<<c.grid<<" points per model"
          <<"\nObserved datasets: "<<c.obs_reps<<"\nESS search: ["<<-c.ess_max<<", "<<c.ess_max<<"]"
          <<"\nTotal workers used: up to "<<c.jobs
          <<"\nSaved file(s) location: "<<fs::absolute(c.output_dir).lexically_normal().string()<<'\n';
        if(c.engine=="exact")std::cout<<"Y losses integrated exactly; ess-reps/samp-reps are not used.\n";
        else {
            std::cout<<"ESS replicates: "<<c.ess_reps<<"; samp_reps: "<<c.samp_reps<<'\n';
            if(c.predictive_mode=="shared")std::cout<<"One latent parameter per ESS replicate, shared across all sampling replicates.\n";
            if(c.engine=="conditional"&&c.predictive_mode=="shared")
                std::cout<<"Predictive Y moments integrated conditional on that latent; samp_reps controls bootstrap datasets.\n";
        }
        std::cout<<separator<<'\n'<<std::flush;
        Figure figure;
        for(int model=0;model<MODELS;++model){
            auto data=observations(c,model);
            std::cout<<"\n"<<model_names[model]<<": grid ["<<c.xmin[model]<<", "<<c.xmax[model]
              <<"], first observed mean="<<data[0].mean
              <<"; true-parameter no-conflict x="<<no_conflict_at(c,model)<<"\n"<<std::flush;
            figure[model]=simulate(c,model,data);
        }
        plot(c,figure);
        std::cout<<separator<<"\nTotal time elapsed: "<<std::fixed<<std::setprecision(2)
          <<std::chrono::duration<double>(Clock::now()-start).count()/60<<" mins\nFile saved to: "
          <<fs::absolute(c.output_dir/c.pdf_name).lexically_normal().string()<<"\nExecution complete\n"<<std::flush;
        return 0;
    }catch(const std::exception& e){std::cerr<<"Error: "<<e.what()<<'\n';return 1;}
}
