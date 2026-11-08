/*
Bernoulli_methods_compare.cpp -- self-contained C++17 five-method comparison.
Plot renderer/style adapted from Bernoulli_CP_compare.cpp (that file is unchanged).
Data Bernoulli(true_p), model Bernoulli(p), target Beta(a0,line_b0), baseline
Beta(base_a,base_b). Defaults reproduce the supplied CP file: uniform baseline,
N=20, 10 observed datasets, 10 ESS replicates, a0 in [1,8], b0=7, 51 points.

Clarke: exhaust all attainable success counts in multisets of the observed data;
minimize KL(target PRIOR || baseline posterior), first over counts then sample size.
For binary data, counts exactly enumerate all distinct likelihoods; no random search.
Morita: curvature at the target-prior mean; Monte Carlo mean baseline curvature.
Reimherr: mean posterior variance + squared mean error, reference observed baseline
posterior mean. Minimize loss difference AFTER averaging conditional datasets.
Lin: KL(observed baseline posterior || target posterior on nested Y^(N-m)).
Jones: nested positive path from one target-observed-posterior p*, independent
negative path from one baseline-observed-posterior p*. Positive branch wins a
branch-minimum tie, as specified. W2 uses genuine logit random-walk MH chains.
All within-branch ties use middle rank or average of two middle candidates.

Morita samples at the target prior mean; Reimherr resamples X; Lin samples at
the observed baseline posterior mean.
Clarke is deterministic conditional on X and its values are repeated, not resampled.
There is one line-plot panel with these method-specific simulation laws.
Common observed data and derived random streams pair hyperparameter comparisons.
Finite Monte Carlo/MCMC estimates have sampling error; no quadrature is used.
Build: c++ -std=c++17 -O3 -pthread Bernoulli_methods_compare.cpp -o Bernoulli_methods_compare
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
#include <map>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;
constexpr double NA=std::numeric_limits<double>::quiet_NaN();
constexpr int NM=5,NS=1;
constexpr const char* PREFIX="Bernoulli_methods_compare";
const std::array<const char*,NM> names={"Clarke","Morita","Reimherr","Lin","Jones"};
struct Config {
 int N=20,ess_max=19,grid=51,obs_reps=10,ess_reps=10,samp_reps=10000;
 int L=100,burn_in=100,n_jobs=0,progress_messages=10;
 double a_min=1,a_max=8,line_b0=7,base_a=1,base_b=1,true_p=.3;
 uint64_t data_seed=20261015,sampling_seed=20261031;
 std::string mode="simulate";
 fs::path output_dir="output_dir",results_file;
 double a_at(int g)const{return a_min+(a_max-a_min)*g/(grid-1);}
 double nominal(double a)const{return a+line_b0-base_a-base_b;}
};
struct Beta{double a,b;};
struct Data{std::vector<int> x;int sum=0;};
struct Minimum{double ess=NA,loss=NA;};
using Curve=std::map<int,double>;
using Row=std::array<Minimum,NM>;
struct Results{std::array<std::vector<Row>,NS> values;uint64_t accepted=0,proposed=0;};
uint64_t mix(uint64_t x){x+=0x9e3779b97f4a7c15ULL;x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;x=(x^(x>>27))*0x94d049bb133111ebULL;return x^(x>>31);}
uint64_t seed(const Config& c,int o,int e,int stream){return mix(c.sampling_seed^mix(uint64_t(o)+1)^mix((uint64_t(e)+1)<<20)^mix(uint64_t(stream)+100));}
size_t index_of(const Config& c,int g,int o,int e){return (size_t(g)*c.obs_reps+o)*c.ess_reps+e;}
bool proper(Beta p){return p.a>0&&p.b>0&&std::isfinite(p.a)&&std::isfinite(p.b);}
Beta baseline(const Config& c,int k,int sum){return {c.base_a+sum,c.base_b+k-sum};}
Beta target(const Config& c,double a,int k,int sum){return {a+sum,c.line_b0+k-sum};}
double digamma(double x){double r=0;while(x<12){r-=1/x;++x;}double z=1/(x*x);return r+std::log(x)-.5/x-z*(1./12-z*(1./120-z*(1./252-z*(1./240-z/132))));}
double kl(Beta p,Beta q){ // KL(p || q), not reversed
 if(!proper(p)||!proper(q))return NA;
 auto lb=[](Beta d){return std::lgamma(d.a)+std::lgamma(d.b)-std::lgamma(d.a+d.b);};
 double v=lb(q)-lb(p)+(p.a-q.a)*digamma(p.a)+(p.b-q.b)*digamma(p.b)+(q.a+q.b-p.a-p.b)*digamma(p.a+p.b);
 return std::isfinite(v)?std::max(0.,v):NA;
}
Minimum minimum(const Curve& curve){double best=std::numeric_limits<double>::infinity();std::vector<int> tied;
 for(auto [m,d]:curve)if(std::isfinite(d)){if(d<best){best=d;tied.clear();}if(d==best)tied.push_back(m);}
 if(tied.empty())return {};size_t n=tied.size();return {n%2?double(tied[n/2]):.5*(double(tied[n/2-1])+tied[n/2]),best};
}
double beta_draw(Beta p,std::mt19937_64& rng){if(!proper(p))return NA;std::gamma_distribution<double> ga(p.a,1),gb(p.b,1);double a=ga(rng),b=gb(rng);return a/(a+b);}
Minimum clarke(const Config& c,const Data& x,double a){Curve curve;
 for(int m=0;m<=c.ess_max;++m){double best=std::numeric_limits<double>::infinity();
  // All-zero/all-one observed samples permit only their respective pure multiset.
  int lo=x.sum==c.N?m:0,hi=x.sum==0?0:m;
  for(int s=lo;s<=hi;++s){double d=kl({a,c.line_b0},baseline(c,m,s));if(std::isfinite(d))best=std::min(best,d);}
  curve[m]=std::isfinite(best)?best:NA;
 }return minimum(curve);
}
struct Moments{long double mean=0,m2=0;int n=0;void add(double x){++n;long double d=x-mean;mean+=d/n;m2+=d*(x-mean);}long double variance()const{return n?m2/n:0;}};
struct Sampling{std::vector<Moments> sums;std::vector<int> lin;};
Sampling sample(const Config& c,const Data& x,int o,int e,int){
 Sampling out;int K=c.N+c.ess_max;out.sums.resize(K+1);out.lin.assign(K+1,0);
 std::mt19937_64 rng(seed(c,o,e,20)),lr(seed(c,o,e,30));
 Beta qb=baseline(c,c.N,x.sum);const double pl=qb.a/(qb.a+qb.b);
 std::bernoulli_distribution line_draw(pl);std::uniform_int_distribution<int> resample(0,c.N-1);
 for(int r=0;r<c.samp_reps;++r){int sum=0;out.sums[0].add(0);for(int k=1;k<=K;++k){sum+=x.x[resample(rng)];out.sums[k].add(sum);}}
 for(int k=1;k<=K;++k)out.lin[k]=out.lin[k-1]+int(line_draw(lr));
 return out;
}
double mean_mse(Beta prior,int k,const Moments& s,double reference){
 if(!proper(prior)||s.n<1)return NA;
 const long double t=prior.a+prior.b+k,es=s.mean,es2=s.variance()+es*es,bias=prior.a+es-reference*t;
 return double((s.variance()+bias*bias)/(t*t)+(prior.a*(prior.b+k)+es*(prior.b+k-prior.a)-es2)/(t*t*(t+1)));
}
std::array<Minimum,3> other_methods(const Config& c,const Data& x,double a,const Sampling& sample,int o,int e){
 const Beta prior{a,c.line_b0},bp{c.base_a,c.base_b},qb=baseline(c,c.N,x.sum);
 double p=a/(a+c.line_b0),q=1-p,reference=qb.a/(qb.a+qb.b);
 double d0=(a-1)/(p*p)+(c.line_b0-1)/(q*q);Curve morita,rh,lin;
 // Curvature is affine in the success count. At each observation position,
 // Binomial(samp_reps,p) exactly simulates the total successes across the inner
 // datasets. Nested cumulative totals preserve their joint prefix distribution.
 // This is a Monte Carlo sample sum, not substitution of its expectation.
 std::mt19937_64 mr(seed(c,o,e,60));std::binomial_distribution<int> batch(c.samp_reps,p);
 uint64_t total_successes=0;
 for(int m=0;m<=c.ess_max;++m){if(m)total_successes+=batch(mr);
  const double es=double(total_successes)/c.samp_reps;
  const double dm=(bp.a+es-1)/(p*p)+(bp.b+m-es-1)/(q*q);
  morita[m]=std::abs(d0-dm);
 }
 const double u=mean_mse(prior,c.N,sample.sums[c.N],reference);
 for(int m=-c.ess_max;m<=c.ess_max;++m){rh[m]=std::abs(u-mean_mse(bp,c.N+m,sample.sums[c.N+m],reference));lin[m]=kl(qb,target(c,a,c.N-m,sample.lin[c.N-m]));}
 return {minimum(morita),minimum(rh),minimum(lin)};
}

namespace cp_mcmc {
struct Draws {
    std::vector<double> sorted;
    std::uint64_t accepted=0,proposed=0;
};
// Symmetric random-walk Metropolis on an unconstrained coordinate. log_target
// must include the transformation Jacobian. Rejected states are retained, too.
// No adaptation or thinning; burn-in and retained draws are counted separately.
template<class LogTarget,class Transform>
Draws sample(int L,int burn_in,double initial,double proposal_sd,std::uint64_t seed,
             LogTarget log_target,Transform transform) {
    Draws out;
    if(L<1||burn_in<0||!std::isfinite(initial)||!(proposal_sd>0)||!std::isfinite(proposal_sd))return out;
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> jump(0,proposal_sd);
    std::uniform_real_distribution<double> uniform(0,1);
    double state=initial,logp=log_target(state);
    if(!std::isfinite(logp))return out;
    out.sorted.reserve(L);
    const std::int64_t iterations=std::int64_t(burn_in)+L;
    for(std::int64_t i=0;i<iterations;++i){
        const double proposal=state+jump(rng),logq=log_target(proposal);
        const double logu=std::log(uniform(rng));
        ++out.proposed;
        if(std::isfinite(logq)&&logu<std::min(0.,logq-logp)){
            state=proposal;logp=logq;++out.accepted;
        }
        if(i>=burn_in){
            const double value=transform(state);
            if(!std::isfinite(value)){out.sorted.clear();return out;}
            out.sorted.push_back(value);
        }
    }
    std::sort(out.sorted.begin(),out.sorted.end());
    return out;
}
// Exact W2 between the two equal-size empirical distributions. Their posterior
// W2 is estimated because the inputs are finite, correlated MCMC samples.
inline double wasserstein(const Draws& p,const Draws& q){
    if(p.sorted.empty()||p.sorted.size()!=q.sorted.size())return std::numeric_limits<double>::quiet_NaN();
    long double total=0;
    for(std::size_t i=0;i<p.sorted.size();++i){
        const long double delta=static_cast<long double>(p.sorted[i])-q.sorted[i];total+=delta*delta;
    }
    return static_cast<double>(std::sqrt(total/p.sorted.size()));
}
inline double softplus(double z){return std::max(0.,z)+std::log1p(std::exp(-std::abs(z)));}
}

cp_mcmc::Draws posterior_chain(const Config& c,Beta d,uint64_t s){if(!proper(d))return {};
 return cp_mcmc::sample(c.L,c.burn_in,std::log(d.a)-std::log(d.b),2.4*std::sqrt(1/d.a+1/d.b),s,
 [=](double z){return -d.a*cp_mcmc::softplus(-z)-d.b*cp_mcmc::softplus(z);},
 [](double z){return z>=0?1/(1+std::exp(-z)):std::exp(z)/(1+std::exp(z));});
}
Minimum jones(const Config& c,const Data& x,int g,int o,int e,uint64_t& accepted,uint64_t& proposed){
 const double a=c.a_at(g);Beta qb=baseline(c,c.N,x.sum),qp=target(c,a,c.N,x.sum);
 std::mt19937_64 pr(seed(c,o,e,40)),br(seed(c,o,e,41));
 double p=beta_draw(qp,pr),b=beta_draw(qb,br);if(!std::isfinite(p)||!std::isfinite(b))return {};
 std::bernoulli_distribution pd(p),bd(b);int sp=0,sb=0;
 auto chain=[&](Beta d,int stream){auto v=posterior_chain(c,d,seed(c,o,e,stream));accepted+=v.accepted;proposed+=v.proposed;return v;};
 const auto P=chain(qp,50),B=chain(qb,51);Curve positive,negative;
 positive[0]=negative[0]=cp_mcmc::wasserstein(P,B);
 for(int m=1;m<=c.ess_max;++m){sp+=pd(pr);sb+=bd(br);
  positive[m]=cp_mcmc::wasserstein(P,chain(baseline(c,c.N+m,x.sum+sp),100+2*m));
  negative[m]=cp_mcmc::wasserstein(B,chain(target(c,a,c.N+m,x.sum+sb),101+2*m));
 }
 const auto plus=minimum(positive),minus=minimum(negative);
 if(std::isfinite(plus.loss)&&(!std::isfinite(minus.loss)||plus.loss<=minus.loss))return plus;
 if(std::isfinite(minus.loss))return {-minus.ess,minus.loss};return {};
}
std::vector<int> selected_schemes(const Config&){return {0};}
std::vector<Data> observations(const Config& c){std::vector<Data> out(c.obs_reps);
 for(int o=0;o<c.obs_reps;++o){std::mt19937_64 rng(mix(c.data_seed^mix(uint64_t(o)+1)));std::bernoulli_distribution d(c.true_p);out[o].x.resize(c.N);for(int& x:out[o].x){x=d(rng);out[o].sum+=x;}}return out;
}
std::string fmt_time(double sec){std::ostringstream out;out<<std::fixed<<std::setprecision(1);if(sec<60)out<<sec<<" s";else out<<sec/60<<" min";return out.str();}
unsigned workers(const Config& c,int tasks){unsigned w=0;if(c.n_jobs>0)w=c.n_jobs;else if(const char* s=std::getenv("SLURM_CPUS_PER_TASK"))w=std::max(1,std::atoi(s));else{w=std::thread::hardware_concurrency();w=w>1?w-1:1;}return std::min<unsigned>(std::max(1u,w),tasks);}
Results simulate(const Config& c,const std::vector<Data>& data){
 Results out;size_t size=size_t(c.grid)*c.obs_reps*c.ess_reps;for(auto& v:out.values)v.resize(size);
 int tasks=c.obs_reps*c.ess_reps,done=0,checkpoint=1;auto start=Clock::now();unsigned count=workers(c,tasks);
 std::cout<<"Simulation: "<<tasks<<" observation/ESS tasks, "<<count<<" workers, "<<c.grid<<" prior points\n"<<std::flush;
 std::atomic<int> next{0};std::atomic<bool> failed{false};std::mutex mutex;std::exception_ptr error;
 // Clarke is deterministic given observed support. Compute once per dataset/grid.
 std::vector<Minimum> ck(size_t(c.obs_reps)*c.grid);for(int o=0;o<c.obs_reps;++o)for(int g=0;g<c.grid;++g)ck[size_t(o)*c.grid+g]=clarke(c,data[o],c.a_at(g));
 auto worker=[&](){try{while(!failed){int task=next.fetch_add(1);if(task>=tasks)break;int o=task/c.ess_reps,e=task%c.ess_reps;
  std::array<Sampling,NS> samples;for(int s:selected_schemes(c))samples[s]=sample(c,data[o],o,e,s);
  uint64_t accepted=0,proposed=0;
  for(int g=0;g<c.grid;++g){auto j=jones(c,data[o],g,o,e,accepted,proposed);
   for(int s:selected_schemes(c)){auto three=other_methods(c,data[o],c.a_at(g),samples[s],o,e);out.values[s][index_of(c,g,o,e)]={ck[size_t(o)*c.grid+g],three[0],three[1],three[2],j};}
  }
  std::lock_guard<std::mutex> lock(mutex);out.accepted+=accepted;out.proposed+=proposed;++done;
  while(checkpoint<=c.progress_messages&&int64_t(done)*c.progress_messages>=int64_t(checkpoint)*tasks){double sec=std::chrono::duration<double>(Clock::now()-start).count();std::cout<<"Progress "<<100.*checkpoint/c.progress_messages<<"%; elapsed "<<fmt_time(sec)<<"; estimated remaining "<<fmt_time(sec*(tasks-done)/done)<<'\n'<<std::flush;++checkpoint;}
 }}catch(...){failed=true;std::lock_guard<std::mutex> lock(mutex);if(!error)error=std::current_exception();}};
 std::vector<std::thread> threads;try{for(unsigned j=0;j<count;++j)threads.emplace_back(worker);}catch(...){failed=true;for(auto& t:threads)t.join();throw;}
 for(auto& t:threads)t.join();if(error)std::rethrow_exception(error);
 std::cout<<"Simulation finished in "<<fmt_time(std::chrono::duration<double>(Clock::now()-start).count())<<"; MH acceptance "<<(out.proposed?100.*out.accepted/out.proposed:0)<<"% (including burn-in)\n";
 return out;
}
using Means=std::array<std::array<std::vector<double>,NM>,NS>;
Means average(const Config& c,const Results& results){
 Means out;
 for(int method=0;method<NM;++method){
  out[0][method].assign(c.grid,NA);size_t valid=0;
  for(int g=0;g<c.grid;++g){
   long double sum=0;int n=0;
   for(int o=0;o<c.obs_reps;++o)for(int e=0;e<c.ess_reps;++e){
    double v=results.values[0][index_of(c,g,o,e)][method].ess;
    if(std::isfinite(v)){sum+=v;++n;}
   }
   if(n)out[0][method][g]=double(sum/n);
   valid+=n;
  }
  std::cout<<names[method]<<": valid="<<valid<<", NA="<<size_t(c.grid)*c.obs_reps*c.ess_reps-valid<<'\n';
 }
 return out;
}

int integer(const std::string& s){size_t n=0;int v=std::stoi(s,&n);if(n!=s.size())throw std::runtime_error("Invalid integer: "+s);return v;}
double real(const std::string& s){size_t n=0;double v=std::stod(s,&n);if(n!=s.size()||!std::isfinite(v))throw std::runtime_error("Invalid real: "+s);return v;}
uint64_t unsigned_number(const std::string& s){if(s.empty()||s[0]=='-')throw std::runtime_error("Seed must be unsigned");size_t n=0;auto v=std::stoull(s,&n);if(n!=s.size())throw std::runtime_error("Invalid seed");return v;}
void setting(Config& c,std::string k,const std::string& v){std::replace(k.begin(),k.end(),'-','_');
 if(k=="N"||k=="n")c.N=integer(v);else if(k=="ess_max")c.ess_max=integer(v);
 else if(k=="grid"||k=="line_grid")c.grid=integer(v);else if(k=="obs_reps")c.obs_reps=integer(v);else if(k=="ess_reps")c.ess_reps=integer(v);
 else if(k=="samp_reps"||k=="sampling_reps")c.samp_reps=integer(v);else if(k=="L"||k=="l")c.L=integer(v);else if(k=="burn_in")c.burn_in=integer(v);
 else if(k=="n_jobs")c.n_jobs=integer(v);else if(k=="progress_messages")c.progress_messages=integer(v);
 else if(k=="a_min")c.a_min=real(v);else if(k=="a_max")c.a_max=real(v);else if(k=="line_b0")c.line_b0=real(v);
 else if(k=="base_a")c.base_a=real(v);else if(k=="base_b")c.base_b=real(v);else if(k=="true_p")c.true_p=real(v);
 else if(k=="data_seed")c.data_seed=unsigned_number(v);else if(k=="sampling_seed")c.sampling_seed=unsigned_number(v);
 else if(k=="mode")c.mode=v;else if(k=="output_dir")c.output_dir=v;else if(k=="results")c.results_file=v;
 else throw std::runtime_error("Unknown setting: "+k);
}
void validate(const Config& c){
 if(c.N<2||c.N>1000000||c.ess_max<0||c.ess_max>=c.N||c.grid<2||c.obs_reps<1||c.ess_reps<1||c.samp_reps<1||c.L<2||c.burn_in<0||c.n_jobs<0||c.progress_messages<1)throw std::runtime_error("Invalid counts: require N>=2, 0<=ess-max<N, grid>=2, positive replicates, L>=2, burn-in>=0");
 if(!(c.a_min>0&&c.a_max>c.a_min&&c.line_b0>0&&c.base_a>0&&c.base_b>0&&c.true_p>=0&&c.true_p<=1))throw std::runtime_error("Invalid Beta shapes, prior range or Bernoulli probability");
 if(c.mode!="simulate"&&c.mode!="plot")throw std::runtime_error("Mode must be simulate or plot");
 if(double(c.obs_reps)*c.ess_reps>std::numeric_limits<int>::max())throw std::runtime_error("Too many observation/ESS tasks");
 long double entries=static_cast<long double>(c.grid)*c.obs_reps*c.ess_reps;
 if(entries>static_cast<long double>(std::numeric_limits<size_t>::max()/sizeof(Row)))throw std::runtime_error("Result allocation overflow");
}
void usage(){std::cout<<"Bernoulli five-method ESS line plot (Clarke, Morita, Reimherr, Lin, Jones)\n"
 <<"--N 20 --ess-max N-1 --grid 51 (alias --line-grid)\n"
 <<"--a-min 1 --a-max 8 --line-b0 7 --base-a 1 --base-b 1 --true-p 0.3\n"
 <<"--obs-reps 10 --ess-reps 10 --samp-reps 10000 (Morita/Reimherr only)\n"
 <<"--L 100 --burn-in 100 (Jones MH only; finite-chain error remains)\n"
 <<"--n-jobs 0 (Slurm allocation or cores-1) --progress-messages 10\n"
 <<"--data-seed 20261015 --sampling-seed 20261031 --output-dir output_dir\n"
 <<"--mode simulate|plot --results PATH (raw CSV to read in plot mode)\n"
 <<"Plots are saved only. Raw estimates, summary and observed data are saved as CSV.\n";}
Config parse(int argc,char** argv){Config c;bool max_set=false;for(int i=1;i<argc;++i){std::string a=argv[i];if(a=="--help"||a=="-h"){usage();std::exit(0);}a.erase(0,a.find_first_not_of('-'));auto eq=a.find('=');std::string k=a.substr(0,eq),v;
 if(eq!=std::string::npos)v=a.substr(eq+1);else{if(++i==argc)throw std::runtime_error("Missing value for "+k);v=argv[i];}if(k=="ess-max"||k=="ess_max")max_set=true;setting(c,k,v);}
 if(!max_set)c.ess_max=c.N-1;validate(c);return c;}
fs::path named(const Config& c,const std::string& suffix){return c.output_dir/(std::string(PREFIX)+suffix);}
void value(std::ostream& out,double x){if(std::isfinite(x))out<<x;else out<<"NA";}
void metadata(std::ostream& out,const Config& c){out<<"# Bernoulli_methods_compare_v1\n"<<std::setprecision(17);
#define META(x) out<<"# " #x "="<<c.x<<'\n'
 META(N);META(ess_max);META(grid);META(obs_reps);META(ess_reps);META(samp_reps);META(L);META(burn_in);META(a_min);META(a_max);META(line_b0);META(base_a);META(base_b);META(true_p);META(data_seed);META(sampling_seed);
#undef META
}
void save(const Config& c,const Results& R,const Means& means,const std::vector<Data>& data){
 fs::create_directories(c.output_dir);
 std::ofstream raw;raw.exceptions(std::ios::badbit|std::ios::failbit);raw.open(named(c,"_raw.csv"));metadata(raw,c);raw<<"grid_index,a0,obs,ess_rep,method,ess_hat,minimum_loss\n";
 for(int g=0;g<c.grid;++g)for(int o=0;o<c.obs_reps;++o)for(int e=0;e<c.ess_reps;++e)for(int m=0;m<NM;++m){auto v=R.values[0][index_of(c,g,o,e)][m];raw<<g<<','<<c.a_at(g)<<','<<o<<','<<e<<','<<names[m]<<',';value(raw,v.ess);raw<<',';value(raw,v.loss);raw<<'\n';}raw.close();
 std::ofstream summary;summary.exceptions(std::ios::badbit|std::ios::failbit);summary.open(named(c,"_summary.csv"));summary<<"a0,method,mean_ess,valid,NA\n"<<std::setprecision(17);
 for(int g=0;g<c.grid;++g)for(int m=0;m<NM;++m){size_t valid=0;for(int o=0;o<c.obs_reps;++o)for(int e=0;e<c.ess_reps;++e)valid+=std::isfinite(R.values[0][index_of(c,g,o,e)][m].ess);summary<<c.a_at(g)<<','<<names[m]<<',';value(summary,means[0][m][g]);summary<<','<<valid<<','<<size_t(c.obs_reps)*c.ess_reps-valid<<'\n';}summary.close();
 std::ofstream observed;observed.exceptions(std::ios::badbit|std::ios::failbit);observed.open(named(c,"_observations.csv"));observed<<"obs,index,x\n";for(int o=0;o<c.obs_reps;++o)for(int j=0;j<c.N;++j)observed<<o<<','<<j<<','<<data[o].x[j]<<'\n';observed.close();
}
Results load(Config& c){fs::path path=c.results_file.empty()?named(c,"_raw.csv"):c.results_file;std::ifstream in(path);if(!in)throw std::runtime_error("Cannot read "+path.string());
 std::string line;if(!std::getline(in,line)||line!="# Bernoulli_methods_compare_v1")throw std::runtime_error("Unsupported results format");
 while(std::getline(in,line)&&line.rfind("# ",0)==0){auto eq=line.find('=');if(eq==std::string::npos)throw std::runtime_error("Malformed metadata");setting(c,line.substr(2,eq-2),line.substr(eq+1));}
 if(line!="grid_index,a0,obs,ess_rep,method,ess_hat,minimum_loss")throw std::runtime_error("Invalid results header");validate(c);
 Results R;size_t n=size_t(c.grid)*c.obs_reps*c.ess_reps;R.values[0].resize(n);std::vector<std::array<bool,NM>> seen(n);size_t count=0;
 auto parse_value=[](const std::string& s){return s=="NA"?NA:real(s);};
 while(std::getline(in,line)){if(line.empty())continue;std::stringstream ss(line);std::vector<std::string> f;std::string v;while(std::getline(ss,v,','))f.push_back(v);if(f.size()!=7)throw std::runtime_error("Malformed result row");
  int g=integer(f[0]),o=integer(f[2]),e=integer(f[3]),method=-1;for(int m=0;m<NM;++m)if(f[4]==names[m])method=m;
  if(g<0||g>=c.grid||o<0||o>=c.obs_reps||e<0||e>=c.ess_reps||method<0)throw std::runtime_error("Result index out of range");
  if(std::abs(real(f[1])-c.a_at(g))>1e-12*std::max(1.,std::abs(c.a_at(g))))throw std::runtime_error("Prior grid does not match metadata");
  size_t id=index_of(c,g,o,e);if(seen[id][method])throw std::runtime_error("Duplicate result");seen[id][method]=true;++count;
  double ess=parse_value(f[5]),loss=parse_value(f[6]);if(std::isfinite(ess)&&(std::abs(ess)>c.ess_max||(method<2&&ess<0)))throw std::runtime_error("ESS outside search range");R.values[0][id][method]={ess,loss};
 }
 if(count!=n*NM)throw std::runtime_error("Incomplete results file");std::cout<<"Loaded "<<path<<"; using its stored simulation settings\n";return R;
}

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
            if(text.compare(i,2,"α")==0){glyphs.push_back({'a',true,false});i+=2;}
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
            const double u=g.symbol?.631:(g.ch>=32&&g.ch<=126?widths[g.ch-32]/1000.:.556);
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

void plot(const Config& c,const Means& means){
 const double left=85,top=25,pw=620,ph=360,W=735,H=500;
 const double tick=11,lab=13;const std::array<std::string,NM> colors={"#9467bd","#2ca02c","#d62728","#1f77b4","#ff7f0e"};
 double lo=std::min(c.nominal(c.a_min),c.nominal(c.a_max)),hi=std::max(c.nominal(c.a_min),c.nominal(c.a_max));
 for(auto& series:means[0])for(double x:series)if(std::isfinite(x)){lo=std::min(lo,x);hi=std::max(hi,x);}
 double pad=std::max(.5,.06*(hi-lo));lo-=pad;hi+=pad;
 auto X=[&](double a){return left+pw*(a-c.a_min)/(c.a_max-c.a_min);};auto Y=[&](double e){return top+ph*(hi-e)/(hi-lo);};
 PdfCanvas pdf;pdf.begin(W,H);pdf.rect(0,0,W,H,"white");
 for(double t:nice_ticks(lo,hi,6,true)){pdf.line(left-4,Y(t),left,Y(t),"#444444");pdf.text(left-8,Y(t)+tick*.35,tick_label(t),tick,"end");}
 for(double a:nice_ticks(c.a_min,c.a_max,7)){pdf.line(X(a),top+ph,X(a),top+ph+4,"#444444");pdf.text(X(a),top+ph+18,tick_label(a),tick);}
 pdf.clip(left,top,pw,ph);
 if(c.true_p<1){double a=c.true_p*c.line_b0/(1-c.true_p);if(a>=c.a_min&&a<=c.a_max)pdf.line(X(a),top,X(a),top+ph,"black",1,"5,4");}
 // As in the supplied Beta CP figure, nominal ESS varies with a0 (slanted).
 pdf.line(X(c.a_min),Y(c.nominal(c.a_min)),X(c.a_max),Y(c.nominal(c.a_max)),"black",1,"5,4");
 for(int m=0;m<NM;++m){std::vector<std::pair<double,double>> segment;auto flush=[&](){pdf.polyline(segment,colors[m],3.0);segment.clear();};for(int g=0;g<c.grid;++g){double v=means[0][m][g];if(std::isfinite(v))segment.push_back({X(c.a_at(g)),Y(v)});else flush();}flush();}
 pdf.unclip();pdf.line(left,top,left,top+ph,"#374151",1.1);pdf.line(left,top+ph,left+pw,top+ph,"#374151",1.1);
 pdf.text(left+pw/2,top+ph+45,"Prior shape a₀",lab);pdf.text(28,top+ph/2,"Estimated ESS",lab,"middle",true);
 for(int m=0;m<NM;++m){double x=left+m*pw/NM,y=top+ph+82;pdf.polyline({{x,y},{x+25,y}},colors[m],3.0);pdf.text(x+32,y+tick*.35,names[m],tick,"start");}
 fs::create_directories(c.output_dir);pdf.save(named(c,".pdf"));std::cout<<"Saved "<<fs::absolute(named(c,".pdf"))<<'\n';
}
int main(int argc,char** argv){try{
 Config c=parse(argc,argv);auto start=Clock::now();Results R;
 if(c.mode=="plot"){R=load(c);auto means=average(c,R);plot(c,means);}
 else{
  std::cout<<"Bernoulli model; target Beta(a0,"<<c.line_b0<<"); baseline Beta("<<c.base_a<<','<<c.base_b<<")\n"
   <<"N="<<c.N<<", grid="<<c.grid<<", obs_reps="<<c.obs_reps<<", ess_reps="<<c.ess_reps<<", samp_reps="<<c.samp_reps<<" (Morita/Reimherr)\n"
   <<"Data seed="<<c.data_seed<<"; simulation seed="<<c.sampling_seed<<"\n"
   <<"Clarke: exhaustive observed multisets; KL(target prior || baseline posterior)\n"
   <<"Morita: target-prior-mean likelihood; Reimherr: resampling; Lin: baseline-posterior-mean likelihood\n"
   <<"Jones: target/baseline posterior-predictive nested paths, MH L="<<c.L<<", burn-in="<<c.burn_in<<"\n"<<std::flush;
  auto data=observations(c);R=simulate(c,data);auto means=average(c,R);save(c,R,means,data);plot(c,means);
 }
 std::cout<<"Total elapsed: "<<fmt_time(std::chrono::duration<double>(Clock::now()-start).count())<<'\n';return 0;
}catch(const std::exception& e){std::cerr<<"Error: "<<e.what()<<'\n';return 1;}}
