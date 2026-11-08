/* Standalone Gaussian Clarke ESS: known AND unknown variance.
Posterior-HDR KL(q_b^alpha || pi), with only q_b truncated on its own HDR.
The target prior remains Gaussian and untruncated. Exhaustive empirical-support
multisets for sizes 2..ESS_max. Both variance cases share the same fixed data.
Build: c++ -O3 -std=c++17 -pthread Clarke_gaussian_hdr.cpp -o Clarke_gaussian_hdr
Run: ./Clarke_gaussian_hdr --N 20 --data-seed 20260920 --ess-max 8 --save yes
Writes one CSV with variance_case=known/unknown; no plotting dependencies.
*/
#include <algorithm>
#include <atomic>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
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


// Whole-run progress. Call update under the worker mutex when used in parallel.
// Formatting is isolated so diagnostics cannot change table or CSV precision.
class TerminalProgress {
    std::string label;
    std::size_t total, checkpoints, next=1;
    std::ostream& log;
    std::chrono::steady_clock::time_point start=std::chrono::steady_clock::now();
public:
    TerminalProgress(std::string name,std::size_t count,int messages,std::ostream& stream=std::cout)
        :label(std::move(name)),total(count),checkpoints(std::size_t(messages)),log(stream) {
        log<<"\n"<<label<<" progression:\n\n"<<std::flush;
    }
    void update(std::size_t completed) {
        while(next<checkpoints && completed>=std::size_t(std::ceil(static_cast<long double>(total)*next/checkpoints))) {
            const double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()/60;
            std::ostringstream line; line<<std::fixed<<std::setprecision(2);
            line<<"Progress ["<<label<<"]: "<<std::min(99L,std::lround(100.*next/checkpoints))
                <<"%, time elapsed: "<<elapsed<<" mins, estimated time left: "
                <<elapsed*(total-completed)/completed<<" mins\n";
            log<<line.str()<<std::flush; ++next;
        }
    }
    void finish() {
        update(total);
        const double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()/60;
        std::ostringstream line; line<<std::fixed<<std::setprecision(2);
        line<<"Progress ["<<label<<"]: 100%, time elapsed: "<<elapsed
            <<" mins, estimated time left: 0.00 mins\nTotal time taken: "<<elapsed<<" mins\n";
        log<<line.str()<<std::flush;
    }
};

namespace {
constexpr bool TRUNCATED = true;
constexpr double PI = 3.141592653589793238462643383279502884;
constexpr double INF = std::numeric_limits<double>::infinity();
const char* METHOD = TRUNCATED ? "truncated" : "original";

std::vector<double> grid(double lo, double hi, int n) {
    std::vector<double> out(n);
    for (int i=0; i<n; ++i) out[i]=lo+(hi-lo)*i/(n-1);
    return out;
}
struct Config {
    std::string output;
    int N=20;
    int ess_reps=1, obs_reps=10;
    std::uint64_t data_seed=20260920;
    double true_mean=0, true_sd=1;
    bool save = true;
    int progress_messages=10;
    int max_m=8, quadrature=128, jobs=30;
    double sigma=1, alpha=.05;
    std::vector<double> means=grid(-4,4,21);
    std::vector<double> sds=grid(std::sqrt(1./7),std::sqrt(1./2),21);
};
std::vector<double> numbers(std::string text) {
    for (char& c:text) if (c==',' || c==';') c=' ';
    std::istringstream in(text); std::vector<double> out; std::string token;
    while (in>>token) {
        std::size_t used=0; double x=std::stod(token,&used);
        if (used!=token.size() || !std::isfinite(x)) throw std::runtime_error("Invalid number: "+token);
        out.push_back(x);
    }
    return out;
}
int integer(const std::string& s) {
    std::size_t used; int v=std::stoi(s,&used);
    if (used!=s.size()) throw std::runtime_error("Invalid integer: "+s);
    return v;
}
double scalar(const std::string& s) {
    auto v=numbers(s);
    if (v.size()!=1) throw std::runtime_error("Expected one number");
    return v[0];
}
Config parse(int argc,char** argv) {
    Config c;
    c.output="output_dir/Clarke_gaussian_hdr.csv";
    for (int i=1;i<argc;++i) {
        std::string k=argv[i];
        if (k=="--help") {
            std::cout<<"Clarke "<<METHOD<<" KL, known and unknown variance, fixed observed data\n"
                <<"--ess-reps INT      ESS replicates (default 1; deterministic repeats)\n"
                <<"--obs-reps INT      independent observed datasets (default 10)\n"
                <<"--N INT             generated sample size (default 20)\n"
                <<"--data-seed UINT    fixed data seed (default 20260920)\n"
                <<"--true-mean FLOAT   generating Gaussian mean (default 0)\n"
                <<"--true-sd FLOAT     generating Gaussian SD (default 1)\n"
                <<"--output PATH       combined CSV (default output_dir/Clarke_gaussian_hdr.csv)\n"
                <<"--ess_max_clarke INT maximum multiset size (default 8; minimum 2; not constrained by N)\n"
                <<"--prior-means CSV   target means (default 21 points in [-4,4])\n"
                <<"--prior-sds CSV     absolute target SDs (default 21 points sqrt(1/7)..sqrt(1/2))\n"
                <<"--sigma FLOAT       known sampling SD (default 1; unused for unknown variance)\n"
                <<"--alpha FLOAT       HDR excluded mass (default .05; unused for original KL)\n"
                <<"--save yes|no       save CSV (default yes); no prints CSV to terminal\n"
                <<"--quadrature INT    HDR t entropy order (default 128; unused for original KL)\n"
                <<"--jobs INT          parallel grid workers (default 30)\n"
                <<"--progress-messages INT  checkpoints for the whole run (default 10)\n";
            std::exit(0);
        }
        if (++i==argc) throw std::runtime_error("Missing value for "+k);
        std::string v=argv[i];
        if (k=="--N") c.N=integer(v);
        else if (k=="--ess-reps" || k=="--ess_reps") c.ess_reps=integer(v);
        else if (k=="--obs-reps" || k=="--obs_reps") c.obs_reps=integer(v);
        else if (k=="--data-seed") {
            if(v.empty() || v.find_first_not_of("0123456789")!=std::string::npos)
                throw std::runtime_error("data-seed must be an unsigned integer");
            c.data_seed=std::stoull(v);
        }
        else if (k=="--true-mean") c.true_mean=scalar(v);
        else if (k=="--true-sd") c.true_sd=scalar(v);
        else if (k=="--output") c.output=v;
        else if (k=="--ess_max_clarke" || k=="--ess-max-clarke" || k=="--ess-max" || k=="--ess_max" || k=="--ESS_max") c.max_m=integer(v);
        else if (k=="--prior-means") c.means=numbers(v);
        else if (k=="--prior-sds") c.sds=numbers(v);
        else if (k=="--sigma") c.sigma=scalar(v);
        else if (k=="--alpha") c.alpha=scalar(v);
        else if (k=="--quadrature") c.quadrature=integer(v);
        else if (k=="--jobs") c.jobs=integer(v);
        else if (k=="--progress-messages") c.progress_messages=integer(v);
        else if (k=="--save") {
            if(v=="yes") c.save=true;
            else if(v=="no") c.save=false;
            else throw std::runtime_error("--save must be yes or no");
        } else throw std::runtime_error("Unknown option: "+k);
    }
    if(c.output.empty()) throw std::runtime_error("An output path is required");
    if(c.ess_reps<1 || c.obs_reps<1) throw std::runtime_error("Replication counts must be positive");
    if(c.N<1 || !(c.true_sd>0) || !std::isfinite(c.true_sd*c.true_sd))
        throw std::runtime_error("Require N >= 1 and finite positive generating SD");
    if(c.progress_messages<1) throw std::runtime_error("progress-messages must be positive");
    if(c.max_m<2 || c.jobs<1 || c.quadrature<16 || c.quadrature>2048)
        throw std::runtime_error("Require ess-max >= 2, jobs >= 1, quadrature in [16,2048]");
    if(!(c.sigma>0) || !std::isfinite(c.sigma*c.sigma) || !(c.alpha>0 && c.alpha<1))
        throw std::runtime_error("Require finite positive sigma^2 and 0 < alpha < 1");
    if(c.means.empty() || c.sds.empty()) throw std::runtime_error("Empty prior grid");
    for(double s:c.sds) if(!(s>0) || !std::isfinite(s*s) || s*s==0)
        throw std::runtime_error("Prior variances must be finite and positive");
    for(auto* values:{&c.means,&c.sds}) {
        std::sort(values->begin(),values->end());
        if(std::adjacent_find(values->begin(),values->end())!=values->end())
            throw std::runtime_error("Duplicate prior grid coordinate");
    }
    return c;
}

// Identical generator in both programs; called once before either variance case.
// Explicit Box-Muller avoids implementation-dependent std::normal_distribution.
std::vector<double> generate_data(const Config& c, std::mt19937_64& rng) {
    auto uniform=[&]() { return (double(rng() >> 12)+0.5)*0x1p-52; };
    std::vector<double> x;
    x.reserve(c.N);
    while(x.size()<static_cast<std::size_t>(c.N)) {
        const double u=uniform(), v=uniform();
        const double radius=std::sqrt(-2*std::log(u)), angle=2*PI*v;
        for(double z:{radius*std::cos(angle),radius*std::sin(angle)}) {
            if(x.size()==static_cast<std::size_t>(c.N)) break;
            const double value=c.true_mean+c.true_sd*z;
            if(!std::isfinite(value)) throw std::runtime_error("Nonfinite generated observation");
            x.push_back(value);
        }
    }
    return x;
}

// Regularized incomplete beta from a continued fraction (Numerical Recipes form).
double beta_cf(double a, double b, double x) {
    constexpr int max_iter = 300;
    constexpr double eps = 3e-14;
    constexpr double fpmin = 1e-300;
    const double qab = a + b, qap = a + 1.0, qam = a - 1.0;
    double c = 1.0;
    double d = 1.0 - qab * x / qap;
    if (std::abs(d) < fpmin) d = fpmin;
    d = 1.0 / d;
    double h = d;
    for (int m = 1; m <= max_iter; ++m) {
        const int m2 = 2 * m;
        double aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d; if (std::abs(d) < fpmin) d = fpmin;
        c = 1.0 + aa / c; if (std::abs(c) < fpmin) c = fpmin;
        d = 1.0 / d; h *= d * c;
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d; if (std::abs(d) < fpmin) d = fpmin;
        c = 1.0 + aa / c; if (std::abs(c) < fpmin) c = fpmin;
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if (std::abs(del - 1.0) <= eps) break;
    }
    return h;
}

double reg_incomplete_beta(double a, double b, double x) {
    if (x <= 0.0) return 0.0;
    if (x >= 1.0) return 1.0;
    const double bt = std::exp(std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b)
                               + a * std::log(x) + b * std::log1p(-x));
    if (x < (a + 1.0) / (a + b + 2.0)) return bt * beta_cf(a, b, x) / a;
    return 1.0 - bt * beta_cf(b, a, 1.0 - x) / b;
}

double student_cdf(double x, double df) {
    if (x == 0.0) return 0.5;
    const double ib = reg_incomplete_beta(0.5 * df, 0.5, df / (df + x * x));
    return x > 0.0 ? 1.0 - 0.5 * ib : 0.5 * ib;
}

double digamma(double x) {
    double out = 0.0;
    while (x < 8.0) { out -= 1.0 / x; x += 1.0; }
    const double inv = 1.0 / x, inv2 = inv * inv;
    out += std::log(x) - 0.5 * inv - inv2 * (1.0 / 12.0 - inv2 * (1.0 / 120.0
           - inv2 * (1.0 / 252.0 - inv2 * (1.0 / 240.0))));
    return out;
}

double student_logpdf(double x, double df) {
    return std::lgamma(0.5 * (df + 1.0)) - std::lgamma(0.5 * df)
         - 0.5 * std::log(df * PI) - 0.5 * (df + 1.0) * std::log1p(x * x / df);
}

std::pair<std::vector<double>, std::vector<double>> gauss_legendre(int n) {
    std::vector<double> x(n), w(n);
    const int m = (n + 1) / 2;
    for (int i = 0; i < m; ++i) {
        double z = std::cos(PI * (i + 0.75) / (n + 0.5)), z1;
        double pp = 0.0;
        do {
            double p1 = 1.0, p2 = 0.0;
            for (int j = 1; j <= n; ++j) {
                const double p3 = p2; p2 = p1;
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j;
            }
            pp = n * (z * p1 - p2) / (z * z - 1.0);
            z1 = z; z = z1 - p1 / pp;
        } while (std::abs(z - z1) > 1e-15);
        x[i] = -z; x[n - 1 - i] = z;
        w[i] = 2.0 / ((1.0 - z * z) * pp * pp);
        w[n - 1 - i] = w[i];
    }
    return {x, w};
}



double normal_cutoff(double alpha) {
    double lo=0,hi=1;
    while(std::erfc(hi/std::sqrt(2.))>alpha) hi*=2;
    for(int i=0;i<100;++i) {
        double mid=(lo+hi)/2;
        if(std::erfc(mid/std::sqrt(2.))>alpha) lo=mid; else hi=mid;
    }
    return (lo+hi)/2;
}
struct Constants { double variance=0, entropy=0, full_entropy=0; int order=0; };
Constants t_constants(int nu,double alpha,int initial_order) {
    const double p=1-alpha;
    // Invert the survival probability via symmetry, avoiding 1-alpha/2 rounding.
    double lo=0,hi=1;
    while(student_cdf(-hi,nu)>alpha/2) hi*=2;
    for(int i=0;i<100;++i) {
        double mid=(lo+hi)/2;
        if(student_cdf(-mid,nu)>alpha/2) lo=mid; else hi=mid;
    }
    const double cutoff=(lo+hi)/2;
    const double log_norm=.5*std::log(nu*PI)+std::lgamma(nu/2.)-std::lgamma((nu+1.)/2);
    Constants out;
    out.full_entropy=log_norm+(nu+1.)/2*(digamma((nu+1.)/2)-digamma(nu/2.));
    double last_v=INF,last_j=INF;
    // z=sqrt(nu)*tan(theta) keeps the central peak resolved even for heavy tails.
    for(int order=initial_order;order<=8192;order*=2) {
        auto rule=gauss_legendre(order);
        const double bound=std::atan(cutoff/std::sqrt(double(nu)));
        double mass=0,v=0,j=0;
        for(int k=0;k<order;++k) {
            const double theta=bound*rule.first[k], z=std::sqrt(double(nu))*std::tan(theta);
            const double logterm=std::log1p(z*z/nu);
            const double weight=bound*rule.second[k]*std::exp(student_logpdf(z,nu)+.5*std::log(nu)+logterm)/p;
            mass+=weight; v+=weight*z*z; j+=weight*logterm;
        }
        const auto close=[](double a,double b){return std::abs(a-b)<=1e-10*(1+std::abs(a));};
        if(close(v,last_v) && close(j,last_j) && std::abs(mass-1)<1e-10) {
            out.variance=v; out.entropy=log_norm+std::log(p)+(nu+1.)/2*j; out.order=order;
            return out;
        }
        last_v=v; last_j=j;
    }
    throw std::runtime_error("Truncated t quadrature did not converge; adjust alpha/order");
}

struct Candidate { double mean,sse,neg_log_scale,variance,tr_variance; };
struct Candidates { std::vector<Candidate> values; std::size_t visited=0; long double total=0; bool exhaustive=true; };
Candidates enumerate(const std::vector<double>& support,int m,const Constants& tc,bool UNKNOWN) {
    Candidates out; out.total=1;
    for(int k=1;k<=m;++k) out.total*=static_cast<long double>(support.size()+k-1)/k;
    // Sorted value-index tuples enumerate every multiset once, independently of input order.
    std::function<void(int,std::size_t,long double,long double)> visit;
    visit=[&](int depth,std::size_t first,long double mean,long double sse) {
        if(depth==m) {
            ++out.visited;
            Candidate q{double(mean),double(sse),0,0,0};
            if(!std::isfinite(q.mean) || !std::isfinite(q.sse)) throw std::runtime_error("Candidate statistics overflow");
            if(UNKNOWN) {
                if(m<2 || !(q.sse>0)) return;
                double scale2=q.sse/(double(m)*(m-1));
                if(!(scale2>0)) throw std::runtime_error("Candidate scale underflow");
                q.neg_log_scale=-.5*std::log(scale2);
                q.variance=m>3 ? q.sse/(double(m)*(m-3)) : INF;
                q.tr_variance=scale2*tc.variance;
            }
            out.values.push_back(q); return;
        }
        for(std::size_t i=first;i<support.size();++i) {
            long double delta=support[i]-mean, next=mean+delta/(depth+1);
            visit(depth+1,i,next,sse+delta*(support[i]-next));
        }
    };
    visit(0,0,0,0);
    if(!UNKNOWN) std::stable_sort(out.values.begin(),out.values.end(),[](const Candidate& a,const Candidate& b){return a.mean<b.mean;});
    return out;
}
struct Result { int ess=0; double loss=INF,mean=0,sse=0; };
void update(Result& r,int m,double loss,const Candidate& q) {
    if(!std::isfinite(loss)) return;
    if(loss < -1e-8) throw std::runtime_error("Negative KL beyond numerical tolerance");
    loss=std::max(0.,loss);
    // m is visited in ascending order: exact ties retain the smaller m.
    if(loss<r.loss) r={m,loss,q.mean,q.sse};
}
std::string observations(const std::vector<double>& x) {
    std::ostringstream s; s<<std::setprecision(17);
    for(std::size_t i=0;i<x.size();++i) {if(i) s<<';'; s<<x[i];} return s.str();
}
std::string run_case(const Config& c,const std::vector<double>& x,const std::vector<double>& support,bool UNKNOWN, TerminalProgress& progress, std::size_t& completed) {
    const char* CASE=UNKNOWN?"unknown":"known";
        const double z=TRUNCATED?normal_cutoff(c.alpha):0, p=1-c.alpha;
        const double K=1-2*z*std::exp(-z*z/2)/std::sqrt(2*PI)/p;
        std::vector<Constants> constants(c.max_m+1);
        std::vector<Candidates> candidates(c.max_m+1);
        bool exhaustive=true; int max_order=0;
        for(int m=2;m<=c.max_m;++m) {
            if(UNKNOWN && m>=2) {
                if(TRUNCATED) constants[m]=t_constants(m-1,c.alpha,c.quadrature);
                else {
                    const int nu=m-1;
                    const double log_norm=.5*std::log(nu*PI)+std::lgamma(nu/2.)-std::lgamma((nu+1.)/2);
                    constants[m].full_entropy=log_norm+(nu+1.)/2*(digamma((nu+1.)/2)-digamma(nu/2.));
                }
            }
            max_order=std::max(max_order,constants[m].order);
            candidates[m]=enumerate(support,m,constants[m],UNKNOWN);
            exhaustive=exhaustive && candidates[m].exhaustive;
            progress.update(++completed);
        }
        const std::size_t cells=c.means.size()*c.sds.size();
        std::vector<Result> results(cells); std::atomic<std::size_t> next{0};
        std::atomic<bool> failed{false}; std::exception_ptr error; std::mutex lock;
        const std::size_t worker_count=std::min(cells,std::size_t(c.jobs));
        auto worker=[&]() {
            try {
                while(!failed) {
                    std::size_t cell=next.fetch_add(1); if(cell>=cells) break;
                    double mu0=c.means[cell/c.sds.size()], sd=c.sds[cell%c.sds.size()], vp=sd*sd;
                    for(int m=2;m<=c.max_m;++m) {
                        const auto& v=candidates[m].values;
                        auto evaluate=[&](const Candidate& q) {
                            const double delta=q.mean-mu0, bias=delta*delta/(2*vp);
                            if(UNKNOWN) {
                                const double base=.5*std::log(2*PI*vp)+q.neg_log_scale+bias;
                                if(TRUNCATED) update(results[cell],m,base-constants[m].entropy+q.tr_variance/(2*vp),q);
                                else if(m>=4) update(results[cell],m,base-constants[m].full_entropy+q.variance/(2*vp),q);
                            } else {
                                const double variance=c.sigma*c.sigma/m, ratio=variance/vp;
                                const double base=.5*std::log(vp/variance)+bias;
                                if(TRUNCATED) update(results[cell],m,base-std::log(p)+.5*K*(ratio-1),q);
                                else update(results[cell],m,base+.5*(ratio-1),q);
                            }
                        };
                        if(UNKNOWN) for(const auto& q:v) evaluate(q);
                        else if(!v.empty()) {
                            auto it=std::lower_bound(v.begin(),v.end(),mu0,[](const Candidate& q,double mu){return q.mean<mu;});
                            if(it!=v.begin()) evaluate(*(it-1));
                            if(it!=v.end()) evaluate(*it);
                        }
                    }
                    std::lock_guard<std::mutex> guard(lock);
                    progress.update(++completed);
                }
            } catch(...) { std::lock_guard<std::mutex> guard(lock); if(!error) error=std::current_exception(); failed=true; }
        };
        std::vector<std::thread> workers;
        try {for(std::size_t i=0;i<worker_count;++i) workers.emplace_back(worker);}
        catch(...) {failed=true;for(auto& t:workers)t.join();throw;}
        for(auto& t:workers) t.join(); if(error) std::rethrow_exception(error);
        std::ostringstream out;
        out<<std::setprecision(17);
        for(std::size_t cell=0;cell<cells;++cell) {
            const auto& r=results[cell]; double sd=c.sds[cell%c.sds.size()];
            out<<c.means[cell/c.sds.size()]<<','<<sd<<','<<sd*sd<<','<<CASE<<','<<METHOD<<',';
            if(r.ess) out<<r.ess<<','<<r.loss<<','<<r.mean<<','<<r.sse<<",ok,";
            else out<<"nan,nan,nan,nan,no_valid_candidate,";
            out<<(r.ess==c.max_m)<<','<<c.max_m<<','<<c.alpha<<','<<x.size()<<','<<support.size()<<','<<exhaustive
                <<','<<0<<','<<max_order<<','<<c.sigma<<','<<(TRUNCATED?"baseline-posterior-HDR":"none")<<",Gaussian,"<<observations(x)<<'\n';
        }
        return out.str();
}

} // namespace

int main(int argc,char** argv) {
    try {
        const Config c=parse(argc,argv);
        const auto started=std::chrono::steady_clock::now();
        const char* separator="===============================================";
        std::cout<<separator<<"\nClarke Gaussian mean: "<<METHOD<<" KL, known and unknown variance\n"<<separator
            <<"\nGenerated Gaussian data: N = "<<c.N<<"; mean = "<<c.true_mean
            <<"; SD = "<<c.true_sd<<"; seed = "<<c.data_seed
            <<"\nObservation replicates: "<<c.obs_reps<<"; ESS replicates: "<<c.ess_reps
            <<"\nMethod: "<<(TRUNCATED?"posterior-HDR truncated KL":"original untruncated KL")
            <<"\nKL direction: baseline posterior || target prior"
            <<"\nESS maximum: "<<c.max_m<<"; exhaustive multiset search"
            <<"\nPrior grid: "<<c.means.size()<<" x "<<c.sds.size()
            <<"\n   prior mean: ["<<c.means.front()<<", "<<c.means.back()<<"]"
            <<"\n   prior SD: ["<<c.sds.front()<<", "<<c.sds.back()<<"]"
            <<"\nAlpha: "<<c.alpha<<"; initial quadrature order: "<<c.quadrature
            <<"\nKnown sampling SD: "<<c.sigma<<" (used in known-variance case only)"
            <<"\nWorkers requested: "<<c.jobs
            <<"\nSaving: "<<(c.save?"yes":"no (CSV printed to terminal)")
            <<"\nConfigured output: "<<std::filesystem::absolute(c.output).lexically_normal()
            <<"\n"<<separator<<"\n"<<std::flush;
        std::ostringstream out;
        out<<"prior_mean,prior_sd,prior_variance,variance_case,method,ess,min_kl,selected_mean,selected_sse,status,at_search_boundary,ess_search_max,alpha,N,support_size,exhaustive,max_sets,quadrature_order,sigma,truncation_domain,target_family,observed_data,obs_rep,ess_rep,obs_reps,ess_reps,data_seed,true_mean,true_sd\n";
        const std::size_t total=std::size_t(c.obs_reps)*(1+2*(std::size_t(c.max_m-1)+c.means.size()*c.sds.size()+c.ess_reps))+1;
        TerminalProgress progress("Overall",total,c.progress_messages);
        std::size_t completed=0;
        std::mt19937_64 rng(c.data_seed);
        for(int obs=1;obs<=c.obs_reps;++obs) {
            const auto x=generate_data(c,rng);
            auto support=x; std::sort(support.begin(),support.end());
            support.erase(std::unique(support.begin(),support.end()),support.end());
            progress.update(++completed);
            // Exhaustive minimization is deterministic: reuse the exact result
            // for ESS replicates, preserving every replicate in the saved array.
            for(bool unknown:{false,true}) {
                const auto rows=run_case(c,x,support,unknown,progress,completed);
                for(int ess=1;ess<=c.ess_reps;++ess) {
                    std::istringstream in(rows); std::string line;
                    while(std::getline(in,line))
                        out<<line<<','<<obs<<','<<ess<<','<<c.obs_reps<<','<<c.ess_reps
                           <<','<<c.data_seed<<','<<std::setprecision(17)<<c.true_mean<<','<<c.true_sd<<'\n';
                    progress.update(++completed);
                }
            }
        }
        if(c.save) {
            auto parent=std::filesystem::path(c.output).parent_path();
            if(!parent.empty()) std::filesystem::create_directories(parent);
            std::ofstream file(c.output);
            if(!file) throw std::runtime_error("Cannot write output: "+c.output);
            file << out.str(); file.close();
            if(!file) throw std::runtime_error("Failed to finish writing CSV");
            std::cout<<"Saved "<<c.means.size()*c.sds.size()*2*c.obs_reps*c.ess_reps<<" rows: "<<c.output<<'\n';
        } else {
            std::cout << "Saving disabled. CSV results follow:\n" << out.str();
        }
        progress.finish();
        std::cout<<separator<<"\nTotal time elapsed with "<<std::min(c.means.size()*c.sds.size(),std::size_t(c.jobs))<<" worker(s) per case: "
            <<std::fixed<<std::setprecision(2)
            <<std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count()/60
            <<" mins\nSimulation complete\n"<<std::flush;
        return 0;
    } catch(const std::exception& e) {std::cerr<<"Error: "<<e.what()<<'\n';return 1;}
}
