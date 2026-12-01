// Self-contained Gaussian known-variance Clarke search: all three KL variants.
// Build (GL GCC 8): g++ -O3 -std=c++17 -pthread Clarke_gaussian_known.cpp -o Clarke_gaussian_known -lstdc++fs
// Defaults: grid 31 x 31, N=20, 10 datasets, candidate sizes 2..8, 30 workers.
#include <algorithm>
#include <array>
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

namespace clarke {
constexpr double PI = 3.141592653589793238462643383279502884;
constexpr double INF = std::numeric_limits<double>::infinity();
constexpr std::array<const char*,3> METHODS={"original","truncated","both_truncated"};
constexpr std::array<const char*,3> DOMAINS={"none","baseline-posterior-HDR","each-own-HDR"};

std::vector<double> grid(double lo, double hi, int n) {
    std::vector<double> out(n);
    for (int i=0; i<n; ++i) out[i]=lo+(hi-lo)*i/(n-1);
    return out;
}
struct Config {
    std::string output;
    int N=20;
    int obs_reps=10;
    std::uint64_t data_seed=20260920;
    double true_mean=0, true_sd=1;
    bool save = true;
    int progress_messages=10;
    int min_m=2, max_m=8, jobs=30;
    double sigma=1, alpha=.05;
    std::vector<double> means=grid(-4,4,31);
    std::vector<double> sds=grid(std::sqrt(1./7),std::sqrt(1./2),31);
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
    int grid_points=31;
    bool custom_means=false,custom_sds=false;
    c.output="output_dir/Clarke_gaussian_known.csv";
    for (int i=1;i<argc;++i) {
        std::string k=argv[i];
        if (k=="--help") {
            std::cout<<"Clarke Gaussian mean: "<<"known"<<" variance; "<<"all three KL methods"<<'\n'
                <<"--obs-reps INT      independent observed datasets (default 10)\n"
                <<"--N INT             generated sample size (default 20)\n"
                <<"--data-seed UINT    fixed data seed (default 20260920)\n"
                <<"--true-mean FLOAT   generating Gaussian mean (default 0)\n"
                <<"--true-sd FLOAT     generating Gaussian SD (default 1)\n"
                <<"--output PATH       CSV (default "<<c.output<<")\n"
                <<"--ess-max INT       maximum multiset size (default 8; not constrained by N)\n"
                <<"--ess-min INT       minimum multiset size (default 2; may be 1)\n"
                <<"--grid-points INT   points per default prior axis (default 31; minimum 2)\n"
                <<"--prior-means CSV   override mean grid (default range [-4,4])\n"
                <<"--prior-sds CSV     override prior SD grid (default range sqrt(1/7)..sqrt(1/2))\n"
                <<"--sigma FLOAT       known sampling SD (default 1)\n"
                <<"--alpha FLOAT       HDR excluded mass (default .05; unused for original KL)\n"
                <<"--save yes|no       save CSV (default yes); no prints CSV to terminal\n"
                <<"--jobs INT          parallel grid workers (default 30)\n"
                <<"--progress-messages INT  checkpoints for the whole run (default 10)\n";
            std::exit(0);
        }
        if (++i==argc) throw std::runtime_error("Missing value for "+k);
        std::string v=argv[i];
        if (k=="--N") c.N=integer(v);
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
        else if (k=="--ess-min") c.min_m=integer(v);
        else if (k=="--grid-points") grid_points=integer(v);
        else if (k=="--prior-means") {c.means=numbers(v);custom_means=true;}
        else if (k=="--prior-sds") {c.sds=numbers(v);custom_sds=true;}
        else if (k=="--sigma") c.sigma=scalar(v);
        else if (k=="--alpha") c.alpha=scalar(v);
        else if (k=="--jobs" || k=="--n-jobs") c.jobs=integer(v);
        else if (k=="--progress-messages") c.progress_messages=integer(v);
        else if (k=="--save") {
            if(v=="yes") c.save=true;
            else if(v=="no") c.save=false;
            else throw std::runtime_error("--save must be yes or no");
        } else throw std::runtime_error("Unknown option: "+k);
    }
    if(grid_points<2) throw std::runtime_error("grid-points must be at least 2");
    // Explicit coordinate lists override their axis regardless of argument order.
    if(!custom_means) c.means=grid(-4,4,grid_points);
    if(!custom_sds) c.sds=grid(std::sqrt(1./7),std::sqrt(1./2),grid_points);
    if(c.output.empty()) throw std::runtime_error("An output path is required");
    if(c.obs_reps<1) throw std::runtime_error("Replication counts must be positive");
    if(c.N<1 || !(c.true_sd>0) || !std::isfinite(c.true_sd*c.true_sd))
        throw std::runtime_error("Require N >= 1 and finite positive generating SD");
    if(c.progress_messages<1) throw std::runtime_error("progress-messages must be positive");
    if(c.min_m<1 || c.max_m<c.min_m || c.jobs<1)
        throw std::runtime_error("Require 1 <= ess-min <= ess-max, jobs >= 1");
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

// Identical generator and seed in both programs; each dataset is shared by all methods.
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

double normal_cutoff(double alpha) {
    double lo=0,hi=1;
    while(std::erfc(hi/std::sqrt(2.))>alpha) hi*=2;
    for(int i=0;i<100;++i) {
        double mid=(lo+hi)/2;
        if(std::erfc(mid/std::sqrt(2.))>alpha) lo=mid; else hi=mid;
    }
    return (lo+hi)/2;
}
bool hdr_contained(double mean,double half,double mu,double prior_half) {
    // Permit only roundoff at an exactly shared boundary.
    const double extent=std::abs(mean-mu)+half;
    return extent<=prior_half+16*std::numeric_limits<double>::epsilon()*std::max(extent,prior_half);
}
struct Candidate { double mean,sse; };
struct Candidates { std::vector<Candidate> values; std::size_t visited=0; long double total=0; bool exhaustive=true; };
Candidates enumerate(const std::vector<double>& support,int m) {
    Candidates out; out.total=1;
    for(int k=1;k<=m;++k) out.total*=static_cast<long double>(support.size()+k-1)/k;
    // Sorted value-index tuples enumerate every multiset once, independently of input order.
    std::function<void(int,std::size_t,long double,long double)> visit;
    visit=[&](int depth,std::size_t first,long double mean,long double sse) {
        if(depth==m) {
            ++out.visited;
            Candidate q{double(mean),double(sse)};
            if(!std::isfinite(q.mean) || !std::isfinite(q.sse)) throw std::runtime_error("Candidate statistics overflow");
            out.values.push_back(q); return;
        }
        for(std::size_t i=first;i<support.size();++i) {
            long double delta=support[i]-mean, next=mean+delta/(depth+1);
            visit(depth+1,i,next,sse+delta*(support[i]-next));
        }
    };
    visit(0,0,0,0);
    std::stable_sort(out.values.begin(),out.values.end(),[](const Candidate& a,const Candidate& b){return a.mean<b.mean;});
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
// Enumerate each dataset once; all three methods use the same candidate multisets.
std::string run_case(const Config& c,const std::vector<double>& x,
                     const std::vector<double>& support,
                     TerminalProgress& progress,std::size_t& completed) {
    const double z=normal_cutoff(c.alpha),p=1-c.alpha;
    const double K=1-2*z*std::exp(-z*z/2)/std::sqrt(2*PI)/p;
    std::vector<Candidates> candidates(c.max_m+1);
    for(int m=c.min_m;m<=c.max_m;++m) {
        candidates[m]=enumerate(support,m);
        progress.update(++completed);
    }
    const std::size_t cells=c.means.size()*c.sds.size();
    std::vector<std::array<Result,3>> results(cells);
    std::array<int,3> max_order{};
    std::atomic<std::size_t> next{0};
    std::atomic<bool> failed{false}; std::exception_ptr error; std::mutex lock;
    const std::size_t worker_count=std::min(cells,std::size_t(c.jobs));
    auto worker=[&]() {
        try {
            while(!failed) {
                const std::size_t cell=next.fetch_add(1); if(cell>=cells) break;
                const double mu0=c.means[cell/c.sds.size()],sd=c.sds[cell%c.sds.size()],vp=sd*sd;
                std::array<int,3> cell_order{};
                for(int m=c.min_m;m<=c.max_m;++m) {
                    const auto& v=candidates[m].values;
                    auto evaluate=[&](const Candidate& q) {
                            const double variance=c.sigma*c.sigma/m,ratio=variance/vp;
                            const double delta=q.mean-mu0;
                            const double base=.5*std::log(vp/variance)+delta*delta/(2*vp);
                            update(results[cell][0],m,base+.5*(ratio-1),q);
                            update(results[cell][1],m,base-std::log(p)+.5*K*(ratio-1),q);
                            if(hdr_contained(q.mean,z*std::sqrt(variance),mu0,z*sd))
                                update(results[cell][2],m,base+.5*K*(ratio-1),q);
                    };
                    if(!v.empty()) {
                        // For fixed m, all three Gaussian objectives increase with
                        // squared distance to mu0; containment also favors the nearest mean.
                        auto it=std::lower_bound(v.begin(),v.end(),mu0,[](const Candidate& q,double mu){return q.mean<mu;});
                        if(it!=v.begin()) evaluate(*(it-1));
                        if(it!=v.end()) evaluate(*it);
                    }
                }
                std::lock_guard<std::mutex> guard(lock);
                for(int method=0;method<3;++method) max_order[method]=std::max(max_order[method],cell_order[method]);
                progress.update(++completed);
            }
        } catch(...) { std::lock_guard<std::mutex> guard(lock); if(!error) error=std::current_exception(); failed=true; }
    };
    std::vector<std::thread> workers;
    try {for(std::size_t i=0;i<worker_count;++i) workers.emplace_back(worker);}
    catch(...) {failed=true;for(auto& t:workers)t.join();throw;}
    for(auto& t:workers) t.join();
    if(error) std::rethrow_exception(error);
    std::ostringstream out; out<<std::setprecision(17);
    for(int method=0;method<3;++method) for(std::size_t cell=0;cell<cells;++cell) {
        const auto& r=results[cell][method]; const double sd=c.sds[cell%c.sds.size()];
        const bool capped=method==2 && !r.ess;
        out<<c.means[cell/c.sds.size()]<<','<<sd<<','<<sd*sd<<','<<"known"<<','<<METHODS[method]<<',';
        if(r.ess) out<<r.ess<<','<<r.loss<<','<<r.mean<<','<<r.sse<<",ok,";
        else if(capped) out<<"nan,inf,nan,nan,all_infinite_kl,";
        else out<<"nan,nan,nan,nan,no_valid_candidate,";
        out<<(capped || r.ess==c.max_m)<<','<<c.max_m<<','<<c.alpha<<','<<x.size()<<','<<support.size()<<",1,0,"
           <<max_order[method]<<','<<c.sigma<<','<<DOMAINS[method]<<','<<"Gaussian"
           <<','<<c.min_m<<','<<"nan,nan,nan"<<','<<observations(x)<<'\n';
    }
    return out.str();
}

int run(int argc,char** argv) {
    try {
        const Config c=parse(argc,argv);
        const auto started=std::chrono::steady_clock::now();
        const std::size_t cells=c.means.size()*c.sds.size(),sizes=c.max_m-c.min_m+1;
        const std::size_t worker_count=std::min(cells,std::size_t(c.jobs));
        const char* separator="===============================================";
        std::cout<<separator<<"\nClarke Gaussian mean: "<<"known"<<" variance\n"<<separator
            <<"\nGenerated Gaussian data: N = "<<c.N<<"; mean = "<<c.true_mean
            <<"; SD = "<<c.true_sd<<"; seed = "<<c.data_seed
            <<"\nDataset replicates: "<<c.obs_reps
            <<"\nMethods: "<<"original; truncated; both_truncated"
            <<"\n   Original: neither density is truncated"
            <<"\n   One-sided: only the baseline posterior is truncated on its central HDR"
            <<"\n   Both-sided: each density is truncated on its own central HDR"
            <<"\nKL direction: baseline posterior || target prior";
        std::cout<<"\nKnown sampling SD: "<<c.sigma;
        std::cout<<"\nESS range: "<<c.min_m<<".."<<c.max_m<<"; exhaustive multiset search"
            <<"\nPrior grid: "<<c.means.size()<<" x "<<c.sds.size()
            <<"\n   prior mean: ["<<c.means.front()<<", "<<c.means.back()<<"]"
            <<"\n   prior SD: ["<<c.sds.front()<<", "<<c.sds.back()<<"]"
            <<"\nAlpha: "<<c.alpha;
        std::cout<<"\nBoth-sided: all-infinite KL is saved as missing ESS with all_infinite_kl status; never as a numeric cap"
            <<"\nWorkers requested: "<<c.jobs
            <<"\nWorkers used: up to "<<worker_count
            <<"\nSaving: "<<(c.save?"yes":"no (CSV printed to terminal)")
            <<"\nConfigured output: "<<std::filesystem::absolute(c.output).lexically_normal()
            <<"\n"<<separator<<"\n"<<std::flush;
        std::ostringstream out;
        out<<"prior_mean,prior_sd,prior_variance,variance_case,method,ess,min_kl,selected_mean,selected_sse,status,at_search_boundary,ess_search_max,alpha,N,support_size,exhaustive,max_sets,quadrature_order,sigma,truncation_domain,target_family,ess_search_min,variance_prior_shape,variance_prior_scale,target_df,observed_data,obs_rep,obs_reps,data_seed,true_mean,true_sd\n";
        const std::size_t total=std::size_t(c.obs_reps)*(1+sizes+cells+1)+1;
        TerminalProgress progress("Overall",total,c.progress_messages);
        std::size_t completed=0;
        // Simulation setup: generate the complete observed-data bank once.
        // No ESS calculation or hyperparameter/method loop generates observations.
        std::vector<std::vector<double>> observed_datasets;
        observed_datasets.reserve(c.obs_reps);
        std::mt19937_64 rng(c.data_seed);
        for(int rep=0;rep<c.obs_reps;++rep) {
            observed_datasets.push_back(generate_data(c,rng));
            progress.update(++completed);
        }
        std::cout<<"\n"<<observed_datasets.size()
                 <<" observed datasets created. Starting ESS estimation.\n"<<std::flush;

        // Algorithm phase: treat each stored dataset as fixed observed input.
        for(int rep=1;rep<=c.obs_reps;++rep) {
            const auto& x=observed_datasets[rep-1];
            auto support=x; std::sort(support.begin(),support.end());
            support.erase(std::unique(support.begin(),support.end()),support.end());
            const auto rows=run_case(c,x,support,progress,completed);
            // Preserve every replicate x prior-grid point x method result.
            // Replicate averaging belongs exclusively to the plotting program.
            std::istringstream in(rows); std::string line;
            while(std::getline(in,line))
                out<<line<<','<<rep<<','<<c.obs_reps<<','<<c.data_seed<<','
                   <<std::setprecision(17)<<c.true_mean<<','<<c.true_sd<<'\n';
            progress.update(++completed);
        }
        if(c.save) {
            const auto path=std::filesystem::path(c.output);
            if(!path.parent_path().empty()) std::filesystem::create_directories(path.parent_path());
            std::ofstream file(path);
            if(!file) throw std::runtime_error("Cannot write output: "+c.output);
            file<<out.str(); file.close();
            if(!file) throw std::runtime_error("Failed to finish writing CSV");
        }
        progress.update(++completed);
        progress.finish();
        std::cout<<separator<<"\nTotal time elapsed with "<<worker_count<<" worker(s): "
            <<std::fixed<<std::setprecision(2)
            <<std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count()/60
            <<" mins\nSimulation complete.\n";
        if(c.save) std::cout<<"Saved "<<3*cells*c.obs_reps<<" rows: "<<std::filesystem::absolute(c.output).lexically_normal()<<'\n';
        else std::cout<<"Saving disabled. CSV results follow:\n"<<out.str();
        std::cout<<std::flush;
        return 0;
    } catch(const std::exception& e) {std::cerr<<"Error: "<<e.what()<<'\n';return 1;}
}
} // namespace clarke

int main(int argc,char** argv) {
    return clarke::run(argc,argv);
}
