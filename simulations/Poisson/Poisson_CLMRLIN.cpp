// Poisson_CLMRLIN.cpp: Clarke, Morita, and Lin simulations; separate CSVs, no plotting.
// Build: g++ -O3 -std=c++17 -pthread Poisson_CLMRLIN.cpp -o Poisson_CLMRLIN
// GCC 8: append -lstdc++fs. Plot separately with Poisson_CLMRLIN_plot.cpp.
// Generate all observed Poisson datasets ONCE, before any method runs.
// Run Clarke -> Morita -> Lin, with separate progress and CSV saves after each method.
// Clarke: exhaustive empirical-support multisets; KL(Gamma(S+1/2,m) || Gamma(a,b)).
// Identical sums at a fixed m define identical posteriors and are evaluated once.
// Morita: prior-only analytic ESS b*(1-1/c), independent of Clarke's bounds.
// Lin: use the SAME in-memory observed datasets as Clarke, with separate predictive
// RNGs; minimize KL within each predictive path, then average selected m values.
// Each path shares one baseline posterior draw and nested predictive prefixes.
// Save Poisson_CL.csv, Poisson_MR.csv, and Poisson_LIN.csv in output_dir.
// Dataset-level results are retained; the plotter averages across observed datasets.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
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
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
using namespace std;
using Clock=chrono::steady_clock;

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

// Digamma: recurrence to x >= 6, then the asymptotic series (~1e-10 accurate).
static double digamma(double x) {
    double result = 0.0;
    while (x < 6.0) { result -= 1.0 / x; x += 1.0; }
    double inv = 1.0 / x, inv2 = inv * inv;
    result += log(x) - 0.5 * inv
              - inv2 * (1.0 / 12.0 - inv2 * (1.0 / 120.0
              - inv2 * (1.0 / 252.0 - inv2 * (1.0 / 240.0))));
    return result;
}

// KL( Gamma(a1, b1) || Gamma(a2, b2) ), shape-rate. NaN on improper arguments.
static double gamma_kl(double a1, double b1, double a2, double b2) {
    if (!(a1 > 0.0) || !(b1 > 0.0) || !(a2 > 0.0) || !(b2 > 0.0))
        return numeric_limits<double>::quiet_NaN();
    return (a1 - a2) * digamma(a1) - lgamma(a1) + lgamma(a2)
           + a2 * (log(b1) - log(b2)) + a1 * (b2 - b1) / b1;
}

struct Config {
    int N=20,obs_reps=10,grid_points=31,min_m=1,max_m=8,jobs=0,progress_messages=10;
    int sampling_reps=1000;
    uint64_t data_seed=20260904,predictive_seed=87112026;
    double true_rate=4,morita_c=1e6;
    bool save=true;
    filesystem::path output_dir="output_dir";
    vector<double> shapes,rates;
};
vector<double> grid(double lo,double hi,int n) {
    vector<double> values(n);
    for(int i=0;i<n;++i) values[i]=lo+(hi-lo)*i/(n-1);
    return values;
}
int int_arg(const string& s) {
    size_t used=0;int value=stoi(s,&used);
    if(used!=s.size()) throw invalid_argument("Invalid integer: "+s);
    return value;
}
double double_arg(const string& s) {
    size_t used=0;double value=stod(s,&used);
    if(used!=s.size() || !isfinite(value)) throw invalid_argument("Invalid number: "+s);
    return value;
}
uint64_t seed_arg(const string& s) {
    if(s.empty() || s.find_first_not_of("0123456789")!=string::npos)
        throw invalid_argument("Seed must be an unsigned integer");
    return stoull(s);
}
vector<double> list_arg(string s) {
    for(char& c:s) if(c==',' || c==';') c=' ';
    istringstream in(s);string word;vector<double> values;
    while(in>>word) values.push_back(double_arg(word));
    if(values.empty()) throw invalid_argument("Prior grid must not be empty");
    return values;
}
void validate_grid(vector<double>& values) {
    sort(values.begin(),values.end());
    if(values.empty() || values.front()<=0 || adjacent_find(values.begin(),values.end())!=values.end())
        throw invalid_argument("Prior grid coordinates must be positive and distinct");
}
Config parse(int argc,char** argv) {
    Config c;bool shapes_set=false,rates_set=false;
    for(int i=1;i<argc;++i) {
        string k=argv[i],v;
        if(k=="--help" || k=="-h") {
            cout<<"Poisson empirical Clarke, uncapped Morita, then Lin; separate CSV outputs\n"
                <<"--N INT                    observed dataset size (20; at least 2)\n"
                <<"--obs-reps INT             observed datasets generated before ESS (10)\n"
                <<"--data-seed UINT           observed-data seed (20260904)\n"
                <<"--sampling-reps INT        predictive paths per Lin ESS estimate (1000)\n"
                <<"--predictive-seed UINT     Lin predictive seed base (87112026)\n"
                <<"--true-rate FLOAT          generating Poisson mean/rate (4; --true-mean alias)\n"
                <<"--grid-points INT          points per default axis (31; --grid alias)\n"
                <<"--prior-shapes CSV         override Gamma shapes (default 0.5..10)\n"
                <<"--prior-rates CSV          override Gamma rates (default 0.1..5)\n"
                <<"--clarke-ess-min INT       smallest candidate multiset size (1)\n"
                <<"--clarke-ess-max INT       largest candidate multiset size (8; may exceed N)\n"
                <<"--morita-c FLOAT           weak-prior variance inflation, >1 (1e6)\n"
                <<"--jobs INT                 workers; 0 uses cores minus one (--n-jobs alias)\n"
                <<"--progress-messages INT    checkpoints per method, including completion (10)\n"
                <<"--save yes|no              save CSV files or print CSVs (yes)\n"
                <<"--output-dir PATH          CSV destination (output_dir)\n"
                <<"Every empirical multiset is searched; no multiset-budget truncation.\n"
                <<"Clarke KL is analytic: no quadrature or independent sampling-SD input.\n"
                <<"Lin searches 1-N..N-1; Clarke's limits do not affect Morita or Lin.\n";
            exit(0);
        }
        auto eq=k.find('=');
        if(eq!=string::npos) {v=k.substr(eq+1);k.resize(eq);}
        else {if(++i==argc) throw invalid_argument("Missing value for "+k);v=argv[i];}
        replace(k.begin(),k.end(),'_','-');
        if(k=="--N") c.N=int_arg(v);
        else if(k=="--obs-reps") c.obs_reps=int_arg(v);
        else if(k=="--sampling-reps") c.sampling_reps=int_arg(v);
        else if(k=="--predictive-seed") c.predictive_seed=seed_arg(v);
        else if(k=="--data-seed") c.data_seed=seed_arg(v);
        else if(k=="--true-rate" || k=="--true-mean") c.true_rate=double_arg(v);
        else if(k=="--grid-points" || k=="--grid") c.grid_points=int_arg(v);
        else if(k=="--prior-shapes") {c.shapes=list_arg(v);shapes_set=true;}
        else if(k=="--prior-rates") {c.rates=list_arg(v);rates_set=true;}
        else if(k=="--clarke-ess-min" || k=="--ess-min") c.min_m=int_arg(v);
        else if(k=="--clarke-ess-max" || k=="--ess-max" || k=="--clarke-max" || k=="--ess-max-clarke") c.max_m=int_arg(v);
        else if(k=="--morita-c") c.morita_c=double_arg(v);
        else if(k=="--jobs" || k=="--n-jobs") c.jobs=int_arg(v);
        else if(k=="--progress-messages") c.progress_messages=int_arg(v);
        else if(k=="--output-dir") c.output_dir=v;
        else if(k=="--save" && (v=="yes" || v=="no")) c.save=v=="yes";
        else throw invalid_argument("Unknown option or invalid value: "+k);
    }
    if(c.N<2 || c.N>numeric_limits<int>::max()/2 || c.sampling_reps<1 || c.obs_reps<1 || c.grid_points<2 || c.min_m<1 || c.max_m<c.min_m ||
       c.jobs<0 || c.progress_messages<1 || c.true_rate<=0 || c.morita_c<=1 || c.output_dir.empty())
        throw invalid_argument("Require N>=2, positive replications/rate, grid>=2, 1<=clarke-ess-min<=clarke-ess-max, c>1, jobs>=0, and progress-messages>=1");
    if(!shapes_set) c.shapes=grid(.5,10,c.grid_points);
    if(!rates_set) c.rates=grid(.1,5,c.grid_points);
    validate_grid(c.shapes);validate_grid(c.rates);
    return c;
}
struct Dataset {vector<long long> values,support;};
vector<Dataset> generate_datasets(const Config& c) {
    mt19937_64 rng(c.data_seed);poisson_distribution<long long> pois(c.true_rate);
    vector<Dataset> data(c.obs_reps);
    for(auto& d:data) {
        d.values.reserve(c.N);
        for(int i=0;i<c.N;++i) d.values.push_back(pois(rng));
        d.support=d.values;sort(d.support.begin(),d.support.end());
        d.support.erase(unique(d.support.begin(),d.support.end()),d.support.end());
    }
    return data;
}
string observations(const vector<long long>& x) {
    ostringstream out;
    for(size_t i=0;i<x.size();++i) {if(i) out<<';';out<<x[i];}
    return out.str();
}
struct Candidates {vector<long long> sums;uint64_t examined=0;};
Candidates enumerate(const vector<long long>& support,int m) {
    Candidates out;set<long long> unique_sums;
    function<void(int,size_t,long long)> visit=[&](int depth,size_t first,long long sum) {
        if(depth==m) {
            if(out.examined==numeric_limits<uint64_t>::max()) throw overflow_error("Multiset count overflow");
            ++out.examined;unique_sums.insert(sum);return;
        }
        for(size_t i=first;i<support.size();++i) {
            if(support[i]>numeric_limits<long long>::max()-sum) throw overflow_error("Candidate sum overflow");
            visit(depth+1,i,sum+support[i]);
        }
    };
    visit(0,0,0);out.sums.assign(unique_sums.begin(),unique_sums.end());return out;
}
struct Result {int m=0;long long sum=0;double kl=numeric_limits<double>::infinity();};
Result clarke_ess(double a,double b,const vector<Candidates>& candidates,const Config& c) {
    Result result;
    for(int m=c.min_m;m<=c.max_m;++m) for(long long sum:candidates[m-c.min_m].sums) {
        double loss=gamma_kl(sum+.5,m,a,b);
        if(!isfinite(loss)) throw runtime_error("Nonfinite Gamma KL; check prior parameters");
        if(loss < -1e-8) throw runtime_error("Negative Gamma KL beyond numerical tolerance");
        loss=max(0.,loss);
        // Ascending m and strict improvement retain the smallest m on exact ties.
        if(loss<result.kl) result={m,sum,loss};
    }
    return result;
}
double morita_ess(double rate,double c) {return rate*(1-1/c);}
static double lin2007_predictive_ess(double alpha0, double beta0,
                                      double baseline_shape, double baseline_rate,
                                      mt19937_64 &rng,const Config& c) {
    const int lower=1-c.N,upper=c.N-1;
    // std::gamma_distribution takes shape and scale (the reciprocal rate).
    gamma_distribution<double> posterior_lambda(baseline_shape, 1.0 / baseline_rate);
    const int max_pseudo = c.N - lower;
    vector<long long> cumulative(static_cast<size_t>(max_pseudo) + 1, 0);
    long double selected_sum=0;
    for (int replication=0; replication<c.sampling_reps; ++replication) {
        const double lambda=posterior_lambda(rng);
        poisson_distribution<int> predictive(lambda);
        for (int i=1;i<=max_pseudo;++i)
            cumulative[static_cast<size_t>(i)]=cumulative[static_cast<size_t>(i-1)]+predictive(rng);
        int best_m=lower;
        double best_kl=numeric_limits<double>::infinity();
        for (int m=lower;m<=upper;++m) {
            const int n_pseudo=c.N-m;
            const double divergence=gamma_kl(baseline_shape,baseline_rate,
                alpha0+static_cast<double>(cumulative[static_cast<size_t>(n_pseudo)]),
                beta0+static_cast<double>(n_pseudo));
            if (!isfinite(divergence))
                throw runtime_error("Nonfinite predictive Gamma KL; check inputs");
            // Ascending candidates and strict improvement select the smallest tie.
            if (divergence<best_kl) {best_kl=divergence;best_m=m;}
        }
        selected_sum+=best_m;
    }
    return static_cast<double>(selected_sum/c.sampling_reps);
}

template<class Work>
void parallel_grid(size_t cells,unsigned jobs,Work work,TerminalProgress& progress,size_t& completed) {
    atomic<size_t> next{0};atomic<bool> failed{false};exception_ptr error;mutex lock;
    auto worker=[&]() {
        try {
            while(!failed) {
                size_t i=next.fetch_add(1);if(i>=cells) break;
                work(i);
                lock_guard<mutex> guard(lock);progress.update(++completed);
            }
        }catch(...) {lock_guard<mutex> guard(lock);if(!error) error=current_exception();failed=true;}
    };
    vector<thread> threads;
    try {for(unsigned i=0;i<jobs;++i) threads.emplace_back(worker);}
    catch(...) {failed=true;for(auto& t:threads)t.join();throw;}
    for(auto& t:threads)t.join();if(error) rethrow_exception(error);
}
void write_csv(const filesystem::path& path,const string& text) {
    if(!path.parent_path().empty()) filesystem::create_directories(path.parent_path());
    ofstream out(path);out.exceptions(ios::failbit|ios::badbit);out<<text;out.close();
}
int main(int argc,char** argv) {
    try {
        const Config c=parse(argc,argv);const auto started=Clock::now();
        auto& log=c.save?cout:cerr;
        const size_t cells=c.shapes.size()*c.rates.size(),sizes=c.max_m-c.min_m+1;
        const unsigned available=thread::hardware_concurrency();
        const unsigned jobs=static_cast<unsigned>(min(cells,size_t(c.jobs?c.jobs:(available>1?available-1:1))));
        log<<"Poisson empirical Clarke, Morita, then Lin\nN="<<c.N<<"; rate="<<c.true_rate
           <<"; data seed="<<c.data_seed<<"; observed replicates="<<c.obs_reps
           <<"\nPrior grid: "<<c.shapes.size()<<" x "<<c.rates.size()
           <<"\nClarke candidate sizes: "<<c.min_m<<".."<<c.max_m
           <<"; exhaustive empirical multisets\nMorita: uncapped analytic ESS; c="<<c.morita_c
           <<"\nLin: mean of pathwise KL minimizers per observed dataset and grid point; predictive paths="<<c.sampling_reps
           <<"; predictive seed="<<c.predictive_seed<<"; candidate ESS="<<1-c.N<<".."<<c.N-1
           <<"\nWorkers for Clarke/Morita: "<<jobs<<'\n'<<flush;
        const auto datasets=generate_datasets(c);
        log<<datasets.size()<<" observed datasets created. Starting ESS estimation.\n"<<flush;
        ostringstream cl;cl<<setprecision(17);
        cl<<"obs_replicate,alpha0,beta0,clarke_ess,best_m,best_sum,min_kl,ess_clarke_min,ess_clarke_cap,"
            "obs_replications,n,lambda_true,data_seed,observed_data,support_size,exhaustive,multisets_examined,"
            "unique_sum_candidates,shape_grid_size,rate_grid_size,baseline_shape,baseline_rate,at_search_boundary\n";
        TerminalProgress cl_progress("CL",size_t(c.obs_reps)*(sizes+cells)+1,c.progress_messages,log);
        size_t completed=0;
        for(int rep=0;rep<c.obs_reps;++rep) {
            const auto& data=datasets[rep];vector<Candidates> candidates(sizes);
            uint64_t examined=0;size_t unique_count=0;
            for(int m=c.min_m;m<=c.max_m;++m) {
                auto& v=candidates[m-c.min_m];v=enumerate(data.support,m);
                if(v.examined>numeric_limits<uint64_t>::max()-examined) throw overflow_error("Multiset count overflow");
                examined+=v.examined;unique_count+=v.sums.size();cl_progress.update(++completed);
            }
            vector<Result> results(cells);
            parallel_grid(cells,jobs,[&](size_t i){results[i]=clarke_ess(c.shapes[i/c.rates.size()],c.rates[i%c.rates.size()],candidates,c);},cl_progress,completed);
            const string observed=observations(data.values);
            for(size_t i=0;i<cells;++i) {
                const auto& r=results[i];
                cl<<rep<<','<<c.shapes[i/c.rates.size()]<<','<<c.rates[i%c.rates.size()]<<','<<r.m<<','<<r.m<<','<<r.sum<<','<<r.kl
                  <<','<<c.min_m<<','<<c.max_m<<','<<c.obs_reps<<','<<c.N<<','<<c.true_rate<<','<<c.data_seed<<','<<observed
                  <<','<<data.support.size()<<",1,"<<examined<<','<<unique_count<<','<<c.shapes.size()<<','<<c.rates.size()<<",0.5,0,"
                  <<(r.m==c.min_m || r.m==c.max_m)<<'\n';
            }
        }
        const auto cl_path=c.output_dir/"Poisson_CL.csv";
        if(c.save) write_csv(cl_path,cl.str());
        else cout<<"# Poisson_CL.csv\n"<<cl.str();
        cl_progress.update(++completed);cl_progress.finish();
        if(c.save) log<<"Saved "<<cl_path<<" ("<<cells*c.obs_reps<<" rows)\n";
        TerminalProgress mr_progress("MR",cells+1,c.progress_messages,log);completed=0;
        vector<double> mr_values(cells);
        parallel_grid(cells,jobs,[&](size_t i){mr_values[i]=morita_ess(c.rates[i%c.rates.size()],c.morita_c);},mr_progress,completed);
        ostringstream mr;mr<<setprecision(17);
        mr<<"alpha0,beta0,morita_ess,morita_c,morita_use_closed_form,reference_rate,shape_grid_size,rate_grid_size\n";
        for(size_t i=0;i<cells;++i) {
            const double a=c.shapes[i/c.rates.size()],b=c.rates[i%c.rates.size()];
            mr<<a<<','<<b<<','<<mr_values[i]<<','<<c.morita_c<<",1,"<<a/b<<','<<c.shapes.size()<<','<<c.rates.size()<<'\n';
        }
        const auto mr_path=c.output_dir/"Poisson_MR.csv";
        if(c.save) write_csv(mr_path,mr.str());else cout<<"# Poisson_MR.csv\n"<<mr.str();
        mr_progress.update(++completed);mr_progress.finish();
        if(c.save) log<<"Saved "<<mr_path<<" ("<<cells<<" rows)\n";
        // Lin reuses the existing observed-data bank; only predictive draws are new.
        {
            const auto& data=datasets;
            const size_t count=size_t(c.obs_reps)*cells;
            const unsigned jobs=static_cast<unsigned>(min(count,size_t(c.jobs?c.jobs:(available>1?available-1:1))));
            vector<long long> sums(c.obs_reps,0);vector<string> observed(c.obs_reps);
            for(int r=0;r<c.obs_reps;++r) {
                for(auto v:data[r].values) {
                    if(v>numeric_limits<long long>::max()-sums[r]) throw overflow_error("Observed sum overflow");
                    sums[r]+=v;
                }
                observed[r]=observations(data[r].values);
            }
            TerminalProgress progress("LIN",count+1,c.progress_messages,log);size_t completed=0;
            vector<double> results(count);
            parallel_grid(count,jobs,[&](size_t index) {
                const size_t cell=index%cells;const int r=static_cast<int>(index/cells);
                const int i=static_cast<int>(cell/c.rates.size()),j=static_cast<int>(cell%c.rates.size());
                uint64_t seed=c.predictive_seed;
                for(int k:{r,i,j}) seed=seed*6364136223846793005ULL+uint64_t(k)+1;
                mt19937_64 rng(seed);
                results[index]=lin2007_predictive_ess(c.shapes[i],c.rates[j],.5+sums[r],c.N,rng,c);
            },progress,completed);
            ostringstream out;out<<setprecision(17);
            out<<"obs_replicate,alpha0,beta0,lin_ess,observed_sum,n,lambda_true,obs_replications,sampling_replications,"
                 "lin_search_min,lin_search_max,baseline_shape,baseline_rate,data_seed,predictive_seed,workers_used,observed_data,shape_grid_size,rate_grid_size,lin_aggregation\n";
            for(size_t index=0;index<count;++index) {
                const size_t cell=index%cells;const int r=static_cast<int>(index/cells);
                out<<r<<','<<c.shapes[cell/c.rates.size()]<<','<<c.rates[cell%c.rates.size()]<<','<<results[index]<<','<<sums[r]
                   <<','<<c.N<<','<<c.true_rate<<','<<c.obs_reps<<','<<c.sampling_reps<<','<<1-c.N<<','<<c.N-1
                   <<','<<.5+sums[r]<<','<<c.N<<','<<c.data_seed<<','<<c.predictive_seed<<','<<jobs<<','<<observed[r]
                   <<','<<c.shapes.size()<<','<<c.rates.size()<<",select_then_average\n";
            }
            const auto path=c.output_dir/"Poisson_LIN.csv";
            if(c.save) write_csv(path,out.str());else cout<<"# Poisson_LIN.csv\n"<<out.str();
            progress.update(++completed);progress.finish();
            if(c.save) log<<"Saved "<<path<<" ("<<count<<" rows)\n";
        }
        log<<"Total time elapsed: "<<fixed<<setprecision(2)<<chrono::duration<double>(Clock::now()-started).count()/60<<" mins\n";
        return 0;
    }catch(const exception& e) {cerr<<"Error: "<<e.what()<<'\n';return 1;}
}
