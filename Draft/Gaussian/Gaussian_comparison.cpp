/*
Jeffreys baseline (flat Gaussian location, Beta(1/2,1/2), Gamma(1/2,0)).
Morita retains its method-specific diffuse reference prior.
The MSE reference is the observed baseline posterior mean. Reimherr averages the
conditional posterior MSE over theta_draws (1000) iid theta* draws from the
observed baseline posterior within each ESS replicate. Lin draws Y directly from the
observed baseline posterior predictive (one path per ESS replicate). Jones draws one
target-posterior latent theta* per ESS replicate and generates fresh datasets from
f(y|theta*) = N(theta*, 1). Morita's expectation is analytic and does not depend on Y.
Jones uses the exact closed-form Gaussian W2 distance, so no MCMC is involved.
Exact ties use the middle candidate, or the average of the two middle candidates.
Only data_seed and sampling_seed are user-controlled seeds; streams are derived.
Simulation only; statistical algorithms and RNG streams are unchanged.
CSV saving defaults to yes. Use Gaussian_comparison_plot.cpp for PDF output.
Shared configuration/CSV format: Gaussian_comparison_common.hpp.
Build: c++ -O3 -std=c++17 -pthread Gaussian_comparison.cpp -o Gaussian_comparison
*/
#include "Gaussian_comparison_common.hpp"

struct Normal { double mean, variance; };
struct Data { std::vector<double> x; double sum=0; };
using Curve=std::map<int,double>;
uint64_t mix(uint64_t x) {
    x+=0x9e3779b97f4a7c15ULL; x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x=(x^(x>>27))*0x94d049bb133111ebULL; return x^(x>>31);
}
uint64_t seed(const Config& c,int obs,int ess,int method) {
    // obs and ess both enter the seed: each ESS replicate has fresh draws.
    // Separate method IDs for Jones directions give separate random streams.
    // No grid index: common random numbers make prior-mean comparisons paired.
    return mix(c.sampling_seed^mix(obs+1)^mix(uint64_t(ess+1)<<20)^mix(method+100));
}
Normal target(const Config& c,double mu0,int k,double sum) {
    const double precision=1/c.tau2+k;
    return {(mu0/c.tau2+sum)/precision,1/precision};
}
Normal baseline(int k,double sum) {
    if(k<1) throw std::runtime_error("Flat baseline requires a positive sample size");
    return {sum/k,1./k};
}
double kl(const Normal& q,const Normal& p) {
    const double r=q.variance/p.variance;
    return .5*(r-1-std::log(r)+std::pow(q.mean-p.mean,2)/p.variance);
}
// Exact 2-Wasserstein distance between two Gaussians.
double w2(const Normal& p,const Normal& q) {
    return std::hypot(p.mean-q.mean,std::sqrt(p.variance)-std::sqrt(q.variance));
}
Minimum minimum(const Curve& curve) {
    double best=INF;std::vector<double> ties;
    for(const auto& [m,loss]:curve)if(std::isfinite(loss)){
        if(loss<best){best=loss;ties.clear();}
        if(loss==best)ties.push_back(m);
    }
    if(ties.empty())return {};
    const size_t n=ties.size();
    return {n%2?ties[n/2]:.5*(ties[n/2-1]+ties[n/2]),best};
}
// Running sums of iid Y_1..Y_length ~ N(mean, sd^2).
std::vector<double> predictive_prefix(double mean,double sd,int length,std::mt19937_64& rng) {
    std::vector<double> sums(length+1,0);
    std::normal_distribution<double> draw(mean,sd);
    for(int k=1;k<=length;++k) sums[k]=sums[k-1]+draw(rng);
    return sums;
}
Result estimate(const Config& c,const Data& data,int g,int obs,int ess,int method=-1) {
    Result r; std::array<Curve,4> curves; const double mu0=mu_at(c,g), reference=data.sum/c.N;
    const auto qb=baseline(c.N,data.sum), qp=target(c,mu0,c.N,data.sum);
    if(method<0 || method==0) {
    // Exact expectation of data-independent curvature, including proper m=0.
    for(int m=0;m<=c.ess_max;++m) curves[0][m]=std::abs(1/c.tau2-(1/c.morita_variance+m));
    r.best[0]=minimum(curves[0]);
    }

    if(method<0 || method==1) {

    // Expected posterior MSE, estimated by averaging over theta_draws separate theta*
    // draws from the observed baseline posterior (same draws for target and baseline).
    std::mt19937_64 rh_rng(seed(c,obs,ess,1));
    std::normal_distribution<double> theta_draw(qb.mean,std::sqrt(qb.variance));
    auto mse=[&](double theta_star,int k,double precision,double weighted_mean){
        const double den=k+precision,bias=weighted_mean+k*theta_star-reference*den;
        return 1/den+(k+bias*bias)/(den*den);
    };
    double rh_target=0;
    std::vector<double> rh_baseline(2*c.ess_max+1,0.);
    for(int d=0;d<c.theta_draws;++d){
        const double theta_star=theta_draw(rh_rng);
        rh_target+=mse(theta_star,c.N,1/c.tau2,mu0/c.tau2);
        for(int m=-c.ess_max;m<=c.ess_max;++m)rh_baseline[m+c.ess_max]+=mse(theta_star,c.N+m,0,0);
    }
    rh_target/=c.theta_draws;
    for(int m=-c.ess_max;m<=c.ess_max;++m)
        curves[1][m]=std::abs(rh_target-rh_baseline[m+c.ess_max]/c.theta_draws);
    r.best[1]=minimum(curves[1]);
    }

    if(method<0 || method==2) {

    // Lin: one direct draw of Y_1..Y_{N+ess_max} per ESS replicate from the observed
    // baseline posterior predictive N(qb.mean, 1+qb.variance).
    std::mt19937_64 lin_rng(seed(c,obs,ess,2));
    const auto lin=predictive_prefix(qb.mean,std::sqrt(1+qb.variance),c.N+c.ess_max,lin_rng);
    for(int m=-c.ess_max;m<=c.ess_max;++m)
        curves[2][m]=kl(qb,target(c,mu0,c.N-m,lin[c.N-m]));
    r.best[2]=minimum(curves[2]);
    }

    if(method<0 || method==3) {

    // Jones (Algorithm 2): one target-posterior latent mean per ESS replicate,
    // shared across all candidate sizes and both augmentation directions.
    std::mt19937_64 latent_rng(seed(c,obs,ess,5));
    std::normal_distribution<double> latent(qp.mean,std::sqrt(qp.variance));
    const double mu_star=latent(latent_rng);
    std::mt19937_64 positive_rng(seed(c,obs,ess,3)),negative_rng(seed(c,obs,ess,4));
    std::normal_distribution<double> positive_noise(0,1),negative_noise(0,1);
    Curve plus,minus;
    for(int m=0;m<=c.ess_max;++m) {
        // Exact sufficient-statistic draws for fresh, non-nested datasets:
        // sum(Y_1,...,Y_m) | mu_star ~ N(m*mu_star,m), since sigma^2=1.
        const double positive_sum=m?m*mu_star+std::sqrt(double(m))*positive_noise(positive_rng):0;
        const double negative_sum=m?m*mu_star+std::sqrt(double(m))*negative_noise(negative_rng):0;
        if(m==0)plus[m]=minus[m]=w2(qp,qb);
        else{
            plus[m]=w2(qp,baseline(c.N+m,data.sum+positive_sum));
            minus[m]=w2(qb,target(c,mu0,c.N+m,data.sum+negative_sum));
        }
        curves[3][m]=plus[m];
        if(m) curves[3][-m]=minus[m]; // Both m=0 distances are identical.
    }
    r.best[3]=minimum(curves[3]);
    }

    return r;
}
Config parse_simulation(int argc,char** argv){
    Config c;bool explicit_max=false;
    for(int i=1;i<argc;++i){
        const std::string k=argv[i];
        if(k=="--help"){
            std::cout<<R"HELP(Gaussian comparison: SIMULATION ONLY
--N 20 --ess-max 19 --grid 201 --mu-min -4 --mu-max 4
--tau2 0.2 (fixed) --morita-variance 1000000
--obs-reps 50 --ess-reps 200 --theta-draws 1000
--true-mean 0 --true-sd 1
--data-seed 20261015 --sampling-seed 20261031
--n-jobs INT (default available cores minus one) --progress-messages 10
--save-csv yes|no (default yes)
--csv-name Gaussian_comparison.csv --output-dir PATH
--mode simulate (optional compatibility flag)
All replicate ESS values and simulation metadata are saved to CSV.
No PDF is produced. Run Gaussian_comparison_plot separately to plot that CSV.
With --save-csv no, results remain in memory and are discarded after the run.
)HELP";std::exit(0);
        }
        if(++i==argc)throw std::runtime_error("Missing value for "+k);
        const std::string v=argv[i];
        if(k=="--N")c.N=integer(v);
        else if(k=="--ess-max"){c.ess_max=integer(v);explicit_max=true;}
        else if(k=="--grid")c.grid=integer(v);
        else if(k=="--mu-min")c.mu_min=real(v);
        else if(k=="--mu-max")c.mu_max=real(v);
        else if(k=="--tau2"){if(real(v)!=Config::tau2)throw std::runtime_error("tau2 is fixed at 0.2");}
        else if(k=="--morita-variance")c.morita_variance=real(v);
        else if(k=="--obs-reps")c.obs_reps=integer(v);
        else if(k=="--ess-reps")c.ess_reps=integer(v);
        else if(k=="--theta-draws")c.theta_draws=integer(v);
        else if(k=="--true-mean")c.true_mean=real(v);
        else if(k=="--true-sd")c.true_sd=real(v);
        else if(k=="--data-seed")c.data_seed=unsigned_number(v);
        else if(k=="--sampling-seed")c.sampling_seed=unsigned_number(v);
        else if(k=="--n-jobs"||k=="--n_jobs"||k=="--jobs")c.n_jobs=integer(v);
        else if(k=="--progress-messages")c.progress_messages=integer(v);
        else if(k=="--output-dir")c.output_dir=v;
        else if(k=="--csv-name")c.csv_name=v;
        else if(k=="--save-csv"){
            if(v!="yes"&&v!="no")throw std::runtime_error("save-csv must be yes or no");
            c.save_csv=v=="yes";
        }
        else if(k=="--mode"){
            if(v!="simulate")throw std::runtime_error("Use Gaussian_comparison_plot for plot-only work");
        }
        else throw std::runtime_error("Unknown simulation option: "+k);
    }
    if(!explicit_max)c.ess_max=c.N-1;
    validate_simulation(c);
    if(c.csv_name.empty()||fs::path(c.csv_name).filename()!=c.csv_name||fs::path(c.csv_name).extension()!=".csv")
        throw std::runtime_error("csv-name must be a filename ending in .csv");
    return c;
}

int main(int argc,char** argv) {
    try {
        const Config c=parse_simulation(argc,argv);
        const auto start=Clock::now();
        const std::size_t tasks=result_count(c);
        const char* separator="===============================================";
        std::cout<<separator<<"\nGaussian-mean parametric model comparison\n"<<separator
            <<"\nData: X~N("<<c.true_mean<<","<<c.true_sd*c.true_sd<<")"
            <<"\nTarget prior: N(mu0, tau0^2)"
            <<"\nBaseline prior: flat Jeffreys prior for the mean"
            <<"\nMethods: Morita et al. [2008], Lin et al. [2007], Reimherr et al. [2014], Jones et al. [2022]"
            <<"\n"<<separator
            <<"\nSample size: N = "<<c.N
            <<"\nPrior grid: "<<c.grid<<" x 1 = "<<c.grid<<" points"
            <<"\n   mu0: ["<<c.mu_min<<", "<<c.mu_max<<"]"
            <<"\n   tau0^2: "<<c.tau2<<" (fixed)"
            <<"\nTotal workers used: up to "<<c.n_jobs
            <<"\nSaved file(s) location: "<<fs::absolute(c.output_dir).lexically_normal().string()
            <<"\n"<<separator<<"\n"<<std::flush;
        std::vector<Data> data(c.obs_reps);
        for(int o=0;o<c.obs_reps;++o) {
            std::mt19937_64 rng(mix(c.data_seed^mix(o+1)));
            std::normal_distribution<double> draw(c.true_mean,c.true_sd);
            data[o].x.resize(c.N);
            for(double& x:data[o].x) {x=draw(rng);data[o].sum+=x;}
        }
        std::vector<Result> results(tasks);
        unsigned peak_workers=0;
        const std::array<std::string,4> labels={"MR","RH","LIN","Jones"};
        for(int method:{0,2,1,3}) {
            std::cout<<"\n"<<labels[method]<<" method progression:\n\n"<<std::flush;
            const auto method_start=Clock::now();
            const std::size_t method_tasks=method==0?std::size_t(c.grid):tasks;
            const int n_jobs=int(std::min(method_tasks,std::size_t(c.n_jobs)));
            const int checkpoints=int(std::min(method_tasks,std::size_t(c.progress_messages)));
            std::atomic<std::size_t> next{0};std::atomic<bool> failed{false};
            std::atomic<unsigned> used{0};
            std::mutex lock;std::exception_ptr error;std::size_t completed=0;int checkpoint=1;
            auto worker=[&]() {
                bool counted=false;
                try {
                    while(!failed.load()) {
                        const std::size_t task=next.fetch_add(1);if(task>=method_tasks)break;
                        if(!counted){++used;counted=true;}
                        if(method==0) {
                            // Morita is independent of observed data and ESS replication.
                            const int g=int(task);
                            const auto value=estimate(c,data[0],g,0,0,method).best[method];
                            for(int o=0;o<c.obs_reps;++o)
                                for(int e=0;e<c.ess_reps;++e)
                                    results[index_of(c,g,o,e)].best[method]=value;
                        } else {
                            const int e=int(task%c.ess_reps),o=int((task/c.ess_reps)%c.obs_reps),
                                      g=int(task/(std::size_t(c.ess_reps)*c.obs_reps));
                            results[task].best[method]=estimate(c,data[o],g,o,e,method).best[method];
                        }
                        std::lock_guard<std::mutex> guard(lock);++completed;
                        while(checkpoint<checkpoints && completed>=(method_tasks*checkpoint+checkpoints-1)/checkpoints) {
                            const double elapsed=std::chrono::duration<double>(Clock::now()-method_start).count()/60;
                            const double remaining=elapsed*(method_tasks-completed)/completed;
                            std::cout<<"Progress ["<<labels[method]<<"]: "<<std::lround(100.*checkpoint/checkpoints)
                                <<"%, time elapsed: "<<std::fixed<<std::setprecision(2)<<elapsed
                                <<" mins, estimated time left: "<<remaining<<" mins\n"<<std::flush;
                            ++checkpoint;
                        }
                    }
                } catch(...) {std::lock_guard<std::mutex> guard(lock);if(!error)error=std::current_exception();failed=true;}
            };
            std::vector<std::thread> threads;
            try {for(int j=0;j<n_jobs;++j)threads.emplace_back(worker);}
            catch(...) {failed=true;for(auto& t:threads)t.join();throw;}
            for(auto& t:threads)t.join();if(error)std::rethrow_exception(error);
            const double elapsed=std::chrono::duration<double>(Clock::now()-method_start).count()/60;
            peak_workers=std::max(peak_workers,used.load());
            std::cout<<"Progress ["<<labels[method]<<"]: 100%, time elapsed: "<<std::fixed<<std::setprecision(2)
                <<elapsed<<" mins, estimated time left: 0.00 mins\n"
                <<"Total time taken: "<<elapsed<<" mins, workers used: "<<used.load()<<"\n"<<std::flush;
        }
        if(c.save_csv)save_results_csv(c,results);
        else std::cout<<"CSV saving disabled; no result files written.\n";
        std::cout<<separator<<"\n\nTotal time elapsed with "<<peak_workers<<" worker(s): "
            <<std::fixed<<std::setprecision(2)<<std::chrono::duration<double>(Clock::now()-start).count()/60
            <<" mins\nSimulation complete\n"<<std::flush;
        return 0;
    } catch(const std::exception& e) {std::cerr<<"Error: "<<e.what()<<'\n';return 1;}
}
