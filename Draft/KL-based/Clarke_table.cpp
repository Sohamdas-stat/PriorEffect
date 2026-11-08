/*
Clarke_table.cpp: Clarke Gaussian ESS table.
Default settings: obs_reps=100, ess_reps=1, exhaustive multisets, ess_max_clarke=8.
Each of 100 standard-normal observed datasets is shared across all prior settings
and its ESS repetitions. Data seed: 20260920. Truncation alpha=0.05.
Unique unordered multisets are considered in decreasing multiplicity order:
for m=5, (5), (4,1), (3,2), (3,1,1), (2,2,1), (2,1,1,1), (1,1,1,1,1).
The target marginal prior is Gaussian. The baseline is flat for known variance
and proportional to 1/sigma2 for unknown variance; unknown variance is integrated
out. Only the baseline posterior is normalized on its own HDR for truncated KL.
The target prior stays untruncated; search sizes run from 2 through ess_max_clarke. Exact expressions are used when available, otherwise quadrature.
With --save yes, output_dir/Clarke_table.csv and Clarke_table.txt are written. Configuration and observed data are
included in the CSV; the LaTeX table is generated from the same summary values.
--train T computes, saves and prints Table 1; --train F reads and prints the
existing summary CSV without recomputing. Command-line options can override defaults.
Build using C++17 and -pthread; output_dir is relative to the working directory.
N=20 multiset counts: m=5:42504; m=6:177100; m=7:657800; m=8:2220075.
*/

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <exception>
#include <cstdint>
#include <fstream>
#include <filesystem>
#include <set>
#include <cctype>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#if defined(__APPLE__) || defined(__linux__)
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#endif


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

const std::string SUMMARY_FILENAME = "Clarke_table.csv";

constexpr double PI = 3.141592653589793238462643383279502884;

struct Config {
    int N = 20;
    int ess_max = 8;
    int obs_replications = 100;
    int ess_replications = 1;
    // Maximum number of unique unordered multisets considered for each size m.
    int progress_messages = 10;
    int quadrature_order = 128;
    int L = 5000;
    int burn_in = 500;
    int jobs = 30;
    uint64_t data_seed = 20260920; // 2026-09-20 (YYYYMMDD), observation master seed
    double true_mean = 0.0;
    double true_sd = 1.0;
    double student_df = 5.0;
    double prior_variance = 0.2;
    double baseline_mean = 0.0;
    double baseline_variance = 1.0e8;
    double alpha = 0.05;
    std::string data_distribution = "normal";
    std::string baseline = "jeffreys";
    bool train = true;
    bool save = true;
    std::string data_file;
    std::vector<double> prior_sds;
    std::vector<double> prior_variances; // Expanded Cartesian grid, aligned with prior_means.
    std::string output_dir;
    std::vector<double> prior_means{0.0, 1.0, 2.0, 3.0};
};

struct CandidateStats {
    double mean = 0.0;
    double sse = 0.0;
};

using Multiset = std::vector<int>;

struct Result {
    int obs_rep = 0;
    int ess_rep = 0;
    int prior_index = 0;
    double prior_mean = 0.0;
    double prior_variance = 0.0;
    std::string variance_case;
    std::string method;
    int ess = 0;
    double min_loss = 0.0;
    int selected_candidate = 0;
    uint64_t data_stream_seed = 0;
};

uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

uint64_t stream_seed(uint64_t base, uint64_t a, uint64_t b = 0) {
    return splitmix64(base ^ splitmix64(a + 0x100000001b3ULL) ^ splitmix64(b));
}

std::vector<double> parse_doubles(const std::string& text) {
    std::vector<double> out;
    std::stringstream ss(text);
    std::string token;
    while (std::getline(ss, token, ',')) out.push_back(std::stod(token));
    if (out.empty()) throw std::runtime_error("prior-means cannot be empty");
    return out;
}

void usage(const char* name) {
    std::cout
        << "Usage: " << name << " [options]\n"
        << "  --N INT                         observed sample size (default 20)\n"
        << "  --ess_max_clarke INT            maximum m (default 8; exhaustive search)\n"
        << "  --obs-replications INT          fixed datasets (default 100)\n"
        << "  --ess-replications INT          ESS repeats/dataset (default 1)\n"
        << "  Aliases: --obs_reps, --ess_reps, --ess-max, --ess_max\n"
        << "  --data-seed UINT64              fixed dataset master seed\n"
        << "  --distribution normal|student_t|laplace\n"
        << "  --true-mean FLOAT --true-sd FLOAT --student-df FLOAT\n"
        << "  --prior-means CSV               e.g. 0,1,2,3\n"
        << "  --prior-sds CSV                  Cartesian product with prior-means; overrides prior-variance\n"
        << "  --data-file PATH                 optional N*obs-reps whitespace/comma-separated observations\n"
        << "  --save yes|no                    save CSV and LaTeX .txt (default yes)\n"
        << "  --sigma FLOAT                   alias for true-sd (known model SD and generated data SD)\n"
        << "  --prior-variance FLOAT           default 0.2\n"
        << "  --baseline jeffreys|gaussian     default jeffreys; Gaussian is legacy mode\n"
        << "  --baseline-mean FLOAT            default 0 (Gaussian mode only)\n"
        << "  --baseline-variance FLOAT        default 1e8 (Gaussian mode only)\n"
        << "  --alpha FLOAT                    truncation tail mass (default 0.05)\n"
        << "  --quadrature-order INT           truncated t-normal rule (default 128)\n"
        << "  --L INT --burn-in INT            recorded MCMC controls (unused here)\n"
        << "  --jobs INT                       parallel grid workers (default 30)\n"
        << "  --progress-messages INT          fixed checkpoint count (default 10)\n"
        << "  --train T|F                     simulate (T, default) or reload saved results (F)\n"
        << "  --output-dir PATH               default: output_dir in working directory\n";
}

Config parse_args(int argc, char** argv) {
    Config c;
    c.output_dir = "output_dir";
    for (int i = 1; i < argc; ++i) {
        std::string key = argv[i];
        if (key == "--help" || key == "-h") { usage(argv[0]); std::exit(0); }
        if (i + 1 >= argc) throw std::runtime_error("missing value after " + key);
        std::string value = argv[++i];
        if (key == "--train") {
            std::transform(value.begin(), value.end(), value.begin(),
                           [](unsigned char ch) { return std::tolower(ch); });
            if (value == "t" || value == "true" || value == "1") c.train = true;
            else if (value == "f" || value == "false" || value == "0") c.train = false;
            else throw std::runtime_error("train must be T/F or true/false");
        }
        else if (key == "--N") c.N = std::stoi(value);
        else if (key == "--ess_max_clarke" || key == "--ess-max-clarke" || key == "--ess-max" || key == "--ess_max") c.ess_max = std::stoi(value);
        else if (key == "--obs-replications" || key == "--obs-reps" || key == "--obs_reps") c.obs_replications = std::stoi(value);
        else if (key == "--ess-replications" || key == "--ess-reps" || key == "--ess_reps") c.ess_replications = std::stoi(value);
        else if (key == "--truncation-domain") {
            if (value != "baseline-posterior-HDR")
                throw std::runtime_error("only baseline-posterior-HDR truncation is supported");
        }
        else if (key == "--data-seed") c.data_seed = std::stoull(value);
        else if (key == "--distribution") c.data_distribution = value;
        else if (key == "--true-mean") c.true_mean = std::stod(value);
        else if (key == "--true-sd" || key == "--sigma") c.true_sd = std::stod(value);
        else if (key == "--student-df") c.student_df = std::stod(value);
        else if (key == "--prior-means") c.prior_means = parse_doubles(value);
        else if (key == "--data-file") c.data_file = value;
        else if (key == "--prior-sds") c.prior_sds = parse_doubles(value);
        else if (key == "--save") {
            if (value == "yes") c.save = true;
            else if (value == "no") c.save = false;
            else throw std::runtime_error("save must be yes or no");
        }
        else if (key == "--prior-variance") c.prior_variance = std::stod(value);
        else if (key == "--baseline") c.baseline = value;
        else if (key == "--baseline-mean") c.baseline_mean = std::stod(value);
        else if (key == "--baseline-variance") c.baseline_variance = std::stod(value);
        else if (key == "--alpha") c.alpha = std::stod(value);
        else if (key == "--quadrature-order") c.quadrature_order = std::stoi(value);
        else if (key == "--L") c.L = std::stoi(value);
        else if (key == "--burn-in") c.burn_in = std::stoi(value);
        else if (key == "--jobs") c.jobs = std::stoi(value);
        else if (key == "--progress-messages") c.progress_messages = std::stoi(value);
        else if (key == "--output-dir") c.output_dir = value;
        else throw std::runtime_error("unknown option: " + key);
    }
    return c;
}

void validate(Config& c) {
    if (c.baseline != "jeffreys" && c.baseline != "gaussian")
        throw std::runtime_error("baseline must be jeffreys or gaussian");
    if (c.N != 20) {
        std::cerr << "Run note: guideline N=20 overridden with N=" << c.N << ".\n";
    }
    if (c.N < 4) throw std::runtime_error("N must be at least 4");
    if (c.ess_max < 2)
        throw std::runtime_error("ess_max_clarke must be at least 2");
    if (c.obs_replications < 1 || c.ess_replications < 1)
        throw std::runtime_error("all replication counts must be positive");
    if (!(c.true_sd > 0.0) || !(c.prior_variance > 0.0) || !(c.baseline_variance > 0.0))
        throw std::runtime_error("true-sd and both prior variances must be positive");
    if (!(c.alpha > 0.0 && c.alpha < 1.0)) throw std::runtime_error("alpha must be in (0,1)");
    if (c.data_distribution != "normal" && c.data_distribution != "student_t" &&
        c.data_distribution != "laplace") throw std::runtime_error("unsupported distribution");
    if (c.data_distribution == "student_t" && c.student_df <= 2.0)
        throw std::runtime_error("student-df must exceed 2 so true-sd is defined");
    if (c.quadrature_order < 8) throw std::runtime_error("quadrature-order must be >= 8");
    if (c.L <= 0 || c.burn_in < 0) throw std::runtime_error("invalid L or burn-in");
    for (double mean : c.prior_means)
        if (!std::isfinite(mean)) throw std::runtime_error("prior means must be finite");
    const bool fixed_variance = c.prior_sds.empty();
    if (fixed_variance) c.prior_sds.push_back(std::sqrt(c.prior_variance));
    const auto means = c.prior_means;
    c.prior_means.clear();
    for (double mean : means) for (double sd : c.prior_sds) {
        if (!(sd > 0) || !std::isfinite(sd*sd)) throw std::runtime_error("prior SDs must be finite and positive");
        c.prior_means.push_back(mean);
        c.prior_variances.push_back(fixed_variance ? c.prior_variance : sd*sd);
    }
    if (c.jobs < 1) c.jobs = 1;
    const int tasks = static_cast<int>(c.prior_means.size());
    c.jobs = std::min(c.jobs, tasks);

}

double draw_distribution(std::mt19937_64& rng, const Config& c, bool force_model_normal) {
    if (force_model_normal || c.data_distribution == "normal") {
        return std::normal_distribution<double>(c.true_mean, c.true_sd)(rng);
    }
    if (c.data_distribution == "student_t") {
        const double scale = c.true_sd * std::sqrt((c.student_df - 2.0) / c.student_df);
        return c.true_mean + scale * std::student_t_distribution<double>(c.student_df)(rng);
    }
    const double scale = c.true_sd / std::sqrt(2.0);
    const double u = std::generate_canonical<double, 64>(rng) - 0.5;
    return c.true_mean - scale * std::copysign(std::log1p(-2.0 * std::abs(u)), u);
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

double student_quantile(double p, double df) {
    if (!(p > 0.0 && p < 1.0)) throw std::runtime_error("student quantile p outside (0,1)");
    if (p == 0.5) return 0.0;
    if (p < 0.5) return -student_quantile(1.0 - p, df);
    double lo = 0.0, hi = 1.0;
    while (student_cdf(hi, df) < p) hi *= 2.0;
    for (int i = 0; i < 100; ++i) {
        const double mid = 0.5 * (lo + hi);
        if (student_cdf(mid, df) < p) lo = mid; else hi = mid;
    }
    return 0.5 * (lo + hi);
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

double normal_log_interval(double lower, double upper, double mean, double sd) {
    const double a = (lower - mean) / sd, b = (upper - mean) / sd;
    double mass;
    if (b <= 0.0) {
        mass = 0.5 * (std::erfc(-b / std::sqrt(2.0)) - std::erfc(-a / std::sqrt(2.0)));
    } else if (a >= 0.0) {
        mass = 0.5 * (std::erfc(a / std::sqrt(2.0)) - std::erfc(b / std::sqrt(2.0)));
    } else {
        mass = 1.0 - 0.5 * std::erfc(b / std::sqrt(2.0)) - 0.5 * std::erfc(-a / std::sqrt(2.0));
    }
    return std::log(std::max(mass, std::numeric_limits<double>::min()));
}

double known_original_loss(double qmean, double qvar, double prior_mean, double prior_var) {
    const double d = qmean - prior_mean;
    return 0.5 * (std::log(prior_var / qvar) + (qvar + d * d) / prior_var - 1.0);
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
double known_truncated_loss(double qmean,double qvar,double prior_mean,double prior_var,double alpha) {
    const double z=normal_cutoff(alpha), p=1-alpha;
    const double K=1-2*z*std::exp(-z*z/2)/std::sqrt(2*PI)/p;
    const double d=qmean-prior_mean;
    return .5*std::log(prior_var/qvar)+d*d/(2*prior_var)-std::log(p)
           +.5*K*(qvar/prior_var-1);
}

double unknown_original_loss(double qmean, double qscale, double df,
                             double prior_mean, double prior_var) {
    const double entropy = std::log(qscale) + 0.5 * std::log(df)
        + std::lgamma(0.5 * df) + std::lgamma(0.5) - std::lgamma(0.5 * (df + 1.0))
        + 0.5 * (df + 1.0) * (digamma(0.5 * (df + 1.0)) - digamma(0.5 * df));
    const double qvar = df * qscale * qscale / (df - 2.0);
    const double d = qmean - prior_mean;
    return -entropy + 0.5 * std::log(2.0 * PI * prior_var) + 0.5 * (qvar + d * d) / prior_var;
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
    double last_v=std::numeric_limits<double>::infinity(),last_j=std::numeric_limits<double>::infinity();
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

double unknown_truncated_loss(double qmean,double qscale,double df,double prior_mean,
                              double prior_var,double alpha,
                              const std::vector<double>& nodes,const std::vector<double>&) {
    using Key=std::tuple<int,double,int>;
    thread_local std::map<Key,Constants> cache;
    const Key key{int(df),alpha,int(nodes.size())};
    auto it=cache.find(key);
    if(it==cache.end()) it=cache.emplace(key,t_constants(int(df),alpha,int(nodes.size()))).first;
    const auto& c=it->second;
    const double d=qmean-prior_mean;
    return .5*std::log(2*PI*prior_var)-std::log(qscale)-c.entropy
           +(d*d+qscale*qscale*c.variance)/(2*prior_var);
}

void integer_partitions(int remaining, int maximum, std::vector<int>& current,
                        std::vector<std::vector<int>>& output) {
    if (remaining == 0) { output.push_back(current); return; }
    for (int next = std::min(remaining, maximum); next >= 1; --next) {
        current.push_back(next);
        integer_partitions(remaining - next, next, current, output);
        current.pop_back();
    }
}

void assign_partition(const std::vector<int>& partition, int block, int N,
                      std::vector<int>& chosen, std::vector<bool>& used,
                      std::vector<Multiset>& output) {
    if (block == static_cast<int>(partition.size())) {
        std::vector<int> counts(N, 0);
        for (size_t j = 0; j < chosen.size(); ++j) counts[chosen[j]] = partition[j];
        Multiset values;
        for (int i = 0; i < N; ++i)
            for (int k = 0; k < counts[i]; ++k) values.push_back(i);
        output.push_back(std::move(values));
        return;
    }
    // Canonical ordering for equal multiplicities removes permutations of the
    // same multiset without building a separate duplicate-filtering container.
    int first = 0;
    if (block > 0 && partition[block] == partition[block - 1]) first = chosen.back() + 1;
    for (int index = first; index < N; ++index) {
        if (used[index]) continue;
        used[index] = true;
        chosen.push_back(index);
        assign_partition(partition, block + 1, N, chosen, used, output);
        chosen.pop_back();
        used[index] = false;
    }
}

std::vector<std::vector<Multiset>> generate_multisets(const Config& c) {
    std::vector<std::vector<Multiset>> by_m(c.ess_max + 1);
    for (int m = 2; m <= c.ess_max; ++m) {
        std::vector<std::vector<int>> partitions;
        std::vector<int> current;
        // Descending multiplicity partitions: for m=5, (5), (4,1), (3,2), ... .
        // Enumerate a whole pattern before moving to the next, without a cap.
        integer_partitions(m, m, current, partitions);
        for (const auto& partition : partitions) {
            std::vector<int> chosen;
            std::vector<bool> used(c.N, false);
            assign_partition(partition, 0, c.N, chosen, used, by_m[m]);
        }
    }
    return by_m;
}

std::vector<std::vector<CandidateStats>> make_candidates(
    const Config& c, const std::vector<double>& observed,
    const std::vector<std::vector<Multiset>>& multisets) {
    std::vector<std::vector<CandidateStats>> by_m(c.ess_max + 1);
    for (int m = 2; m <= c.ess_max; ++m) {
        by_m[m].reserve(multisets[m].size());
        for (const auto& indices : multisets[m]) {
            CandidateStats cs;
            for (int index : indices) cs.mean += observed[index];
            cs.mean /= m;
            for (int index : indices) {
                const double d = observed[index] - cs.mean;
                cs.sse += d * d;
            }
            if (std::all_of(indices.begin(), indices.end(), [&](int index) {
                    return observed[index] == observed[indices.front()];
                })) cs.sse = 0.0;
            by_m[m].push_back(cs);
        }
    }
    return by_m;
}

std::pair<int, std::pair<double, int>> select_ess(
    const Config& c, const std::vector<std::vector<CandidateStats>>& candidates,
    double prior_mean, bool unknown, bool truncated,
    const std::vector<double>& nodes, const std::vector<double>& weights) {
    const int m_min = 2;
    int best_m = m_min, best_candidate = -1;
    double best_loss = std::numeric_limits<double>::infinity();
    for (int m = m_min; m <= c.ess_max; ++m) {
        double loss_at_m = std::numeric_limits<double>::infinity();
        int candidate_at_m = -1;
        for (int r = 0; r < static_cast<int>(candidates[m].size()); ++r) {
            const auto& cs = candidates[m][r];
            double loss;
            const double sigma2 = c.true_sd * c.true_sd;
            if (!unknown) {
                const double qvar = c.baseline == "jeffreys" ? sigma2 / m
                    : 1.0 / (1.0 / c.baseline_variance + m / sigma2);
                const double qmean = c.baseline == "jeffreys" ? cs.mean
                    : qvar * (c.baseline_mean / c.baseline_variance + m * cs.mean / sigma2);
                loss = truncated
                    ? known_truncated_loss(qmean, qvar, prior_mean, c.prior_variance, c.alpha)
                    : known_original_loss(qmean, qvar, prior_mean, c.prior_variance);
            } else {
                double qmean, df, qscale;
                if (c.baseline == "jeffreys") {
                    // Reference/independence Jeffreys prior: pi(mu,sigma2) proportional to 1/sigma2.
                    // A constant pseudo-sample has an improper posterior. Check the original
                    // indices through equality of values in make_candidates, avoiding roundoff SSE.
                    if (!(cs.sse > 0.0)) continue;
                    qmean = cs.mean;
                    df = static_cast<double>(m - 1);
                    qscale = std::sqrt(cs.sse / (m * df));
                    // The t_2 posterior is proper but its KL to a Gaussian is infinite.
                    if (!truncated && df <= 2.0) continue;
                } else {
                    const double kappa0 = 1.0 / c.baseline_variance;
                    const double kappa = kappa0 + m;
                    qmean = (kappa0 * c.baseline_mean + m * cs.mean) / kappa;
                    const double center = cs.mean - c.baseline_mean;
                    const double beta = 0.5 * (cs.sse + kappa0 * m * center * center / kappa);
                    if (!(beta > 0.0)) continue;
                    df = static_cast<double>(m);
                    qscale = std::sqrt(2.0 * beta / (m * kappa));
                }
                loss = truncated
                    ? unknown_truncated_loss(qmean, qscale, df, prior_mean, c.prior_variance,
                                             c.alpha, nodes, weights)
                    : unknown_original_loss(qmean, qscale, df, prior_mean, c.prior_variance);
            }
            if (std::isfinite(loss) && loss < loss_at_m) { loss_at_m = loss; candidate_at_m = r; }
        }
        if (loss_at_m < best_loss) { best_loss = loss_at_m; best_m = m; best_candidate = candidate_at_m; }
    }
    if (!std::isfinite(best_loss) || best_candidate < 0)
        return {0, {std::numeric_limits<double>::infinity(), -1}};
    return {best_m, {best_loss, best_candidate}};
}

std::string join_doubles(const std::vector<double>& values) {
    std::ostringstream out;
    for (size_t i = 0; i < values.size(); ++i) { if (i) out << ','; out << values[i]; }
    return out.str();
}

double memory_mb() {
#if defined(__APPLE__) || defined(__linux__)
    rusage r{};
    if (getrusage(RUSAGE_SELF, &r) == 0) {
#if defined(__APPLE__)
        return static_cast<double>(r.ru_maxrss) / (1024.0 * 1024.0);
#else
        return static_cast<double>(r.ru_maxrss) / 1024.0;
#endif
    }
#endif
    return std::numeric_limits<double>::quiet_NaN();
}

void ensure_directory(const std::string& path) {
    std::filesystem::create_directories(path);
}

struct SummaryKey {
    int prior_index;
    std::string variance_case;
    std::string method;
    bool operator<(const SummaryKey& other) const {
        return std::tie(prior_index, variance_case, method)
             < std::tie(other.prior_index, other.variance_case, other.method);
    }
};

std::pair<double, double> mean_sd(const std::vector<double>& x) {
    for(double v:x) if(!std::isfinite(v)) {
        const double nan=std::numeric_limits<double>::quiet_NaN();
        return {nan,nan};
    }
    const double mean = std::accumulate(x.begin(), x.end(), 0.0) / x.size();
    double ss = 0.0;
    for (double v : x) { const double d = v - mean; ss += d * d; }
    const double sd = x.size() > 1 ? std::sqrt(ss / (x.size() - 1.0)) : 0.0;
    return {mean, sd};
}

std::pair<double, double> summary_at(const std::map<SummaryKey, std::vector<double>>& g,
                                     int p, const std::string& variance_case,
                                     const std::string& method) {
    auto it = g.find(SummaryKey{p, variance_case, method});
    if (it == g.end()) throw std::runtime_error("missing summary cell");
    return mean_sd(it->second);
}

// Store the actual observed data in the final CSV, avoiding auxiliary files.
std::string serialize_observations(const std::vector<std::vector<double>>& datasets) {
    std::ostringstream out;
    out << std::setprecision(17);
    for (size_t r = 0; r < datasets.size(); ++r) {
        if (r) out << '|';
        for (size_t i = 0; i < datasets[r].size(); ++i) {
            if (i) out << ';';
            out << datasets[r][i];
        }
    }
    return out.str();
}

const std::string SUMMARY_METADATA_HEADER =
    ",ess_search_min,ess_search_max,exhaustive,obs_replications,ess_replications,alpha,N,data_seed,baseline,"
    "truncation_domain,quadrature_order,data_distribution,true_mean,true_sd,observed_data";

void write_summary_metadata(std::ostream& out, const Config& c, const std::string& observed) {
    out << ',' << 2 << ',' << c.ess_max << ',' << 1 << ',' << c.obs_replications << ','
        << c.ess_replications << ',' << c.alpha << ',' << c.N << ',' << c.data_seed << ','
        << c.baseline << ",baseline-posterior-HDR," << c.quadrature_order << ',' << c.data_distribution
        << ',' << c.true_mean << ',' << c.true_sd << ',' << observed << '\n';
}

// Read and print the final CSV; no sidecar files or rewrites are required.
void report_summary(const Config& c, std::istream& in, const std::string& path, bool simulation_skipped) {
    const auto split = [](const std::string& line) {
        std::vector<std::string> fields;
        std::stringstream stream(line);
        std::string field;
        while (std::getline(stream, field, ',')) fields.push_back(field);
        return fields;
    };
    std::string line;
    if (!std::getline(in, line)) throw std::runtime_error("empty summary CSV");
    const auto header = split(line);
    std::vector<size_t> numeric;
    size_t search_column = header.size();
    for (size_t j = 0; j < header.size(); ++j) {
        if (header[j] == "ess_mean" || header[j] == "ess_sd" ||
            header[j].find("_mean") != std::string::npos ||
            header[j].find("_sd") != std::string::npos) numeric.push_back(j);
        if (header[j] == "ess_search_max") search_column = j;
    }
    if (numeric.empty() || search_column == header.size())
        throw std::runtime_error("unrecognized summary CSV schema");
    const auto column = [&](const std::string& name) {
        const auto found = std::find(header.begin(), header.end(), name);
        if (found == header.end()) throw std::runtime_error("missing CSV column: " + name);
        return static_cast<size_t>(found - header.begin());
    };
    if (std::find(header.begin(),header.end(),"exhaustive")==header.end())
        throw std::runtime_error("Legacy table CSV lacks exhaustive-search metadata; rerun with --train T.");
    column("ess_search_min");
    const size_t mean_column = column("prior_mean");
    const size_t variance_column = column("prior_variance");
    const size_t alpha_column = column("alpha");
    const std::vector<size_t> result_columns = {
        column("known_original_mean"), column("known_original_sd"),
        column("known_truncated_mean"), column("known_truncated_sd"),
        column("unknown_original_mean"), column("unknown_original_sd"),
        column("unknown_truncated_mean"), column("unknown_truncated_sd")
    };
    std::ostringstream table;
    table << std::fixed << std::setprecision(2);
    std::ostringstream latex;
    latex << std::fixed << std::setprecision(2);
    std::string caption;
    size_t rows = 0;
    std::string saved_max;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        const auto fields = split(line);
        if (fields.size() != header.size()) throw std::runtime_error("malformed summary row");
        for (size_t j : numeric)
            if (std::isinf(std::stod(fields[j]))) throw std::runtime_error("infinite summary value");
        if(fields[column("truncation_domain")]!="baseline-posterior-HDR" ||
           fields[column("ess_search_min")]!="2")
            throw std::runtime_error("Saved table uses an older search or truncation rule; rerun --train T");
        if (rows == 0) saved_max = fields[search_column];
        else if (saved_max != fields[search_column]) throw std::runtime_error("mixed saved ESS limits");
        if (rows == 0) {
            const double coverage = 100.0 * (1.0 - std::stod(fields[alpha_column]));
            std::ostringstream coverage_text;
            coverage_text << std::setprecision(6) << coverage;
            latex << R"TEX(\begin{table}[ht]
\centering
\begin{tabular}{c|cc|cc|cc|cc}
\hline
& \multicolumn{4}{c|}{Variance known}
& \multicolumn{4}{c}{Variance unknown} \\
\cline{2-9}
Target prior
& \multicolumn{2}{c|}{Original}
& \multicolumn{2}{c|}{)TEX" << coverage_text.str() << R"TEX(\% truncated}
& \multicolumn{2}{c|}{Original}
& \multicolumn{2}{c}{)TEX" << coverage_text.str() << R"TEX(\% truncated} \\
\cline{2-9}
& mean & sd & mean & sd & mean & sd & mean & sd \\
\hline
)TEX";
            std::ostringstream cap;
            cap << "Mean and standard deviation of KL-based ESS estimates from \\citep{clarke1996implications} for $"
                << fields[column("obs_replications")] << "$ observed dataset(s), with $"
                << fields[column("ess_replications")] << "$ ESS replications per dataset. Each dataset has size $N="
                << fields[column("N")] << "$. The assumed Gaussian model treats the variance as either known ($\\sigma^2="
                << std::pow(std::stod(fields[column("true_sd")]),2) << "$) or unknown. "
                << "The target prior is $\\mu\\sim\\mathcal{N}(\\mu_0,\\tau_0^2)$; each row reports its mean and variance. ";
            if (fields[column("baseline")] == "jeffreys")
                cap << "The baseline is flat for the mean when variance is known, and proportional to $1/\\sigma^2$ when variance is unknown. "
                    << "For known variance, the nominal ESS is $m_0=\\sigma^2/\\tau_0^2$. ";
            else cap << "The Gaussian baseline option is used. ";
            cap << "The truncated comparison normalizes only the baseline posterior on its own central " << coverage_text.str()
                << "\\% HDR; the target prior is untruncated. The search uses $2\\le m\\le " << fields[search_column]
                << "$ (excluding improper or infinite-loss candidates), enumerating all multisets with replacement at each size. Estimates are deterministic for a given dataset and search configuration; repeating a fixed dataset does not create independent observations.";
            caption = cap.str();
            table << "\nTable 1. KL-based ESS (mean and SD); truncation retains "
                  << coverage << "% of the baseline posterior.\n\n"
                  << std::left << std::setw(20) << "Target prior"
                  << std::setw(20) << "Known: original"
                  << std::setw(20) << "Known: truncated"
                  << std::setw(20) << "Unknown: original"
                  << std::setw(20) << "Unknown: truncated" << '\n'
                  << std::setw(20) << "N(mean, variance)";
            for (int j = 0; j < 4; ++j) table << std::setw(20) << "mean (SD)";
            table << '\n' << std::string(100, '-') << '\n';
        }
        std::ostringstream prior;
        prior << std::fixed << std::setprecision(2) << "N("
              << std::stod(fields[mean_column]) << ", "
              << std::stod(fields[variance_column]) << ')';
        table << std::left << std::setw(20) << prior.str();
        for (size_t j = 0; j < result_columns.size(); j += 2) {
            std::ostringstream cell;
            cell << std::fixed << std::setprecision(2)
                 << std::stod(fields[result_columns[j]]) << " ("
                 << std::stod(fields[result_columns[j+1]]) << ')';
            table << std::setw(20) << cell.str();
        }
        table << '\n';
        latex << "$\\mathcal{N}(" << std::stod(fields[mean_column]) << ","
              << std::stod(fields[variance_column]) << ")$";
        for (size_t j : result_columns) latex << " & " << std::stod(fields[j]);
        latex << " \\\\\n";
        ++rows;
    }
    if (rows == 0) throw std::runtime_error("summary CSV has no results");
    std::cout << "Loaded " << rows << " saved summary rows from " << path
              << "; saved ESS_max=" << saved_max
              << (simulation_skipped ? ". Simulation skipped.\n" : ".\n");
    std::cout << table.str() << '\n';
    latex << "\\hline\n\\end{tabular}\n\\caption{" << caption
          << "}\n\\label{tab:clarke_gaussian}\n\\end{table}\n";
    if (c.save) {
        ensure_directory(c.output_dir);
        std::ofstream out(c.output_dir + "/Clarke_table.txt");
        out << latex.str(); out.close();
        if (!out) throw std::runtime_error("cannot write LaTeX table");
        std::cout << "LaTeX table saved to " << c.output_dir << "/Clarke_table.txt\n";
    }
}

void report_saved(const Config& c) {
    const std::string path = c.output_dir + "/" + SUMMARY_FILENAME;
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Missing " + path + "; first run with --train T.");
    report_summary(c, in, path, true);
}

void write_summary_csv(const Config& c,
                       const std::map<SummaryKey, std::vector<double>>& grouped,
                       const std::vector<std::vector<double>>& datasets) {
    std::ostringstream csv;
    csv << "prior_mean,prior_variance,known_original_mean,known_original_sd,known_truncated_mean,known_truncated_sd,unknown_original_mean,unknown_original_sd,unknown_truncated_mean,unknown_truncated_sd"
        << SUMMARY_METADATA_HEADER << '\n';
    csv << std::setprecision(17);
    const auto observed = serialize_observations(datasets);
    for (size_t p = 0; p < c.prior_means.size(); ++p) {
        csv << c.prior_means[p] << ',' << c.prior_variances[p];
        for (const std::string variance_case : {"known", "unknown"})
            for (const std::string method : {"original", "truncated"}) {
                const auto summary = mean_sd(grouped.at({static_cast<int>(p+1), variance_case, method}));
                csv << ',' << summary.first << ',' << summary.second;
            }
        write_summary_metadata(csv, c, observed);
    }
    if (c.save) {
        std::ofstream out(c.output_dir + "/" + SUMMARY_FILENAME);
        out << csv.str(); out.close();
        if (!out) throw std::runtime_error("failed to finish writing table CSV");
        std::cout << "Summary CSV saved to " << c.output_dir << "/" << SUMMARY_FILENAME << '\n';
    }
    std::istringstream in(csv.str());
    report_summary(c, in, c.save ? c.output_dir + "/" + SUMMARY_FILENAME : "memory (saving disabled)", false);
}

} // namespace

int main(int argc, char** argv) {
    try {
        Config c = parse_args(argc, argv);
        if(c.progress_messages<1) throw std::runtime_error("progress-messages must be positive");
        const auto started = std::chrono::steady_clock::now();
        if (!c.train) {
            std::cout<<"===============================================\nClarke table: reload saved results\n"
                <<"Input CSV: "<<c.output_dir<<"/"<<SUMMARY_FILENAME
                <<"\nSaving LaTeX: "<<(c.save?"yes":"no")<<"\n"<<std::flush;
            TerminalProgress loading("Table loading and reporting",1,1);
            report_saved(c);
            loading.finish();
            std::cout<<"Total time elapsed: "<<std::fixed<<std::setprecision(2)
                <<std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count()/60
                <<" mins\nTable reporting complete\n"<<std::flush;
            return 0;
        }
        validate(c);
        if (c.save) ensure_directory(c.output_dir);
        std::cout << "===============================================\n"
                  << "Clarke Gaussian model ESS comparison\n"
                  << "===============================================\n"
                  << "Data: " << (c.data_file.empty() ? c.data_distribution + " (generated)" : c.data_file + " (loaded)") << "\n"
                  << "Target prior: N(mu0, tau0^2)\nBaseline: " << c.baseline
                  << "\nMethod: Clarke et al. [1996], original and truncated KL\n"
                  << "Variance cases: known and unknown\n"
                  << "===============================================\n"
                  << "Sample size: N = " << c.N << "\nPrior grid: "
                  << c.prior_means.size()/c.prior_sds.size() << " x " << c.prior_sds.size()
                  << " = " << c.prior_means.size() << " points\n"
                  << "   mu0: [" << *std::min_element(c.prior_means.begin(),c.prior_means.end())
                  << ", " << *std::max_element(c.prior_means.begin(),c.prior_means.end()) << "]\n"
                  << "   tau0: [" << *std::min_element(c.prior_sds.begin(),c.prior_sds.end())
                  << ", " << *std::max_element(c.prior_sds.begin(),c.prior_sds.end()) << "]\n"
                  << "Replications: obs=" << c.obs_replications << ", ESS=" << c.ess_replications
                  << "\nESS maximum: " << c.ess_max << "; exhaustive multisets (no cap)"
                  << "\nTotal workers used: up to " << c.jobs
                  << "\nSaved file(s) location: " << std::filesystem::absolute(c.output_dir).string()
                  << "\nSaving: " << (c.save ? "yes" : "no")
                  << "\n===============================================\n" << std::flush;

        // Generate the default single N(0,1) dataset once, before all parallel ESS
        // tasks. Every prior, method and ESS repetition reuses these observations.
        const int prior_count = static_cast<int>(c.prior_means.size());
        const int total_tasks = c.obs_replications * c.ess_replications * prior_count;
        TerminalProgress search("Overall",std::size_t(c.obs_replications)*prior_count+3,c.progress_messages);
        std::vector<std::vector<double>> datasets(c.obs_replications, std::vector<double>(c.N));
        std::vector<uint64_t> data_seeds(c.obs_replications);
        for (int r = 0; r < c.obs_replications; ++r) {
            data_seeds[r] = stream_seed(c.data_seed, r + 1);
            std::mt19937_64 rng(data_seeds[r]);
            for (double& x : datasets[r]) x = draw_distribution(rng, c, false);
        }

        if (!c.data_file.empty()) {
            std::ifstream file(c.data_file);
            if (!file) throw std::runtime_error("cannot open data-file: " + c.data_file);
            std::ostringstream buffer; buffer << file.rdbuf();
            std::string text=buffer.str(); std::replace(text.begin(),text.end(),',',' ');
            std::istringstream input(text);
            for (auto& data : datasets) for (double& x : data)
                if (!(input >> x) || !std::isfinite(x))
                    throw std::runtime_error("data-file must contain exactly N*obs-reps finite numbers");
            std::string extra;
            if (input >> extra) throw std::runtime_error("extra values in data-file; require exactly N*obs-reps numbers");
            std::fill(data_seeds.begin(),data_seeds.end(),0); // Loaded, not generated.
        }
        search.update(1);
        const auto rule = gauss_legendre(c.quadrature_order);
        const auto multisets = generate_multisets(c);
        std::cout << "Candidate multiset counts by m:";
        for (int m = 2; m <= c.ess_max; ++m) std::cout << " m=" << m << ':' << multisets[m].size();
        std::cout << "\n";
        const size_t per_task = 4;
        // Candidates depend only on the observed dataset, not on the prior or repeat.
        std::vector<std::vector<std::vector<CandidateStats>>> candidates_by_obs;
        for (const auto& data : datasets)
            candidates_by_obs.push_back(make_candidates(c, data, multisets));
        std::vector<Result> results(static_cast<size_t>(total_tasks) * per_task);
        std::atomic<int> next_prior{0};
        int current_obs=0;
        int completed = 0;
        std::atomic<bool> failed{false};
        std::exception_ptr worker_error;
        std::mutex progress_mutex;

        search.update(2);
        auto worker = [&]() {
          try {
            while (!failed) {
                const int p = next_prior.fetch_add(1);
                if (p >= prior_count) break;
                const int obs = current_obs;
                Config local = c;
                local.prior_variance = c.prior_variances[p];
                const auto& candidates = candidates_by_obs[obs];
                std::vector<Result> grid_results;
                for (int unknown = 0; unknown <= 1; ++unknown) {
                    for (int truncated = 0; truncated <= 1; ++truncated) {
                        auto selected = select_ess(local, candidates, c.prior_means[p], unknown,
                                                   truncated, rule.first, rule.second);
                        Result r;
                        r.obs_rep = obs + 1; r.ess_rep = 1; r.prior_index = p + 1;
                        r.prior_mean = c.prior_means[p]; r.prior_variance = c.prior_variances[p];
                        r.variance_case = unknown ? "unknown" : "known";
                        r.method = truncated ? "truncated" : "original";
                        r.ess = selected.first; r.min_loss = selected.second.first;
                        r.selected_candidate = selected.second.second + 1;
                        r.data_stream_seed = data_seeds[obs];
                        grid_results.push_back(std::move(r));
                    }
                }

                // The exhaustive answer is deterministic for this dataset and
                // grid point: retain all ESS repeats without rerunning the search.
                for(int ess_rep=0;ess_rep<c.ess_replications;++ess_rep) {
                    const auto task=(std::size_t(obs)*c.ess_replications+ess_rep)*prior_count+p;
                    auto offset=task*per_task;
                    for(auto r:grid_results) {
                        r.ess_rep=ess_rep+1;
                        results[offset++]=std::move(r);
                    }
                }

                // Completion counting and printing share a lock, ensuring ordered checkpoints.
                std::lock_guard<std::mutex> lock(progress_mutex);
                search.update(2+(++completed));
            }
          } catch(...) {
            std::lock_guard<std::mutex> guard(progress_mutex);
            if(!worker_error) worker_error=std::current_exception();
            failed=true;
          }
        };

        for(current_obs=0;current_obs<c.obs_replications;++current_obs) {
            next_prior=0;
            std::vector<std::thread> threads;
            try {for (int j = 0; j < c.jobs; ++j) threads.emplace_back(worker);}
            catch(...) {failed=true;for(auto& t:threads)t.join();throw;}
            for (auto& t : threads) t.join();
            if(worker_error) std::rethrow_exception(worker_error);
        }

        for (const auto& r : results) {
            if(r.ess==0 && !std::isfinite(r.min_loss)) continue;
            if (r.ess < 2 || r.ess > c.ess_max ||
                !std::isfinite(r.min_loss)) throw std::runtime_error("post-run result validation failed");
        }
        std::map<SummaryKey, std::vector<double>> grouped;
        for (const auto& result : results)
            grouped[{result.prior_index, result.variance_case, result.method}].push_back(result.ess ? double(result.ess) : std::numeric_limits<double>::quiet_NaN());
        const size_t expected_groups = c.prior_means.size() * 4;
        if (grouped.size() != expected_groups) throw std::runtime_error("saved CSV group validation failed");
        for (const auto& item : grouped)
            if (item.second.size() != static_cast<size_t>(c.obs_replications * c.ess_replications))
                throw std::runtime_error("saved CSV replication-array validation failed");
        if(!c.save) std::cout<<"Saving disabled; no result files written.\n"<<std::flush;
        write_summary_csv(c, grouped, datasets);
        search.finish();

        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count() / 60.0;
        const double mem = memory_mb();
        std::cout << std::fixed << std::setprecision(2)
                  << "===============================================\nTotal time elapsed with " << c.jobs << " worker(s): " << elapsed << " mins\n"
                  << "Maximum resident memory: " << mem << " MB\n"
                  << "Simulation complete\n" << std::flush;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}
