// Poisson_CLMRLIN.cpp
// Build: c++ -O3 -std=c++17 -pthread Poisson_CLMRLIN.cpp -o Poisson_CLMRLIN
// GCC 8: append -lstdc++fs after the source and output arguments.
//
// Prior Effective Sample Size (ESS) for X_1..X_N ~ Poisson(lambda) with target
// prior pi(lambda) = Gamma(alpha0, beta0) (shape-rate), swept over a 2-D
// hyperparameter grid, under three ESS methods.
//
// Conjugacy: pi(lambda | n obs summing to S) = Gamma(S + alpha0, n + beta0).
// Baseline is the Jeffreys prior pi_b(lambda) ~ lambda^(-1/2) = Gamma(1/2, 0),
// whose posterior Gamma(S + 1/2, n) is proper for n >= 1. KL between two Gammas
// is closed form, so every loss here is exact; no MCMC is used anywhere.
//
// METHODS
//   Clarke (1996), JASA 91(433):173-184. Exact KL loss, capped search. Minimizes
//       D( w_N(.|x^n) || w(.) ) = KL( Ga(S + 1/2, n) || Ga(alpha0, beta0) )
//   over hypothetical data sets x^n, with the Jeffreys posterior in the first
//   entry and the target prior -- never updated -- in the second (his p. 177).
//   This implementation exhausts every candidate size 1..ESS_MAX_CLARKE,
//   examining up to the multiset cap at each size, and selects the global
//   minimum KL within that capped search (without stepwise early stopping).
//
//   Lin et al. (2007), expected-KL formulation (Section II-A, p. 4440).
//   The baseline posterior given X_obs stays fixed. Draw Y^{N-m} from the
//   baseline posterior predictive, average KL over paths, then minimize over m.
//   The pathwise loss is
//       L(m) = KL( pi_b(lambda|X_N) || pi(lambda|Y^{N-m}) ).
//   Rate-matching gives beta0 + (N - m) = N, i.e. m = beta0, so this targets the
//   same quantity as the other two; the shape term (alpha0 + S_{N-m} vs
//   S_N + 1/2) pulls against it and the minimizer balances the two.
//
//   Morita et al. (2008), Biometrics 64(2):595-602. Exact. Definition 1 with
//   distance (3): minimize delta(m) = |D_p(lambda_bar) - D_q(m, lambda_bar)|,
//   where D_p = -d^2/dlambda^2 log p at the prior mean lambda_bar = alpha0/beta0,
//   q_0 = Gamma(alpha0/c, beta0/c) is the epsilon-information prior (Table 1),
//   with the same mean as the target and c times its variance at each grid point.
//   and D_q averages the posterior curvature over Y_m generated from the
//   likelihood at the target prior mean. D_q is linear in sum(Y), whose mean is
//   m*lambda_bar, so the expectation is analytic and the answer is beta0.
//
// Clarke's and Morita's ESS are functionals of the prior alone (no observed
// data), so they are computed once per grid point; only Lin uses X_obs.
//
// SEARCH RANGES: Clarke 1 <= m <= ESS_MAX_CLARKE; m = 0 is excluded.
// Lin and Morita -ESS_MAX <= m <= ESS_MAX, so a prior needing more
// than N observations to match the baseline yields a negative ESS.
//
// Output: output_dir/Poisson_CL.csv, Poisson_LIN.csv, and Poisson_MR.csv.
// Methods run in CL, MR, LIN order; each uses the full worker budget and saves
// its CSV before the next method starts. Plotting is separate.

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
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace std;
using Clock = chrono::steady_clock;

// ===========================================================================
// ALL SIMULATION / MODEL / CODE PARAMETERS
// ===========================================================================
namespace cfg {

// ---- Model and data ----
constexpr double LAMBDA_TRUE = 4.0;    // data-generating Poisson rate
constexpr int    N           = 20;     // observations per data set

// ---- Target prior Gamma(alpha0, beta0) grid ----
inline int       GRID       = 21;
constexpr double ALPHA0_MIN = 0.5;
constexpr double ALPHA0_MAX = 10.0;
constexpr double BETA0_MIN  = 0.1;
constexpr double BETA0_MAX  = 5.0;

// ---- Baseline prior: Jeffreys, Gamma(1/2, 0) ----
constexpr double JEFFREYS_SHAPE = 0.5;
constexpr double JEFFREYS_RATE  = 0.0;

// ---- ESS search ranges ----
constexpr int ESS_MAX        = N - 1;  // Lin and Morita search -ESS_MAX..ESS_MAX
inline int ESS_MAX_CLARKE = 8;      // Clarke searches 1..ESS_MAX_CLARKE

// ---- Clarke multiset search ----
constexpr int  CLARKE_Y_MAX = 40;      // pseudo-observations drawn from {0..CLARKE_Y_MAX}
// Cap on how many m-multisets are examined per m. The enumeration runs in
// decreasing-multiplicity order and stops only at this cap or after every
// possible multiset has been examined. Budget-limited sizes are reported.
inline long long CLARKE_MAX_COMBINATIONS_PER_M = 10000;

// ---- Morita epsilon-information prior ----
constexpr double MORITA_C = 1e6;             // variance-inflation constant
constexpr bool   MORITA_USE_CLOSED_FORM = true;  // false -> Monte Carlo path

// ---- Replications ----
inline int obs_replications      = 1;    // X_obs replications
inline int ess_replications      = 100;  // Lin ESS replicates per observed data set
inline int sampling_replications = 1000; // predictive paths inside each Lin estimate

// ---- Sequential augmentation ----
constexpr int SEQUENTIAL_STEP = 1;

// ---- Seeds and reporting ----
constexpr uint64_t DATA_SEED         = 20260904ULL;
constexpr uint64_t RESAMPLE_SEED     = 87112026ULL;
inline int           PROGRESS_MESSAGES = 10; // ESS progress updates per method, including completion
inline int           N_JOBS = 0;             // 0: hardware_concurrency - 1
inline filesystem::path OUTPUT_DIR = "output_dir";

}  // namespace cfg

static_assert(cfg::SEQUENTIAL_STEP == 1, "Sequential augmentation adds one observation at a time.");
static_assert(cfg::ESS_MAX <= cfg::N - 1, "ESS_max must not exceed N - 1.");

using namespace cfg;

// ------------------------------ Diagnostics --------------------------------

static atomic<long long> reported_non_finite_skip{0};
static atomic<long long> reported_clarke_cap_hit{0};
static atomic<long long> reported_clarke_budget_hit{0};
static atomic<long long> reported_morita_no_crossing{0};

// --------------------------------- Math ------------------------------------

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

static double bounded_ess(double ess, double lo, double hi) {
    if (!isfinite(ess)) return numeric_limits<double>::quiet_NaN();
    return min(max(ess, lo), hi);
}

// ------------------------------- Data model --------------------------------

struct Dataset {
    vector<int> y;
    long long sum = 0;
};

static Dataset simulate_dataset(mt19937_64 &rng) {
    Dataset d;
    d.y.resize(N);
    poisson_distribution<int> pois(LAMBDA_TRUE);
    for (int i = 0; i < N; ++i) { d.y[i] = pois(rng); d.sum += d.y[i]; }
    return d;
}

// -------------------- Clarke: multiset enumeration -------------------------

// Multiplicity patterns for size m: partitions of m into exactly `parts` pieces,
// non-increasing, generated with the largest piece descending so the most
// concentrated patterns come first.
static void multiplicity_patterns(int remaining, int parts, int max_piece,
                                   vector<int> &current, vector<vector<int>> &out) {
    if (parts == 0) { if (remaining == 0) out.push_back(current); return; }
    const int hi = min(max_piece, remaining - (parts - 1));
    const int lo = (remaining + parts - 1) / parts;   // keeps a non-increasing tail feasible
    for (int piece = hi; piece >= lo; --piece) {
        current.push_back(piece);
        multiplicity_patterns(remaining - piece, parts - 1, piece, current, out);
        current.pop_back();
    }
}

// Sums of m-element multisets over {0..y_max}, visited in
// DECREASING-MULTIPLICITY order: {y,...,y} first (singletons when m = 1), then
// {y1 x (m-1), y2}, {y1 x (m-2), y2 x 2}, ... down to m all-distinct values.
// Every enumerated multiset contributes a sum, including repeated sums.
// At most max_combinations multisets are examined; all are evaluated by Clarke.
static long long total_multisets(int m,int y_max) {
    // Number of m-multisets drawn from y_max+1 distinct values.
    long long count=1;
    for(int i=1;i<=m;++i) count=count*(y_max+i)/i;
    return count;
}
struct ClarkeMultisetStats {
    long long examined=0,distinct_sums=0,attainable_sums=0;
    bool budget_hit=false,sum_complete=false;
};
static vector<long long> clarke_multiset_sums(
        int m, int y_max,
        long long max_combinations = CLARKE_MAX_COMBINATIONS_PER_M,
        ClarkeMultisetStats *stats = nullptr) {
    const long long target_count = 1LL * m * y_max + 1;
    vector<char> seen(static_cast<size_t>(target_count), 0);
    vector<long long> sums;
    const long long possible=total_multisets(m,y_max);
    sums.reserve(static_cast<size_t>(min(max_combinations,possible)));
    long long covered = 0, examined = 0;

    vector<char> used(static_cast<size_t>(y_max) + 1, 0);
    vector<int> pattern_buffer;

    for (int parts = 1; parts <= m; ++parts) {
        if (examined >= max_combinations) break;
        vector<vector<int>> patterns;
        pattern_buffer.clear();
        multiplicity_patterns(m, parts, m, pattern_buffer, patterns);

        for (const vector<int> &mult : patterns) {
            if (examined >= max_combinations) break;
            // Assign a distinct value to each multiplicity. Values ascend within
            // a run of equal multiplicities so each multiset is visited once.
            function<void(size_t, int, long long)> assign =
                [&](size_t idx, int min_value, long long running) {
                if (examined >= max_combinations) return;
                if (idx == mult.size()) {
                    ++examined;
                    sums.push_back(running);
                    if (!seen[static_cast<size_t>(running)]) {
                        seen[static_cast<size_t>(running)] = 1;
                        ++covered;
                    }
                    return;
                }
                const int start = (idx > 0 && mult[idx] == mult[idx - 1]) ? min_value : 0;
                for (int v = start; v <= y_max; ++v) {
                    if (used[static_cast<size_t>(v)]) continue;
                    used[static_cast<size_t>(v)] = 1;
                    assign(idx + 1, v + 1, running + 1LL * mult[idx] * v);
                    used[static_cast<size_t>(v)] = 0;
                    if (examined >= max_combinations) return;
                }
            };
            assign(0, 0, 0);
        }
    }
    if (stats) {
        stats->examined=examined;
        stats->distinct_sums=covered;
        stats->attainable_sums=target_count;
        stats->sum_complete=(covered==target_count);
        stats->budget_hit=(examined>=max_combinations && examined<possible);
    }
    return sums;
}

// ----------------------------- Clarke (1996) -------------------------------

struct ClarkeResult {
    double ess = numeric_limits<double>::quiet_NaN();
    int    best_m = -1;
    long long best_sum = -1;
    double best_kl = numeric_limits<double>::infinity();
};

// Search every m = 1..m_cap and every enumerated multiset at each m.
// Minimize KL( Ga(S + ref_shape, m + ref_rate) || Ga(alpha0, beta0) )
// globally over this capped search. The reference prior is a
// parameter so the paper's Ga(1,1) example can be validated directly.
static ClarkeResult clarke_1996_ess(double alpha0, double beta0,
                                     const vector<vector<long long>> &sums_by_m,
                                     double ref_shape = JEFFREYS_SHAPE,
                                     double ref_rate = JEFFREYS_RATE,
                                     int m_cap = ESS_MAX_CLARKE) {
    ClarkeResult out;

    for (int m = 1; m <= m_cap; ++m) {
        double min_kl = numeric_limits<double>::infinity();
        long long argmin_sum = -1;
        for (long long S : sums_by_m[static_cast<size_t>(m)]) {
            double kl = gamma_kl(static_cast<double>(S) + ref_shape,
                                  static_cast<double>(m) + ref_rate, alpha0, beta0);
            if (isfinite(kl) && kl < min_kl) { min_kl = kl; argmin_sum = S; }
        }
        if (!isfinite(min_kl)) { ++reported_non_finite_skip; continue; }
        if (min_kl < out.best_kl) {
            out.best_m = m;
            out.best_sum = argmin_sum;
            out.best_kl = min_kl;
        }
    }

    if (out.best_m < 0) return out;
    if (out.best_m == m_cap) ++reported_clarke_cap_hit;
    out.ess = bounded_ess(static_cast<double>(out.best_m), 1.0, static_cast<double>(m_cap));
    return out;
}

// --------------- Lin et al. (2007) + posterior prediction ------------------

// L(m) = KL( pi_b(lambda|X_N) || pi(lambda|Y^{N-m}) ). For each inner path,
// draw one lambda from Ga(baseline_shape, baseline_rate), the baseline observed
// posterior, then draw all Y_i | lambda iid Poisson. The baseline posterior
// remains fixed in the first KL argument; the target prior is updated with Y.
// The ESS is the minimizing m over -ESS_MAX..ESS_MAX.
// Each chain draws one nested sequence of length N + ESS_MAX; the pseudo-data
// for a given m is its length-(N-m) prefix, so lowering m by one appends exactly
// one Y_i (SEQUENTIAL_STEP = 1). N - m runs from 1 to N + ESS_MAX, never zero.
static double lin2007_predictive_ess(double alpha0, double beta0,
                                      double baseline_shape, double baseline_rate,
                                      mt19937_64 &rng) {
    // std::gamma_distribution takes shape and scale (the reciprocal rate).
    gamma_distribution<double> posterior_lambda(baseline_shape, 1.0 / baseline_rate);
    auto slot = [](int m) { return static_cast<size_t>(m + ESS_MAX); };
    vector<double> mean_kl(static_cast<size_t>(2 * ESS_MAX + 1), 0.0);
    vector<int> valid_counts(mean_kl.size(), 0);

    const int max_pseudo = N + ESS_MAX;
    vector<long long> cumulative(static_cast<size_t>(max_pseudo) + 1, 0);

    for (int chain = 0; chain < sampling_replications; ++chain) {
        double lambda = posterior_lambda(rng);
        poisson_distribution<int> predictive(lambda);
        for (int i = 1; i <= max_pseudo; i += SEQUENTIAL_STEP)
            cumulative[static_cast<size_t>(i)] =
                cumulative[static_cast<size_t>(i - 1)] + predictive(rng);

        for (int m = -ESS_MAX; m <= ESS_MAX; ++m) {
            const int n_pseudo = N - m;
            double kl = gamma_kl(baseline_shape, baseline_rate,
                                  alpha0 + static_cast<double>(cumulative[static_cast<size_t>(n_pseudo)]),
                                  beta0 + static_cast<double>(n_pseudo));
            if (isfinite(kl)) {
                mean_kl[slot(m)] += kl;
                ++valid_counts[slot(m)];
            } else {
                ++reported_non_finite_skip;
            }
        }
    }

    int best_m = 0;
    bool found = false;
    double best_kl = numeric_limits<double>::infinity();
    for (int m = -ESS_MAX; m <= ESS_MAX; ++m) {
        // Exclude invalid losses from both the sum and the averaging denominator.
        if (valid_counts[slot(m)] == 0) continue;
        double avg = mean_kl[slot(m)] / static_cast<double>(valid_counts[slot(m)]);
        if (isfinite(avg) && avg < best_kl) { best_kl = avg; best_m = m; found = true; }
    }
    if (!found) return numeric_limits<double>::quiet_NaN();
    return bounded_ess(static_cast<double>(best_m), -static_cast<double>(ESS_MAX),
                        static_cast<double>(ESS_MAX));
}

// ---------------------------- Morita (2008) --------------------------------

// D_q(m), closed form: q_m = Ga(alpha0/c + sum(Y), beta0/c + m) and the
// reference-predictive mean of sum(Y) at the target prior mean is
// m * lambda_bar exactly.
static double morita_Dq_closed(double m, double alpha0, double beta0) {
    const double lambda_bar = alpha0 / beta0;
    return (alpha0 / MORITA_C + m * lambda_bar - 1.0) / (lambda_bar * lambda_bar);
}

// D_q(m), Monte Carlo path (paper Section 3.2): sampling_replications draws of
// sum(Y_m) from the reference predictive at the target prior mean, simulated
// as Poisson(m * lambda_bar). Defined for m >= 0.
static double morita_Dq_mc(double m, double alpha0, double beta0, mt19937_64 &rng,
                            double *standard_error = nullptr) {
    if (m < 0.0) {
        if (standard_error) *standard_error = 0.0;
        return morita_Dq_closed(m, alpha0, beta0);
    }
    const double lambda_bar = alpha0 / beta0;
    double acc = 0.0, acc_sq = 0.0;
    for (int s = 0; s < sampling_replications; ++s) {
        double sum_y = 0.0;
        if (m > 0.0) { poisson_distribution<long long> pois(m * lambda_bar); sum_y = static_cast<double>(pois(rng)); }
        double term = (alpha0 / MORITA_C + sum_y - 1.0) / (lambda_bar * lambda_bar);
        acc += term;
        acc_sq += term * term;
    }
    const double n = static_cast<double>(sampling_replications);
    const double mean = acc / n;
    if (standard_error) *standard_error = sqrt(max(0.0, acc_sq / n - mean * mean) / n);
    return mean;
}

// Algorithm 1 over -ESS_MAX..ESS_MAX. g(m) = D_p - D_q(m) is strictly decreasing,
// so the interpolated minimizer of |g| is where g crosses zero.
static double morita_2008_ess(double alpha0, double beta0, mt19937_64 *rng = nullptr) {
    const double lambda_bar = alpha0 / beta0;
    const double D_p = (alpha0 - 1.0) / (lambda_bar * lambda_bar);
    auto g = [&](double m) {
        double dq = (MORITA_USE_CLOSED_FORM || rng == nullptr)
                        ? morita_Dq_closed(m, alpha0, beta0)
                        : morita_Dq_mc(m, alpha0, beta0, *rng);
        return D_p - dq;
    };

    double g_prev = g(-static_cast<double>(ESS_MAX));
    if (!isfinite(g_prev)) { ++reported_non_finite_skip; return numeric_limits<double>::quiet_NaN(); }
    if (g_prev <= 0.0) { ++reported_morita_no_crossing; return -static_cast<double>(ESS_MAX); }

    for (int m = -ESS_MAX + 1; m <= ESS_MAX; ++m) {
        double g_cur = g(static_cast<double>(m));
        if (!isfinite(g_cur)) { ++reported_non_finite_skip; return numeric_limits<double>::quiet_NaN(); }
        if (g_cur <= 0.0)
            return bounded_ess((m - 1) + g_prev / (g_prev - g_cur),
                                -static_cast<double>(ESS_MAX), static_cast<double>(ESS_MAX));
        g_prev = g_cur;
    }
    ++reported_morita_no_crossing;
    return static_cast<double>(ESS_MAX);
}

// -------------------------- Progress and memory ----------------------------

static constexpr const char *SEPARATOR = "===============================================";

static void method_complete(const string &method, double seconds, unsigned workers) {
    cout<<"Progress ["<<method<<"]: 100%, time elapsed: "<<fixed<<setprecision(2)
        <<seconds/60.0<<" mins, estimated time left: 0.00 mins\n"
        <<"Total time taken: "<<seconds/60.0<<" mins, workers used: "<<workers
        <<'\n'<<flush;
}

// --------------------------------- Driver ----------------------------------

struct GridPoint { int obs_replicate, ess_replicate, alpha_index, beta_index; };

template<class Work>
static unsigned parallel_stage(size_t jobs,Work &&work,
                               unsigned worker_limit=0, const string &progress_label="") {
    if(jobs==0) return 0;
    const unsigned available=thread::hardware_concurrency();
    const unsigned requested=worker_limit?worker_limit:
        (N_JOBS>0?static_cast<unsigned>(N_JOBS):(available>1?available-1:1));
    const unsigned launched=static_cast<unsigned>(min<size_t>(requested,jobs));
    atomic<size_t> next{0};
    atomic<unsigned> used{0};
    atomic<bool> failed{false};
    mutex error_mutex,progress_mutex;
    size_t completed=0,last_checkpoint=0;
    const size_t checkpoints=min<size_t>(PROGRESS_MESSAGES,jobs);
    const auto started=Clock::now();
    exception_ptr error;
    auto worker=[&]() {
        bool counted=false;
        try {
            while(!failed) {
                const size_t index=next.fetch_add(1);
                if(index>=jobs) break;
                if(!counted){used.fetch_add(1);counted=true;}
                work(index);
                if(!progress_label.empty()) {
                    lock_guard<mutex> lock(progress_mutex);
                    ++completed;
                    const size_t checkpoint=completed*checkpoints/jobs;
                    if(completed<jobs && checkpoint>last_checkpoint) {
                        last_checkpoint=checkpoint;
                        const double fraction=static_cast<double>(completed)/jobs;
                        const double minutes=chrono::duration<double>(Clock::now()-started).count()/60.0;
                        cout<<"Progress ["<<progress_label<<"]: "
                            <<static_cast<int>(100.0*fraction+0.5)
                            <<"%, time elapsed: "<<fixed<<setprecision(2)<<minutes
                            <<" mins, estimated time left: "<<minutes*(1.0-fraction)/fraction
                            <<" mins\n"<<flush;
                    }
                }
            }
        } catch(...) {
            lock_guard<mutex> lock(error_mutex);
            if(!error) error=current_exception();
            failed=true;
        }
    };
    vector<thread> pool;
    try { for(unsigned t=0;t<launched;++t) pool.emplace_back(worker); }
    catch(...) {
        failed=true;
        for(auto &th:pool) th.join();
        throw;
    }
    for(auto &th:pool) th.join();
    if(error) rethrow_exception(error);
    return used.load();
}

static int option_integer(const string &value,const string &key) {
    size_t used=0;
    int result=stoi(value,&used);
    if(used!=value.size()) throw invalid_argument("Invalid value for "+key+": "+value);
    return result;
}
static long long option_long_long(const string &value,const string &key) {
    size_t used=0;
    long long result=stoll(value,&used);
    if(used!=value.size()) throw invalid_argument("Invalid value for "+key+": "+value);
    return result;
}

static bool parse_options(int argc,char **argv) {
    for(int i=1;i<argc;++i) {
        string arg=argv[i],key,value;
        if(arg=="--help" || arg=="-h") {
            cout<<"Poisson_CLMRLIN options:\n"
                <<"  --grid 21 --obs-reps 1 --ess-reps 100 --sampling-reps 1000\n"
                <<"  --clarke-max 8 --clarke-max-combinations-per-m 10000\n"
                <<"  --progress-messages 10 --n-jobs 0 --output-dir output_dir\n"
                <<"Options accept --key value or --key=value. Each method uses\n"
                <<"the full --n-jobs worker budget in sequence; 0 uses cores minus one.\n"
                <<"--progress-messages sets ESS progress updates per method,\n"
                <<"including the final completion message. Multiset preparation is quiet.\n"
                <<"Clarke searches every m=1..clarke-max over multisets from {0,...,40}.\n"
                <<"--obs-reps must be 1; --ess-reps applies only to Lin.\n";
            return false;
        }
        if(arg.rfind("--",0)!=0) throw invalid_argument("Expected --option: "+arg);
        auto equal=arg.find('=');
        key=arg.substr(2,equal==string::npos?string::npos:equal-2);
        if(equal==string::npos) {
            if(i+1>=argc) throw invalid_argument("Missing value for --"+key);
            value=argv[++i];
        } else value=arg.substr(equal+1);
        replace(key.begin(),key.end(),'-','_');
        if(key=="grid") GRID=option_integer(value,key);
        else if(key=="obs_reps") obs_replications=option_integer(value,key);
        else if(key=="ess_reps") ess_replications=option_integer(value,key);
        else if(key=="sampling_reps") sampling_replications=option_integer(value,key);
        else if(key=="clarke_max") ESS_MAX_CLARKE=option_integer(value,key);
        else if(key=="clarke_max_combinations_per_m")
            CLARKE_MAX_COMBINATIONS_PER_M=option_long_long(value,key);
        else if(key=="progress_messages") PROGRESS_MESSAGES=option_integer(value,key);
        else if(key=="n_jobs") N_JOBS=option_integer(value,key);
        else if(key=="output_dir") OUTPUT_DIR=value;
        else throw invalid_argument("Unknown option: --"+key);
    }
    if(ESS_MAX_CLARKE < 1)
        throw invalid_argument("--clarke-max must be at least 1.");
    if(obs_replications!=1)
        throw invalid_argument("--obs-reps is fixed at 1; --ess-reps controls Lin replicates only.");
    if(GRID<2 || obs_replications<1 || ess_replications<1 ||
       sampling_replications<1 || PROGRESS_MESSAGES<1 || N_JOBS<0 ||
       CLARKE_MAX_COMBINATIONS_PER_M<1)
        throw invalid_argument("Grid must be at least 2; replications, progress messages, and Clarke's per-m cap must be positive.");
    return true;
}

static void save_cl(const filesystem::path &path,
                    const vector<double> &alpha,const vector<double> &beta,
                    const vector<ClarkeResult> &results) {
    ofstream out(path);
    out.exceptions(ios::failbit|ios::badbit);
    out<<"alpha0,beta0,clarke_ess,best_m,best_sum,min_kl,ess_clarke_cap,"
          "clarke_y_max,clarke_max_combinations_per_m,grid_size\n";
    out<<fixed<<setprecision(10);
    for(int i=0;i<GRID;++i)for(int j=0;j<GRID;++j) {
        const ClarkeResult &r=results[static_cast<size_t>(i)*GRID+j];
        out<<alpha[i]<<','<<beta[j]<<','<<r.ess<<','<<r.best_m<<','
           <<r.best_sum<<','<<r.best_kl<<','<<ESS_MAX_CLARKE<<','
           <<CLARKE_Y_MAX<<','<<CLARKE_MAX_COMBINATIONS_PER_M<<','<<GRID<<'\n';
    }
    out.close();
}

static void save_lin(const filesystem::path &path,
                     const vector<double> &alpha,const vector<double> &beta,
                     const vector<Dataset> &data,const vector<GridPoint> &jobs,
                     const vector<double> &results,unsigned workers_used) {
    ofstream out(path);
    out.exceptions(ios::failbit|ios::badbit);
    out<<"obs_replicate,ess_replicate,alpha0,beta0,lin_ess,observed_sum,"
          "n,lambda_true,obs_replications,ess_replications,sampling_replications,"
          "ess_max,baseline_shape,baseline_rate,data_seed,predictive_seed,workers_used\n";
    out<<fixed<<setprecision(10);
    for(size_t index=0;index<jobs.size();++index) {
        const GridPoint &job=jobs[index];
        const Dataset &d=data[job.obs_replicate];
        out<<job.obs_replicate<<','<<job.ess_replicate<<','
           <<alpha[job.alpha_index]<<','<<beta[job.beta_index]<<','
           <<results[index]<<','<<d.sum<<','<<N<<','<<LAMBDA_TRUE<<','
           <<obs_replications<<','<<ess_replications<<','<<sampling_replications<<','
           <<ESS_MAX<<','<<(JEFFREYS_SHAPE+d.sum)<<','<<(JEFFREYS_RATE+N)<<','
           <<DATA_SEED<<','<<RESAMPLE_SEED<<','<<workers_used<<'\n';
    }
    out.close();
}

static void save_mr(const filesystem::path &path,
                    const vector<double> &alpha,const vector<double> &beta,
                    const vector<double> &results) {
    ofstream out(path);
    out.exceptions(ios::failbit|ios::badbit);
    out<<"alpha0,beta0,morita_ess,ess_max,morita_c,"
          "morita_use_closed_form,reference_rate,grid_size\n";
    out<<fixed<<setprecision(10);
    for(int i=0;i<GRID;++i)for(int j=0;j<GRID;++j)
        out<<alpha[i]<<','<<beta[j]<<','
           <<results[static_cast<size_t>(i)*GRID+j]<<','
           <<ESS_MAX<<','<<MORITA_C<<','<<MORITA_USE_CLOSED_FORM<<','
           <<alpha[i]/beta[j]<<','<<GRID<<'\n';
    out.close();
}

struct LinOutput {
    vector<Dataset> datasets;
    vector<GridPoint> jobs;
    vector<double> values;
    unsigned workers_used=0;
};

static LinOutput compute_lin(const vector<double> &alpha,const vector<double> &beta,
                             size_t cells,unsigned worker_limit) {
    LinOutput result;
    result.datasets.resize(obs_replications);
    mt19937_64 data_rng(DATA_SEED);
    for(auto &data:result.datasets) data=simulate_dataset(data_rng);
    result.jobs.reserve(static_cast<size_t>(obs_replications)*ess_replications*cells);
    for(int r=0;r<obs_replications;++r)
        for(int e=0;e<ess_replications;++e)
            for(int i=0;i<GRID;++i)
                for(int j=0;j<GRID;++j)
                    result.jobs.push_back({r,e,i,j});
    result.values.assign(result.jobs.size(),numeric_limits<double>::quiet_NaN());
    result.workers_used=parallel_stage(result.jobs.size(),[&](size_t index) {
        const GridPoint &gp=result.jobs[index];
        uint64_t job_seed=RESAMPLE_SEED;
        for(int k:{gp.obs_replicate,gp.ess_replicate,gp.alpha_index,gp.beta_index})
            job_seed=job_seed*6364136223846793005ULL+static_cast<uint64_t>(k)+1ULL;
        mt19937_64 rng(job_seed);
        const Dataset &d=result.datasets[gp.obs_replicate];
        result.values[index]=lin2007_predictive_ess(
            alpha[gp.alpha_index],beta[gp.beta_index],
            JEFFREYS_SHAPE+static_cast<double>(d.sum),
            JEFFREYS_RATE+static_cast<double>(N),rng);
    },worker_limit,"LIN");
    return result;
}

struct MrOutput {
    vector<double> values;
    unsigned workers_used=0;
};

static MrOutput compute_mr(const vector<double> &alpha,const vector<double> &beta,
                           size_t cells,unsigned worker_limit) {
    if(MORITA_USE_CLOSED_FORM) {
        mt19937_64 check_rng(RESAMPLE_SEED^0x5eedULL);
        double worst_z=0.0;
        for(int i=0;i<GRID;i+=5)
            for(int j=0;j<GRID;j+=5)
                for(int m:{1,5,12}) {
                    double se=0.0;
                    const double mc=morita_Dq_mc(m,alpha[i],beta[j],check_rng,&se);
                    const double exact=morita_Dq_closed(m,alpha[i],beta[j]);
                    if(se>0.0) worst_z=max(worst_z,fabs(exact-mc)/se);
                }
    }
    MrOutput result;
    result.values.assign(cells,numeric_limits<double>::quiet_NaN());
    result.workers_used=parallel_stage(cells,[&](size_t index) {
        const int i=static_cast<int>(index/GRID),j=static_cast<int>(index%GRID);
        result.values[index]=morita_2008_ess(alpha[i],beta[j]);
    },worker_limit,"MR");
    return result;
}

int main(int argc,char **argv) {
    try {
        if(!parse_options(argc,argv)) return 0;
        const auto overall_start=Clock::now();
        filesystem::create_directories(OUTPUT_DIR);
        vector<double> alpha0_grid(GRID),beta0_grid(GRID);
        for(int i=0;i<GRID;++i) {
            double t=static_cast<double>(i)/(GRID-1);
            alpha0_grid[i]=ALPHA0_MIN+t*(ALPHA0_MAX-ALPHA0_MIN);
            beta0_grid[i]=BETA0_MIN+t*(BETA0_MAX-BETA0_MIN);
        }
        const size_t cells=static_cast<size_t>(GRID)*GRID;
        // Each method uses the full budget and saves its CSV before the next.
        const unsigned available=thread::hardware_concurrency();
        const unsigned budget=N_JOBS>0?static_cast<unsigned>(N_JOBS):(available>1?available-1:1);

        cout<<SEPARATOR<<"\nPoisson-Gamma parametric model comparison\n"<<SEPARATOR
            <<"\nData: X~Poi("<<LAMBDA_TRUE<<")"
            <<"\nTarget prior: Ga(alpha0, beta0)"
            <<"\nBaseline prior: Ga("<<JEFFREYS_SHAPE<<","<<JEFFREYS_RATE<<")"
            <<"\nMethods: Clarke [1996], Morita et al. [2008], Lin et al. [2007]"
            <<"\n"<<SEPARATOR
            <<"\nSample size: N = "<<N
            <<"\nPrior grid: "<<GRID<<" x "<<GRID<<" = "<<cells<<" points"
            <<"\n   alpha0: ["<<ALPHA0_MIN<<", "<<ALPHA0_MAX<<"]"
            <<"\n   beta0:  ["<<BETA0_MIN<<", "<<BETA0_MAX<<"]"
            <<"\nTotal workers used: up to "<<budget
            <<"\nSaved file(s) location: "<<filesystem::absolute(OUTPUT_DIR).lexically_normal().string()
            <<"\n"<<SEPARATOR
            <<"\nESS_max for Clarke: "<<ESS_MAX_CLARKE
            <<"\nMaximum multisets per m: "<<CLARKE_MAX_COMBINATIONS_PER_M
            <<"\n"<<SEPARATOR<<"\n"<<flush;

        // CL: enumerate hypothetical multisets, then evaluate grid cells.
        cout<<"\nCL method progression:\n\n"<<flush;
        const auto cl_start=Clock::now();
        vector<vector<long long>> clarke_sums_by_m(ESS_MAX_CLARKE+1);
        vector<ClarkeMultisetStats> multiset_stats(ESS_MAX_CLARKE+1);
        const unsigned cl_multiset_workers=parallel_stage(ESS_MAX_CLARKE,[&](size_t index) {
            const int m=static_cast<int>(index)+1;
            clarke_sums_by_m[m]=clarke_multiset_sums(
                m,CLARKE_Y_MAX,CLARKE_MAX_COMBINATIONS_PER_M,&multiset_stats[m]);
            if(multiset_stats[m].budget_hit) ++reported_clarke_budget_hit;
        },budget);
        vector<ClarkeResult> clarke(cells);
        const unsigned cl_grid_workers=parallel_stage(cells,[&](size_t index) {
            const int i=static_cast<int>(index/GRID),j=static_cast<int>(index%GRID);
            clarke[index]=
                clarke_1996_ess(alpha0_grid[i],beta0_grid[j],clarke_sums_by_m);
        },budget,"CL");
        const auto cl_path=OUTPUT_DIR/"Poisson_CL.csv";
        save_cl(cl_path,alpha0_grid,beta0_grid,clarke);
        const double cl_total_seconds=chrono::duration<double>(Clock::now()-cl_start).count();
        method_complete("CL",cl_total_seconds,cl_grid_workers);

        // MR: prior-only grid calculation.
        cout<<"\nMR method progression:\n\n"<<flush;
        const auto mr_start=Clock::now();
        auto mr_result=compute_mr(alpha0_grid,beta0_grid,cells,budget);
        const auto mr_path=OUTPUT_DIR/"Poisson_MR.csv";
        save_mr(mr_path,alpha0_grid,beta0_grid,mr_result.values);
        method_complete("MR",chrono::duration<double>(Clock::now()-mr_start).count(),
                        mr_result.workers_used);

        // LIN: fixed observed data and target-prior predictive paths.
        cout<<"\nLIN method progression:\n\n"<<flush;
        const auto lin_start=Clock::now();
        auto lin_result=compute_lin(alpha0_grid,beta0_grid,cells,budget);
        const auto lin_path=OUTPUT_DIR/"Poisson_LIN.csv";
        save_lin(lin_path,alpha0_grid,beta0_grid,
                 lin_result.datasets,lin_result.jobs,lin_result.values,
                 lin_result.workers_used);
        method_complete("LIN",chrono::duration<double>(Clock::now()-lin_start).count(),
                        lin_result.workers_used);

        const unsigned peak_workers=max({cl_multiset_workers,cl_grid_workers,
                                         mr_result.workers_used,lin_result.workers_used});
        cout<<SEPARATOR<<"\n\nTotal time elapsed with "<<peak_workers<<" worker(s): "
            <<fixed<<setprecision(2)
            <<chrono::duration<double>(Clock::now()-overall_start).count()/60.0
            <<" mins\n"
            <<"File(s) saved to: "<<filesystem::absolute(OUTPUT_DIR).lexically_normal().string()
            <<"\nExecution complete\n"<<flush;
        return 0;
    } catch(const exception &error) {
        cerr<<"Error: "<<error.what()<<'\n';
        return 1;
    }
}
