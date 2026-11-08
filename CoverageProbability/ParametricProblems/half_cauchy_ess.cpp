// Standalone C++17 simulation of Reimherr, Jones 2-Wasserstein and coverage ESS.
// Build: c++ -O3 -std=c++17 -pthread half_cauchy_ess.cpp -o half_cauchy_ess
// On GCC 8, append -lstdc++fs after the source/object files.
// Check: ./half_cauchy_ess --b-grid 2 --A-grid 2 --line-grid 3 \
//        --obs-reps 1 --ess-reps 1 --sim-reps 8 --draws 256 \
//        --output-dir results/cpp_check
// MCMC warm-up defaults to ceil(0.10 * draws), in addition to retained draws.
// Full defaults use a 31x31 heatmap grid. The fourth PDF panel fixes A=2.27
// and varies b over 51 points. CSV and vector PDF output are entirely C++.
// Output: raw.csv, summary.csv, line_raw.csv, line_summary.csv, heatmaps.pdf
// in output_dir beside the executable by default; --output-dir overrides it.
// theta=sigma^2; mu|theta~N(mu0,tau0^2 theta); target theta~IG(a,b);
// baseline sigma~Half-Cauchy(A). All comparisons marginalize mu analytically.
// Reimherr bootstraps X independently for each of its 50 inner Y paths;
// it uses exact IG posterior moments and Gibbs baseline moments.
// Jones uses one posterior predictive pair per direction and ESS replicate;
// each pair generates one nested Y path for empirical W2 comparisons.
// CP generates each nested Y path at the observed baseline posterior mean
// (mu_hat, theta_hat), with exact IG CDF/HPD and sampled baseline coverage.
// CP loss 1 is (r1-r2)^2+(1-alpha-r1)^2; loss 2 uses both coverage deficits.
// All searches are capped at |m|<=N-3. Reimherr omits m=-(N-3), since
// the half-Cauchy posterior variance needed for its loss is infinite at n=3.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using Rng = std::mt19937_64;
constexpr double NA = std::numeric_limits<double>::quiet_NaN();

struct Config {
    int N=20, obs_reps=1, ess_reps=10, samp_reps=50, draws=1000, burn_in=100;
    int jones_draws=5000, cp_draws=1000;
    int b_grid=31, A_grid=31, line_grid=51, cp_loss=1, max_tasks=0, progress_messages=10, n_jobs=0;
    double a=3, mu0=0, tau0=1, b_min=.01, b_max=100, A_min=.1, A_max=50;
    double line_A=2.27, alpha=.05, true_mean=0, true_sd=1;
    double progress_seconds=10;
    uint64_t data_seed=20261015, sampling_seed=20261031;
    std::string cp_truncation="two-sided", output_dir="output_dir";
    bool plot_only=false, output_dir_explicit=false, burn_in_explicit=false;
};
int ess_max(const Config& c) { return c.N-3; }

uint64_t mix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x = (x^(x>>27))*0x94d049bb133111ebULL;
    return x^(x>>31);
}
Rng stream(const Config& c, int o, int e, int tag, int extra=0) {
    return Rng(mix(c.sampling_seed ^ mix(o) ^ mix(e) ^ mix(tag) ^ mix(extra)));
}
double uniform(Rng& rng) { return std::generate_canonical<double, 53>(rng); }
double normal(Rng& rng) { std::normal_distribution<double> d; return d(rng); }
double gamma(double shape, Rng& rng) {
    std::gamma_distribution<double> d(shape,1.0);
    return d(rng);
}
double ig_draw(double shape, double scale, Rng& rng) { return scale/gamma(shape,rng); }

// Regularized lower incomplete gamma P(s,x): series below s+1, fraction above.
double gamma_p(double s, double x) {
    if (x<=0) return 0;
    const double gl=std::lgamma(s);
    if (x<s+1) {
        double term=1/s, sum=term;
        for (int i=1;i<=1000;++i) {
            term*=x/(s+i); sum+=term;
            if (std::abs(term)<std::abs(sum)*1e-14) break;
        }
        return std::clamp(sum*std::exp(-x+s*std::log(x)-gl),0.0,1.0);
    }
    double b=x+1-s, c=1e300, d=1/std::max(b,1e-300), h=d;
    for (int i=1;i<=1000;++i) {
        const double an=-i*(i-s);
        b+=2; d=an*d+b; if (std::abs(d)<1e-300) d=1e-300;
        c=b+an/c; if (std::abs(c)<1e-300) c=1e-300;
        d=1/d; double delta=d*c; h*=delta;
        if (std::abs(delta-1)<1e-14) break;
    }
    return std::clamp(1-std::exp(-x+s*std::log(x)-gl)*h,0.0,1.0);
}
double ig_cdf(double theta, double shape, double scale) {
    return theta<=0 ? 0 : 1-gamma_p(shape,scale/theta);
}
double log_ig(double theta, double shape, double scale) {
    return -(shape+1)*std::log(theta)-scale/theta; // constant cancels in HPD tests
}
double log_base(double theta, int n, double t, double A) {
    return -(.5*n+.5)*std::log(theta)-t/theta-std::log(A*A+theta);
}
double base_mode(int n, double t, double A) {
    double lo=1e-300, hi=std::max(t,A*A);
    auto slope=[&](double z) { return t/z-(.5*n+.5)-z/(A*A+z); };
    while (slope(hi)>0) hi*=2;
    for (int i=0;i<90;++i) {
        double mid=(lo+hi)/2;
        if (slope(mid)>0) lo=mid; else hi=mid;
    }
    return (lo+hi)/2;
}

struct Stats { int n=0; double sum=0, squares=0, t=0; };
void add(Stats& s, double x, const Config& c) {
    ++s.n; s.sum+=x; s.squares+=x*x;
    double scatter=std::max(0.0,s.squares-s.sum*s.sum/s.n);
    double m0=1/(c.tau0*c.tau0), mean=s.sum/s.n;
    s.t=.5*(scatter+m0*s.n/(m0+s.n)*(mean-c.mu0)*(mean-c.mu0));
}
std::vector<Stats> prefixes(const std::vector<double>& y, const Config& c) {
    std::vector<Stats> out; out.reserve(y.size()); Stats s;
    for (double v:y) { add(s,v,c); out.push_back(s); }
    return out;
}
std::vector<double> baseline(int n, double t, double A, const Config& c, Rng& rng) {
    if (t<=0 || n<1) return {};
    double theta=std::max((t+.5*A*A)/(.5*n+1.5),1e-300);
    double inv_xi=1/(1/(A*A)+1/theta);
    std::vector<double> draws; draws.reserve(c.draws);
    for (int i=0;i<c.burn_in+c.draws;++i) {
        theta=(t+inv_xi)/gamma((n+1)/2.0,rng);
        inv_xi=gamma(1,rng)/(1/(A*A)+1/theta);
        if (!std::isfinite(theta) || theta<=0) return {};
        if (i>=c.burn_in) draws.push_back(theta);
    }
    return draws;
}
double mean(const std::vector<double>& v) {
    return std::accumulate(v.begin(),v.end(),0.0)/v.size();
}
double variance(const std::vector<double>& v, double mu) {
    double out=0;
    for (double x:v) out+=(x-mu)*(x-mu);
    return out/v.size();
}
std::pair<double,double> latent(const Stats& s, const std::vector<double>& theta,
                                const Config& c, Rng& rng) {
    double v=theta[std::min(theta.size()-1, size_t(uniform(rng)*theta.size()))];
    double m0=1/(c.tau0*c.tau0);
    double mu=(m0*c.mu0+s.sum)/(m0+s.n)+std::sqrt(v/(m0+s.n))*normal(rng);
    return {mu,v};
}
std::vector<double> bootstrap_path(int len, const std::vector<double>& X, Rng& rng) {
    std::vector<double> y; y.reserve(len);
    for (int i=0;i<len;++i) y.push_back(X[std::min(X.size()-1,size_t(uniform(rng)*X.size()))]);
    return y;
}
std::vector<double> normal_path(int len, double mu, double theta, Rng& rng) {
    std::vector<double> y; y.reserve(len);
    for (int i=0;i<len;++i) y.push_back(mu+std::sqrt(theta)*normal(rng));
    return y;
}
struct Result { double ess=NA, loss=NA; };
Result choose(const std::vector<double>& loss, const std::vector<int>& candidates) {
    double best=std::numeric_limits<double>::infinity();
    std::vector<int> ties;
    for (size_t i=0;i<loss.size();++i) {
        if (!std::isfinite(loss[i])) continue;
        if (loss[i]<best) { best=loss[i]; ties.clear(); ties.push_back(candidates[i]); }
        else if (loss[i]==best) ties.push_back(candidates[i]);
    }
    if (ties.empty()) return {};
    return {double(ties[(ties.size()-1)/2]+ties[ties.size()/2])/2,best};
}

std::vector<Result> reimherr(const Config& c, const std::vector<double>& X, double A,
    const std::vector<double>& b, double reference, int o, int e) {
    const int K=c.N+ess_max(c);
    const int first_n=std::max(4,c.N-ess_max(c));
    std::vector<double> ub(K,0), up(b.size(),0);
    Rng data_rng=stream(c,o,e,20), chain_rng=stream(c,o,e,21);
    double shape=c.a+c.N/2.0;
    for (int r=0;r<c.samp_reps;++r) {
        // Independent resample of X; all candidate n use prefixes of this path.
        auto st=prefixes(bootstrap_path(K,X,data_rng),c);
        for (int n=first_n;n<=K;++n) {
            auto d=baseline(n,st[n-1].t,A,c,chain_rng);
            if (d.empty()) { ub[n-1]=NA; continue; }
            double m=mean(d);
            ub[n-1]+=variance(d,m)+(m-reference)*(m-reference);
        }
        for (size_t j=0;j<b.size();++j) {
            if (shape<=2) { up[j]=NA; continue; }
            double scale=b[j]+st[c.N-1].t;
            double m=scale/(shape-1);
            up[j]+=scale*scale/((shape-1)*(shape-1)*(shape-2))+(m-reference)*(m-reference);
        }
    }
    std::vector<int> candidates;
    for (int n=first_n;n<=K;++n) candidates.push_back(n-c.N);
    std::vector<Result> out;
    for (double u:up) {
        std::vector<double> losses;
        for (int n=first_n;n<=K;++n) losses.push_back(std::abs(u-ub[n-1])/c.samp_reps);
        out.push_back(choose(losses,candidates));
    }
    return out;
}

std::vector<double> target_sample(int n, double t, double b, const Config& c, Rng& rng) {
    std::vector<double> q; q.reserve(c.draws);
    for (int i=0;i<c.draws;++i) q.push_back(ig_draw(c.a+n/2.0,b+t,rng));
    std::sort(q.begin(),q.end());
    return q;
}
double w2_sorted(const std::vector<double>& p, const std::vector<double>& q) {
    double sum=0;
    for (size_t i=0;i<p.size();++i) sum+=(p[i]-q[i])*(p[i]-q[i]);
    return std::sqrt(sum/p.size());
}
std::vector<Result> jones(const Config& c, const std::vector<double>& X, double A,
    const std::vector<double>& b, const std::vector<double>& observed_base,
    const Stats& observed, int o, int e, int b_offset=0) {
    Rng minus_rng=stream(c,o,e,31);
    auto base=observed_base; std::sort(base.begin(),base.end());
    auto minus_pair=latent(observed,observed_base,c,minus_rng);
    std::vector<double> minus_data=X;
    for (int i=1;i<=ess_max(c);++i)
        minus_data.push_back(minus_pair.first+std::sqrt(minus_pair.second)*normal(minus_rng));
    auto minus_stats=prefixes(minus_data,c);
    std::vector<Result> out;
    for (size_t j=0;j<b.size();++j) {
        const int key=b_offset+int(j)+1;
        Rng target_rng=stream(c,o,e,30,key), target_chain=stream(c,o,e,34,key);
        Rng plus_chain=stream(c,o,e,33,key);
        double theta=ig_draw(c.a+c.N/2.0,b[j]+observed.t,target_rng);
        double m0=1/(c.tau0*c.tau0);
        double mu=(m0*c.mu0+observed.sum)/(m0+c.N)
                  +std::sqrt(theta/(m0+c.N))*normal(target_rng);
        std::vector<double> plus_data=X;
        for (int i=1;i<=ess_max(c);++i) plus_data.push_back(mu+std::sqrt(theta)*normal(target_rng));
        auto plus_stats=prefixes(plus_data,c);
        auto target=target_sample(c.N,observed.t,b[j],c,target_chain);
        double d0=w2_sorted(target,base);
        std::vector<double> dp{d0}, dm{d0};
        std::vector<int> candidates{0};
        for (int m=1;m<=ess_max(c);++m) {
            int n=c.N+m; candidates.push_back(m);
            auto q=baseline(n,plus_stats[n-1].t,A,c,plus_chain);
            if (q.empty()) dp.push_back(NA);
            else { std::sort(q.begin(),q.end()); dp.push_back(w2_sorted(target,q)); }
            auto t=target_sample(n,minus_stats[n-1].t,b[j],c,target_chain);
            dm.push_back(w2_sorted(base,t));
        }
        Result pos=choose(dp,candidates), neg=choose(dm,candidates);
        if (std::isfinite(pos.loss) && (!std::isfinite(neg.loss) || pos.loss<=neg.loss)) out.push_back(pos);
        else { neg.ess=-neg.ess; out.push_back(neg); }
    }
    return out;
}

// Find both endpoints of the density superlevel interval for a unimodal density.
template<typename F> std::pair<double,double> level_interval(F logp, double mode, double level) {
    double lo=mode, hi=mode;
    for (int i=0;i<1000 && logp(lo)>level;++i) lo*=.5;
    for (int i=0;i<1000 && logp(hi)>level;++i) hi*=2;
    double left=lo, right=mode;
    for (int i=0;i<70;++i) {
        double mid=(left+right)/2;
        if (logp(mid)<level) left=mid; else right=mid;
    }
    double lower=(left+right)/2;
    left=mode; right=hi;
    for (int i=0;i<70;++i) {
        double mid=(left+right)/2;
        if (logp(mid)>level) left=mid; else right=mid;
    }
    return {lower,(left+right)/2};
}
std::pair<double,double> target_hpd(int n, double t, double b, const Config& c) {
    double shape=c.a+n/2.0, scale=b+t, mode=scale/(shape+1);
    auto logp=[&](double x) { return log_ig(x,shape,scale); };
    double high=logp(mode), low=high-1, step=1;
    auto mass=[&](double level) {
        auto interval=level_interval(logp,mode,level);
        return ig_cdf(interval.second,shape,scale)-ig_cdf(interval.first,shape,scale);
    };
    while (mass(low)<1-c.alpha) { step*=2; low=high-step; }
    for (int i=0;i<65;++i) {
        double mid=(low+high)/2;
        if (mass(mid)>1-c.alpha) low=mid; else high=mid;
    }
    return level_interval(logp,mode,(low+high)/2);
}
std::vector<Result> cp(const Config& c, double A,
    const std::vector<double>& b, const std::vector<double>& base, const Stats& observed,
    double reference, int o, int e) {
    Rng rng=stream(c,o,e,40);
    double m0=1/(c.tau0*c.tau0);
    double mu_hat=(m0*c.mu0+observed.sum)/(m0+observed.n);
    // A new path per ESS replicate from one fixed baseline posterior-mean model.
    auto st=prefixes(normal_path(c.N+ess_max(c),mu_hat,reference,rng),c);
    double cap=1-c.alpha;
    std::vector<double> levels;
    for (double x:base) levels.push_back(log_base(x,c.N,observed.t,A));
    std::sort(levels.begin(),levels.end());
    double p_level=levels[std::min(levels.size()-1,size_t(c.alpha*levels.size()))];
    auto p_hpd=level_interval([&](double x){return log_base(x,c.N,observed.t,A);},
                              base_mode(c.N,observed.t,A),p_level);
    std::vector<int> candidates;
    for (int n=c.N-ess_max(c);n<=c.N+ess_max(c);++n) candidates.push_back(c.N-n);
    std::vector<Result> out;
    for (double bj:b) {
        std::vector<double> losses;
        bool identified=false;
        for (int n=c.N-ess_max(c);n<=c.N+ess_max(c);++n) {
            auto q_hpd=target_hpd(n,st[n-1].t,bj,c);
            double left=q_hpd.first, right=q_hpd.second;
            if (c.cp_truncation=="two-sided") {
                left=std::max(left,p_hpd.first); right=std::min(right,p_hpd.second);
            }
            double r1=0,r2=0;
            if (right>left) {
                for (double x:base) if (x>=left && x<=right) r1+=1;
                r1/=base.size();
                r2=ig_cdf(right,c.a+n/2.0,bj+st[n-1].t)
                   -ig_cdf(left,c.a+n/2.0,bj+st[n-1].t);
            }
            if (c.cp_truncation=="one-sided") r2=cap;
            else { r1=std::min(r1,cap); r2=std::min(r2,cap); }
            identified|=(r1>0 || (c.cp_truncation=="two-sided" && r2>0));
            if (c.cp_loss==1) losses.push_back(std::pow(cap-r1,2)+std::pow(r1-r2,2));
            else losses.push_back(std::pow(cap-std::min(cap,r1),2)+std::pow(cap-std::min(cap,r2),2));
        }
        out.push_back(identified ? choose(losses,candidates) : Result{});
    }
    return out;
}

std::vector<double> geomspace(double lo, double hi, int n) {
    std::vector<double> v(n);
    for (int i=0;i<n;++i) v[i]=std::exp(std::log(lo)+(std::log(hi)-std::log(lo))*i/(n-1));
    return v;
}

struct PlotRow { double b,A,value; int method; };
int plot_method(const std::string& name) {
    if (name=="ESS (reimherr)" || name=="Reimherr") return 0;
    if (name=="mOPESS" || name=="Jones") return 1;
    if (name=="ESS (CP)" || name=="CP") return 2;
    throw std::runtime_error("Unknown method in summary CSV: "+name);
}
std::vector<PlotRow> read_summary(const fs::path& file) {
    std::ifstream in(file);
    if (!in) throw std::runtime_error("Cannot read "+file.string());
    std::string line;
    std::getline(in,line); // header: a,b,A,method,mean_ess,valid_estimates
    std::vector<PlotRow> rows;
    while (std::getline(in,line)) {
        if (line.empty()) continue;
        std::array<std::string,6> cols;
        std::istringstream fields(line);
        for (auto& col:cols)
            if (!std::getline(fields,col,',')) throw std::runtime_error("Malformed "+file.string());
        rows.push_back({std::stod(cols[1]),std::stod(cols[2]),
                        cols[4]=="NA" ? NA : std::stod(cols[4]),plot_method(cols[3])});
    }
    if (rows.empty()) throw std::runtime_error("No grid cells in "+file.string());
    return rows;
}
std::vector<double> unique_axis(const std::vector<PlotRow>& rows,bool use_b) {
    std::vector<double> x;
    for (const auto& row:rows) x.push_back(use_b?row.b:row.A);
    std::sort(x.begin(),x.end());
    x.erase(std::unique(x.begin(),x.end()),x.end());
    return x;
}
size_t axis_index(const std::vector<double>& x,double value) {
    auto it=std::lower_bound(x.begin(),x.end(),value);
    if (it==x.end() || *it!=value) throw std::runtime_error("Unmatched grid coordinate");
    return size_t(it-x.begin());
}
struct PlotData {
    std::vector<double> b,A,heat,line_b,line;
    double line_A=NA;
    size_t heat_at(size_t ia,size_t ib,int k) const { return (ia*b.size()+ib)*3+k; }
    size_t line_at(size_t ib,int k) const { return ib*3+k; }
};
PlotData load_plot_data(const Config& c) {
    PlotData data;
    auto rows=read_summary(fs::path(c.output_dir)/"summary.csv");
    data.b=unique_axis(rows,true);
    data.A=unique_axis(rows,false);
    if (data.b.size()<2 || data.A.size()<2)
        throw std::runtime_error("Heatmap CSV needs at least two b and A coordinates");
    data.heat.assign(data.b.size()*data.A.size()*3,NA);
    for (const auto& row:rows)
        data.heat[data.heat_at(axis_index(data.A,row.A),axis_index(data.b,row.b),row.method)]=row.value;
    const fs::path line_file=fs::path(c.output_dir)/"line_summary.csv";
    if (fs::exists(line_file)) {
        auto lines=read_summary(line_file);
        auto line_A=unique_axis(lines,false);
        if (line_A.size()!=1) throw std::runtime_error("Line CSV must have one fixed A");
        data.line_A=line_A[0];
        data.line_b=unique_axis(lines,true);
        if (data.line_b.size()<2) throw std::runtime_error("Line CSV needs at least two b coordinates");
        data.line.assign(data.line_b.size()*3,NA);
        for (const auto& row:lines)
            data.line[data.line_at(axis_index(data.line_b,row.b),row.method)]=row.value;
    } else {
        // Plot-only compatibility with older heatmap-only output.
        auto it=std::min_element(data.A.begin(),data.A.end(),
            [&](double x,double y){return std::abs(x-c.line_A)<std::abs(y-c.line_A);});
        const size_t ia=size_t(it-data.A.begin());
        data.line_A=*it; data.line_b=data.b;
        data.line.assign(data.line_b.size()*3,NA);
        for (size_t ib=0;ib<data.b.size();++ib)
            for (int k=0;k<3;++k) data.line[data.line_at(ib,k)]=data.heat[data.heat_at(ia,ib,k)];
    }
    return data;
}
class PdfCanvas {
    double width_=0,height_=0;
    std::ostringstream content_;
    void color(const std::string& hex,bool stroke) {
        unsigned rgb=hex=="white"?0xffffff:hex=="black"?0:std::stoul(hex.substr(1),nullptr,16);
        content_<<((rgb>>16)&255)/255.0<<' '<<((rgb>>8)&255)/255.0<<' '
                <<(rgb&255)/255.0<<(stroke?" RG\n":" rg\n");
    }
public:
    void begin(double w,double h) { width_=w;height_=h;content_<<std::setprecision(8); }
    void rect(double x,double y,double w,double h,const std::string& fill) {
        color(fill,false);
        content_<<x<<' '<<height_-y-h<<' '<<w<<' '<<h<<" re f\n";
    }
    void clip(double x,double y,double w,double h) {
        content_<<"q "<<x<<' '<<height_-y-h<<' '<<w<<' '<<h<<" re W n\n";
    }
    void unclip() { content_<<"Q\n"; }
    void polyline(const std::vector<std::pair<double,double>>& points,
                  const std::string& stroke,double width) {
        if (points.size()<2) return;
        color(stroke,true);content_<<width<<" w [] 0 d\n";
        for (size_t i=0;i<points.size();++i)
            content_<<points[i].first<<' '<<height_-points[i].second
                    <<(i?" l\n":" m\n");
        content_<<"S\n";
    }
    void line(double x1,double y1,double x2,double y2,
              const std::string& stroke="#374151",double width=1) {
        polyline({{x1,y1},{x2,y2}},stroke,width);
    }
    void text(double x,double y,const std::string& label,double size,
              const std::string& anchor="middle",bool rotated=false) {
        std::string escaped;
        for (char ch:label) {
            if (ch=='(' || ch==')' || ch=='\\') escaped.push_back('\\');
            escaped.push_back(ch);
        }
        // Helvetica's average advance is about half the font size.
        double advance=0;
        for (char ch:label) advance+=size*(ch==' '?0.28:0.52);
        double offset=anchor=="middle"?-advance/2:anchor=="end"?-advance:0;
        content_<<"q "<<(rotated?"0 1 -1 0 ":"1 0 0 1 ")
                <<x<<' '<<height_-y<<" cm 0 0 0 rg BT /F1 "<<size
                <<" Tf "<<offset<<" 0 Td ("<<escaped<<") Tj ET Q\n";
    }
    void save(const fs::path& path) {
        std::ofstream out(path,std::ios::binary);
        out.exceptions(std::ios::failbit|std::ios::badbit);
        const std::string drawing=content_.str();
        std::ostringstream page;page<<width_<<' '<<height_;
        const std::vector<std::string> objects={
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 "+page.str()+
              "] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
            "<< /Length "+std::to_string(drawing.size())+" >>\nstream\n"+drawing+"\nendstream"};
        out<<"%PDF-1.4\n%\342\343\317\323\n";
        std::vector<std::streamoff> offsets;
        for (size_t i=0;i<objects.size();++i) {
            offsets.push_back(out.tellp());
            out<<i+1<<" 0 obj\n"<<objects[i]<<"\nendobj\n";
        }
        const auto xref=out.tellp();
        out<<"xref\n0 "<<objects.size()+1<<"\n0000000000 65535 f \n";
        for (auto offset:offsets)
            out<<std::setw(10)<<std::setfill('0')<<offset<<" 00000 n \n";
        out<<"trailer\n<< /Size "<<objects.size()+1
           <<" /Root 1 0 R >>\nstartxref\n"<<xref<<"\n%%EOF\n";
    }
};
double symlog(double x) {
    const double a=std::abs(x),linear=.25/.9;
    return std::copysign(a<=1?a*linear:linear+std::log10(a),x);
}
double signed_position(double x,double limit) {
    const double span=symlog(limit);
    return std::clamp((symlog(x)+span)/(2*span),0.0,1.0);
}
std::string rgb_hex(const std::array<int,3>& color) {
    char buf[8];
    std::snprintf(buf,sizeof buf,"#%02x%02x%02x",color[0],color[1],color[2]);
    return buf;
}
std::string ess_color(double value,int limit) {
    if (!std::isfinite(value)) return "#dddddd";
    const std::array<double,6> anchors={-double(limit),-.75*limit,-.5*limit,0,
                                         .5*limit,double(limit)};
    const std::array<std::array<int,3>,6> colors={{{139,0,0},{217,95,14},
        {239,138,98},{255,255,255},{33,102,172},{8,69,148}}};
    const double p=signed_position(value,limit);
    for (size_t k=1;k<anchors.size();++k) {
        const double hi=signed_position(anchors[k],limit);
        if (p<=hi || k+1==anchors.size()) {
            const double lo=signed_position(anchors[k-1],limit);
            const double f=hi>lo?std::clamp((p-lo)/(hi-lo),0.0,1.0):0;
            std::array<int,3> rgb{};
            for (int channel=0;channel<3;++channel)
                rgb[channel]=int(std::lround(colors[k-1][channel]+
                    f*(colors[k][channel]-colors[k-1][channel])));
            return rgb_hex(rgb);
        }
    }
    return "#084594";
}
std::string number_label(double x) {
    std::ostringstream out;
    out<<std::setprecision(3)<<x;
    return out.str();
}
std::vector<double> decade_ticks(double min,double max) {
    std::vector<double> ticks;
    for (int exponent=int(std::floor(std::log10(min)));
         exponent<=int(std::ceil(std::log10(max)));++exponent) {
        const double x=std::pow(10.0,exponent);
        if (x>=min*(1-1e-10) && x<=max*(1+1e-10)) ticks.push_back(x);
    }
    return ticks;
}
std::vector<double> log_edges(const std::vector<double>& values) {
    std::vector<double> z(values.size()+1);
    for (size_t i=1;i<values.size();++i)
        z[i]=.5*(std::log10(values[i-1])+std::log10(values[i]));
    z[0]=2*std::log10(values[0])-z[1];
    z.back()=2*std::log10(values.back())-z[values.size()-1];
    return z;
}
void plot_pdf(const Config& c) {
    const PlotData data=load_plot_data(c);
    double largest=0;
    for (double value:data.heat) if (std::isfinite(value))
        largest=std::max(largest,std::abs(value));
    const int limit=std::max(1,int(std::ceil(largest)));
    const double left=77,top=57,panel=238,gap=56;
    const double line_x=left+3*(panel+gap),width=line_x+panel+37;
    const double color_y=top+panel+78,height=color_y+85;
    PdfCanvas pdf;pdf.begin(width,height);
    pdf.rect(0,0,width,height,"white");
    const std::array<std::string,3> names={"ESS (reimherr)","mOPESS","ESS (CP)"};
    const std::array<std::string,3> line_colors={"#2166ac","#b2182b","#333333"};
    const auto bx=log_edges(data.b), ay=log_edges(data.A);
    auto x_heat=[&](double x,double x0) {
        return x0+panel*(x-bx.front())/(bx.back()-bx.front());
    };
    auto y_heat=[&](double y) {
        return top+panel*(ay.back()-y)/(ay.back()-ay.front());
    };
    for (int k=0;k<3;++k) {
        const double x0=left+k*(panel+gap);
        pdf.text(x0+panel/2,top-20,names[k],14);
        for (size_t ia=0;ia<data.A.size();++ia)
            for (size_t ib=0;ib<data.b.size();++ib) {
                const double xa=x_heat(bx[ib],x0),xb=x_heat(bx[ib+1],x0);
                const double ya=y_heat(ay[ia+1]),yb=y_heat(ay[ia]);
                pdf.rect(xa,ya,xb-xa+.05,yb-ya+.05,
                    ess_color(data.heat[data.heat_at(ia,ib,k)],limit));
                if (!std::isfinite(data.heat[data.heat_at(ia,ib,k)])) {
                    const double cx=(xa+xb)/2,cy=(ya+yb)/2;
                    const double radius=.20*std::min(xb-xa,yb-ya);
                    const double stroke=std::min(.8,radius*.3);
                    pdf.line(cx-radius,cy-radius,cx+radius,cy+radius,"#444444",stroke);
                    pdf.line(cx-radius,cy+radius,cx+radius,cy-radius,"#444444",stroke);
                }
            }
        pdf.line(x0,top,x0+panel,top);
        pdf.line(x0,top+panel,x0+panel,top+panel);
        pdf.line(x0,top,x0,top+panel);
        pdf.line(x0+panel,top,x0+panel,top+panel);
        for (double tick:decade_ticks(data.b.front(),data.b.back())) {
            const double xx=x_heat(std::log10(tick),x0);
            pdf.line(xx,top+panel,xx,top+panel+4);
            pdf.text(xx,top+panel+17,number_label(tick),9);
        }
        for (double tick:decade_ticks(data.A.front(),data.A.back())) {
            const double yy=y_heat(std::log10(tick));
            pdf.line(x0-4,yy,x0,yy);
            pdf.text(x0-8,yy+3,number_label(tick),9,"end");
        }
        pdf.text(x0+panel/2,top+panel+36,"Inverse-gamma scale b",11);
        if (k==0) pdf.text(x0-48,top+panel/2,"Half-Cauchy scale A",11,"middle",true);
    }
    const double line_min=std::log10(data.line_b.front()),
                 line_max=std::log10(data.line_b.back());
    auto line_X=[&](double b) {
        return line_x+panel*(std::log10(b)-line_min)/(line_max-line_min);
    };
    auto line_Y=[&](double value) {
        return top+panel*(ess_max(c)-value)/(2.0*ess_max(c));
    };
    pdf.text(line_x+panel/2,top-20,"ESS at A = "+number_label(data.line_A),14);
    for (int tick=-5*(ess_max(c)/5);tick<=5*(ess_max(c)/5);tick+=5) {
        const double yy=line_Y(tick);
        pdf.line(line_x-4,yy,line_x,yy);
        pdf.text(line_x-8,yy+3,std::to_string(tick),9,"end");
    }
    if (ess_max(c)%5!=0) {
        for (int tick:{-ess_max(c),ess_max(c)}) {
            const double yy=line_Y(tick);
            pdf.line(line_x-4,yy,line_x,yy);
            pdf.text(line_x-8,yy+3,std::to_string(tick),9,"end");
        }
    }
    for (double tick:decade_ticks(data.line_b.front(),data.line_b.back())) {
        const double xx=line_X(tick);
        pdf.line(xx,top+panel,xx,top+panel+4);
        pdf.text(xx,top+panel+17,number_label(tick),9);
    }
    pdf.clip(line_x,top,panel,panel);
    pdf.line(line_x,line_Y(0),line_x+panel,line_Y(0),"#aaaaaa",.7);
    for (int k=0;k<3;++k) {
        std::vector<std::pair<double,double>> segment;
        auto flush=[&]() { pdf.polyline(segment,line_colors[k],2.2);segment.clear(); };
        for (size_t ib=0;ib<data.line_b.size();++ib) {
            const double value=data.line[data.line_at(ib,k)];
            if (std::isfinite(value)) segment.push_back({line_X(data.line_b[ib]),line_Y(value)});
            else flush();
        }
        flush();
    }
    pdf.unclip();
    pdf.line(line_x,top,line_x+panel,top);
    pdf.line(line_x,top+panel,line_x+panel,top+panel);
    pdf.line(line_x,top,line_x,top+panel);
    pdf.line(line_x+panel,top,line_x+panel,top+panel);
    pdf.text(line_x+panel/2,top+panel+36,"Inverse-gamma scale b",11);
    pdf.text(line_x-46,top+panel/2,"Mean ESS",11,"middle",true);
    for (int k=0;k<3;++k) {
        const double yy=color_y+7+k*20;
        pdf.line(line_x+5,yy,line_x+32,yy,line_colors[k],2.2);
        pdf.text(line_x+40,yy+3,names[k],10,"start");
    }
    // Shared signed blue/red legend, with integer ticks and both endpoints.
    const double color_x=left,color_width=3*panel+2*gap,color_height=16;
    const int steps=300;
    for (int i=0;i<steps;++i) {
        const double x=color_x+color_width*i/steps;
        // Invert the signed normalization in the linear neighborhood of zero.
        const double z=(2.0*(i+.5)/steps-1)*symlog(limit);
        const double inverse=std::abs(z)<=.25/.9 ? z/(.25/.9)
            : std::copysign(std::pow(10.0,std::abs(z)-.25/.9),z);
        pdf.rect(x,color_y,color_width/steps+.1,color_height,ess_color(inverse,limit));
    }
    pdf.line(color_x,color_y,color_x+color_width,color_y);
    pdf.line(color_x,color_y+color_height,color_x+color_width,color_y+color_height);
    pdf.line(color_x,color_y,color_x,color_y+color_height);
    pdf.line(color_x+color_width,color_y,color_x+color_width,color_y+color_height);
    std::vector<int> ticks={-limit,0,limit};
    for (int tick=-5*(limit/5);tick<=5*(limit/5);tick+=5) ticks.push_back(tick);
    std::sort(ticks.begin(),ticks.end());
    ticks.erase(std::unique(ticks.begin(),ticks.end()),ticks.end());
    for (int tick:ticks) {
        const double xx=color_x+color_width*signed_position(tick,limit);
        pdf.line(xx,color_y+color_height,xx,color_y+color_height+4);
        if (std::abs(tick)==limit && limit%5!=0)
            pdf.text(xx,color_y-6,std::to_string(tick),9);
        else pdf.text(xx,color_y+color_height+17,std::to_string(tick),9);
    }
    pdf.text(color_x+color_width/2,color_y+color_height+35,
             "Mean effective sample size",11);
    const fs::path path=fs::path(c.output_dir)/"heatmaps.pdf";
    pdf.save(path);
    std::cout<<"Saved vector PDF: "<<fs::absolute(path)<<'\n'<<std::flush;
}
Config parse(int argc, char** argv) {
    Config c;
    for (int i=1;i<argc;++i) {
        std::string key=argv[i];
        if (key=="--help") {
            std::cout<<"Options: --N --obs-reps --ess-reps --sim-reps (--samp-reps alias) "
                     <<"--draws --jones-draws --cp-draws --burn-in "
                     <<"--b-grid --A-grid --line-grid --line-A --a --mu0 --tau0 "
                     <<"--b-min --b-max --A-min --A-max "
                     <<"--alpha --true-mean --true-sd --data-seed --sampling-seed "
                     <<"--cp-loss 1|2 "
                     <<"--cp-truncation one-sided|two-sided --max-tasks --progress-messages --progress-seconds --n-jobs --output-dir --plot-only\n"
                     <<"Line panel defaults: fixed --line-A 2.27, 51 b points; "
                     <<"--max-tasks limits each section independently; "
                     <<"--progress-messages defaults to 10 completion checkpoints per section; "
                     <<"--progress-seconds controls the monitor wake interval.\n"
                     <<"Default output: output_dir beside the executable; "
                     <<"--output-dir overrides this location.\n"
                     <<"MCMC: --draws is the retained sample size; warm-up defaults to "
                     <<"ceil(0.10 * draws). --burn-in explicitly overrides it.\n"
                     <<"Retained samples: --draws 1000 for Reimherr, --jones-draws 5000 for W2, "
                     <<"--cp-draws 1000 for CP. Each uses 10% warm-up unless --burn-in overrides it.\n"
                     <<"--sim-reps / --samp-reps controls only Reimherr bootstrap paths; "
                     <<"no warm-up is applied to those resamples.\n"
                     <<"Threads: --n-jobs 0 (default) uses SLURM_CPUS_PER_TASK when set, "
                     <<"otherwise all available hardware threads.\n"
                     <<"ESS search is capped at |m| <= N-3; Reimherr skips m=-(N-3) "
                     <<"because its baseline posterior variance is infinite at n=3.\n"
                     <<"Simulation defaults: 1 observed dataset, 10 ESS repeats, "
                     <<"50 Reimherr-only bootstrap repeats (--sim-reps). Jones uses two-sided posterior "
                     <<"predictive paths; CP uses baseline posterior-mean model paths.\n";
            std::exit(0);
        }
        if (key=="--plot-only") { c.plot_only=true; continue; }
        if (i+1>=argc) throw std::invalid_argument("Missing value for "+key);
        std::string val=argv[++i];
        auto integer=[&](){return std::stoi(val);};
        auto real=[&](){return std::stod(val);};
        if (key=="--N") c.N=integer(); else if (key=="--obs-reps") c.obs_reps=integer();
        else if (key=="--ess-reps") c.ess_reps=integer();
        else if (key=="--sim-reps" || key=="--samp-reps") c.samp_reps=integer();
        else if (key=="--draws" || key=="--L") c.draws=integer();
        else if (key=="--jones-draws") c.jones_draws=integer();
        else if (key=="--cp-draws") c.cp_draws=integer();
        else if (key=="--burn-in") { c.burn_in=integer(); c.burn_in_explicit=true; }
        else if (key=="--b-grid") c.b_grid=integer(); else if (key=="--A-grid") c.A_grid=integer();
        else if (key=="--line-grid") c.line_grid=integer(); else if (key=="--line-A") c.line_A=real();
        else if (key=="--line-b" || key=="--line-vary")
            throw std::invalid_argument("The line plot always varies b; use --line-A to set its fixed half-Cauchy scale");
        else if (key=="--a") c.a=real(); else if (key=="--mu0") c.mu0=real();
        else if (key=="--tau0") c.tau0=real(); else if (key=="--b-min") c.b_min=real();
        else if (key=="--b-max") c.b_max=real(); else if (key=="--A-min") c.A_min=real();
        else if (key=="--A-max") c.A_max=real(); else if (key=="--alpha") c.alpha=real();
        else if (key=="--true-mean") c.true_mean=real(); else if (key=="--true-sd") c.true_sd=real();
        else if (key=="--data-seed") c.data_seed=std::stoull(val);
        else if (key=="--sampling-seed") c.sampling_seed=std::stoull(val);
        else if (key=="--sampling")
            throw std::invalid_argument("--sampling is obsolete: Reimherr uses resampling, Jones uses two-sided predictive, CP uses the baseline posterior-mean model");
        else if (key=="--cp-loss") c.cp_loss=integer();
        else if (key=="--cp-truncation") c.cp_truncation=val;
        else if (key=="--output-dir") { c.output_dir=val; c.output_dir_explicit=true; }
        else if (key=="--max-tasks") c.max_tasks=integer();
        else if (key=="--progress-messages") c.progress_messages=integer();
        else if (key=="--progress-seconds") c.progress_seconds=real();
        else if (key=="--n-jobs" || key=="--threads") c.n_jobs=integer();
        else throw std::invalid_argument("Unknown option: "+key);
    }
    if (!c.burn_in_explicit) c.burn_in=c.draws/10+(c.draws%10!=0);
    if (c.N<4 || c.obs_reps<1 || c.ess_reps<1 || c.samp_reps<1 || c.draws<20 || c.burn_in<0
        || c.b_grid<2 || c.A_grid<2 || c.line_grid<2 || c.line_A<=0 || c.max_tasks<0
        || c.progress_messages<1 || c.n_jobs<0 || c.jones_draws<20 || c.cp_draws<20
        || !std::isfinite(c.progress_seconds) || c.progress_seconds<=0
        || c.a<=0 || c.tau0<=0 || c.true_sd<=0
        || c.b_min<=0 || c.b_max<=c.b_min || c.A_min<=0 || c.A_max<=c.A_min
        || c.alpha<=0 || c.alpha>=1 || (c.cp_loss!=1 && c.cp_loss!=2)
        || (c.cp_truncation!="one-sided" && c.cp_truncation!="two-sided"))
        throw std::invalid_argument("Invalid configuration; use --help for options");
    return c;
}
struct Accum { double sum=0; int count=0; void add(double x) { if (std::isfinite(x)) {sum+=x; ++count;} } };
using Clock=std::chrono::steady_clock;
std::string fmt_time(double s) {
    std::ostringstream out;
    out<<std::fixed;
    if (s<60) out<<std::setprecision(1)<<s<<" s";
    else if (s<3600) out<<std::setprecision(2)<<s/60<<" mins";
    else out<<std::setprecision(2)<<s/3600<<" hrs";
    return out.str();
}
unsigned requested_workers(const Config& c) {
    if (c.n_jobs>0) return unsigned(c.n_jobs);
    if (const char* allocated=std::getenv("SLURM_CPUS_PER_TASK")) {
        const int count=std::atoi(allocated);
        if (count>0) return unsigned(count);
    }
    const unsigned available=std::thread::hardware_concurrency();
    return available?available:1;
}
unsigned worker_count(const Config& c,int jobs) {
    return std::min(requested_workers(c),unsigned(jobs));
}
int main(int argc, char** argv) {
    try {
        Config c=parse(argc,argv);
        const auto program_start=Clock::now();
        if (!c.output_dir_explicit) {
            fs::path executable;
            std::error_code error;
            executable=fs::read_symlink("/proc/self/exe",error);
            if (error) executable=fs::absolute(argv[0]);
            c.output_dir=(executable.parent_path()/"output_dir").string();
        }
        fs::create_directories(c.output_dir);
        if (c.plot_only) { plot_pdf(c); return 0; }
        std::cout<<"Simulation worker threads requested: "<<requested_workers(c);
        if (const char* allocated=std::getenv("SLURM_CPUS_PER_TASK"))
            if (*allocated) std::cout<<"; Slurm CPUs allocated: "<<allocated;
        std::cout<<'\n'<<std::flush;
        std::array<Config,3> method_config={c,c,c};
        method_config[1].draws=c.jones_draws;
        method_config[2].draws=c.cp_draws;
        const std::array<std::string,3> labels={"Reimherr","Jones","CP"};
        for (int k=0;k<3;++k) {
            auto& cfg=method_config[k];
            if (!c.burn_in_explicit) cfg.burn_in=cfg.draws/10+(cfg.draws%10!=0);
            std::cout<<labels[k]<<": "<<cfg.draws<<" retained posterior samples, "
                     <<cfg.burn_in<<" half-Cauchy warm-up iterations.\n";
        }
        std::cout<<"IG sampling is direct (no warm-up); CP uses the IG CDF. Reimherr uses "
                 <<c.samp_reps<<" bootstrap resamples with no resampling warm-up.\n"<<std::flush;
        std::ofstream timing(fs::path(c.output_dir)/"timings.csv");
        if (!timing) throw std::runtime_error("Cannot create timings.csv");
        timing<<"section,wall_seconds,reimherr_worker_seconds,jones_worker_seconds,cp_worker_seconds\n";
        auto b=geomspace(c.b_min,c.b_max,c.b_grid), A=geomspace(c.A_min,c.A_max,c.A_grid);
        auto line_scales=std::vector<double>{c.line_A};
        auto line_rates=geomspace(c.b_min,c.b_max,c.line_grid);
        Rng data(c.data_seed);
        std::vector<std::vector<double>> X(c.obs_reps,std::vector<double>(c.N));
        for (auto& row:X) for (double& x:row) x=c.true_mean+c.true_sd*normal(data);
        std::array<std::string,3> names={"ESS (reimherr)","mOPESS","ESS (CP)"};
        auto run_section=[&](const std::vector<double>& scales,const std::vector<double>& rates,
                             const std::string& prefix,int index,const std::string& name,int method) {
            const int available_pairs=int(scales.size())*c.obs_reps;
            const int pair_limit=c.max_tasks?std::min(c.max_tasks,available_pairs):available_pairs;
            const int nb=int(rates.size());
            const int64_t job_count=int64_t(pair_limit)*c.ess_reps*nb;
            if (job_count>std::numeric_limits<int>::max())
                throw std::runtime_error("Too many grid/replicate jobs");
            const int jobs=int(job_count);
            const int replicates=pair_limit*c.ess_reps;
            const unsigned workers=worker_count(c,jobs);
            const auto section_start=Clock::now();
            std::cout<<"\n=== Section "<<index<<"/4: "<<name<<" ===\n"
                     <<"  A points: "<<scales.size()<<", b points: "<<rates.size()
                     <<", tasks: "<<jobs<<" (A, b, observed, ESS), workers: "<<workers
                     <<'\n'<<std::flush;
            struct TaskBase { Stats observed; std::array<std::vector<double>,3> base;
                              std::array<double,3> reference={NA,NA,NA}; };
            std::array<double,3> method_seconds={0,0,0};
            std::vector<TaskBase> bases(pair_limit);
            for (int pair=0;pair<pair_limit;++pair) {
                const int ia=pair/c.obs_reps,o=pair%c.obs_reps;
                auto& item=bases[pair];
                item.observed=prefixes(X[o],c).back();
                for (int k=0;k<3;++k) if (method<0 || method==k) {
                    const auto start=Clock::now();
                    Rng chain=stream(c,o,0,10);
                    item.base[k]=baseline(c.N,item.observed.t,scales[ia],method_config[k],chain);
                    if (item.base[k].empty()) throw std::runtime_error("Invalid baseline posterior draw");
                    item.reference[k]=mean(item.base[k]);
                    method_seconds[k]+=std::chrono::duration<double>(Clock::now()-start).count();
                }
            }
            std::ofstream raw(fs::path(c.output_dir)/(prefix+"raw.csv"));
            if (!raw) throw std::runtime_error("Cannot create raw CSV");
            raw<<std::setprecision(17)<<"a,b,A,observed_rep,ess_rep,method,ess,minimum_loss\n";
            std::vector<Accum> totals(scales.size()*rates.size()*3);
            std::vector<std::array<Result,3>> cells(jobs);
            std::vector<std::once_flag> rh_ready(replicates);
            std::vector<std::vector<Result>> rh_cache(replicates);
            std::vector<uint8_t> completed(jobs,0);
            std::atomic<int> next{0};
            std::atomic<bool> failed{false};
            std::mutex mutex;
            std::condition_variable progress_changed;
            std::exception_ptr worker_error;
            int done=0,next_flush=0,checkpoint=1;
            auto worker=[&]() {
                try {
                    while (!failed) {
                        const int task=next.fetch_add(1);
                        if (task>=jobs) break;
                        // Visit independent replicates first to spread expensive work.
                        const int replicate=task%replicates,ib=task/replicates;
                        const int pair=replicate/c.ess_reps,e=replicate%c.ess_reps;
                        const int ia=pair/c.obs_reps,o=pair%c.obs_reps;
                        const auto& item=bases[pair];
                        const std::vector<double> rate={rates[ib]};
                        const int output_index=replicate*nb+ib;
                        std::array<double,3> seconds={0,0,0};
                        if (method<0 || method==0) {
                            std::call_once(rh_ready[replicate],[&]() {
                                const auto start=Clock::now();
                                rh_cache[replicate]=reimherr(method_config[0],X[o],scales[ia],rates,item.reference[0],o,e);
                                seconds[0]=std::chrono::duration<double>(Clock::now()-start).count();
                            });
                            cells[output_index][0]=rh_cache[replicate][ib];
                        }
                        if (method<0 || method==1) {
                            const auto start=Clock::now();
                            cells[output_index][1]=jones(method_config[1],X[o],scales[ia],rate,item.base[1],item.observed,o,e,ib)[0];
                            seconds[1]=std::chrono::duration<double>(Clock::now()-start).count();
                        }
                        if (method<0 || method==2) {
                            const auto start=Clock::now();
                            cells[output_index][2]=cp(method_config[2],scales[ia],rate,item.base[2],item.observed,item.reference[2],o,e)[0];
                            seconds[2]=std::chrono::duration<double>(Clock::now()-start).count();
                        }
                        std::lock_guard<std::mutex> lock(mutex);
                        for (int k=0;k<3;++k) method_seconds[k]+=seconds[k];
                        completed[output_index]=1;
                        ++done;
                        while (next_flush<jobs && completed[next_flush]) {
                            const int write_rep=next_flush/nb;
                            const int write_pair=write_rep/c.ess_reps;
                            const int write_e=write_rep%c.ess_reps;
                            const int write_ia=write_pair/c.obs_reps;
                            const int write_o=write_pair%c.obs_reps;
                            {
                                const size_t ib=size_t(next_flush%nb);
                                const auto& row=cells[next_flush];
                                for (int k=0;k<3;++k) {
                                    if (method>=0 && method!=k) continue;
                                    totals[(size_t(write_ia)*rates.size()+ib)*3+k].add(row[k].ess);
                                    raw<<c.a<<','<<rates[ib]<<','<<scales[write_ia]<<','
                                       <<write_o<<','<<write_e<<','<<names[k]<<',';
                                    if (std::isfinite(row[k].ess)) raw<<row[k].ess; else raw<<"NA";
                                    raw<<',';
                                    if (std::isfinite(row[k].loss)) raw<<row[k].loss; else raw<<"NA";
                                    raw<<'\n';
                                }
                            }
                            ++next_flush;
                        }
                        raw.flush();
                        progress_changed.notify_one();
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lock(mutex);
                    if (!worker_error) worker_error=std::current_exception();
                    failed=true;
                    progress_changed.notify_one();
                }
            };
            std::vector<std::thread> threads;
            try {
                for (unsigned i=0;i<workers;++i) threads.emplace_back(worker);
            } catch (...) {
                failed=true;
                for (auto& thread:threads) thread.join();
                throw;
            }
            {
                std::unique_lock<std::mutex> lock(mutex);
                while (!failed) {
                    progress_changed.wait_for(lock,std::chrono::duration<double>(c.progress_seconds),[&]() {
                        return failed || done==jobs ||
                            int64_t(done)*c.progress_messages>=int64_t(checkpoint)*jobs;
                    });
                    if (failed) break;
                    const int reached=int(int64_t(done)*c.progress_messages/jobs);
                    if (reached>=checkpoint) {
                        const double minutes=std::chrono::duration<double>(Clock::now()-section_start).count()/60;
                        std::ostringstream message;
                        message<<"  "<<std::lround(100.0*reached/c.progress_messages)
                               <<"% complete. Time elapsed: "<<std::fixed<<std::setprecision(2)
                               <<minutes<<" mins. Time left: "<<minutes*(jobs-done)/done<<" mins.";
                        std::cout<<message.str()<<'\n'<<std::flush;
                        checkpoint=reached+1;
                    }
                    if (done==jobs) break;
                }
            }
            for (auto& thread:threads) thread.join();
            if (worker_error) std::rethrow_exception(worker_error);
            if (next_flush!=jobs || !raw)
                throw std::runtime_error("Incomplete raw CSV output");
            std::ofstream summary(fs::path(c.output_dir)/(prefix+"summary.csv"));
            if (!summary) throw std::runtime_error("Cannot create summary CSV");
            summary<<std::setprecision(17)<<"a,b,A,method,mean_ess,valid_estimates\n";
            for (size_t ia=0;ia<scales.size();++ia) for (size_t ib=0;ib<rates.size();++ib)
                for (int k=0;k<3;++k) {
                    if (method>=0 && method!=k) continue;
                    auto t=totals[(ia*rates.size()+ib)*3+k];
                    summary<<c.a<<','<<rates[ib]<<','<<scales[ia]<<','<<names[k]<<',';
                    if (t.count) summary<<t.sum/t.count; else summary<<"NA";
                    summary<<','<<t.count<<'\n';
                }
            const double wall=std::chrono::duration<double>(Clock::now()-section_start).count();
            timing<<name<<','<<wall;
            for (double seconds:method_seconds) timing<<','<<seconds;
            timing<<'\n';timing.flush();
            for (int k=0;k<3;++k) if (method<0 || method==k)
                std::cout<<"  "<<labels[k]<<" accumulated worker time: "<<fmt_time(method_seconds[k])<<'\n';
            std::cout<<"  Section "<<index<<"/4 finished in "
                     <<fmt_time(std::chrono::duration<double>(Clock::now()-section_start).count())
                     <<"; total time so far: "
                     <<fmt_time(std::chrono::duration<double>(Clock::now()-program_start).count())
                     <<'\n'<<std::flush;
        };
        run_section(A,b,"reimherr_",1,"Reimherr heatmap",0);
        run_section(A,b,"jones_",2,"Jones heatmap",1);
        run_section(A,b,"cp_",3,"CP heatmap",2);
        // Combined tables retain the plotting interface and all method labels.
        for (const std::string suffix:{"raw.csv","summary.csv"}) {
            std::ofstream out(fs::path(c.output_dir)/suffix);
            if (!out) throw std::runtime_error("Cannot create combined CSV");
            bool first=true;
            for (const std::string prefix:{"reimherr_","jones_","cp_"}) {
                std::ifstream in(fs::path(c.output_dir)/(prefix+suffix));
                if (!in) throw std::runtime_error("Cannot read method CSV");
                std::string line;std::getline(in,line);
                if (first) { out<<line<<'\n';first=false; }
                out<<in.rdbuf();
            }
        }
        run_section(line_scales,line_rates,"line_",4,"Line plot",-1);
        plot_pdf(c);
        std::cout<<"Saved heatmap and line CSV tables in "<<fs::absolute(c.output_dir)<<'\n';
        std::cout<<"Total time: "
                 <<fmt_time(std::chrono::duration<double>(Clock::now()-program_start).count())
                 <<'\n'<<std::flush;
        return 0;
    } catch (const std::exception& ex) { std::cerr<<"Error: "<<ex.what()<<'\n'; return 1; }
}
