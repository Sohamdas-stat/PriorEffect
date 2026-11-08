/* Poisson comparison of two methods: Reimherr with empirical resampling
and Wiesenfarth with baseline posterior
predictive. Only RHWF_variations.pdf is saved. Gamma parameters are shape/rate.
Build: c++ -O3 -std=c++17 -pthread RHWF_variations.cpp -o RHWF_variations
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

struct Config {
    int N=20,grid=201,obs_reps=1,ess_reps=1000,samp_reps=1000,ess_max=-1;
    int jobs=std::max(1,int(std::thread::hardware_concurrency())-1),progress_messages=10;
    std::string engine="conditional",predictive_mode="shared",baseline="jeffreys";
    double xmin=1,xmax=40,true_rate=4,prior_rate=5,baseline_shape=.5,baseline_rate=.1;
    uint64_t data_seed=20261015,sampling_seed=20261031;
    fs::path output_dir=fs::absolute(fs::path(__FILE__)).parent_path()/"output_dir";
};
void usage(){std::cout<<R"HELP(RHWF_variations: Poisson only, one RH curve and one WF curve
--N 20 --grid 201 --obs-reps 1 --ess-max INT (default N-1)
--engine conditional|exact|mc (default conditional)
--predictive-mode shared|iid (default shared; applies to both predictive schemes)
--ess-reps 1000 --samp-reps 1000
--alpha-min 1 --alpha-max 40 --true-rate 4 --prior-rate 5
--baseline jeffreys|epsilon --baseline-shape 0.5 --baseline-rate 0.1 (epsilon only)
--data-seed 20261015 --sampling-seed 20261031
--n-jobs INT --progress-messages 10 --output-dir PATH
Only RHWF_variations.pdf is written. Gamma parameters use shape/rate.
RH: empirical resampling (reference=baseline posterior mean).
WF: baseline posterior predictive (reference=baseline posterior mean).
Conditional integrates sampling losses given sampled parameters; mc samples datasets.
Exact ignores ess-reps/samp-reps/sampling-seed.
)HELP";}
Config parse(int argc,char** argv){
    Config c;
    for(int i=1;i<argc;++i){std::string k=argv[i];if(k=="--help"){usage();std::exit(0);}
        if(++i==argc)throw std::runtime_error("Missing value for "+k);std::string v=argv[i];std::size_t used=0;
        auto integer=[&](){int n=std::stoi(v,&used);if(used!=v.size())throw std::runtime_error("Invalid integer for "+k);return n;};
        auto real=[&](){double n=std::stod(v,&used);if(used!=v.size()||!std::isfinite(n))throw std::runtime_error("Invalid number for "+k);return n;};
        auto seed=[&](){if(v.empty()||v[0]=='-')throw std::runtime_error("Invalid seed");auto n=std::stoull(v,&used);if(used!=v.size())throw std::runtime_error("Invalid seed");return n;};
        if(k=="--N")c.N=integer();else if(k=="--grid")c.grid=integer();
        else if(k=="--obs-reps")c.obs_reps=integer();else if(k=="--ess-reps")c.ess_reps=integer();
        else if(k=="--samp-reps")c.samp_reps=integer();else if(k=="--ess-max")c.ess_max=integer();
        else if(k=="--n-jobs")c.jobs=integer();else if(k=="--progress-messages")c.progress_messages=integer();
        else if(k=="--engine")c.engine=v;else if(k=="--predictive-mode")c.predictive_mode=v;
        else if(k=="--baseline")c.baseline=v;
        else if(k=="--alpha-min"||k=="--poisson-alpha-min")c.xmin=real();
        else if(k=="--alpha-max"||k=="--poisson-alpha-max")c.xmax=real();
        else if(k=="--true-rate"||k=="--poisson-true-rate")c.true_rate=real();
        else if(k=="--prior-rate"||k=="--poisson-prior-rate")c.prior_rate=real();
        else if(k=="--baseline-shape")c.baseline_shape=real();else if(k=="--baseline-rate")c.baseline_rate=real();
        else if(k=="--data-seed")c.data_seed=seed();else if(k=="--sampling-seed")c.sampling_seed=seed();
        else if(k=="--output-dir")c.output_dir=v;else throw std::runtime_error("Unknown option: "+k);
    }
    if(c.ess_max==-1)c.ess_max=c.N-1;
    if(c.N<2||c.N>1000000||c.grid<3||c.obs_reps<1||c.ess_reps<1||c.samp_reps<1||c.jobs<1||c.progress_messages<1
       ||c.ess_max<1||c.ess_max>=c.N||c.xmin<=0||c.xmin>=c.xmax||c.true_rate<0)throw std::runtime_error("Invalid dimensions or model parameters");
    if(c.engine!="exact"&&c.engine!="conditional"&&c.engine!="mc")throw std::runtime_error("Invalid engine");
    if(c.predictive_mode!="shared"&&c.predictive_mode!="iid")throw std::runtime_error("Invalid predictive-mode");
    if(c.baseline!="jeffreys"&&c.baseline!="epsilon")throw std::runtime_error("Invalid baseline");
    for(double v:{c.prior_rate,c.baseline_shape,c.baseline_rate})
        if(!(v>0)||!std::isfinite(1/v))throw std::runtime_error("Gamma parameters must be positive");
    return c;
}

uint64_t mix(uint64_t x){x+=0x9e3779b97f4a7c15ULL;x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;x=(x^(x>>27))*0x94d049bb133111ebULL;return x^(x>>31);}
struct Data {std::vector<double> x;double sum=0,mean=0,variance=0;};
struct Prior {double a,b;};
struct Moments {double mean,variance;};
struct Law {double mean,within,between;};
using Losses=std::array<double,2>;
Prior posterior(Prior p,int k,double sum){return {p.a+sum,p.b+k};}
int minimum(const std::vector<double>& gaps,int M){
    double best=std::numeric_limits<double>::infinity();std::vector<int> ties;
    for(int j=0;j<int(gaps.size());++j){
        if(!std::isfinite(gaps[j]))throw std::runtime_error("Nonfinite loss gap");
        if(gaps[j]<best){best=gaps[j];ties.clear();}if(gaps[j]==best)ties.push_back(j-M);
    }
    return ties[(ties.size()-1)/2];
}
// Exact endpoints with the no-conflict parameter inserted at the nearest interior point.
double grid_value(double lo,double hi,int size,int index,double anchor){
    if(index==0)return lo;if(index==size-1)return hi;
    if(anchor>lo&&anchor<hi){
        const int nearest=std::clamp(int(std::lround((anchor-lo)/(hi-lo)*(size-1))),1,size-2);
        if(index==nearest)return anchor;
    }
    return lo+(hi-lo)*index/(size-1);
}
class Progress {
    std::string label;std::size_t total,checkpoints,next=1;Clock::time_point start=Clock::now();
public:
    Progress(std::string name,std::size_t tasks,int messages):label(name),total(tasks),checkpoints(std::min(tasks,std::size_t(messages))){
        std::cout<<"\n"<<label<<" progression:\n"<<std::flush;
    }
    void update(std::size_t done){
        while(next<checkpoints&&done>=std::size_t(std::ceil(static_cast<long double>(total)*next/checkpoints))){
            const double elapsed=std::chrono::duration<double>(Clock::now()-start).count()/60;
            std::ostringstream out;out<<std::fixed<<std::setprecision(2)
                <<"Progress ["<<label<<"]: "<<std::min(99L,std::lround(100.*next/checkpoints))
                <<"%, time elapsed: "<<elapsed<<" mins, estimated time left: "<<elapsed*(total-done)/done<<" mins\n";
            std::cout<<out.str()<<std::flush;++next;
        }
    }
    void finish(){
        std::ostringstream out;out<<std::fixed<<std::setprecision(2)
            <<"Progress ["<<label<<"]: 100%, time elapsed: "<<std::chrono::duration<double>(Clock::now()-start).count()/60
            <<" mins, estimated time left: 0.00 mins\n";std::cout<<out.str()<<std::flush;
    }
};
template<class Work> void grid_work(int grid,int requested,int messages,const std::string& label,Work work){
    Progress progress(label,grid,messages);std::atomic<int> next{0};std::atomic<bool> failed{false};
    std::mutex lock;std::exception_ptr error;int completed=0;
    auto worker=[&](){try{while(!failed){int g=next.fetch_add(1);if(g>=grid)break;work(g);
        std::lock_guard<std::mutex> guard(lock);progress.update(++completed);
    }}catch(...){std::lock_guard<std::mutex> guard(lock);if(!error)error=std::current_exception();failed=true;}};
    std::vector<std::thread> threads;
    try{for(int j=0;j<std::min(grid,requested);++j)threads.emplace_back(worker);}
    catch(...){failed=true;for(auto& t:threads)t.join();throw;}
    for(auto& t:threads)t.join();if(error)std::rethrow_exception(error);progress.finish();
}

enum Scheme {TARGET_PRIOR,BASELINE_POSTERIOR,RESAMPLING,KNOWN_TRUE};
Prior baseline(const Config& c){return c.baseline=="jeffreys"?Prior{.5,0}:Prior{c.baseline_shape,c.baseline_rate};}
Prior target(const Config& c,double alpha){return {alpha,c.prior_rate};}
Law predictive(Prior p){return {p.a/p.b,p.a/p.b,p.a/(p.b*p.b)};}
Moments sum_moments(const Config& c,Law law,int k){return {k*law.mean,k*law.within+(c.predictive_mode=="shared"?double(k)*k:k)*law.between};}
std::vector<Moments> all_sums(const Config& c,Law law){
    std::vector<Moments> sums(c.N+c.ess_max+1);for(int k=1;k<int(sums.size());++k)sums[k]=sum_moments(c,law,k);return sums;
}
Losses expected_losses(Prior prior,int k,Moments sum,double reference){
    double den=prior.b+k,mean=(prior.a+sum.mean)/den;
    double error=sum.variance/(den*den)+(mean-reference)*(mean-reference);
    double variance=(prior.a+sum.mean)/(den*den);
    if(!std::isfinite(error)||!std::isfinite(variance))throw std::runtime_error("Nonfinite posterior loss");
    // Reimherr: expected posterior variance + squared posterior-mean error.
    // Wiesenfarth (2020, pp. 328-329): sampling MSE of the posterior mean only.
    return {error+variance,error};
}
int estimate(const Config& c,Prior pi,Prior base,double reference,const std::vector<Moments>& sums,int method){
    std::vector<double> target_u(c.N+c.ess_max+1),base_u(target_u.size());
    for(int k=1;k<int(target_u.size());++k){target_u[k]=expected_losses(pi,k,sums[k],reference)[method];base_u[k]=expected_losses(base,k,sums[k],reference)[method];}
    std::vector<double> gaps(2*c.ess_max+1);
    for(int m=-c.ess_max;m<=c.ess_max;++m)
        gaps[m+c.ess_max]=method==0?std::abs(target_u[c.N]-base_u[c.N+m]):std::abs(target_u[c.N-m]-base_u[c.N]);
    return minimum(gaps,c.ess_max);
}
std::vector<Data> observations(const Config& c){
    std::vector<Data> all(c.obs_reps);
    for(int o=0;o<c.obs_reps;++o){std::mt19937_64 rng(mix(c.data_seed^mix(2)^mix(uint64_t(o+1)<<16)));
        std::poisson_distribution<int> draw(c.true_rate);auto& d=all[o];d.x.resize(c.N);
        for(double& x:d.x){x=draw(rng);d.sum+=x;}d.mean=d.sum/c.N;
        for(double x:d.x)d.variance+=(x-d.mean)*(x-d.mean);d.variance/=c.N;
    }return all;
}
// Preserve the original Poisson scheme seeds and paired grid draws.
uint64_t sampling_seed(const Config& c,int scheme,int o,int e){return mix(c.sampling_seed^mix(2)^mix(uint64_t(o+1)<<12)^mix(uint64_t(e+1)<<32)^mix(scheme+100));}
double draw_parameter(Prior p,std::mt19937_64& rng){return std::gamma_distribution<double>(p.a,1/p.b)(rng);}
Law sampled_parameter_law(const Config& c,Prior p,uint64_t seed){
    std::mt19937_64 rng(seed);
    if(c.predictive_mode=="shared"){double theta=draw_parameter(p,rng);return {theta,theta,0};}
    double mean=0,m2=0,within=0;
    for(int s=1;s<=c.samp_reps;++s){double theta=draw_parameter(p,rng),delta=theta-mean;
        mean+=delta/s;m2+=delta*(theta-mean);within+=(theta-within)/s;}
    return {mean,std::max(0.,within),std::max(0.,m2/c.samp_reps)};
}
std::vector<Moments> sampled_sums(const Config& c,int scheme,const Data& d,Prior generating,uint64_t seed){
    int length=c.N+c.ess_max;std::vector<double> means(length+1,0),m2(length+1,0);
    std::mt19937_64 rng(seed);std::uniform_int_distribution<int> resample(0,c.N-1);
    double latent=0;
    if(scheme!=RESAMPLING&&scheme!=KNOWN_TRUE&&c.predictive_mode=="shared")latent=draw_parameter(generating,rng);
    for(int s=1;s<=c.samp_reps;++s){double sum=0;
        for(int k=1;k<=length;++k){double y;
            if(scheme==RESAMPLING)y=d.x[resample(rng)];
            else if(scheme==KNOWN_TRUE)y=std::poisson_distribution<int>(c.true_rate)(rng);
            else {double theta=c.predictive_mode=="shared"?latent:draw_parameter(generating,rng);y=std::poisson_distribution<int>(theta)(rng);}
            sum+=y;double delta=sum-means[k];means[k]+=delta/s;m2[k]+=delta*(sum-means[k]);
        }
    }
    std::vector<Moments> sums(length+1);for(int k=1;k<=length;++k)sums[k]={means[k],std::max(0.,m2[k]/c.samp_reps)};return sums;
}
using Curves=std::array<std::vector<double>,3>;
Curves simulate(const Config& c,const std::vector<Data>& data){
    Curves curves;for(auto& v:curves)v.resize(c.grid);const Prior base=baseline(c);
    const int reps=c.engine=="exact"?1:c.ess_reps;
    using Bank=std::vector<std::vector<Moments>>;
    Bank baseline_bank(std::size_t(c.obs_reps)*reps),bootstrap_bank(baseline_bank.size());
    Progress preparation("Shared sampling moments",baseline_bank.size(),c.progress_messages);std::size_t done=0;
    for(int o=0;o<c.obs_reps;++o){const auto& d=data[o];Prior qb=posterior(base,c.N,d.sum);
        for(int e=0;e<reps;++e){auto id=std::size_t(o)*reps+e;
            if(c.engine=="exact"){
                baseline_bank[id]=all_sums(c,predictive(qb));bootstrap_bank[id]=all_sums(c,Law{d.mean,d.variance,0});
            }else{
                baseline_bank[id]=c.engine=="conditional"?all_sums(c,sampled_parameter_law(c,qb,sampling_seed(c,BASELINE_POSTERIOR,o,e))):sampled_sums(c,BASELINE_POSTERIOR,d,qb,sampling_seed(c,BASELINE_POSTERIOR,o,e));
                bootstrap_bank[id]=sampled_sums(c,RESAMPLING,d,qb,sampling_seed(c,RESAMPLING,o,e));
            }preparation.update(++done);
        }
    }preparation.finish();
    // Fixed true parameter: iid Poisson draws, with no latent prior mixing.
    const int true_reps=c.engine=="mc"?c.ess_reps:1;
    Bank true_bank(true_reps);
    for(int e=0;e<true_reps;++e)
        true_bank[e]=c.engine=="mc"
            ?sampled_sums(c,KNOWN_TRUE,data[0],base,sampling_seed(c,KNOWN_TRUE,0,e))
            :all_sums(c,Law{c.true_rate,c.true_rate,0});
    grid_work(c.grid,c.jobs,c.progress_messages,"Poisson RH and WF predictive comparison",[&](int g){
        Prior pi=target(c,grid_value(c.xmin,c.xmax,c.grid,g,c.true_rate*c.prior_rate));std::array<double,3> totals{};
        for(int o=0;o<c.obs_reps;++o){Prior qb=posterior(base,c.N,data[o].sum);const double reference=qb.a/qb.b;
            for(int e=0;e<reps;++e){auto id=std::size_t(o)*reps+e;
                totals[1]+=estimate(c,pi,base,reference,baseline_bank[id],1)/(double(reps)*c.obs_reps);
                totals[0]+=estimate(c,pi,base,reference,bootstrap_bank[id],0)/(double(reps)*c.obs_reps);
            }
        }
        for(int e=0;e<true_reps;++e)
            totals[2]+=double(estimate(c,pi,base,c.true_rate,true_bank[e],0))/true_reps;
        for(int curve=0;curve<3;++curve)curves[curve][g]=totals[curve];
    });return curves;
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
        const std::string theta_true=R"(\theta_{\text{true}})";
        for(size_t i=0;i<text.size();){
            if(text.compare(i,theta_star.size(),theta_star)==0){
                glyphs.push_back({'q',true,false});
                glyphs.push_back({'*',false,false,false,false,true});i+=theta_star.size();
            }
            else if(text.compare(i,theta_true.size(),theta_true)==0){
                glyphs.push_back({'q',true,false});
                for(unsigned char ch:std::string("true"))glyphs.push_back({ch,false,true});
                i+=theta_true.size();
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

void plot(const Config& c,const Curves& curves){
    PdfCanvas pdf;pdf.begin(650,700);pdf.rect(0,0,650,700,"white");
    const double left=80,top=65,side=520,limit=c.ess_max+1;
    auto px=[&](double x){return left+(x-c.xmin)/(c.xmax-c.xmin)*side;};
    auto py=[&](double y){return top+(limit-y)/(2*limit)*side;};
    pdf.text(left+side/2,30,"Poisson: Reimherr and Wiesenfarth",24,"middle",false);
    for(int t=0;t<=4;++t){double y=-limit+2*limit*t/4;
        pdf.line(left,py(y),left+side,py(y),"#E8E8E8",.7,"");pdf.text(left-10,py(y)+5,number(y),20,"end",false);
    }
    std::vector<double> ticks;
    if(c.xmin==1 && c.xmax==40) ticks={1,10,20,30,40};
    else for(int t=0;t<=4;++t) ticks.push_back(c.xmin+(c.xmax-c.xmin)*t/4);
    for(double x:ticks) pdf.text(px(x),top+side+28,number(x),20,"middle",false);
    pdf.line(left,py(0),left+side,py(0),"#BBBBBB",.8,"");
    double anchor=c.true_rate*c.prior_rate;
    if(anchor>=c.xmin&&anchor<=c.xmax)pdf.line(px(anchor),top,px(anchor),top+side,"black",3,"9 5");
    const std::array<std::string,3> colors={"#0072B2","#D55E00","#0072B2"};
    const std::array<std::string,3> dashes={"","","9 5"};
    for(int curve=0;curve<3;++curve){std::ostringstream path;path<<std::setprecision(12);
        for(int g=0;g<c.grid;++g)path<<(g?'L':'M')<<' '<<px(grid_value(c.xmin,c.xmax,c.grid,g,anchor))<<' '<<py(curves[curve][g])<<' ';
        pdf.path(path.str(),colors[curve],2.5,dashes[curve]);
    }
    pdf.line(left,top,left,top+side,"black",1.1,"");pdf.line(left,top+side,left+side,top+side,"black",1.1,"");
    pdf.text(left+side/2,top+side+65,"Prior shape α₀",24,"middle",false);pdf.text(25,top+side/2,"Mean estimated ESS",24,"middle",true);
    const std::array<std::string,3> labels={"Reimherr","Wiesenfarth","Reimherr (known truth)"};
    const double legend_width=335,legend_left=left+side-10-legend_width;
    pdf.rect(legend_left,top+10,legend_width,120,"white");
    for(int curve=0;curve<3;++curve){double y=top+35+curve*36;
        pdf.line(legend_left+15,y,legend_left+65,y,colors[curve],2.5,dashes[curve]);
        pdf.text(legend_left+80,y+8,labels[curve],24,"start",false);
    }
    fs::create_directories(c.output_dir);pdf.save(c.output_dir/"RHWF_variations.pdf");
}
int main(int argc,char** argv){try{
    const Config c=parse(argc,argv);const auto start=Clock::now();
    std::cout<<"===============================================\nPoisson: RH variations and one WF curve\n"
        <<"N="<<c.N<<"; grid="<<c.grid<<"; observations="<<c.obs_reps<<"; ESS search=["<<-c.ess_max<<", "<<c.ess_max<<"]\n"
        <<"Engine: "<<c.engine<<"; Predictive mode: "<<c.predictive_mode<<"; baseline: "<<c.baseline<<'\n'
        <<"WF: baseline posterior predictive, reference theta_star=theta_hat_b\n"
        <<"Only PDF is saved; intermediate results stay in memory.\n"<<std::flush;
    auto data=observations(c);auto curves=simulate(c,data);
    for(int i=0;i<3;++i){auto bounds=std::minmax_element(curves[i].begin(),curves[i].end());std::cout<<"Curve "<<i+1<<": mean ESS range ["<<*bounds.first<<", "<<*bounds.second<<"]\n";}
    plot(c,curves);std::cout<<"PDF saved to "<<fs::absolute(c.output_dir/"RHWF_variations.pdf")
        <<"\nTotal time: "<<std::chrono::duration<double>(Clock::now()-start).count()/60<<" mins\nExecution complete\n";
    return 0;
}catch(const std::exception& e){std::cerr<<"Error: "<<e.what()<<'\n';return 1;}}
