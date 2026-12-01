/* Three Poisson ESS cases with observation and sampling replication.
Standalone build: c++ -O3 -std=c++17 -pthread RHWF_versions.cpp -o RHWF_versions
Default output: output_dir/RHWF_versions.pdf. Gamma uses shape/rate. */
#include "Reimherr_plot_font.h"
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
    int N=20,grid=201,observation_replication=10,sampling_replication=1000,ess_max=-1;
    int jobs=4,progress_messages=10;
    bool save_data=false;
    std::string engine="mc",baseline="jeffreys";
    double xmin=1,xmax=40,true_rate=3,prior_rate=5,baseline_shape=.5,baseline_rate=.1;
    uint64_t data_seed=20261015,sampling_seed=20261031;
    fs::path output_dir=fs::absolute(fs::path(__FILE__)).parent_path()/"output_dir";
};
void usage(){std::cout<<R"HELP(RHWF_versions: three Poisson ESS cases, fixed generating parameters
--N 20 --grid 201 --observation-replication 10 --sampling-replication 1000
--ess-max INT (default N-1) --engine mc|exact (default mc)
--alpha-min 1 --alpha-max 40 --true-rate 3 --prior-rate 5
--baseline jeffreys|epsilon --baseline-shape 0.5 --baseline-rate 0.1
--data-seed 20261015 --sampling-seed 20261031
--n-jobs INT (default 4) --progress-messages 10 --output-dir PATH
--save-data yes|no (default no; only RHWF_versions.pdf is saved)
Case I: Reimherr posterior MSE, Y_j iid Poisson(true_rate), reference=true_rate.
Case II: Reimherr posterior MSE, Y_j resampled with replacement from observed data,
reference=theta_hat_b.
Case III: Wiesenfarth posterior-mean MSE, Y_j iid Poisson(theta_hat_b),
reference=theta_hat_b; target N-m.
Gamma uses shape/rate. Jeffreys: pi_b(lambda) proportional to lambda^(-1/2),
formally Gamma(1/2,0), improper; posterior Gamma(sum(x)+1/2,N).
MC averages losses across sampling-replication datasets BEFORE selecting one ESS per observed dataset.
Exact analytically integrates sampling losses and ignores sampling-replication and sampling-seed.
Lines and bands summarize one ESS estimate per observed dataset; observation-replication=1 collapses bands.
Writes RHWF_versions.pdf. With --save-data yes, also saves replicate/summary data and settings.
Bands are pointwise empirical 25th-75th percentiles, not confidence intervals.
)HELP";}
Config parse(int argc,char** argv){
    Config c;
    for(int i=1;i<argc;++i){std::string k=argv[i];if(k=="--help"){usage();std::exit(0);}
        if(++i==argc)throw std::runtime_error("Missing value for "+k);std::string v=argv[i];std::size_t used=0;
        auto integer=[&](){int n=std::stoi(v,&used);if(used!=v.size())throw std::runtime_error("Invalid integer for "+k);return n;};
        auto real=[&](){double n=std::stod(v,&used);if(used!=v.size()||!std::isfinite(n))throw std::runtime_error("Invalid number for "+k);return n;};
        auto seed=[&](){if(v.empty()||v[0]=='-')throw std::runtime_error("Invalid seed");auto n=std::stoull(v,&used);if(used!=v.size())throw std::runtime_error("Invalid seed");return n;};
        if(k=="--N")c.N=integer();else if(k=="--grid")c.grid=integer();
        else if(k=="--observation-replication")c.observation_replication=integer();
        else if(k=="--sampling-replication")c.sampling_replication=integer();else if(k=="--ess-max")c.ess_max=integer();
        else if(k=="--n-jobs")c.jobs=integer();else if(k=="--progress-messages")c.progress_messages=integer();
        else if(k=="--engine")c.engine=v;
        else if(k=="--baseline")c.baseline=v;
        else if(k=="--alpha-min")c.xmin=real();else if(k=="--alpha-max")c.xmax=real();
        else if(k=="--true-rate")c.true_rate=real();else if(k=="--prior-rate")c.prior_rate=real();
        else if(k=="--baseline-shape")c.baseline_shape=real();else if(k=="--baseline-rate")c.baseline_rate=real();
        else if(k=="--data-seed")c.data_seed=seed();else if(k=="--sampling-seed")c.sampling_seed=seed();
        else if(k=="--save-data"){
            if(v!="yes"&&v!="no")throw std::runtime_error("save-data must be yes or no");
            c.save_data=v=="yes";
        }
        else if(k=="--output-dir")c.output_dir=v;else throw std::runtime_error("Unknown option: "+k);
    }
    if(c.ess_max==-1)c.ess_max=c.N-1;
    if(c.N<2||c.N>1000000||c.grid<3||c.observation_replication<1||c.sampling_replication<1||c.jobs<1||c.progress_messages<1
       ||c.ess_max<1||c.ess_max>=c.N||c.xmin<=0||c.xmin>=c.xmax||c.true_rate<0)
        throw std::runtime_error("Invalid dimensions or model parameters");
    if(c.engine!="exact"&&c.engine!="mc")throw std::runtime_error("Invalid engine (use mc or exact)");
    if(c.baseline!="jeffreys"&&c.baseline!="epsilon")throw std::runtime_error("Invalid baseline");
    for(double v:{c.prior_rate,c.baseline_shape,c.baseline_rate})if(!(v>0)||!std::isfinite(1/v))throw std::runtime_error("Gamma parameters must be positive");
    return c;
}
uint64_t mix(uint64_t x){x+=0x9e3779b97f4a7c15ULL;x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;x=(x^(x>>27))*0x94d049bb133111ebULL;return x^(x>>31);}
struct Data {std::vector<double> x;double sum=0,mean=0,variance=0;};
struct Prior {double a,b;};
struct Moments {double mean,variance;};
using Losses=std::array<double,2>;
Prior posterior(Prior p,int k,double sum){return {p.a+sum,p.b+k};}
int minimum(const std::vector<double>& gaps,int M,bool closest_to_zero){
    double best=std::numeric_limits<double>::infinity();std::vector<int> ties;
    for(int j=0;j<int(gaps.size());++j){
        if(!std::isfinite(gaps[j]))throw std::runtime_error("Nonfinite loss gap");
        if(gaps[j]<best){best=gaps[j];ties.clear();}if(gaps[j]==best)ties.push_back(j-M);
    }
    return closest_to_zero?*std::min_element(ties.begin(),ties.end(),[](int a,int b){return std::abs(a)<std::abs(b);}):ties[(ties.size()-1)/2];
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
    return minimum(gaps,c.ess_max,method==0);
}
std::vector<Data> observations(const Config& c){
    std::vector<Data> all(c.observation_replication);
    for(int o=0;o<c.observation_replication;++o){std::mt19937_64 rng(mix(c.data_seed^mix(2)^mix(uint64_t(o+1)<<16)));
        std::poisson_distribution<int> draw(c.true_rate);auto& d=all[o];d.x.resize(c.N);
        for(double& x:d.x){x=draw(rng);d.sum+=x;}d.mean=d.sum/c.N;
        for(double x:d.x)d.variance+=(x-d.mean)*(x-d.mean);d.variance/=c.N;
    }return all;
}

Prior baseline(const Config& c){return c.baseline=="jeffreys"?Prior{.5,0}:Prior{c.baseline_shape,c.baseline_rate};}
Prior target(const Config& c,double alpha){return {alpha,c.prior_rate};}
// One fixed theta per case/dataset. Each sampling replicate is an independent
// iid Poisson dataset. Nested prefixes pair sample sizes, including N-m and N+m.
std::vector<Moments> sampling_moments(const Config& c,double theta,uint64_t seed,const Data* empirical=nullptr){
    const int length=c.N+c.ess_max;std::vector<Moments> sums(length+1);
    if(c.engine=="exact"){
        for(int k=1;k<=length;++k)sums[k]=empirical
            ?Moments{k*empirical->mean,k*empirical->variance}:Moments{k*theta,k*theta};
        return sums;
    }
    std::mt19937_64 rng(seed);std::poisson_distribution<int> draw(theta);
    std::uniform_int_distribution<int> resample(0,c.N-1);
    std::vector<double> m2(length+1);
    for(int s=1;s<=c.sampling_replication;++s){double sum=0;
        for(int k=1;k<=length;++k){sum+=empirical?empirical->x[resample(rng)]:draw(rng);double delta=sum-sums[k].mean;
            sums[k].mean+=delta/s;m2[k]+=delta*(sum-sums[k].mean);}
    }
    // Divide by S, not S-1: these moments reproduce the empirical mean loss.
    for(int k=1;k<=length;++k)sums[k].variance=std::max(0.,m2[k]/c.sampling_replication);
    return sums;
}
using Triple=std::array<int,3>;
struct Results {
    int G;std::vector<Triple> values;
    Results(const Config& c):G(c.grid),values(size_t(c.observation_replication)*G){}
    Triple& at(int o,int g){return values[size_t(o)*G+g];}
    const Triple& at(int o,int g)const{return values[size_t(o)*G+g];}
};
Results simulate(const Config& c,const std::vector<Data>& data){
    Results results(c);const Prior base=baseline(c);
    grid_work(c.observation_replication,c.jobs,c.progress_messages,"Observation replications",[&](int o){
        Prior qb=posterior(base,c.N,data[o].sum);double reference=qb.a/qb.b;
        uint64_t seed=mix(c.sampling_seed^mix(uint64_t(o+1)<<12)^mix(uint64_t(1)<<32));
        const auto truth=sampling_moments(c,c.true_rate,mix(seed^mix(1)));
        const auto plugin=sampling_moments(c,reference,mix(seed^mix(2)));
        const auto bootstrap=sampling_moments(c,reference,mix(seed^mix(3)),&data[o]);
        // Reuse each method's Monte Carlo bank across alpha0 grid points.
        for(int g=0;g<c.grid;++g){Prior pi=target(c,grid_value(c.xmin,c.xmax,c.grid,g,c.true_rate*c.prior_rate));
            results.at(o,g)={estimate(c,pi,base,c.true_rate,truth,0),
                              estimate(c,pi,base,reference,bootstrap,0),
                              estimate(c,pi,base,reference,plugin,1)};
        }
    });return results;
}
struct Summary {double mean,q25,q75;int count;};
Summary summarize(std::vector<double> values){
    std::sort(values.begin(),values.end());
    auto quantile=[&](double p){double h=(values.size()-1)*p;size_t i=size_t(h);return values[i]+(h-i)*(values[std::min(i+1,values.size()-1)]-values[i]);};
    return {std::accumulate(values.begin(),values.end(),0.)/values.size(),quantile(.25),quantile(.75),int(values.size())};
}
using Summaries=std::array<std::vector<Summary>,3>;
Summaries summaries(const Config& c,const Results& results){
    Summaries out;for(auto& v:out)v.resize(c.grid);
    for(int g=0;g<c.grid;++g)for(int method=0;method<3;++method){std::vector<double> v;
        v.reserve(c.observation_replication);
        for(int o=0;o<c.observation_replication;++o)v.push_back(results.at(o,g)[method]);
        out[method][g]=summarize(v);
    }return out;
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
    void filled_path(const std::string& d,const std::string& color){
        if(d.empty())return;
        rgb(color,false);std::istringstream in(d);char op;double x,y;
        while(in>>op>>x>>y)s_<<x<<' '<<h_-y<<(op=='M'?" m\n":" l\n");
        s_<<"h f\n";
    }
    void path(const std::string& d,const std::string& c,double width,const std::string& dash){
        if(d.empty())return;
        pen(c,width,dash);std::istringstream in(d);char op;double x,y;
        while(in>>op>>x>>y)s_<<x<<' '<<h_-y<<(op=='M'?" m\n":" l\n");
        s_<<"S\n";
    }
    void band(const std::vector<std::pair<double,double>>& points,const std::string& color){
        if(points.empty())return;
        s_<<"q /Band gs\n";rgb(color,false);
        for(size_t i=0;i<points.size();++i)s_<<points[i].first<<' '<<h_-points[i].second<<(i?" l\n":" m\n");
        s_<<"h f Q\n";
    }
    static double font_width(unsigned char ch){
        return ch>=32?dejavu_widths[ch-32]/1000.:0;
    }
    void circle(double x,double y,double radius,const std::string& color){
        std::ostringstream d;
        for(int i=0;i<24;++i){double a=2*std::acos(-1.)*i/24;
            d<<(i?'L':'M')<<' '<<x+radius*std::cos(a)<<' '<<y+radius*std::sin(a)<<' ';}
        filled_path(d.str(),color);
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
            double u=font_width(g.ch);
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
        std::ostringstream widths;
        for(int width:dejavu_widths)widths<<width<<' ';
        const std::string font_data(reinterpret_cast<const char*>(dejavu_font),sizeof(dejavu_font));
        std::vector<std::string> objects={
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 "+box.str()+"] /Resources << /Font << /F1 4 0 R /F2 5 0 R >> /ExtGState << /Band << /Type /ExtGState /ca 0.20 >> >> >> /Contents 6 0 R >>",
            "<< /Type /Font /Subtype /TrueType /BaseFont /DejaVuSans /FirstChar 32 /LastChar 255 /Widths ["+widths.str()+"] /FontDescriptor 7 0 R /Encoding /WinAnsiEncoding >>",
            "<< /Type /Font /Subtype /Type1 /BaseFont /Symbol >>",
            "<< /Length "+std::to_string(content.size())+" >>\nstream\n"+content+"endstream",
            "<< /Type /FontDescriptor /FontName /DejaVuSans /Flags 32 /FontBBox [-1021 -463 1793 1232] /ItalicAngle 0 /Ascent 928 /Descent -236 /CapHeight 729 /StemV 80 /FontFile2 8 0 R >>",
            "<< /Length "+std::to_string(font_data.size())+" /Length1 "+std::to_string(font_data.size())+" >>\nstream\n"+font_data+"\nendstream"};
        out<<"%PDF-1.4\n%\342\343\317\323\n";std::vector<std::streamoff> positions;
        for(size_t i=0;i<objects.size();++i){positions.push_back(out.tellp());out<<i+1<<" 0 obj\n"<<objects[i]<<"\nendobj\n";}
        const std::streamoff xref=out.tellp();out<<"xref\n0 9\n0000000000 65535 f \n";
        for(auto pos:positions)out<<std::setw(10)<<std::setfill('0')<<pos<<" 00000 n \n";
        out<<"trailer\n<< /Size 9 /Root 1 0 R >>\nstartxref\n"<<xref<<"\n%%EOF\n";out.close();
    }
};

std::string number(double value){std::ostringstream s;s<<std::setprecision(4)<<value;return s.str();}
void plot(const Config& c,const Summaries& curves){
    // Single-column figure with a separate legend below the axes.
    // Coordinates and fonts are in PDF points.
    constexpr double page_width=3.5*72,page_height=3*72;
    constexpr double tick_font=6,label_font=8,title_font=8,legend_font=8;
    PdfCanvas pdf;pdf.begin(page_width,page_height);pdf.rect(0,0,page_width,page_height,"white");
    pdf.text(page_width/2,12,"Moment-based methods: Poisson-Gamma model",title_font,"middle",false);
    const double left=40,top=20,width=202,height=122;
    auto px=[&](double x){return left+(x-c.xmin)/(c.xmax-c.xmin)*width;};
    // Fit the plotted means and quartiles; the legend needs no space inside the axes.
    double lowest=std::numeric_limits<double>::infinity(),highest=-lowest;
    for(const auto& curve:curves)for(const auto& point:curve){
        lowest=std::min(lowest,std::min(point.q25,point.mean));
        highest=std::max(highest,std::max(point.q75,point.mean));
    }
    const double padding=std::max(.5,.02*(highest-lowest));
    const double lower=std::floor(lowest-padding);
    const double upper=std::ceil(highest+padding);
    const double tick_step=std::max(1.,std::ceil((upper-lower)/6));
    auto py=[&](double y){return top+(upper-y)/(upper-lower)*height;};
    for(double y=std::ceil(lower/tick_step)*tick_step;y<=upper+1e-9;y+=tick_step){
        pdf.line(left-2.5,py(y),left,py(y),"black",.6,"");pdf.text(left-5,py(y)+2.8,number(y),tick_font,"end",false);}
    std::vector<double> ticks;
    if(c.xmin==1&&c.xmax==40)ticks={1,10,20,30,40};
    else for(int t=0;t<=4;++t)ticks.push_back(c.xmin+(c.xmax-c.xmin)*t/4);
    for(double x:ticks){
        pdf.line(px(x),top+height,px(x),top+height+2.5,"black",.6,"");
        pdf.text(px(x),top+height+10,number(x),tick_font,"middle",false);}
    const std::array<std::string,3> colors={"#994776","#126688","#474747"};
    const std::array<std::string,3> dashes={"","",""};
    auto gx=[&](int g){return px(grid_value(c.xmin,c.xmax,c.grid,g,c.true_rate*c.prior_rate));};
    for(int method=0;method<3;++method){std::vector<std::pair<double,double>> points;
        for(int g=0;g<c.grid;++g)points.push_back({gx(g),py(curves[method][g].q25)});
        for(int g=c.grid-1;g>=0;--g)points.push_back({gx(g),py(curves[method][g].q75)});
        pdf.band(points,colors[method]);
    }
    if(lower<=0&&upper>=0)pdf.line(left,py(0),left+width,py(0),"#999999",.7,"");
    double anchor=c.true_rate*c.prior_rate;
    if(anchor>=c.xmin&&anchor<=c.xmax)pdf.line(px(anchor),top,px(anchor),top+height,"black",.8,"8 3");
    for(int method=0;method<3;++method){std::ostringstream path;path<<std::setprecision(12);
        for(int g=0;g<c.grid;++g)path<<(g?'L':'M')<<' '<<gx(g)<<' '<<py(curves[method][g].mean)<<' ';
        pdf.path(path.str(),colors[method],1.2,dashes[method]);
        for(int g=0;g<c.grid;g+=std::max(1,(c.grid-1)/10))
            pdf.circle(gx(g),py(curves[method][g].mean),1.8,colors[method]);}
    pdf.line(left,top,left,top+height,"black",.7,"");pdf.line(left,top+height,left+width,top+height,"black",.7,"");
    pdf.text(left+width/2,top+height+19,"Prior shape α₀",label_font,"middle",false);
    pdf.text(left-27,top+height/2,"Estimated EPSS",label_font,"middle",true);
    const std::array<std::string,3> labels={"Posterior MSE +",
        "Posterior MSE +","Posterior-mean MSE +"};
    const std::array<std::string,3> descriptions={"true likelihood sampling",
        "resampling from observed data","estimated likelihood sampling"};
    const double legend_left=10;
    for(int method=0;method<3;++method){double y=178+method*11;
        pdf.band({{legend_left,y-4},{legend_left+20,y-4},
            {legend_left+20,y+4},{legend_left,y+4}},colors[method]);
        pdf.line(legend_left,y,legend_left+20,y,colors[method],1.2,dashes[method]);
        pdf.circle(legend_left+10,y,1.8,colors[method]);
        if(method<2){
            pdf.text(legend_left+26,y+3,labels[method]+" "+descriptions[method],legend_font,"start",false);
        }else{
            pdf.text(legend_left+26,y+3,labels[method],legend_font,"start",false);
            pdf.text(legend_left+26,y+12,descriptions[method],legend_font,"start",false);
        }}
    pdf.save(c.output_dir/"RHWF_versions.pdf");
}
std::ofstream output(const fs::path& p){std::ofstream out(p);out.exceptions(std::ios::failbit|std::ios::badbit);out<<std::setprecision(17);return out;}
void save(const Config& c,const std::vector<Data>& data,const Results& results){
    auto raw=output(c.output_dir/"RHWF_replicates.csv");raw<<"observation_replication,alpha0,case,theta_star,ess,at_search_boundary\n";
    auto observations_file=output(c.output_dir/"RHWF_observations.csv");observations_file<<"observation_replication,index,x,theta_hat_b\n";
    for(int o=0;o<c.observation_replication;++o){Prior qb=posterior(baseline(c),c.N,data[o].sum);double reference=qb.a/qb.b;
        for(int i=0;i<c.N;++i)observations_file<<o+1<<','<<i+1<<','<<data[o].x[i]<<','<<reference<<'\n';
        for(int g=0;g<c.grid;++g)for(int method=0;method<3;++method){int value=results.at(o,g)[method];
            raw<<o+1<<','<<grid_value(c.xmin,c.xmax,c.grid,g,c.true_rate*c.prior_rate)<<','<<method+1<<','
               <<(method==0?c.true_rate:reference)<<','<<value<<','<<(std::abs(value)==c.ess_max)<<'\n';}
    }
    auto summary_file=output(c.output_dir/"RHWF_summary.csv");summary_file<<"alpha0,case,mean,q25,q75,count\n";
    const auto values=summaries(c,results);
    for(int g=0;g<c.grid;++g)for(int method=0;method<3;++method){const auto& v=values[method][g];
        summary_file<<grid_value(c.xmin,c.xmax,c.grid,g,c.true_rate*c.prior_rate)<<','<<method+1<<','<<v.mean<<','<<v.q25<<','<<v.q75<<','<<v.count<<'\n';}
    auto settings=output(c.output_dir/"RHWF_settings.txt");
    settings<<"N="<<c.N<<"\ngrid="<<c.grid<<"\nalpha_min="<<c.xmin<<"\nalpha_max="<<c.xmax<<"\ntrue_rate="<<c.true_rate
        <<"\nprior_rate="<<c.prior_rate<<"\nbaseline="<<c.baseline<<"\nbaseline_shape="<<baseline(c).a<<"\nbaseline_rate="<<baseline(c).b
        <<"\nobservation_replication="<<c.observation_replication<<"\nsampling_replication="<<c.sampling_replication<<"\ness_max="<<c.ess_max
        <<"\nengine="<<c.engine<<"\ndata_seed="<<c.data_seed<<"\nsampling_seed="<<c.sampling_seed
        <<"\nSampling: I iid Poisson(true_rate); II empirical resampling with replacement; III iid Poisson(theta_hat_b)."
        <<"\nSeparate sampling streams per method; grid points share draws."
        <<"\nBands: empirical pointwise quartiles, linear interpolation (type 7).\n";
}
int main(int argc,char** argv){try{
    const Config c=parse(argc,argv);const auto start=Clock::now();
    std::cout<<"Poisson ESS: known-truth sampling, empirical resampling, and Wiesenfarth plug-in sampling\nN="<<c.N<<"; grid="<<c.grid
        <<"; observation_replication="<<c.observation_replication<<"; sampling_replication="<<c.sampling_replication<<"; engine="<<c.engine<<'\n';
    if(c.engine=="exact")std::cout<<"Exact sampling expectations; variation is across observed datasets.\n";
    auto data=observations(c);auto results=simulate(c,data);
    fs::create_directories(c.output_dir);if(c.save_data)save(c,data,results);
    plot(c,summaries(c,results));
    std::cout<<"Saved RHWF_versions.pdf"<<(c.save_data?" plus replicate/summary data":"")<<" to "<<fs::absolute(c.output_dir)
        <<"\nTotal time: "<<std::chrono::duration<double>(Clock::now()-start).count()/60<<" mins\n";
    return 0;
}catch(const std::exception& e){std::cerr<<"Error: "<<e.what()<<'\n';return 1;}}
