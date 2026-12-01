/* Gaussian-only Reimherr comparison. Both panels use the same empirical bootstrap
sums and RH loss: posterior variance plus squared error about the panel-specific
baseline posterior mean given observed X. The right panel swaps the priors;
it does not negate the left panel's ESS. Only the PDF is saved; ESS values remain in memory.
Build: c++ -O3 -std=c++17 -pthread Reimherr_comparison.cpp -o Reimherr_comparison
*/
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
    int N=20,grid=201,observation_replication=100,sampling_replication=1000,ess_max=-1;
    int jobs=std::max(1,int(std::thread::hardware_concurrency())),progress_messages=10;
    std::string engine="conditional",baseline="jeffreys";
    double xmin=-4,xmax=4,true_mean=0,data_sd=1,model_variance=1,prior_variance=.2;
    double baseline_mean=0,baseline_variance=100;
    uint64_t data_seed=20261015,sampling_seed=20261031;
    fs::path output_dir=fs::absolute(fs::path(__FILE__)).parent_path()/"output_dir";
};
void usage(){std::cout<<R"HELP(Reimherr_comparison: Gaussian RH only, usual and reversed prior roles
--N 20 --grid 201 --observation-replication 100 --ess-max INT (default N-1)
--engine conditional|mc|exact (default conditional)
--sampling-replication 1000
--mu-min -4 --mu-max 4 --true-mean 0 --data-sd 1 --model-variance 1
--prior-variance 0.2 --baseline jeffreys|epsilon
--baseline-mean 0 --baseline-variance 100 (epsilon only)
--data-seed 20261015 --sampling-seed 20261031
--n-jobs INT --output-dir PATH
--progress-messages INT is accepted for compatibility but ignored.
No progress messages are printed; only initial settings and final elapsed time.
Only output_dir/Reimherr_comparison.pdf is saved. ESS values remain in memory.
Grid points are processed in parallel, limited by n-jobs.
Lines: mean across observation-replication ESS estimates at each grid point.
Shading: their pointwise 25th-75th percentiles (central 50% replicate interval).
Each sampling replication generates one empirical-bootstrap path, reused through its prefixes.
Average posterior MSE over sampling-replication paths, then minimize once per observed dataset.
Defaults produce one ESS estimate per observed dataset, across 100 datasets.
Exact mode uses one ESS estimate per observed dataset; observation-replication=1 collapses the band.
The reference is recomputed from each panel's baseline posterior given X.
Conditional and mc both use actual bootstrap datasets; exact integrates empirical moments.
Exact ignores sampling-replication and sampling-seed. Ties: smallest absolute m, then smaller signed m.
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
        else if(k=="--engine")c.engine=v;else if(k=="--baseline")c.baseline=v;
        else if(k=="--mu-min"||k=="--gaussian-mu-min")c.xmin=real();
        else if(k=="--mu-max"||k=="--gaussian-mu-max")c.xmax=real();
        else if(k=="--true-mean")c.true_mean=real();else if(k=="--data-sd")c.data_sd=real();
        else if(k=="--model-variance")c.model_variance=real();else if(k=="--prior-variance")c.prior_variance=real();
        else if(k=="--baseline-mean")c.baseline_mean=real();else if(k=="--baseline-variance")c.baseline_variance=real();
        else if(k=="--data-seed")c.data_seed=seed();else if(k=="--sampling-seed")c.sampling_seed=seed();
        else if(k=="--output-dir")c.output_dir=v;else throw std::runtime_error("Unknown option: "+k);
    }
    if(c.ess_max==-1)c.ess_max=c.N-1;
    if(c.N<2||c.N>1000000||c.grid<3||c.observation_replication<1||c.sampling_replication<1||c.jobs<1||c.progress_messages<1
       ||c.ess_max<1||c.ess_max>=c.N||c.xmin>=c.xmax)throw std::runtime_error("Invalid dimensions or grid; see --help");
    if(c.engine!="exact"&&c.engine!="conditional"&&c.engine!="mc")throw std::runtime_error("Invalid engine");
    if(c.baseline!="jeffreys"&&c.baseline!="epsilon")throw std::runtime_error("Invalid baseline");
    for(double v:{c.data_sd,c.model_variance,c.prior_variance,c.baseline_variance})
        if(!(v>0)||!std::isfinite(1/v))throw std::runtime_error("Variances/scales must be positive");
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
    return *std::min_element(ties.begin(),ties.end(),[](int a,int b){return std::abs(a)<std::abs(b);});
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
template<class Work> void grid_work(int grid,int requested,Work work){
    if(requested==1){for(int g=0;g<grid;++g)work(g);return;}
    std::atomic<int> next{0};std::atomic<bool> failed{false};
    std::mutex lock;std::exception_ptr error;
    auto worker=[&](){try{while(!failed){int g=next.fetch_add(1);if(g>=grid)break;work(g);
    }}catch(...){std::lock_guard<std::mutex> guard(lock);if(!error)error=std::current_exception();failed=true;}};
    std::vector<std::thread> threads;
    try{for(int j=0;j<std::min(grid,requested);++j)threads.emplace_back(worker);}
    catch(...){failed=true;for(auto& t:threads)t.join();throw;}
    for(auto& t:threads)t.join();if(error)std::rethrow_exception(error);
}

Prior baseline(const Config& c){if(c.baseline=="jeffreys")return {0,0};double b=c.model_variance/c.baseline_variance;return {c.baseline_mean*b,b};}
Prior target(const Config& c,double mu){double b=c.model_variance/c.prior_variance;return {mu*b,b};}
// This is exactly the sample average of posterior variance plus squared error
// over the sampling_replication paths. The population variance divisor is sampling_replication:
// average[(posterior_mean-reference)^2] = variance(posterior_mean)
//                                      + (average(posterior_mean)-reference)^2.
// Thus minimization below occurs AFTER averaging losses, not path by path.
double rh_loss(const Config& c,Prior prior,int k,Moments sum,double reference){
    double den=prior.b+k,mean=(prior.a+sum.mean)/den;
    return c.model_variance/den+sum.variance/(den*den)+(mean-reference)*(mean-reference);
}
std::vector<Data> observations(const Config& c){
    std::vector<Data> all(c.observation_replication);
    for(int o=0;o<c.observation_replication;++o){std::mt19937_64 rng(mix(c.data_seed^mix(1)^mix(uint64_t(o+1)<<16)));
        std::normal_distribution<double> draw(c.true_mean,c.data_sd);auto& d=all[o];d.x.resize(c.N);
        for(double& x:d.x){x=draw(rng);d.sum+=x;}d.mean=d.sum/c.N;
        for(double x:d.x)d.variance+=(x-d.mean)*(x-d.mean);d.variance/=c.N;
    }return all;
}
// One empirical-bootstrap Y path per sampling replication, with prefixes reused for every k.
// Distinct observed datasets receive distinct streams. The empirical resampling
// law is unchanged; no parametric or posterior-predictive sampling is introduced.
std::vector<Moments> resampled_sums(const Config& c,const Data& d,int o){
    const int length=c.N+c.ess_max;std::vector<Moments> sums(length+1);
    if(c.engine=="exact"){
        for(int k=1;k<=length;++k)sums[k]={k*d.mean,k*d.variance};return sums;
    }
    uint64_t seed=mix(c.sampling_seed^mix(1)^mix(uint64_t(o+1)<<12)^mix(uint64_t(1)<<32)^mix(102));
    std::mt19937_64 rng(seed);std::uniform_int_distribution<int> draw(0,c.N-1);
    std::vector<double> means(length+1,0),m2(length+1,0);
    for(int s=1;s<=c.sampling_replication;++s){double sum=0;
        // This inner loop constructs one path Y_1,...,Y_(N+ess_max).
        for(int k=1;k<=length;++k){sum+=d.x[draw(rng)];double delta=sum-means[k];means[k]+=delta/s;m2[k]+=delta*(sum-means[k]);}
    }
    for(int k=1;k<=length;++k)sums[k]={means[k],std::max(0.,m2[k]/c.sampling_replication)};return sums;
}
struct PanelCurve {
    std::vector<double> mean,lower,upper,individual_min,individual_max;
};
using Curves=std::array<PanelCurve,2>;
// Linear empirical quantiles: central 50% replicate interval, not a CI for the mean.
double quantile(const std::vector<double>& sorted,double probability){
    const double position=(sorted.size()-1)*probability;
    const auto lo=static_cast<std::size_t>(std::floor(position));
    const auto hi=static_cast<std::size_t>(std::ceil(position));
    return sorted[lo]+(position-lo)*(sorted[hi]-sorted[lo]);
}
Curves simulate(const Config& c,const std::vector<Data>& data){
    Curves curves;for(auto& v:curves){v.mean.resize(c.grid);v.lower.resize(c.grid);v.upper.resize(c.grid);v.individual_min.assign(c.grid,std::numeric_limits<double>::infinity());v.individual_max.assign(c.grid,-std::numeric_limits<double>::infinity());}
    std::vector<std::vector<Moments>> bank(c.observation_replication);
    for(int o=0;o<c.observation_replication;++o)bank[o]=resampled_sums(c,data[o],o);
    const Prior weak=baseline(c);
    grid_work(c.grid,c.jobs,[&](int g){
        Prior informative=target(c,grid_value(c.xmin,c.xmax,c.grid,g,c.true_mean));
        for(int panel=0;panel<2;++panel){
            const Prior pi=panel==0?informative:weak,base=panel==0?weak:informative;double total=0;
            std::vector<double> estimates;estimates.reserve(std::size_t(c.observation_replication));
            for(int o=0;o<c.observation_replication;++o){
                const Prior qb=posterior(base,c.N,data[o].sum);const double reference=qb.a/qb.b;
                const auto& sums=bank[o];
                const double target_u=rh_loss(c,pi,c.N,sums[c.N],reference);
                std::vector<double> gaps(2*c.ess_max+1);
                for(int m=-c.ess_max;m<=c.ess_max;++m)gaps[m+c.ess_max]=std::abs(target_u-rh_loss(c,base,c.N+m,sums[c.N+m],reference));
                const double estimate=minimum(gaps,c.ess_max);
                estimates.push_back(estimate);
                curves[panel].individual_min[g]=std::min(curves[panel].individual_min[g],estimate);
                curves[panel].individual_max[g]=std::max(curves[panel].individual_max[g],estimate);
                total+=estimate/c.observation_replication;
            }
            curves[panel].mean[g]=total;
            std::sort(estimates.begin(),estimates.end());
            curves[panel].lower[g]=quantile(estimates,.25);
            curves[panel].upper[g]=quantile(estimates,.75);
        }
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
        for(size_t i=0;i<text.size();){
            if(text.compare(i,theta_star.size(),theta_star)==0){
                glyphs.push_back({'q',true,false});
                glyphs.push_back({'*',false,false,false,false,true});i+=theta_star.size();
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
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 "+box.str()+"] /Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> /Contents 6 0 R >>",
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

void plot(const Config& c,const Curves& curves,Clock::time_point started){
    // PDF coordinates and font sizes are points (72 pt = 1 inch).
    // Reserve separate bands for titles, tick labels, axis labels, and the legend.
    constexpr double page_width=5*72,page_height=3*72;
    // Typography: 7-point ticks and 10-point other text.
    constexpr double tick_font=7,label_font=10,title_font=10,legend_font=10;
    PdfCanvas pdf;pdf.begin(page_width,page_height);pdf.rect(0,0,page_width,page_height,"white");
    const std::array<std::string,2> titles={"Informative target","Non-informative target"};
    const std::array<std::string,2> subtitles={"vs. non-informative baseline","vs. informative baseline"};
    // Shared limits and tick locations make both prior orders directly comparable.
    double minimum=std::numeric_limits<double>::infinity();
    double maximum=-std::numeric_limits<double>::infinity();
    for(const auto& panel:curves){
        minimum=std::min(minimum,*std::min_element(panel.individual_min.begin(),panel.individual_min.end()));
        maximum=std::max(maximum,*std::max_element(panel.individual_max.begin(),panel.individual_max.end()));
    }
    const double padding=std::max(.5,.03*(maximum-minimum));
    const double ymin=std::floor(minimum-padding),ymax=std::ceil(maximum+padding);
    for(int panel=0;panel<2;++panel){
        const double left=36+panel*174,top=48,width=144,height=90;
        auto px=[&](double x){return left+(x-c.xmin)/(c.xmax-c.xmin)*width;};
        auto py=[&](double y){return top+(ymax-y)/(ymax-ymin)*height;};
        pdf.text(left+width/2,15,titles[panel],title_font,"middle",false);
        pdf.text(left+width/2,28,subtitles[panel],title_font,"middle",false);
        // A light tint of the curve's blue, drawn before grid and reference lines.
        std::ostringstream band;band<<std::setprecision(12);
        for(int g=0;g<c.grid;++g)
            band<<(g?'L':'M')<<' '<<px(grid_value(c.xmin,c.xmax,c.grid,g,c.true_mean))<<' '<<py(curves[panel].upper[g])<<' ';
        for(int g=c.grid-1;g>=0;--g)
            band<<'L'<<' '<<px(grid_value(c.xmin,c.xmax,c.grid,g,c.true_mean))<<' '<<py(curves[panel].lower[g])<<' ';
        pdf.filled_path(band.str(),"#D0E0E7");
        const int tick_step=std::max(1,int(std::ceil((ymax-ymin)/5)));
        std::vector<double> ticks{ymin,ymax};
        for(double y=std::ceil(ymin/tick_step)*tick_step;y<=ymax;y+=tick_step)
            if(y-ymin>=.6*tick_step && ymax-y>=.6*tick_step)ticks.push_back(y);
        std::sort(ticks.begin(),ticks.end());
        for(double y:ticks){
            pdf.line(left-2.5,py(y),left,py(y),"black",.6,"");
            pdf.text(left-5,py(y)+2.8,number(y),tick_font,"end",false);
        }
        for(int t=0;t<=4;++t){
            double x=c.xmin+(c.xmax-c.xmin)*t/4;
            pdf.line(px(x),top+height,px(x),top+height+2.5,"black",.6,"");
            pdf.text(px(x),top+height+14,number(x),tick_font,"middle",false);
        }
        if(ymin<=0&&ymax>=0)pdf.line(left,py(0),left+width,py(0),"#999999",.7,"");
        if(c.true_mean>=c.xmin&&c.true_mean<=c.xmax)pdf.line(px(c.true_mean),top,px(c.true_mean),top+height,"black",0.8,"8 3");
        std::ostringstream path;path<<std::setprecision(12);
        for(int g=0;g<c.grid;++g)path<<(g?'L':'M')<<' '<<px(grid_value(c.xmin,c.xmax,c.grid,g,c.true_mean))<<' '<<py(curves[panel].mean[g])<<' ';
        pdf.path(path.str(),"#126688",1.2,"");
        // Sparse markers preserve readability on the dense simulation grid.
        for(int g=0;g<c.grid;g+=std::max(1,(c.grid-1)/10))
            pdf.circle(px(grid_value(c.xmin,c.xmax,c.grid,g,c.true_mean)),py(curves[panel].mean[g]),1.8,"#126688");
        pdf.line(left,top,left,top+height,"black",.7,"");pdf.line(left,top+height,left+width,top+height,"black",.7,"");
        pdf.text(left+width/2,top+height+28,"Prior mean μ₀",label_font,"middle",false);
        if(panel==0)pdf.text(left-27,top+height/2,"Estimated EPSS",label_font,"middle",true);
    }
    pdf.rect(12,180,24,8,"#D0E0E7");
    pdf.line(12,184,36,184,"#126688",1.2,"");
    pdf.circle(24,184,1.8,"#126688");
    pdf.text(42,187,"Mean estimated EPSS + Central 50% interval",legend_font,"start",false);
    pdf.line(12,200,36,200,"black",0.8,"8 3");
    pdf.text(42,203,"No target prior-data conflict",legend_font,"start",false);
    fs::create_directories(c.output_dir);
    const auto file=fs::absolute(c.output_dir/"Reimherr_comparison.pdf");
    pdf.save(file);
    std::cout<<"PDF saved to "<<file.string()
        <<"\nTotal computation time: "<<std::fixed<<std::setprecision(2)
        <<std::chrono::duration<double>(Clock::now()-started).count()/60<<" mins\n";

}
int main(int argc,char** argv){try{
    const Config c=parse(argc,argv);const auto start=Clock::now();
    std::cout<<"===============================================\nReimherr: Gaussian comparison of prior roles\n"
        <<"N="<<c.N<<"; grid="<<c.grid<<"; observations="<<c.observation_replication<<"; ESS search=["<<-c.ess_max<<", "<<c.ess_max<<"]\n"
        <<"Engine: "<<c.engine<<"; baseline: "<<c.baseline<<"; workers: up to "<<std::min(c.grid,c.jobs)<<'\n'
        <<"Sample paths per ESS estimate: "<<c.sampling_replication<<'\n'
        <<"One ESS estimate per observed dataset; central 50% across observation replications\n"
        <<"Reference: each panel's baseline posterior mean given X\n"
        <<"Parallel grid evaluation; no nested parallelism.\n"
        <<"Only PDF is saved; ESS values remain in memory.\n"<<std::flush;
    auto data=observations(c);auto curves=simulate(c,data);
    plot(c,curves,start);
    return 0;
}catch(const std::exception& e){std::cerr<<"Error: "<<e.what()<<'\n';return 1;}}
