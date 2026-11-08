/*
Eight Lin sampling variants. Exact conjugate posterior KL, no MCMC.
1/4: iid draws from the marginal baseline posterior predictive.
2/5: one baseline posterior parameter draw shared by all Y in a path.
3/6: iid draws at the fixed baseline posterior mean.
7/8: iid draws with replacement from the observed dataset.
1,2,3,7 average KL over sampling_reps paths BEFORE minimizing over m.
4,5,6,8 use the first path alone. All use nested prefixes across sizes.
Paths are shared across prior grid points for paired comparisons.
Defaults: 50 observed datasets, 200 ESS replicates, 1000 sampling paths.
*/
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cerrno>
#include <exception>
#include <filesystem>
#include <fstream>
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
#include <vector>
#if defined(__APPLE__) || defined(__linux__)
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
constexpr double NA = std::numeric_limits<double>::quiet_NaN();
constexpr double INF = std::numeric_limits<double>::infinity();
struct Config {
    int N=20, ess_max=19, grid=51, obs_reps=50, ess_reps=200, sampling_reps=1000;
    int n_jobs=std::max(1,int(std::thread::hardware_concurrency())-1), progress_messages=10;
    double alpha_min=1, alpha_max=8, beta0=7, true_mean=0.3;
    uint64_t data_seed=20261015, sampling_seed=20261031;
    static constexpr double text_size=18, tick_size=14;
    std::string x_label="Prior shape α₀", y_label="Estimated ESS";
    fs::path output_dir=fs::absolute(fs::path(__FILE__)).parent_path()/"output_dir";
};
struct Posterior { double a,b; };
struct Data { std::vector<int> x; int sum=0; };
using Curve=std::map<int,double>;
struct Minimum { double ess=NA, loss=NA; };
struct Result { std::array<Minimum,8> best; };
uint64_t mix(uint64_t x) {
    x+=0x9e3779b97f4a7c15ULL; x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x=(x^(x>>27))*0x94d049bb133111ebULL; return x^(x>>31);
}
uint64_t seed(const Config& c,int obs,int ess,int method) {
    // obs and ess both enter the seed: each ESS replicate has fresh draws.
    // Separate scheme IDs give separate random streams.
    // No grid index: common random numbers make prior-mean comparisons paired.
    return mix(c.sampling_seed^mix(obs+1)^mix(uint64_t(ess+1)<<20)^mix(method+100));
}
double alpha_at(const Config& c,int i) {return c.alpha_min+(c.alpha_max-c.alpha_min)*i/(c.grid-1);}
double digamma(double x) {
    double value=0;while(x<10){value-=1/x;x+=1;}
    const double z=1/(x*x);
    return value+std::log(x)-.5/x-z*(1./12-z*(1./120-z*(1./252-z*(1./240-z/132))));
}
Posterior baseline(int n,int sum){return {.5+sum,.5+n-sum};}
Posterior target(const Config& c,double a,int k,int sum){return {a+sum,c.beta0+k-sum};}
double posterior_mean(const Posterior& q){return q.a/(q.a+q.b);}
double kl(const Posterior& q,const Posterior& p){
 return std::lgamma(p.a)+std::lgamma(p.b)-std::lgamma(p.a+p.b)
       -std::lgamma(q.a)-std::lgamma(q.b)+std::lgamma(q.a+q.b)
       +(q.a-p.a)*digamma(q.a)+(q.b-p.b)*digamma(q.b)
       +(p.a+p.b-q.a-q.b)*digamma(q.a+q.b);
}
struct Sampler {
 const Data& data;std::mt19937_64 rng;std::gamma_distribution<double> ga,gb;
 std::uniform_int_distribution<int> pick;double mean;
 Sampler(const Data& d,const Posterior& q,uint64_t seed):data(d),rng(seed),ga(q.a,1),gb(q.b,1),pick(0,int(d.x.size())-1),mean(posterior_mean(q)){}
 double parameter(){double a,b;do{a=ga(rng);b=gb(rng);}while(a+b==0);return a/(a+b);}
 double start(int scheme){return scheme==1?parameter():mean;}
 int draw(int scheme,double shared){
   if(scheme==3)return data.x[pick(rng)];
   // Marginal Beta-Bernoulli predictive equals Bernoulli(posterior mean).
   std::bernoulli_distribution y(scheme==1?shared:mean);return y(rng);
 }
};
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
// Histograms of prefix sums preserve the exact sampled average KL. Repeated
// sums are weighted by their frequencies, never averaged over sample sizes.
std::vector<Result> estimate_paths(const Config& c,const Data& data,int obs,int ess) {
 const auto qb=baseline(c.N,data.sum);const int length=c.N+c.ess_max;
 std::vector<Result> result(c.grid);
 for(int scheme=0;scheme<4;++scheme){
  Sampler sampler(data,qb,seed(c,obs,ess,scheme==2?0:scheme));
  std::vector<std::vector<int>> counts(length+1);
  std::vector<int> first(length+1,0);int max_sum=0;
  for(int path=0;path<c.sampling_reps;++path){
   const double shared=sampler.start(scheme);int sum=0;
   for(int k=1;k<=length;++k){
    sum+=sampler.draw(scheme,shared);
    if(sum>=int(counts[k].size()))counts[k].resize(sum+1,0);
    ++counts[k][sum];if(path==0)first[k]=sum;
    max_sum=std::max(max_sum,sum);
   }
  }
  const double qa=digamma(qb.a),qb_loggamma=std::lgamma(qb.a);
  const double qbb=digamma(qb.b),qab=digamma(qb.a+qb.b);
  const double logb=qb_loggamma+std::lgamma(qb.b)-std::lgamma(qb.a+qb.b);
  std::vector<double> log_beta_shape(length+1);
  for(int v=0;v<=length;++v)log_beta_shape[v]=std::lgamma(c.beta0+v);
  for(int g=0;g<c.grid;++g){
   const double a=alpha_at(c,g);
   std::vector<double> log_shape(max_sum+1);
   for(int v=0;v<=max_sum;++v)log_shape[v]=std::lgamma(a+v);
   Curve average,single;
   for(int m=-c.ess_max;m<=c.ess_max;++m){
    const int k=c.N-m;
    const double norm=std::lgamma(a+c.beta0+k);
    auto loss=[&](int v){return log_shape[v]+log_beta_shape[k-v]-norm-logb+(qb.a-a-v)*qa+(qb.b-c.beta0-k+v)*qbb+(a+c.beta0+k-qb.a-qb.b)*qab;};
    double total=0;
    for(int v=0;v<int(counts[k].size());++v)
      if(counts[k][v])total+=counts[k][v]*loss(v);
    average[m]=total/c.sampling_reps;single[m]=loss(first[k]);
   }
   result[g].best[scheme==3?6:scheme]=minimum(average);
   result[g].best[scheme==3?7:scheme+3]=minimum(single);
  }
 }
 return result;
}
void number(std::ostream& out,double value) {if(std::isfinite(value)) out<<value; else out<<"NA";}
double memory_mb() {
#if defined(__APPLE__) || defined(__linux__)
    rusage r{}; if(getrusage(RUSAGE_SELF,&r)!=0) return NA;
#if defined(__APPLE__)
    return r.ru_maxrss/(1024.*1024.);
#else
    return r.ru_maxrss/1024.;
#endif
#else
    return NA;
#endif
}
std::size_t index_of(const Config& c,int g,int o,int e) {
    return (std::size_t(g)*c.obs_reps+o)*c.ess_reps+e;
}
int integer(const std::string& s) {std::size_t k;int n=std::stoi(s,&k);if(k!=s.size())throw std::runtime_error("Invalid integer");return n;}
double real(const std::string& s) {std::size_t k;double n=std::stod(s,&k);if(k!=s.size()||!std::isfinite(n))throw std::runtime_error("Invalid number");return n;}
uint64_t unsigned_number(const std::string& s) {
    if(s.empty() || s[0]=='-') throw std::runtime_error("Seed must be unsigned");
    std::size_t k;auto n=std::stoull(s,&k);if(k!=s.size())throw std::runtime_error("Invalid seed");return n;
}
Config parse(int argc,char** argv) {
    Config c; bool explicit_max=false;
    for(int i=1;i<argc;++i) {
        std::string k=argv[i];
        if(k=="--help") {
            std::cout<<"Beta Lin sampling comparison\n"
                <<"--N 20; --ess-max 19; --grid 51 (>= 2)\n"
                <<"--alpha-min 1; --alpha-max 8; --beta0 7\n"
                <<"--obs-reps 50; --ess-reps 200; --sampling-reps 1000 (paths for methods 1..3 and 7; others use one)\n"
                <<"--true-mean 0.3; --data-seed 20261015; --sampling-seed 20261031\n"
                <<"--n-jobs INT (available cores minus one); --progress-messages 10\n"
                <<"--x-label TEXT; --y-label TEXT\n"
                <<"Runs the simulation and saves a vector PDF.\n"
                <<"No CSV or raw-result export. --output-dir PATH changes the PDF folder.\n"
                <<"Fixed parameter uses the baseline posterior mean. Empirical sampling uses replacement.\n";
            std::exit(0);
        }
        if(++i==argc) throw std::runtime_error("Missing value for "+k);
        std::string v=argv[i];
        if(k=="--N") c.N=integer(v);
        else if(k=="--ess-max") {c.ess_max=integer(v);explicit_max=true;}
        else if(k=="--grid") c.grid=integer(v);
        else if(k=="--alpha-min") c.alpha_min=real(v);
        else if(k=="--alpha-max") c.alpha_max=real(v);
        else if(k=="--beta0") c.beta0=real(v);
        else if(k=="--obs-reps") c.obs_reps=integer(v);
        else if(k=="--ess-reps") c.ess_reps=integer(v);
        else if(k=="--sampling-reps" || k=="--samp-reps")c.sampling_reps=integer(v);
        else if(k=="--output-dir") c.output_dir=v;
        else if(k=="--true-mean") c.true_mean=real(v);
        else if(k=="--data-seed") c.data_seed=unsigned_number(v);
        else if(k=="--sampling-seed") c.sampling_seed=unsigned_number(v);
        else if(k=="--n-jobs"||k=="--n_jobs"||k=="--jobs") c.n_jobs=integer(v);
        else if(k=="--progress-messages") c.progress_messages=integer(v);
        else if(k=="--x-label") c.x_label=v;
        else if(k=="--y-label") c.y_label=v;
        else throw std::runtime_error("Unknown option: "+k);
    }
    if(!explicit_max)c.ess_max=c.N-1;
    if(c.N<2 || c.N>1000000 || c.ess_max<1 || c.ess_max>=c.N || c.grid<2 || c.sampling_reps<1 || c.alpha_min>=c.alpha_max
       || c.obs_reps<1 || c.ess_reps<1 || c.n_jobs<1 || c.progress_messages<1
       || !(c.beta0>0) || !(c.alpha_min>0)
       || !(c.true_mean>0) || !(c.true_mean<1))
        throw std::runtime_error("Invalid configuration; require N>=2, 1<=ess-max<N, grid>=2, positive replicates/draws/scales");
    return c;
}
// Native vector PDF renderer; uses standard PDF fonts.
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
    void begin(double w,double h){w_=w;h_=h;s_.str("");s_.clear();s_<<std::setprecision(8);}
    void rect(double x,double y,double w,double h,const std::string& c){rgb(c,false);s_<<x<<' '<<h_-y-h<<' '<<w<<' '<<h<<" re f\n";}
    void line(double x,double y,double xx,double yy,const std::string& c,double width,const std::string& dash){
        pen(c,width,dash);s_<<x<<' '<<h_-y<<" m "<<xx<<' '<<h_-yy<<" l S\n";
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
    void text(double x,double y,const std::string& text,double size,const std::string& anchor,bool rotated){
        struct Glyph{unsigned char ch;bool symbol;bool sub;};std::vector<Glyph> glyphs;
        for(size_t i=0;i<text.size();){
            if(text.compare(i,2,"μ")==0){glyphs.push_back({'m',true,false});i+=2;}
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
            if(g.symbol)u=g.ch=='a'?.631:g.ch=='b'?.549:g.ch=='t'?.439:.576;
            return u*(g.sub?.7:1);
        };
        double total=0;for(auto g:glyphs)total+=advance(g)*size;
        double offset=anchor=="middle"?-total/2:anchor=="end"?-total:0;
        s_<<"q "<<(rotated?"0 1 -1 0 ":"1 0 0 1 ")<<x<<' '<<h_-y<<" cm 0 0 0 rg\n";
        // Consecutive glyphs of one font and size go out as a single string, so the
        // viewer applies the font's own spacing instead of per-glyph placement.
        for(size_t i=0;i<glyphs.size();){
            size_t j=i;double run_width=0;
            while(j<glyphs.size()&&glyphs[j].symbol==glyphs[i].symbol&&glyphs[j].sub==glyphs[i].sub){
                run_width+=advance(glyphs[j])*size;++j;
            }
            const bool sub=glyphs[i].sub;
            s_<<"BT 0 Tc 0 Tw 100 Tz /"<<(glyphs[i].symbol?"F2":"F1")<<' '<<size*(sub?.7:1)<<" Tf 1 0 0 1 "<<offset<<' '<<(sub?-size*.2:0)<<" Tm (";
            for(size_t k=i;k<j;++k){
                const unsigned char ch=glyphs[k].ch;
                if(ch=='('||ch==')'||ch=='\\')s_<<'\\';
                s_<<static_cast<char>(ch);
            }
            s_<<") Tj ET\n";offset+=run_width;i=j;
        }
        s_<<"Q\n";
    }
    void save(const fs::path& path){
        std::ofstream out(path,std::ios::binary);out.exceptions(std::ios::failbit|std::ios::badbit);
        const std::string content=s_.str();std::ostringstream box;box<<w_<<' '<<h_;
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


std::string plot_number(double value,int digits=1) {
    if(std::abs(value)<1e-10)value=0;
    std::ostringstream out;out<<std::fixed<<std::setprecision(digits)<<value;
    std::string text=out.str();
    if(digits) {while(!text.empty() && text.back()=='0')text.pop_back();if(!text.empty()&&text.back()=='.')text.pop_back();}
    return text;
}
void render_plot(const Config& c,const std::map<std::string,std::string>& settings,
                 const std::array<std::vector<double>,8>& values) {
    const int limit=integer(settings.at("ess_max")),grid=integer(settings.at("grid"));
    const double xmin=real(settings.at("alpha_min")),xmax=real(settings.at("alpha_max"));
    // Vector PDF: lines and text remain sharp at any zoom; no rasterization/DPI dependency.
    // Okabe-Ito qualitative palette: blue, orange, bluish green, reddish purple.
    const std::array<std::string,8> colors={"#0072B2","#D55E00","#009E73","#0072B2","#D55E00","#009E73","#CC79A7","#CC79A7"};
    const std::array<std::string,8> dashes={"","","","9 5","9 5","9 5","","9 5"};
    const std::string paths=std::to_string(c.sampling_reps)+" paths";
    const std::array<std::string,8> labels={"1. Marginal iid / "+paths,"2. Shared posterior draw / "+paths,
        "3. Fixed posterior mean / "+paths,"4. Marginal iid / 1 path",
        "5. Shared posterior draw / 1 path","6. Fixed posterior mean / 1 path",
        "7. Empirical resampling / "+paths,"8. Empirical resampling / 1 path"};
    // Figure and plotting area are both exactly 3:2 (width:height).
    const double width=1050,height=700,left=100,top=45,plot_width=870,plot_height=580;
    const double legend_font=15,legend_row=30,legend_pad=12,legend_width=430;
    const double legend_height=2*legend_pad+8*legend_row;
    const double ymin=-limit-.5;
    const double ymax=limit+.5+(2*limit+1)*(legend_height+24)/(plot_height-legend_height-24);
    auto px=[&](double x){return left+(x-xmin)/(xmax-xmin)*plot_width;};
    auto py=[&](double y){return top+(ymax-y)/(ymax-ymin)*plot_height;};
    PdfCanvas pdf;pdf.begin(width,height);pdf.rect(0,0,width,height,"white");
    const int step=std::max(1,int(std::ceil(2.*limit/8)));
    std::vector<int> yticks={-limit,limit,0};
    for(int y=(-limit/step)*step;y<=limit;y+=step)yticks.push_back(y);
    std::sort(yticks.begin(),yticks.end());yticks.erase(std::unique(yticks.begin(),yticks.end()),yticks.end());
    for(int y:yticks) {
        pdf.line(left-5,py(y),left,py(y),"black",1,"");
        pdf.text(left-12,py(y)+c.tick_size*.35,std::to_string(y),c.tick_size,"end",false);
    }
    for(int i=0;i<=8;++i) {
        const double x=xmin+(xmax-xmin)*i/8;
        pdf.line(px(x),top+plot_height,px(x),top+plot_height+5,"black",1,"");
        pdf.text(px(x),top+plot_height+24,plot_number(x),c.tick_size,"middle",false);
    }
    pdf.line(left,top,left,top+plot_height,"black",1.2,"");
    pdf.line(left,top+plot_height,left+plot_width,top+plot_height,"black",1.2,"");
    // Nominal ESS varies with prior shape: m0 = alpha0 + beta0 - 2.
    pdf.line(px(xmin),py(xmin+c.beta0-2),px(xmax),py(xmax+c.beta0-2),"#6b7280",1.1,"6 5");
    // Vertical line at the data-generating mean: no data-prior conflict.
    const double true_mean=c.beta0*c.true_mean/(1-c.true_mean);const bool has_true=true_mean>=xmin && true_mean<=xmax;
    if(has_true)pdf.line(px(true_mean),top,px(true_mean),top+plot_height,"black",1.8,"6 4");
    for(int method=0;method<8;++method) {
        std::ostringstream path;path<<std::setprecision(12);bool connected=false;
        for(int g=0;g<grid;++g) {
            const double ess=values[method][g];
            if(!std::isfinite(ess)){connected=false;continue;}
            const double x=xmin+(xmax-xmin)*g/(grid-1);
            path<<(connected?'L':'M')<<' '<<px(x)<<' '<<py(ess)<<' ';connected=true;
        }
        pdf.path(path.str(),colors[method],3.0,dashes[method]);
    }
    // Draw the legend last, inside the top-right corner of the plotting area.
    const double legend_x=left+plot_width-legend_width-12,legend_top=top+12;
    pdf.rect(legend_x,legend_top,legend_width,legend_height,"white");
    for(int method=0;method<8;++method) {
        const double legend_y=legend_top+legend_pad+legend_row*(method+.5);
        pdf.line(legend_x+12,legend_y,legend_x+60,legend_y,colors[method],3.0,dashes[method]);
        pdf.text(legend_x+74,legend_y+legend_font*.35,labels[method],legend_font,"start",false);
    }
    // Consistent inset and baseline: the label sits just above the reference line.
    const double nominal_y=py(xmin+c.beta0-2),nominal_font=14;
    pdf.rect(left+8,nominal_y-nominal_font-11,100,nominal_font+5,"white");
    pdf.text(left+12,nominal_y-8,"Nominal ESS",nominal_font,"start",false);
    pdf.text(left+plot_width/2,top+plot_height+62,c.x_label,c.text_size,"middle",false);
    pdf.text(32,top+plot_height/2,c.y_label,c.text_size,"middle",true);
    fs::create_directories(c.output_dir);
    const auto destination=fs::absolute(c.output_dir/"Beta_Lin_sampling.pdf");
    pdf.save(destination);

}

// Build the same NA-omitted observation-weighted means directly in memory.
// Plot the current simulation results without exporting them.
void plot_current(const Config& c,const std::vector<Result>& results) {
    auto precise=[](double v){std::ostringstream out;out<<std::setprecision(17)<<v;return out.str();};
    const std::map<std::string,std::string> settings={
        {"N",std::to_string(c.N)},{"true_mean",precise(c.true_mean)},{"ess_max",std::to_string(c.ess_max)},{"grid",std::to_string(c.grid)},
        {"alpha_min",precise(c.alpha_min)},{"alpha_max",precise(c.alpha_max)},{"beta0",precise(c.beta0)},
        {"obs_reps",std::to_string(c.obs_reps)},{"ess_reps",std::to_string(c.ess_reps)}};
    std::array<std::vector<double>,8> values;
    for(int method=0;method<8;++method) {
        values[method].assign(c.grid,NA);
        for(int g=0;g<c.grid;++g) {
            double total=0;int observed_count=0;
            for(int o=0;o<c.obs_reps;++o) {
                double sum=0;int count=0;
                for(int e=0;e<c.ess_reps;++e) {
                    double value=results[index_of(c,g,o,e)].best[method].ess;
                    if(std::isfinite(value)){sum+=value;++count;}
                }
                if(count){total+=sum/count;++observed_count;}
            }
            if(observed_count)values[method][g]=total/observed_count;
        }
    }
    render_plot(c,settings,values);
}

int main(int argc,char** argv) {
    try {
        const Config c=parse(argc,argv);
        const auto start=Clock::now();
        const std::size_t tasks=std::size_t(c.grid)*c.obs_reps*c.ess_reps;
        if(tasks/std::size_t(c.grid)/c.obs_reps!=std::size_t(c.ess_reps))throw std::runtime_error("Task count overflow");
        const char* separator="===============================================";
        std::cout<<separator<<"\nBeta Lin sampling comparison\n"<<separator
            <<"\nData parameter: "<<c.true_mean
            <<"\nTarget prior: Beta(alpha0,beta0)"
            <<"\nBaseline prior: Jeffreys Beta(0.5,0.5)"
            <<"\nMethods: marginal iid, shared posterior draw, fixed posterior mean, empirical resampling; averaged and single-path"
            <<"\n"<<separator
            <<"\nObserved datasets: "<<c.obs_reps<<"; ESS replicates: "<<c.ess_reps<<"; sampling paths: "<<c.sampling_reps
            <<"\nSample size: N = "<<c.N
            <<"\nPrior grid: "<<c.grid<<" x 1 = "<<c.grid<<" points"
            <<"\n   alpha0: ["<<c.alpha_min<<", "<<c.alpha_max<<"]"
            <<"\n   beta0: "<<c.beta0
            <<"\nTotal workers used: up to "<<c.n_jobs
            <<"\nSaved file(s) location: "<<fs::absolute(c.output_dir).lexically_normal().string()
            <<"\n"<<separator<<"\n"<<std::flush;
        std::vector<Data> data(c.obs_reps);
        for(int o=0;o<c.obs_reps;++o) {
            std::mt19937_64 rng(mix(c.data_seed^mix(o+1)));
            std::bernoulli_distribution draw(c.true_mean);
            data[o].x.resize(c.N);
            for(int& x:data[o].x) {x=draw(rng);data[o].sum+=x;}
        }
        std::vector<Result> results(tasks);
        unsigned peak_workers=0;
        // One job per observed dataset and ESS replicate; its paths serve all
        // prior-grid points and all eight methods, with disjoint output slots.
        const std::size_t jobs=std::size_t(c.obs_reps)*c.ess_reps;
        const int workers=int(std::min(jobs,std::size_t(c.n_jobs)));
        std::atomic<std::size_t> next{0};std::atomic<bool> failed{false};
        std::mutex lock;std::exception_ptr error;std::size_t completed=0;
        const std::size_t interval=std::max(std::size_t(1),jobs/std::size_t(c.progress_messages));
        auto worker=[&]() {
            try {
                while(!failed.load()) {
                    const auto task=next.fetch_add(1);if(task>=jobs)break;
                    const int o=int(task/c.ess_reps),e=int(task%c.ess_reps);
                    const auto values=estimate_paths(c,data[o],o,e);
                    for(int g=0;g<c.grid;++g)results[index_of(c,g,o,e)]=values[g];
                    std::lock_guard<std::mutex> guard(lock);++completed;
                    if(completed%interval==0 || completed==jobs)
                        std::cout<<"Lin sampling: "<<completed<<"/"<<jobs<<" ESS replicates completed\n"<<std::flush;
                }
            } catch(...) {
                std::lock_guard<std::mutex> guard(lock);
                if(!error)error=std::current_exception();failed=true;
            }
        };
        std::vector<std::thread> threads;
        try {for(int j=0;j<workers;++j)threads.emplace_back(worker);}
        catch(...) {failed=true;for(auto& t:threads)t.join();throw;}
        for(auto& t:threads)t.join();if(error)std::rethrow_exception(error);
        peak_workers=workers;
        plot_current(c,results);
        std::cout<<separator<<"\n\nTotal time elapsed with "<<peak_workers<<" worker(s): "
            <<std::fixed<<std::setprecision(2)<<std::chrono::duration<double>(Clock::now()-start).count()/60
            <<" mins\nFile(s) saved to: "<<fs::absolute(c.output_dir).lexically_normal().string()
            <<"\nExecution complete\n"<<std::flush;
        return 0;
    } catch(const std::exception& e) {std::cerr<<"Error: "<<e.what()<<'\n';return 1;}
}
