/*
Journal-style plot of existing Gaussian comparison ESS CSVs; no simulations.
The legend sits outside the axes on the right in one column. Text sizes are PDF points.
No smoothing or interpolation beyond straight segments between saved grid values.
Build: c++ -O3 -std=c++17 -pthread Gaussian_comparison_plot.cpp -o Gaussian_comparison_plot
Keep Gaussian_comparison_common.hpp beside this source file.
*/
#include "Gaussian_comparison_common.hpp"

Config parse_plot(int argc,char** argv){
    Config c;
    c.text_size=24; c.tick_size=22; c.legend_size=24;
    for(int i=1;i<argc;++i){
        const std::string k=argv[i];
        if(k=="--help"){
            std::cout<<R"HELP(Gaussian comparison: PLOTTING ONLY (no simulation)
--input-csv PATH (default output-dir/csv-name)
--output-dir PATH (default output_dir beside source)
--csv-name Gaussian_comparison.csv
--text-size 24 --tick-size 22 --legend-size 24 (PDF points)
--progress-messages 10 (checkpoints per method while averaging)
--x-label TEXT --y-label TEXT
--mode plot (optional compatibility flag)
The saved CSV supplies grid, sample size, replicate counts and prior parameters.
Preserves the observation-weighted means and reference lines. Uses a compact
external legend and distinct line styles. Produces Gaussian_comparison.pdf
without modifying the CSV. Larger fonts expand the page to prevent crowding.
)HELP";std::exit(0);
        }
        if(++i==argc)throw std::runtime_error("Missing value for "+k);
        const std::string v=argv[i];
        if(k=="--input-csv")c.input_csv=v;
        else if(k=="--output-dir")c.output_dir=v;
        else if(k=="--csv-name")c.csv_name=v;
        else if(k=="--text-size")c.text_size=real(v);
        else if(k=="--tick-size")c.tick_size=real(v);
        else if(k=="--legend-size")c.legend_size=real(v);
        else if(k=="--progress-messages")c.progress_messages=integer(v);
        else if(k=="--x-label")c.x_label=v;
        else if(k=="--y-label")c.y_label=v;
        else if(k=="--mode"){
            if(v!="plot")throw std::runtime_error("Use Gaussian_comparison for simulation");
        }
        else throw std::runtime_error("Unknown plotting option: "+k);
    }
    if(c.csv_name.empty()||fs::path(c.csv_name).filename()!=c.csv_name||fs::path(c.csv_name).extension()!=".csv")
        throw std::runtime_error("csv-name must be a filename ending in .csv");
    if(c.text_size<8||c.text_size>36||c.tick_size<6||c.tick_size>=c.text_size||c.legend_size<8||c.legend_size>36)
        throw std::runtime_error("Require text/legend sizes in [8,36], and 6 <= tick-size < text-size");
    if(c.progress_messages<1)throw std::runtime_error("progress-messages must be positive");
    return c;
}

// Plotting is sequential. Report real completed grid points, without worker counts
// or simulated progress during CSV I/O and PDF serialization.
class PlotProgress {
    std::string label;
    Clock::time_point start=Clock::now();
    std::size_t total;
    int checkpoints, next=1;
public:
    PlotProgress(std::string name,std::size_t tasks,int messages)
        :label(std::move(name)),total(tasks),checkpoints(int(std::min(tasks,std::size_t(messages)))) {
        std::cout<<"\n"<<label<<" progression:\n\n"<<std::flush;
    }
    void update(std::size_t completed) {
        while(next<checkpoints && completed>=(total*next+checkpoints-1)/checkpoints) {
            const double elapsed=std::chrono::duration<double>(Clock::now()-start).count()/60;
            std::cout<<"Progress ["<<label<<"]: "<<std::min(99L,std::lround(100.*next/checkpoints))
                <<"%, time elapsed: "<<std::fixed<<std::setprecision(2)<<elapsed
                <<" mins, estimated time left: "<<elapsed*(total-completed)/completed<<" mins\n"<<std::flush;
            ++next;
        }
    }
    void finish() {
        const double elapsed=std::chrono::duration<double>(Clock::now()-start).count()/60;
        std::cout<<"Progress ["<<label<<"]: 100%, time elapsed: "<<std::fixed<<std::setprecision(2)
            <<elapsed<<" mins, estimated time left: 0.00 mins\n"
            <<"Total time taken: "<<elapsed<<" mins\n"<<std::flush;
    }
};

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
    void begin(double w,double h){w_=w;h_=h;s_.str("");s_.clear();s_.imbue(std::locale::classic());s_<<std::fixed<<std::setprecision(6);}
    void clip(double x,double y,double w,double h){s_<<"q "<<x<<' '<<h_-y-h<<' '<<w<<' '<<h<<" re W n\n";}
    void unclip(){s_<<"Q\n";}
    void rect(double x,double y,double w,double h,const std::string& c){rgb(c,false);s_<<x<<' '<<h_-y-h<<' '<<w<<' '<<h<<" re f\n";}
    void line(double x,double y,double xx,double yy,const std::string& c,double width,const std::string& dash){
        pen(c,width,dash);s_<<x<<' '<<h_-y<<" m "<<xx<<' '<<h_-yy<<" l S\n";
    }
    // Zero-length dashes with round caps render as circular, heavier dots.
    void dotted_line(double x,double y,double xx,double yy,double scale){
        s_<<"q 1 J\n";
        std::ostringstream dash;dash.imbue(std::locale::classic());dash<<"0 "<<8*scale;
        line(x,y,xx,yy,"#333333",3.5*scale,dash.str());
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
                 const std::array<std::vector<double>,4>& values) {
    const int limit=integer(settings.at("ess_max")),grid=integer(settings.at("grid"));
    const double xmin=real(settings.at("mu_min")),xmax=real(settings.at("mu_max"));
    const double nominal=1/real(settings.at("tau0_squared"));
    const double true_mean=real(settings.at("true_mean"));
    const bool has_true=true_mean>=xmin && true_mean<=xmax;
    // Colorblind-friendly palette; dash patterns also distinguish grayscale copies.
    const std::array<std::string,4> colors={"#0072B2","#D55E00","#009E73","#CC79A7"};
    const std::array<std::string,4> dashes={"7 3","","4 2 1 2",""};
    const std::array<std::string,4> labels={"Morita et al. (2008)","Reimherr et al. (2014)","Lin et al. (2007)","Jones et al. (2022)"};
    // Keep the original 3:2 axes; reserve explicit space for the external legend.
    const double scale=std::max({1.,c.text_size/24.,c.tick_size/22.,c.legend_size/24.});
    const double width=1090*scale,height=540*scale,left=85*scale,top=25*scale;
    const double plot_width=600*scale,plot_height=400*scale;
    const double bottom=top+plot_height;
    const int step=std::max(1,int(std::ceil(2.*limit/8)));
    const double ymin=-std::ceil(double(limit)/step)*step;
    const double ymax=std::ceil(std::max(double(limit),nominal)/step)*step;
    auto px=[&](double x){return left+(x-xmin)/(xmax-xmin)*plot_width;};
    auto py=[&](double y){return top+(ymax-y)/(ymax-ymin)*plot_height;};
    PdfCanvas pdf;pdf.begin(width,height);pdf.rect(0,0,width,height,"white");
    for(double y=ymin;y<=ymax+1e-9;y+=step){
        pdf.line(left,py(y),left+plot_width,py(y),"#E8E8E8",.7*scale,"");
        pdf.line(left-3*scale,py(y),left,py(y),"#333333",1.2*scale,"");
        pdf.text(left-8*scale,py(y)+c.tick_size*.35,plot_number(y,0),c.tick_size,"end",false);
    }
    for(int i=0;i<=8;++i){
        const double x=xmin+(xmax-xmin)*i/8;
        pdf.line(px(x),bottom,px(x),bottom+3*scale,"#333333",1.2*scale,"");
        pdf.text(px(x),bottom+30*scale,plot_number(x),c.tick_size,"middle",false);
    }
    pdf.clip(left,top,plot_width,plot_height);
    pdf.line(left,py(nominal),left+plot_width,py(nominal),"#555555",1.8*scale,"7 4");
    if(has_true)pdf.dotted_line(px(true_mean),top,px(true_mean),bottom,scale);
    for(int method=0;method<4;++method){
        std::ostringstream path;path.imbue(std::locale::classic());path<<std::setprecision(12);
        bool connected=false;
        for(int g=0;g<grid;++g){
            const double ess=values[method][g];
            if(!std::isfinite(ess)){connected=false;continue;}
            path<<(connected?'L':'M')<<' '<<px(xmin+(xmax-xmin)*g/(grid-1))<<' '<<py(ess)<<' ';
            connected=true;
        }
        pdf.path(path.str(),colors[method],3.5*scale,dashes[method]);
    }
    pdf.unclip();
    pdf.line(left,top,left,bottom,"#333333",1.4*scale,"");
    pdf.line(left,bottom,left+plot_width,bottom,"#333333",1.4*scale,"");
    pdf.text(left+plot_width/2,bottom+65*scale,c.x_label,c.text_size,"middle",false);
    pdf.text(28*scale,top+plot_height/2,c.y_label,c.text_size,"middle",true);
    // One column outside the right edge, vertically centered beside the axes.
    auto legend=[&](int item,const std::string& label,const std::string& color,
                    double stroke,const std::string& dash){
        const int entries=has_true?6:5;
        const double x=left+plot_width+22*scale;
        const double y=top+plot_height/2+(item-(entries-1)/2.)*38*scale;
        if(item==5)pdf.dotted_line(x,y,x+60*scale,y,scale);
        else pdf.line(x,y,x+60*scale,y,color,stroke*scale,dash);
        pdf.text(x+72*scale,y+c.legend_size*.35,label,c.legend_size,"start",false);
    };
    for(int method=0;method<4;++method)legend(method,labels[method],colors[method],3.5,dashes[method]);
    legend(4,"Nominal ESS", "#555555",1.8,"7 4");
    if(has_true)legend(5,"No prior-data conflict", "#333333",3.5,"0 8");
    fs::create_directories(c.output_dir);
    pdf.save(fs::absolute(c.output_dir/"Gaussian_comparison.pdf"));

}

// Build the same NA-omitted observation-weighted means directly in memory.
// Use this same averaging path for fresh and CSV-loaded results.
void plot_current(const Config& c,const std::vector<Result>& results) {
    auto precise=[](double v){std::ostringstream out;out<<std::setprecision(17)<<v;return out.str();};
    const std::map<std::string,std::string> settings={
        {"N",std::to_string(c.N)},{"true_mean",precise(c.true_mean)},{"ess_max",std::to_string(c.ess_max)},{"grid",std::to_string(c.grid)},
        {"mu_min",precise(c.mu_min)},{"mu_max",precise(c.mu_max)},{"tau0_squared",precise(c.tau2)},
        {"morita_baseline_variance",precise(c.morita_variance)},
        {"obs_reps",std::to_string(c.obs_reps)},{"ess_reps",std::to_string(c.ess_reps)}};
    std::array<std::vector<double>,4> values;
    const std::array<std::string,4> labels={"MR","RH","LIN","Jones"};
    for(int method=0;method<4;++method) {
        PlotProgress progress(labels[method]+" averaging",c.grid,c.progress_messages);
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
            progress.update(g+1);
        }
        progress.finish();
    }
    PlotProgress rendering("PDF rendering and saving",1,1);
    render_plot(c,settings,values);
    rendering.finish();
}

int main(int argc,char** argv){
    try{
        Config c=parse_plot(argc,argv);
        const auto start=Clock::now();
        const char* separator="===============================================";
        const fs::path input=c.input_csv.empty()?c.output_dir/c.csv_name:c.input_csv;
        std::cout<<separator<<"\nGaussian-mean comparison plotting\n"<<separator
            <<"\nMode: plotting only; no simulation"
            <<"\nExecution: sequential"
            <<"\nInput CSV: "<<fs::absolute(input).lexically_normal().string()
            <<"\nOutput PDF: "<<fs::absolute(c.output_dir/"Gaussian_comparison.pdf").lexically_normal().string()
            <<"\nFont sizes (PDF points): text="<<c.text_size<<", ticks="<<c.tick_size<<", legend="<<c.legend_size
            <<"\nProgress checkpoints per method: up to "<<c.progress_messages
            <<"\n"<<separator<<"\n"<<std::flush;
        PlotProgress loading("CSV loading and validation",1,1);
        const auto results=load_csv(input,c);
        loading.finish();
        std::cout<<std::defaultfloat<<std::setprecision(6)
            <<"Loaded "<<results.size()<<" replicate rows"
            <<"\nSample size: N = "<<c.N
            <<"\nESS search maximum: "<<c.ess_max
            <<"\nPrior grid: "<<c.grid<<" x 1 = "<<c.grid<<" points"
            <<"\n   mu0: ["<<c.mu_min<<", "<<c.mu_max<<"]"
            <<"\n   tau0^2: "<<c.tau2<<" (fixed)"
            <<"\nObservation replicates: "<<c.obs_reps
            <<"\nESS replicates per observation: "<<c.ess_reps
            <<"\nAveraging: equal weight per observation, omitting unavailable estimates\n"<<std::flush;
        plot_current(c,results);
        std::cout<<"PDF saved to "<<fs::absolute(c.output_dir/"Gaussian_comparison.pdf").lexically_normal().string()
            <<"\n"<<separator<<"\n\nTotal time elapsed: "<<std::fixed<<std::setprecision(2)
            <<std::chrono::duration<double>(Clock::now()-start).count()/60
            <<" mins\nPlotting complete\n"<<std::flush;
        return 0;
    }catch(const std::exception& e){std::cerr<<"Error: "<<e.what()<<'\n';return 1;}
}
