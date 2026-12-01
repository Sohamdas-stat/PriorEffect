/*
Journal-style plot of existing Gaussian comparison ESS CSVs; no simulations.
The legend sits outside the axes on the right in one column. Text sizes are PDF points.
No smoothing or interpolation beyond straight segments between saved grid values.
Build: c++ -O3 -std=c++17 -pthread Gaussian_comparison_plot.cpp -o Gaussian_comparison_plot
Keep Gaussian_comparison_common.hpp beside this source file.
*/
#include "Gaussian_comparison_common.hpp"
#include "Gaussian_plot_font.h"
#include "Gaussian_plot_bold_font.h"

Config parse_plot(int argc,char** argv){
    Config c;
    c.text_size=10; c.tick_size=8; c.legend_size=10;
    c.y_label="Estimated EPSS";
    c.x_label="Target prior mean, μ₀";
    for(int i=1;i<argc;++i){
        const std::string k=argv[i];
        if(k=="--help"){
            std::cout<<R"HELP(Gaussian comparison: PLOTTING ONLY (no simulation)
--input-csv PATH (default output-dir/csv-name)
--output-dir PATH (default output_dir beside source)
--csv-name Gaussian_comparison.csv
--text-size 10 --tick-size 8 --legend-size 10 (PDF points)
--progress-messages 10 (checkpoints per method while averaging)
--x-label TEXT --y-label TEXT
--mode plot (optional compatibility flag)
The saved CSV supplies grid, sample size, replicate counts and prior parameters.
Preserves the observation-weighted means and reference lines. Uses a compact
external legend and distinct line styles. Produces Gaussian_comparison.pdf
without modifying the CSV. PDF width is fixed at 7 inches (504 points).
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

// Native vector PDF renderer with embedded DejaVu Sans.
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
    void dotted_line(double x,double y,double xx,double yy,double width){
        s_<<"q 1 J\n";
        line(x,y,xx,yy,"#777777",width,"0 3");
        s_<<"Q\n";
    }
    void hollow_circle(double x,double y,double radius,const std::string& color,double width){
        circle(x,y,radius,"white");
        std::ostringstream d;
        for(int i=0;i<=32;++i){double a=2*std::acos(-1.)*i/32;
            d<<(i?'L':'M')<<' '<<x+radius*std::cos(a)<<' '<<y+radius*std::sin(a)<<' ';}
        path(d.str(),color,width,"");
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
    void text(double x,double y,const std::string& text,double size,const std::string& anchor,bool rotated,bool bold=false){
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
        auto advance=[bold](const Glyph& g){
            double u=bold&&g.ch>=32&&g.ch<=126?dejavu_bold_widths[g.ch-32]/1000.:font_width(g.ch);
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
            s_<<"BT 0 Tc 0 Tw 100 Tz /"<<(glyphs[i].symbol?"F2":bold?"F3":"F1")<<' '<<size*(sub?.7:1)<<" Tf 1 0 0 1 "<<offset<<' '<<(sub?-size*.2:0)<<" Tm (";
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
        const std::string content=s_.str();std::ostringstream box;box.imbue(std::locale::classic());box<<std::fixed<<std::setprecision(8)<<w_<<' '<<h_;
        std::ostringstream widths;
        for(int width:dejavu_widths)widths<<width<<' ';
        const std::string font_data(reinterpret_cast<const char*>(dejavu_font),sizeof(dejavu_font));
        std::ostringstream bold_widths;for(int width:dejavu_bold_widths)bold_widths<<width<<' ';
        const std::string bold_data(reinterpret_cast<const char*>(dejavu_bold_font),sizeof(dejavu_bold_font));
        std::vector<std::string> objects={
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 "+box.str()+"] /Resources << /Font << /F1 4 0 R /F2 5 0 R /F3 9 0 R >> >> /Contents 6 0 R >>",
            "<< /Type /Font /Subtype /TrueType /BaseFont /DejaVuSans /FirstChar 32 /LastChar 255 /Widths ["+widths.str()+"] /FontDescriptor 7 0 R /Encoding /WinAnsiEncoding >>",
            "<< /Type /Font /Subtype /Type1 /BaseFont /Symbol >>",
            "<< /Length "+std::to_string(content.size())+" >>\nstream\n"+content+"endstream",
            "<< /Type /FontDescriptor /FontName /DejaVuSans /Flags 32 /FontBBox [-1021 -463 1793 1232] /ItalicAngle 0 /Ascent 928 /Descent -236 /CapHeight 729 /StemV 80 /FontFile2 8 0 R >>",
            "<< /Length "+std::to_string(font_data.size())+" /Length1 "+std::to_string(font_data.size())+" >>\nstream\n"+font_data+"\nendstream",
            "<< /Type /Font /Subtype /TrueType /BaseFont /DejaVuSans-Bold /FirstChar 32 /LastChar 126 /Widths ["+bold_widths.str()+"] /FontDescriptor 10 0 R /Encoding /WinAnsiEncoding >>",
            "<< /Type /FontDescriptor /FontName /DejaVuSans-Bold /Flags 32 /FontBBox [-1069 -415 1975 1175] /ItalicAngle 0 /Ascent 928 /Descent -236 /CapHeight 729 /StemV 120 /FontFile2 11 0 R >>",
            "<< /Length "+std::to_string(bold_data.size())+" /Length1 "+std::to_string(bold_data.size())+" >>\nstream\n"+bold_data+"\nendstream"};
        out<<"%PDF-1.4\n%\342\343\317\323\n";std::vector<std::streamoff> positions;
        for(size_t i=0;i<objects.size();++i){positions.push_back(out.tellp());out<<i+1<<" 0 obj\n"<<objects[i]<<"\nendobj\n";}
        const std::streamoff xref=out.tellp();out<<"xref\n0 12\n0000000000 65535 f \n";
        for(auto pos:positions)out<<std::setw(10)<<std::setfill('0')<<pos<<" 00000 n \n";
        out<<"trailer\n<< /Size 12 /Root 1 0 R >>\nstartxref\n"<<xref<<"\n%%EOF\n";out.close();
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
    const std::array<std::string,4> colors={"#747474","#126688","#994776","#7C8546"};
    const std::array<std::string,4> dashes={"","","","9.28 2.32 1.45 2.32"};
    constexpr double line_width=1.2;
    const std::array<std::string,4> labels={"Prior density curvature matching",
        "Moment-based posterior loss matching","Coverage-based posterior matching",
        "Posterior Wasserstein distance minimization"};
    // Reserve a title band and a wider gap before the external legend.
    constexpr double width=7*72,scale=width/1090;
    const double height=540*scale+28,left=85*scale,top=25*scale+28;
    const double plot_width=600*scale-14,plot_height=400*scale;
    const double bottom=top+plot_height;
    const int step=std::max(1,int(std::ceil(2.*limit/8)));
    const double ymin=-std::ceil(double(limit)/step)*step;
    const double ymax=std::ceil(std::max(double(limit),nominal)/step)*step;
    auto px=[&](double x){return left+(x-xmin)/(xmax-xmin)*plot_width;};
    auto py=[&](double y){return top+(ymax-y)/(ymax-ymin)*plot_height;};
    PdfCanvas pdf;pdf.begin(width,height);pdf.rect(0,0,width,height,"white");
    pdf.text(width/2,22,"Different interpretations of EPSS for Gaussian-mean model",
        10,"middle",false);
    for(double y=ymin;y<=ymax+1e-9;y+=step){
        pdf.line(left-3*scale,py(y),left,py(y),"black",.6,"");
        pdf.text(left-8*scale,py(y)+c.tick_size*.35,plot_number(y,0),c.tick_size,"end",false);
    }
    for(int i=0;i<=8;++i){
        const double x=xmin+(xmax-xmin)*i/8;
        pdf.line(px(x),bottom,px(x),bottom+3*scale,"black",.6,"");
        pdf.text(px(x),bottom+30*scale,plot_number(x),c.tick_size,"middle",false);
    }
    pdf.clip(left,top,plot_width,plot_height);
    pdf.line(left,py(nominal),left+plot_width,py(nominal),"#555555",line_width,"3.885 1.68");
    if(has_true)pdf.dotted_line(px(true_mean),top,px(true_mean),bottom,2.0);
    for(int method=0;method<4;++method){
        std::ostringstream path;path.imbue(std::locale::classic());path<<std::setprecision(12);
        bool connected=false;
        for(int g=0;g<grid;++g){
            const double ess=values[method][g];
            if(!std::isfinite(ess)){connected=false;continue;}
            path<<(connected?'L':'M')<<' '<<px(xmin+(xmax-xmin)*g/(grid-1))<<' '<<py(ess)<<' ';
            connected=true;
        }
        if(method!=0)pdf.path(path.str(),colors[method],line_width,dashes[method]);
        else for(int g=std::min(5,(grid-1)/2);g<grid;g+=std::max(1,(grid-1)/10))
            if(std::isfinite(values[method][g]))
                pdf.hollow_circle(px(xmin+(xmax-xmin)*g/(grid-1)),py(values[method][g]),2.,colors[method],line_width);
    }
    pdf.unclip();
    pdf.line(left,top,left,bottom,"black",.7,"");
    pdf.line(left,bottom,left+plot_width,bottom,"black",.7,"");
    pdf.text(left+plot_width/2,bottom+65*scale,c.x_label,c.text_size,"middle",false);
    pdf.text(28*scale,top+plot_height/2,c.y_label,c.text_size,"middle",true);
    // Wrap the external legend to the available page width using font metrics.
    const double legend_x=left+plot_width+22*scale+14;
    const double text_x=legend_x+72*scale;
    const double line_height=c.legend_size*1.2;
    std::vector<std::vector<std::string>> legend_lines;
    std::vector<std::string> legend_labels(labels.begin(),labels.end());
    legend_labels.push_back("Nominal EPSS for Gaussian-mean model");
    if(has_true)legend_labels.push_back("No target prior-data conflict");
    double legend_height=0;
    for(const auto& label:legend_labels){
        std::vector<std::string> lines;std::istringstream words(label);
        std::string word,line;
        while(words>>word){
            const std::string candidate=line.empty()?word:line+" "+word;
            double advance=0;
            for(unsigned char ch:candidate)advance+=(legend_lines.size()==2&&ch>=32&&ch<=126?dejavu_bold_widths[ch-32]/1000.:PdfCanvas::font_width(ch))*c.legend_size;
            if(!line.empty()&&advance>width-text_x-10){lines.push_back(line);line=word;}
            else line=candidate;
        }
        if(!line.empty())lines.push_back(line);
        legend_height+=lines.size()*line_height+6;
        legend_lines.push_back(lines);
    }
    legend_height-=6;
    double legend_top=std::max(12.,top+(plot_height-legend_height)/2);
    auto legend=[&](int item,const std::string& label,const std::string& color,
                    double stroke,const std::string& dash){
        const double x=legend_x;
        const auto& lines=legend_lines[item];
        const double y=legend_top+lines.size()*line_height/2;
        if(item==0)pdf.hollow_circle(x+30*scale,y,2.,color,line_width);
        else if(item==5)pdf.dotted_line(x,y,x+60*scale,y,2.0);
        else pdf.line(x,y,x+60*scale,y,color,line_width,item==4?"3.885 1.68":dash);
        for(size_t row=0;row<lines.size();++row)
            pdf.text(text_x,legend_top+(row+.5)*line_height+c.legend_size*.35,
                lines[row],c.legend_size,"start",false,item==2);
        legend_top+=lines.size()*line_height+6;
    };
    for(int method=0;method<4;++method)legend(method,labels[method],colors[method],3.5,dashes[method]);
    legend(4,legend_labels[4], "#333333",3.5,"0 8");
    if(has_true)legend(5,legend_labels[5], "#555555",1.8,"7 4");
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
    const std::array<std::string,4> labels={"MR","RH","CP","Jones"};
    for(int method=0;method<4;++method) {
        PlotProgress progress(labels[method]+" averaging",c.grid,c.progress_messages);
        values[method].assign(c.grid,NA);
        for(int g=0;g<c.grid;++g) {
            if(method==0&&c.mr_single){
                values[method][g]=results[index_of(c,g,0,0)].best[0].ess;
                progress.update(g+1);continue;
            }
            double total=0;int observed_count=0;
            for(int o=0;o<c.obs_reps;++o) {
                double sum=0;int count=0;
                for(int e=0;e<(((method==1&&c.rh_single)||(method==2&&c.cp_single))?1:c.ess_reps);++e) {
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
            <<"\nESS replicates per observation (Jones): "<<c.ess_reps
            <<"\nCoverage estimates per observation/grid: "<<(c.cp_single?1:c.ess_reps)
            <<"\nReimherr estimates per observation/grid: "<<(c.rh_single?1:c.ess_reps)
            <<"\nAveraging: equal weight per observation, omitting unavailable estimates\n"<<std::flush;
        plot_current(c,results);
        std::cout<<"PDF saved to "<<fs::absolute(c.output_dir/"Gaussian_comparison.pdf").lexically_normal().string()
            <<"\n"<<separator<<"\n\nTotal time elapsed: "<<std::fixed<<std::setprecision(2)
            <<std::chrono::duration<double>(Clock::now()-start).count()/60
            <<" mins\nPlotting complete\n"<<std::flush;
        return 0;
    }catch(const std::exception& e){std::cerr<<"Error: "<<e.what()<<'\n';return 1;}
}
