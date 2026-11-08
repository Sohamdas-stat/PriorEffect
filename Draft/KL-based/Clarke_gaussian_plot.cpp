// Standalone C++17 PDF plotter. No GUI, Python, or plotting library required.
// Reads the original and HDR method CSVs; never runs a simulation.
#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <locale>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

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

using Row = std::map<std::string, std::string>;
std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> v; std::string x; std::istringstream in(s);
    while(std::getline(in,x,',')) v.push_back(x);
    return v;
}
std::vector<Row> read(const std::filesystem::path& path, const std::string& expected) {
    std::ifstream in(path); if(!in) throw std::runtime_error("Cannot read "+path.string());
    std::string line; std::getline(in,line); auto header=split(line); std::vector<Row> rows;
    while(std::getline(in,line)) {
        if(line.empty()) continue;
        if(line.back()=='\r') line.pop_back();
        auto fields=split(line); if(fields.size()!=header.size()) throw std::runtime_error("Malformed CSV row");
        Row r; for(size_t i=0;i<header.size();++i) r[header[i]]=fields[i];
        if(r.at("method")!=expected || (r.at("variance_case")!="known" && r.at("variance_case")!="unknown") || r.at("target_family")!="Gaussian" ||
           r.at("truncation_domain")!=(expected=="original" ? "none" : "baseline-posterior-HDR") || r.at("exhaustive")!="1")
            throw std::runtime_error("Expected exhaustive Gaussian results for the requested method");
        rows.push_back(r);
    }
    if(rows.empty()) throw std::runtime_error("Empty CSV");
    return rows;
}
// Collapse the saved hyperparameter x ESS-replicate x observation-replicate
// array to mean ESS. Missing candidates remain missing (never treated as zero).
std::vector<Row> average_replicates(const std::vector<Row>& rows,
                                   std::map<int,std::string>& datasets) {
    if(!rows.front().count("obs_rep")) {
        for(const auto& r:rows) {
            auto found=datasets.emplace(1,r.at("observed_data"));
            if(found.first->second!=r.at("observed_data")) throw std::runtime_error("Mismatched observed data");
        }
        return rows; // Existing single-dataset CSVs remain readable.
    }
    using Key=std::tuple<double,double,std::string,std::string>;
    std::map<Key,std::vector<const Row*>> groups;
    const Row& ref=rows.front();
    const int obs_n=std::stoi(ref.at("obs_reps")), ess_n=std::stoi(ref.at("ess_reps"));
    if(obs_n<1 || ess_n<1) throw std::runtime_error("Invalid replication counts");
    for(const auto& r:rows) {
        for(const auto& key:{"obs_reps","ess_reps","data_seed","true_mean","true_sd",
                            "ess_search_max","alpha","N","sigma","max_sets"})
            if(r.at(key)!=ref.at(key)) throw std::runtime_error("Inconsistent replicate settings");
        int obs=std::stoi(r.at("obs_rep")), ess=std::stoi(r.at("ess_rep"));
        if(obs<1 || obs>obs_n || ess<1 || ess>ess_n) throw std::runtime_error("Invalid replicate index");
        auto found=datasets.emplace(obs,r.at("observed_data"));
        if(found.first->second!=r.at("observed_data")) throw std::runtime_error("Mismatched data for observation replicate");
        groups[{std::stod(r.at("prior_mean")),std::stod(r.at("prior_sd")),
                r.at("variance_case"),r.at("method")}].push_back(&r);
    }
    std::vector<Row> averaged;
    for(const auto& entry:groups) {
        std::set<std::pair<int,int>> seen;
        double sum=0; std::size_t valid=0; bool boundary=false;
        for(const Row* r:entry.second) {
            if(!seen.emplace(std::stoi(r->at("obs_rep")),std::stoi(r->at("ess_rep"))).second)
                throw std::runtime_error("Duplicate replicate cell");
            if(r->at("status")=="ok") {
                double ess=std::stod(r->at("ess"));
                int minimum=r->at("variance_case")=="known"?2:r->at("method")=="original"?4:2;
                if(!std::isfinite(ess) || ess!=std::floor(ess) || ess<minimum ||
                   ess>std::stoi(r->at("ess_search_max"))) throw std::runtime_error("Invalid replicate ESS");
                sum+=ess; ++valid; boundary=boundary || r->at("at_search_boundary")=="1";
            } else if(r->at("status")!="no_valid_candidate") throw std::runtime_error("Invalid status");
        }
        if(seen.size()!=std::size_t(obs_n)*ess_n) throw std::runtime_error("Incomplete replicate array");
        Row r=*entry.second.front();
        std::ostringstream mean; mean<<std::setprecision(17)<<(valid?sum/valid:0);
        r["ess"]=valid?mean.str():"nan";
        r["status"]=valid?"ok":"no_valid_candidate";
        r["at_search_boundary"]=boundary?"1":"0";
        averaged.push_back(std::move(r));
    }
    return averaged;
}
// Minimal vector PDF writer using the standard Helvetica font; no runtime dependencies.
class PDF {
    std::ostringstream content;
    static std::string escaped(const std::string& s) {
        std::string out;
        for(char c:s) { if(c=='(' || c==')' || c=='\\') out+='\\'; out+=c; }
        return out;
    }
public:
    PDF() { content.imbue(std::locale::classic()); content<<std::fixed<<std::setprecision(5); }
    void rect(double x,double y,double w,double h,const std::array<double,3>& rgb) {
        content<<rgb[0]<<' '<<rgb[1]<<' '<<rgb[2]<<" rg "<<x<<' '<<730-y-h<<' '<<w<<' '<<h<<" re f\n";
    }
    void text(double x,double y,const std::string& s,bool rotated=false,double size=44) {
        static const int widths[]={278,278,355,556,556,889,667,191,333,333,389,584,278,333,278,278,556,556,556,556,556,556,556,556,556,556,278,278,584,584,584,556,1015,667,667,722,722,667,611,778,722,278,500,667,556,833,722,778,667,778,722,667,611,722,667,944,667,667,611,278,278,278,469,556,333,556,556,500,556,556,278,556,556,222,222,500,222,833,556,556,556,556,333,500,278,556,500,722,500,500,500,334,260,334,584};
        double width=0;
        for(unsigned char c:s) width+=(c>=32 && c<=126 ? widths[c-32] : 600)*size/1000;
        content<<"0 0 0 rg BT /F1 "<<size<<" Tf ";
        if(rotated) content<<"0 1 -1 0 "<<x<<' '<<730-y-width/2;
        else content<<"1 0 0 1 "<<x-width/2<<' '<<730-y;
        content<<" Tm ("<<escaped(s)<<") Tj ET\n";
    }
    void line(double x1,double y1,double x2,double y2,double gray=0,double width=.6) {
        content<<gray<<" G "<<width<<" w "<<x1<<' '<<730-y1<<" m "<<x2<<' '<<730-y2<<" l S\n";
    }
    void math_label(double x,double y,const std::string& prefix,char symbol,bool rotated=false,bool hat=false) {
        const double size=44, width=prefix.size()*size*.49+size;
        content<<"q ";
        if(rotated) content<<"0 1 -1 0 "<<x<<' '<<730-y<<" cm ";
        else content<<"1 0 0 1 "<<x<<' '<<730-y<<" cm ";
        content<<"0 0 0 rg BT /F1 44 Tf 1 0 0 1 "<<-width/2<<" 0 Tm ("<<escaped(prefix)
               <<") Tj /"<<(hat?"F3":"F2")<<" 44 Tf ("<<symbol<<") Tj ";
        if(hat) content<<"/F1 32 Tf 14 Ts [600 (^)] TJ ";
        else content<<"/F1 29 Tf -6 Ts (0) Tj ";
        content<<"ET Q\n";
    }
    std::string bytes() const {
        const std::string stream=content.str();
        const std::vector<std::string> objects={
            "<< /Type /Catalog /Pages 2 0 R >>",
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 2660 730] /Resources << /Font << /F1 4 0 R /F2 6 0 R /F3 7 0 R >> >> /Contents 5 0 R >>",
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
            "<< /Length "+std::to_string(stream.size())+" >>\nstream\n"+stream+"endstream",
            "<< /Type /Font /Subtype /Type1 /BaseFont /Symbol >>",
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Oblique >>"};
        std::ostringstream out; out.imbue(std::locale::classic()); out<<"%PDF-1.4\n";
        std::vector<std::streamoff> offsets{0};
        for(size_t i=0;i<objects.size();++i) {
            offsets.push_back(out.tellp()); out<<i+1<<" 0 obj\n"<<objects[i]<<"\nendobj\n";
        }
        const auto xref=out.tellp();
        out<<"xref\n0 "<<objects.size()+1<<"\n0000000000 65535 f \n";
        for(size_t i=1;i<offsets.size();++i) out<<std::setw(10)<<std::setfill('0')<<offsets[i]<<" 00000 n \n";
        out<<"trailer\n<< /Size "<<objects.size()+1<<" /Root 1 0 R >>\nstartxref\n"<<xref<<"\n%%EOF\n";
        return out.str();
    }
};
std::array<double,3> color(double value,double minimum,double maximum) {
    double t=maximum>minimum ? (value-minimum)/(maximum-minimum) : 1;
    t=std::clamp(t,0.,1.);
    return {1-t,1-t,1};
}
int main(int argc,char** argv) {
  try {
    std::filesystem::path dir="output_dir", output; bool save=true; int progress_messages=10;
    for(int i=1;i<argc;++i) {
        std::string k=argv[i];
        if(k=="--help") {std::cout<<"--input-dir PATH (output_dir) --output PATH --save yes|no --progress-messages 10\n";return 0;}
        if(++i==argc) throw std::runtime_error("Missing option value");
        std::string v=argv[i];
        if(k=="--input-dir") dir=v;
        else if(k=="--output") output=v;
        else if(k=="--progress-messages") {
            std::size_t used=0;progress_messages=std::stoi(v,&used);
            if(used!=v.size() || progress_messages<1) throw std::runtime_error("progress-messages must be a positive integer");
        }
        else if(k=="--save" && (v=="yes" || v=="no")) save=v=="yes";
        else throw std::runtime_error("Unknown option or invalid value: "+k);
    }
    if(output.empty()) output=dir/"ESS_Clarke_heatmap.pdf";
    if(output.extension()!=".pdf") throw std::runtime_error("Plot output must have a .pdf extension");
    const auto started=std::chrono::steady_clock::now();
    // Keep stdout a valid PDF stream when --save no is selected.
    std::ostream& log=save?std::cout:std::cerr;
    const char* separator="===============================================";
    log<<separator<<"\nClarke Gaussian mean plotting\n"<<separator
        <<"\nMode: plotting only; no simulation\nExecution: sequential"
        <<"\nInput directory: "<<std::filesystem::absolute(dir).lexically_normal()
        <<"\nConfigured output: "<<std::filesystem::absolute(output).lexically_normal()
        <<"\nSaving: "<<(save?"yes":"no (PDF written to stdout)")<<"\n"<<separator<<"\n"<<std::flush;
    TerminalProgress progress("Overall",1766,progress_messages,log);
    auto original=read(dir/"Clarke_gaussian.csv","original");
    auto truncated=read(dir/"Clarke_gaussian_hdr.csv","truncated");
    if(original.front().count("obs_rep")!=truncated.front().count("obs_rep"))
        throw std::runtime_error("Cannot mix legacy and replicated CSV schemas");
    if(original.front().count("obs_rep"))
        for(const auto& key:{"obs_reps","ess_reps","data_seed","true_mean","true_sd"})
            if(original.front().at(key)!=truncated.front().at(key))
                throw std::runtime_error("Mismatched replication settings between methods");
    const auto raw_count=original.size()+truncated.size();
    std::map<int,std::string> datasets;
    original=average_replicates(original,datasets);
    truncated=average_replicates(truncated,datasets);

    std::vector<Row> known,unknown;
    for(const auto* rows:{&original,&truncated}) for(const auto& r:*rows)
        (r.at("variance_case")=="known" ? known : unknown).push_back(r);
    const Row& reference=known.front();
    for(const auto* rows:{&known,&unknown}) for(const auto& r:*rows)
        for(const auto& key:{"ess_search_max","alpha","N","sigma","max_sets"})
            if(r.at(key)!=reference.at(key)) throw std::runtime_error(std::string("Mismatched setting: ")+key);
    const int maximum=std::stoi(reference.at("ess_search_max"));
    if(maximum<1) throw std::runtime_error("Invalid ESS search maximum");
    std::set<double> mx,sy;
    for(const auto& r:known) {mx.insert(std::stod(r.at("prior_mean")));sy.insert(std::stod(r.at("prior_sd")));}
    if(mx.size()!=21 || sy.size()!=21) throw std::runtime_error("Plot requires a 21 x 21 prior grid");
    std::vector<double> means(mx.begin(),mx.end()), sds(sy.begin(),sy.end());
    progress.update(1);
    log<<"Loaded "<<raw_count<<" replicate rows; N = "<<reference.at("N")
        <<"; ESS maximum = "<<maximum<<"; alpha = "<<reference.at("alpha")
        <<"\nPrior grid: 21 x 21; panels: 4\n"<<std::flush;
    PDF pdf;
    pdf.rect(0,0,2660,730,{1,1,1});
    double color_min=maximum;
    for(const auto* rows:{&known,&unknown}) for(const auto& r:*rows)
        if(r.at("status")=="ok") color_min=std::min(color_min,std::stod(r.at("ess")));
    color_min=std::floor(color_min);
    if(color_min>=maximum) color_min=maximum>1?maximum-1:0;
    auto text=[&](double x,double y,const std::string& s){pdf.text(x,y,s);};
    const std::array<std::string,4> titles={"Known variance: original","Known variance: truncated","Unknown variance: original","Unknown variance: truncated"};
    for(int panel=0;panel<4;++panel) {
        const auto& rows=panel<2?known:unknown;
        std::map<std::tuple<double,double,std::string>,const Row*> cells;
        for(const auto& r:rows) {
            double mu=std::stod(r.at("prior_mean")), sd=std::stod(r.at("prior_sd"));
            auto method=r.at("method");
            if(!mx.count(mu) || !sy.count(sd) || (method!="original" && method!="truncated") ||
               !cells.emplace(std::make_tuple(mu,sd,method),&r).second)
                throw std::runtime_error("Inconsistent grid, method, or duplicate cell");
        }
        if(cells.size()!=882) throw std::runtime_error("Incomplete grid");
        const double left=125+panel*600, top=70, side=530, cell=side/21;
        text(left+side/2,50,titles[panel]);
        for(int j=0;j<21;++j) for(int i=0;i<21;++i) {
            const Row& r=*cells.at({means[i],sds[j],panel%2?"truncated":"original"});
            std::array<double,3> fill={221./255,221./255,221./255};
            if(r.at("status")=="ok") {
                double ess=std::stod(r.at("ess"));
                int minimum=panel==2?4:panel==3?2:2;
                if(!std::isfinite(ess) || ess<minimum || ess>maximum)
                    throw std::runtime_error("Invalid ESS");
                fill=color(ess,color_min,maximum);
            } else if(r.at("status")!="no_valid_candidate") throw std::runtime_error("Invalid status");
            double x=left+i*cell,y=top+(20-j)*cell;
            pdf.rect(x,y,cell,cell,fill);
            progress.update(2+panel*441+j*21+i);
        }
        for(int i=0;i<=21;++i) {
            pdf.line(left+i*cell,top,left+i*cell,top+side,.45,.5);
            pdf.line(left,top+i*cell,left+side,top+i*cell,.45,.5);
        }
        pdf.line(left,top,left+side,top);
        pdf.line(left,top+side,left+side,top+side);
        pdf.line(left,top,left,top+side);
        pdf.line(left+side,top,left+side,top+side);
        for(int i=0;i<21;++i) {
            std::ostringstream a,b; a.precision(3);b.precision(2);a<<means[i];b<<sds[i];
            if(i%5==0) {
                pdf.text(left+(i+.5)*cell,top+side+39,a.str(),false,34);
                pdf.line(left+(i+.5)*cell,top+side,left+(i+.5)*cell,top+side+5);
            }
            if(panel==0 && i%5==0) {
                pdf.text(left-42,top+(20-i+.5)*cell+7,b.str(),false,34);
                pdf.line(left-5,top+(20-i+.5)*cell,left,top+(20-i+.5)*cell);
            }
        }
        pdf.math_label(left+side/2,top+side+90,"prior mean, ",'m');
        if(panel==0) pdf.math_label(35,top+side/2,"prior sd, ",'s',true);
    }
    const double bar_x=2490,bar_y=83,bar_h=504,bar_w=26;
    for(int i=0;i<256;++i)
        pdf.rect(bar_x,bar_y+bar_h*(255-i)/256,bar_w,bar_h/256+.05,
                 color(color_min+(maximum-color_min)*i/255.,color_min,maximum));
    pdf.line(bar_x,bar_y,bar_x+bar_w,bar_y);
    pdf.line(bar_x,bar_y+bar_h,bar_x+bar_w,bar_y+bar_h);
    pdf.line(bar_x,bar_y,bar_x,bar_y+bar_h);
    pdf.line(bar_x+bar_w,bar_y,bar_x+bar_w,bar_y+bar_h);
    const int tick_step=std::max(1,int(std::ceil((maximum-color_min)/4)));
    for(int value=int(color_min);value<=maximum;++value) {
        if((value-int(color_min))%tick_step!=0 && value!=maximum) continue;
        double y=bar_y+bar_h*(maximum-value)/(maximum-color_min);
        pdf.line(bar_x+bar_w,y,bar_x+bar_w+5,y);
        pdf.text(bar_x+bar_w+29,y+7,std::to_string(value),false,34);
    }
    pdf.math_label(2620,bar_y+bar_h/2,"Estimated ESS, ",'m',true,true);
    const std::string document=pdf.bytes();
    if(save) {
        for(const auto& name:{"Clarke_gaussian.csv","Clarke_gaussian_hdr.csv"}) {
            auto input=dir/name;
            if(std::filesystem::absolute(output).lexically_normal()==std::filesystem::absolute(input).lexically_normal() ||
               (std::filesystem::exists(output) && std::filesystem::equivalent(output,input)))
                throw std::runtime_error("Plot output must not overwrite input CSV");
        }
        if(!output.parent_path().empty()) std::filesystem::create_directories(output.parent_path());
        std::ofstream out(output,std::ios::binary);out<<document;out.close();
        if(!out) throw std::runtime_error("Cannot save PDF");
        std::cout<<"Saved "<<output<<'\n';
    } else std::cout<<document;
    progress.finish();
    log<<separator<<"\nTotal time elapsed: "<<std::fixed<<std::setprecision(2)
        <<std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count()/60
        <<" mins\nPlotting complete\n"<<std::flush;
    return 0;
  } catch(const std::exception& e) {std::cerr<<"Error: "<<e.what()<<'\n';return 1;}
}
