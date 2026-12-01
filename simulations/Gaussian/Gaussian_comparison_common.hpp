#pragma once
// Shared configuration and CSV contract for Gaussian_comparison.cpp and
// Gaussian_comparison_plot.cpp. Keep this header beside both source files.
// Version 5 replaces Lin with deletion-based reciprocal coverage; reject legacy CSVs.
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
#include <locale>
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
    int N=20, ess_max=19, grid=201, obs_reps=50, ess_reps=200, sampling_reps=1000, coverage_reps=1000;
    double coverage_level=.95;
    int n_jobs=std::max(1,int(std::thread::hardware_concurrency())-1), progress_messages=10;
    static constexpr double tau2=0.2; // Fixed target-prior variance.
    double mu_min=-4, mu_max=4, morita_variance=1e6;
    double true_mean=0, true_sd=1;
    uint64_t data_seed=20261015, sampling_seed=20261031;
    double text_size=24, tick_size=22, legend_size=24;
    bool save_csv=true, rh_single=true, mr_single=true, cp_single=true;
    std::string csv_name="Gaussian_comparison.csv";
    fs::path input_csv;
    std::string x_label="Prior mean μ₀", y_label="Estimated ESS";
    fs::path output_dir=fs::absolute(fs::path(__FILE__)).parent_path()/"output_dir";
};
struct Minimum { double ess=NA, loss=NA; };
struct Result { std::array<Minimum,4> best; };
inline double mu_at(const Config& c,int i) { return c.mu_min+(c.mu_max-c.mu_min)*i/(c.grid-1); }
inline void number(std::ostream& out,double value) {if(std::isfinite(value)) out<<value; else out<<"NA";}
inline std::size_t index_of(const Config& c,int g,int o,int e) {
    return (std::size_t(g)*c.obs_reps+o)*c.ess_reps+e;
}
inline int integer(const std::string& s) {std::size_t k;int n=std::stoi(s,&k);if(k!=s.size())throw std::runtime_error("Invalid integer");return n;}
inline double real(const std::string& s) {std::size_t k;double n=std::stod(s,&k);if(k!=s.size()||!std::isfinite(n))throw std::runtime_error("Invalid number");return n;}
inline uint64_t unsigned_number(const std::string& s) {
    if(s.empty() || s[0]=='-') throw std::runtime_error("Seed must be unsigned");
    std::size_t k;auto n=std::stoull(s,&k);if(k!=s.size())throw std::runtime_error("Invalid seed");return n;
}
inline void validate_simulation(const Config& c){
    if(c.N<2 || c.N>1000000 || c.ess_max<1 || c.ess_max>=c.N || c.grid<2 || c.sampling_reps<1 || c.mu_min>=c.mu_max
       || c.obs_reps<1 || c.ess_reps<1 || c.n_jobs<1 || c.progress_messages<1
       || !(c.tau2>0) || !std::isfinite(1/c.tau2) || !(c.morita_variance>c.tau2)
       || !(c.true_sd>0) || c.coverage_reps<1 || !(c.coverage_level>0 && c.coverage_level<1))
        throw std::runtime_error("Invalid configuration; require N>=2, 1<=ess-max<N, grid>=2, positive replicates/draws/scales");
}
// The CSV preserves every ESS estimate; no averaging occurs during export.
// Comment-prefixed metadata makes the file self-contained and pandas-compatible.
inline std::size_t result_count(const Config& c){
    std::size_t n=1;
    for(int dimension:{c.grid,c.obs_reps,c.ess_reps}){
        if(dimension<1||n>std::numeric_limits<std::size_t>::max()/std::size_t(dimension))
            throw std::runtime_error("Result dimensions overflow");
        n*=std::size_t(dimension);
    }
    if(n>std::vector<Result>().max_size())throw std::runtime_error("Result array too large");
    return n;
}
inline const std::string csv_columns="grid_index,mu0,obs_index,ess_index,Morita,Reimherr,Coverage,Jones";
inline void save_results_csv(const Config& c,const std::vector<Result>& results){
    if(results.size()!=result_count(c))throw std::runtime_error("Wrong result array dimensions");
    fs::create_directories(c.output_dir);const auto path=c.output_dir/c.csv_name;
    std::ofstream out;out.exceptions(std::ios::failbit|std::ios::badbit);out.open(path);
    out.imbue(std::locale::classic());out<<std::setprecision(17);
    out<<"#format,Gaussian_comparison_ESS_v5\n"
       <<"#N,"<<c.N<<"\n#ess_max,"<<c.ess_max<<"\n#grid,"<<c.grid
       <<"\n#obs_reps,"<<c.obs_reps<<"\n#ess_reps,"<<c.ess_reps
       <<"\n#sampling_reps,"<<c.sampling_reps<<"\n#reimherr_ess_reps,1\n#coverage_ess_reps,1"<<"\n#mu_min,"<<c.mu_min<<"\n#mu_max,"<<c.mu_max
       <<"\n#tau0_squared,"<<c.tau2<<"\n#morita_variance,"<<c.morita_variance
       <<"\n#coverage_reps,"<<c.coverage_reps<<"\n#coverage_level,"<<c.coverage_level
       <<"\n#coverage_rule,gaussian_central\n#coverage_aggregation,select_then_average"
       <<"\n#true_mean,"<<c.true_mean<<"\n#true_sd,"<<c.true_sd
       <<"\n#data_seed,"<<c.data_seed<<"\n#sampling_seed,"<<c.sampling_seed<<'\n'
       <<csv_columns<<'\n';
    for(int g=0;g<c.grid;++g)for(int o=0;o<c.obs_reps;++o)for(int e=0;e<c.ess_reps;++e){
        out<<g<<','<<mu_at(c,g)<<','<<o<<','<<e;
        for(const auto& value:results[index_of(c,g,o,e)].best){out<<',';number(out,value.ess);}
        out<<'\n';
    }
    out.close();std::cout<<"Full replicate ESS CSV saved to "<<fs::absolute(path).string()<<'\n';
}
inline std::vector<std::string> csv_fields(const std::string& line){
    std::vector<std::string> fields;std::size_t start=0;
    while(true){const auto comma=line.find(',',start);fields.push_back(line.substr(start,comma-start));
        if(comma==std::string::npos)break;start=comma+1;}
    return fields;
}
inline std::vector<Result> load_csv(const fs::path& path,Config& c){
    std::ifstream in(path);if(!in)throw std::runtime_error("Cannot open saved ESS CSV: "+path.string());
    std::map<std::string,std::string> metadata;std::string line;bool header=false;
    auto getline_clean=[&](){
        if(!std::getline(in,line))return false;
        if(!line.empty()&&line.back()=='\r')line.pop_back();return true;
    };
    while(getline_clean()){
        if(line.empty())continue;
        if(line[0]!='#'){
            if(line!=csv_columns)throw std::runtime_error("Unexpected ESS CSV columns; regenerate legacy Lin results with coverage matching");
            header=true;break;
        }
        const auto comma=line.find(',');
        if(comma==std::string::npos||comma==1)throw std::runtime_error("Malformed ESS CSV metadata");
        if(!metadata.emplace(line.substr(1,comma-1),line.substr(comma+1)).second)
            throw std::runtime_error("Duplicate ESS CSV metadata key");
    }
    if(!header)throw std::runtime_error("Missing ESS CSV header");
    auto get=[&](const std::string& key)->const std::string&{
        const auto it=metadata.find(key);if(it==metadata.end())throw std::runtime_error("Missing ESS CSV metadata: "+key);
        return it->second;
    };
    const auto format=get("format");
    if(format!="Gaussian_comparison_ESS_v5")
        throw std::runtime_error("Legacy Gaussian CSV uses Lin; regenerate with coverage matching (v5)");
    c.rh_single=c.cp_single=c.mr_single=true;
    if(integer(get("coverage_ess_reps"))!=1 || integer(get("reimherr_ess_reps"))!=1)
        throw std::runtime_error("Coverage and Reimherr require one estimate per dataset/grid");
    if(get("coverage_rule")!="gaussian_central" || get("coverage_aggregation")!="select_then_average")
        throw std::runtime_error("Unsupported coverage definition or aggregation");
    c.sampling_reps=integer(get("sampling_reps"));
    c.coverage_reps=integer(get("coverage_reps"));c.coverage_level=real(get("coverage_level"));
    c.N=integer(get("N"));c.ess_max=integer(get("ess_max"));c.grid=integer(get("grid"));
    c.obs_reps=integer(get("obs_reps"));c.ess_reps=integer(get("ess_reps"));
    c.mu_min=real(get("mu_min"));c.mu_max=real(get("mu_max"));
    if(real(get("tau0_squared"))!=Config::tau2)throw std::runtime_error("CSV prior variance must equal 0.2");
    c.morita_variance=real(get("morita_variance"));c.true_mean=real(get("true_mean"));c.true_sd=real(get("true_sd"));
    c.data_seed=unsigned_number(get("data_seed"));c.sampling_seed=unsigned_number(get("sampling_seed"));
    validate_simulation(c);
    const auto expected=result_count(c);std::vector<Result> results(expected);std::size_t row=0;
    while(getline_clean()){
        if(line.empty())continue;
        if(row>=expected)throw std::runtime_error("ESS CSV has extra replicate rows");
        const auto f=csv_fields(line);if(f.size()!=8)throw std::runtime_error("ESS CSV row must have eight columns");
        const int g=int(row/(std::size_t(c.obs_reps)*c.ess_reps));
        const int o=int((row/c.ess_reps)%c.obs_reps),e=int(row%c.ess_reps);
        if(integer(f[0])!=g||integer(f[2])!=o||integer(f[3])!=e)
            throw std::runtime_error("ESS CSV indices missing, duplicated, or out of grid/obs/ess order at row "+std::to_string(row));
        const double mu=mu_at(c,g);
        if(std::abs(real(f[1])-mu)>1e-12*std::max(1.,std::abs(mu)))
            throw std::runtime_error("ESS CSV prior grid disagrees with metadata");
        for(int method=0;method<4;++method){
            const auto& field=f[4+method];const double value=field=="NA"?NA:real(field);
            if(std::isfinite(value)&&!(c.mr_single&&method==0)&&(value < -c.ess_max||value > c.ess_max))
                throw std::runtime_error("ESS CSV estimate exceeds saved search bounds");
            if(c.mr_single&&method==0&&((o==0&&e==0)!=std::isfinite(value)))
                throw std::runtime_error("Analytic Morita must be present only at obs_index=0, ess_index=0");
            if(c.rh_single&&method==1&&((e==0)!=std::isfinite(value)))
                throw std::runtime_error("Reimherr must be present only at ess_index=0");
            if(c.cp_single&&method==2&&((e==0)!=std::isfinite(value)))
                throw std::runtime_error("Coverage must be present only at ess_index=0");
            results[row].best[method].ess=value;
        }
        ++row;
    }
    if(in.bad())throw std::runtime_error("Error reading ESS CSV");
    if(row!=expected)throw std::runtime_error("Incomplete ESS CSV: expected "+std::to_string(expected)+" rows, found "+std::to_string(row));
    return results;
}

