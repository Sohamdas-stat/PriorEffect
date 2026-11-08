/*
Four effective sample size comparisons for the Gaussian mixture in
Mixture_CP_compare.cpp. Build beside that file:
  c++ -O3 -std=c++17 -pthread mixture_gaussian_compare.cpp -o mixture_gaussian_compare

The model, priors, Metropolis-Hastings sampler, and PDF primitives are reused
from Mixture_CP_compare.cpp. The five PDF panels show four method heatmaps and
one line plot at fixed tau0^2. Signed ESS is m=N-n; positive means the target
prior adds information, and negative means prior-data conflict.
Retained posterior draws are configured separately with --moment-draws,
--jones-draws, --lin-draws, and --cp-draws. Each has its own default 10%
burn-in; --burn-in overrides all four. The baseline posterior pool is shared.

Moment-based: Reimherr-style matching of posterior squared-error risks about
the observed baseline posterior mean. Target and baseline risks use independent
bootstrap paths from X_N and are averaged over
--moment-reps paths. The reported m minimizes the absolute risk difference.
2-Wasserstein: Jones-style signed mOPESS. One posterior-predictive extension
from each observed posterior defines the positive and negative directions;
empirical W2 is the Euclidean distance between sorted posterior draws.
KL (Lin et al., 2007): directional KL from the observed baseline posterior q_b(.|X_N)
to the target posterior q_pi(.|Y^(N-m)) on a nested baseline posterior
predictive path (one posterior theta draw per complete path).
The one-dimensional posterior normalizing constants are computed by stable
deterministic integration; the expectation uses baseline posterior draws.
Coverage: Y is generated from the mixture likelihood at the observed baseline
posterior mean. The comparison uses the two-sided intersection of the baseline
and target HPD sets and loss1 from Mixture_CP_compare.cpp. HPD sets may be
disconnected.
The moment, KL, and coverage searches use n=1,...,2N-1; Jones compares
both predictive directions for n=N,...,2N-1. Exact ties choose the lower
middle m. All posterior comparisons are for the marginal distribution of
theta, the only unknown parameter in this example.
*/
#define main mixture_cp_compare_original_main
#include "Mixture_CP_compare.cpp"
#undef main

namespace methods {
constexpr int K=4;
constexpr std::array<const char*,K> names={
    "ESS (moment-based)","mOPESS (2-Wasserstein distance)",
    "ESS (KL divergence)","ESS (coverage prob)"};
struct Options {
    Config c; int moment_reps=5,shared_draws=-1;
    std::array<int,K> draws={1000,5000,3000,1000};
    std::array<int,K> draw_overrides={-1,-1,-1,-1};
    std::array<int,K> burn_overrides={-1,-1,-1,-1};
};
struct Result { double ess=NA,loss=NA; };
using Results=std::array<Result,K>;
using Surface4=std::array<std::vector<double>,K>;
struct TimedResults { Results values; std::array<double,K> seconds{}; };
std::string minutes(double seconds) {
    std::ostringstream out;
    out<<std::fixed<<std::setprecision(2)<<seconds/60.0<<" mins";
    return out.str();
}

Config method_config(const Options& opt,int method) {
    Config c=opt.c;c.draws=opt.draws[method];
    if(opt.burn_overrides[method]>=0)c.burn_in=opt.burn_overrides[method];
    else if(!c.burn_in_explicit)c.burn_in=c.draws/10+(c.draws%10!=0);
    return c;
}
std::vector<double> baseline_draws(const Baseline& B,int draws) {
    std::vector<double> result(draws);
    for(int i=0;i<draws;++i)
        result[i]=B.pool[size_t(i)*B.pool.size()/size_t(draws)];
    return result;
}
struct BaseHpd {std::vector<double> draws;std::vector<char> in;double level=NA;};
BaseHpd baseline_hpd(const Config& c,const Series& X,const Baseline& B) {
    BaseHpd h;h.draws=baseline_draws(B,c.draws);
    const Dens p{X.y.data(),X.a.data(),c.N,c.base_mu,1/(c.base_sd*c.base_sd)};
    std::vector<double> levels(c.draws);
    for(int i=0;i<c.draws;++i)levels[i]=logp(p,h.draws[i]);
    const size_t cut=std::min<size_t>(c.draws-1,size_t(std::floor(c.alpha*c.draws+1e-9)));
    std::nth_element(levels.begin(),levels.begin()+cut,levels.end());
    h.level=levels[cut];h.in.resize(c.draws);
    for(int i=0;i<c.draws;++i)h.in[i]=logp(p,h.draws[i])>=h.level;
    return h;
}

uint64_t seed(const Config& c,int o,int e,int i,int j,int section,int tag) {
    return mix(c.sampling_seed^mix(uint64_t(o+1))^mix(uint64_t(e+1)<<16)
        ^mix(uint64_t(i+1)<<32)^mix(uint64_t(j+1)<<40)
        ^mix(uint64_t(section+1)<<48)^mix(uint64_t(tag+1)));
}
std::vector<double> posterior(const Config& c,const Series& s,int n,
    double mu,double sd,const Baseline& B,std::mt19937_64& rng,double start=NA) {
    const Dens d{s.y.data(),s.a.data(),n,mu,1/(sd*sd)};
    const Prop pr{{{mu,sd},{B.mean,1.5*B.sd}},0.5,2/std::sqrt(d.nu+.5*n)};
    std::vector<double> out(c.draws);
    mh_chain(d,pr,c.burn_in,c.draws,c.thin,
             std::isfinite(start)?start:B.mean,rng,out.data());
    return out;
}
double mean_of(const std::vector<double>& x) {
    return std::accumulate(x.begin(),x.end(),0.0)/x.size();
}
double risk(const std::vector<double>& x,double ref) {
    double sum=0;for(double v:x){const double d=v-ref;sum+=d*d;}return sum/x.size();
}
Result select(const std::vector<double>& losses,int N) {
    double best=INF;std::vector<int> tied;
    for(size_t k=0;k<losses.size();++k) {
        if(!std::isfinite(losses[k]))continue;
        const int m=N-(int(k)+1);
        if(losses[k]<best){best=losses[k];tied.clear();tied.push_back(m);}
        else if(losses[k]==best)tied.push_back(m);
    }
    if(tied.empty())return {};
    std::sort(tied.begin(),tied.end());
    return {double(tied[(tied.size()-1)/2]),best};
}
double w2(std::vector<double> a,std::vector<double> b) {
    std::sort(a.begin(),a.end());std::sort(b.begin(),b.end());
    double d=0;for(size_t i=0;i<a.size();++i){const double z=a[i]-b[i];d+=z*z;}
    return std::sqrt(d/a.size());
}
std::vector<double> extend(const Series& x,int extra,double theta,std::mt19937_64& rng) {
    std::vector<double> y=x.y;std::normal_distribution<double> normal(0,1);
    std::bernoulli_distribution coin(.5);
    for(int i=0;i<extra;++i)y.push_back((coin(rng)?theta:0.)+normal(rng));
    return y;
}
std::vector<Series> build_cp_paths(const Config& c,const std::vector<Baseline>& base) {
    std::vector<Series> paths(size_t(c.obs_reps)*c.ess_reps);
    for(int o=0;o<c.obs_reps;++o)for(int e=0;e<c.ess_reps;++e){
        std::mt19937_64 rng(mix(c.sampling_seed^mix(uint64_t(o+1))
                                ^mix((uint64_t(e)+1)<<20)^mix(70)));
        std::normal_distribution<double> normal(0,1);
        std::bernoulli_distribution coin(.5);
        std::vector<double> y(2*c.N-1);
        for(double& v:y)v=(coin(rng)?base[o].mean:0.)+normal(rng);
        paths[size_t(o)*c.ess_reps+e]=make_series(y);
    }
    return paths;
}
// Integrate the unnormalised density over 24 prior standard deviations.
// The normal prior leaves less than 4e-33 mass outside this interval; the
// likelihood is bounded, so the omitted posterior mass is also negligible.
double log_normalizer(const Dens& d,double prior_sd) {
    constexpr int steps=4096;
    const double lo=d.mu-12*prior_sd,hi=d.mu+12*prior_sd;
    const double h=(hi-lo)/steps;
    std::vector<double> lp(steps+1);
    double top=-INF;
    for(int i=0;i<=steps;++i){
        lp[i]=logp(d,lo+i*h);top=std::max(top,lp[i]);
    }
    double sum=0;
    for(int i=0;i<=steps;++i)
        sum+=(i==0||i==steps?.5:1.)*std::exp(lp[i]-top);
    if(!(sum>0)||!std::isfinite(sum))throw std::runtime_error("Posterior normalization failed");
    return top+std::log(h*sum);
}
double lin_kl(const Dens& p,const Dens& q,const std::vector<double>& pd,
              double log_zp,double target_sd) {
    double average=0;
    for(double x:pd)average+=logp(p,x)-logp(q,x);
    return std::max(0.0,average/pd.size()+log_normalizer(q,target_sd)-log_zp);
}
std::pair<double,bool> coverage_loss(const Config& c,const Dens& p,const Dens& q,
    const std::vector<double>& pd,const std::vector<double>& qd,
    const std::vector<char>& pin,double pt) {
    const int L=c.draws;const double cap=1-c.alpha;
    std::vector<double> levels(L);
    for(int t=0;t<L;++t)levels[t]=logp(q,qd[t]);
    const size_t cut=std::min<size_t>(L-1,size_t(std::floor(c.alpha*L+1e-9)));
    std::nth_element(levels.begin(),levels.begin()+cut,levels.end());
    const double qt=levels[cut];int c1=0,c2=0;
    for(int t=0;t<L;++t){
        if(pin[t]&&logp(q,pd[t])>=qt)++c1;
        if(logp(q,qd[t])>=qt&&logp(p,qd[t])>=pt)++c2;
    }
    const double r1=std::min(cap,double(c1)/L),r2=std::min(cap,double(c2)/L);
    return {loss1(r1,r2,cap),r1>0||r2>0};
}
TimedResults calculate(const Options& opt,const Series& X,const Baseline& B,
    const Series& lin_path,const Series& cp_path,double log_zp,
    int o,int e,int i,int j,int section,double mu,double tau) {
    const Config& c=opt.c;const int N=c.N,L=2*N-1;
    const Dens p{X.y.data(),X.a.data(),N,c.base_mu,1/(c.base_sd*c.base_sd)};
    TimedResults output;

    auto started=Clock::now();
    const Config cm=method_config(opt,0);
    std::mt19937_64 moment_rng(seed(c,o,e,i,j,section,1));
    double target_risk=0;
    std::vector<double> moment(L,0);
    // Reimherr-style bootstrap risks. Each bootstrap path supplies all n.
    std::uniform_int_distribution<int> pick_x(0,N-1);
    for(int r=0;r<opt.moment_reps;++r){
        std::vector<double> y(L);
        for(double& v:y)v=X.y[pick_x(moment_rng)];
        Series boot=make_series(y);
        auto target_boot=posterior(cm,boot,N,mu,tau,B,moment_rng);
        target_risk+=risk(target_boot,B.mean)/opt.moment_reps;
        for(int n=1;n<=L;++n){
            auto bdraw=posterior(cm,boot,n,c.base_mu,c.base_sd,B,moment_rng);
            moment[n-1]+=risk(bdraw,B.mean)/opt.moment_reps;
        }
    }
    for(double& v:moment)v=std::abs(v-target_risk);
    output.values[0]=select(moment,N);
    output.seconds[0]=std::chrono::duration<double>(Clock::now()-started).count();

    started=Clock::now();
    const Config cj=method_config(opt,1);
    std::mt19937_64 jones_rng(seed(c,o,e,i,j,section,4));
    auto target_obs=posterior(cj,X,N,mu,tau,B,jones_rng);
    auto pdraw_jones=baseline_draws(B,cj.draws);
    std::uniform_int_distribution<int> pick(0,cj.draws-1);
    Series plus=make_series(extend(X,N-1,target_obs[pick(jones_rng)],jones_rng));
    Series minus=make_series(extend(X,N-1,pdraw_jones[pick(jones_rng)],jones_rng));
    const double d0=w2(target_obs,pdraw_jones);
    Result jones{0,d0};
    for(int n=N+1;n<=L;++n){
        auto bplus=posterior(cj,plus,n,c.base_mu,c.base_sd,B,jones_rng);
        auto qminus=posterior(cj,minus,n,mu,tau,B,jones_rng);
        const double dp=w2(target_obs,bplus),dm=w2(pdraw_jones,qminus);
        // Positive m: augment the baseline; negative m: augment the target.
        const int mp=n-N,mn=N-n;
        if(dp<jones.loss || (dp==jones.loss&&mp<jones.ess))jones={double(mp),dp};
        if(dm<jones.loss || (dm==jones.loss&&mn<jones.ess))jones={double(mn),dm};
    }
    output.values[1]=jones;
    output.seconds[1]=std::chrono::duration<double>(Clock::now()-started).count();

    started=Clock::now();
    const Config cl=method_config(opt,2);
    const auto pdraw_lin=baseline_draws(B,cl.draws);
    std::vector<double> kl(L,NA);
    for(int n=1;n<=L;++n){
        const Dens q{lin_path.y.data(),lin_path.a.data(),n,mu,1/(tau*tau)};
        kl[n-1]=lin_kl(p,q,pdraw_lin,log_zp,tau);
    }
    output.values[2]=select(kl,N);
    output.seconds[2]=std::chrono::duration<double>(Clock::now()-started).count();

    started=Clock::now();
    const Config cc=method_config(opt,3);
    std::mt19937_64 cp_rng(seed(c,o,e,i,j,section,3));
    const auto cp_base=baseline_hpd(cc,X,B);
    std::vector<double> cp(L,NA);bool any_overlap=false;
    for(int n=1;n<=L;++n){
        const Dens q_cp{cp_path.y.data(),cp_path.a.data(),n,mu,1/(tau*tau)};
        auto qdraw=posterior(cc,cp_path,n,mu,tau,B,cp_rng);
        const auto coverage=coverage_loss(cc,p,q_cp,cp_base.draws,qdraw,
                                          cp_base.in,cp_base.level);
        cp[n-1]=coverage.first;any_overlap|=coverage.second;
    }
    output.values[3]=any_overlap?select(cp,N):Result{};
    output.seconds[3]=std::chrono::duration<double>(Clock::now()-started).count();
    return output;
}

Surface4 run_grid(const Options& opt,const std::vector<Series>& X,
    const std::vector<Baseline>& B,const PathSet& paths,
    const std::vector<Series>& cp_paths,
    const std::vector<double>& mus,const std::vector<double>& taus,int section,
    std::ostream& timing) {
    const Config& c=opt.c;Surface4 out;
    for(auto& v:out)v.assign(mus.size()*taus.size(),NA);
    const auto section_start=Clock::now();
    std::vector<double> baseline_log_z(c.obs_reps);
    for(int o=0;o<c.obs_reps;++o){
        const Dens p{X[o].y.data(),X[o].a.data(),c.N,c.base_mu,1/(c.base_sd*c.base_sd)};
        baseline_log_z[o]=log_normalizer(p,c.base_sd);
    }
    const int cells=int(mus.size()*taus.size());
    std::atomic<int> next{0},done{0};std::atomic<bool> failed{false};
    std::mutex mutex;std::exception_ptr error;
    std::array<double,K> method_seconds{};
    method_seconds[2]=std::chrono::duration<double>(Clock::now()-section_start).count();
    auto worker=[&](){try{
        std::array<double,K> local_seconds{};
        while(!failed){
        const int cell=next.fetch_add(1);if(cell>=cells)break;
        const int i=cell/int(taus.size()),j=cell%int(taus.size());
        std::array<double,K> sum{};std::array<int,K> count{};
        for(int o=0;o<c.obs_reps;++o)for(int e=0;e<c.ess_reps;++e){
            const size_t id=size_t(o)*c.ess_reps+e;
            const auto R=calculate(opt,X[o],B[o],paths[PREDICTIVE][id],cp_paths[id],
                                   baseline_log_z[o],o,e,i,j,section,mus[i],taus[j]);
            for(int k=0;k<K;++k){
                local_seconds[k]+=R.seconds[k];
                if(std::isfinite(R.values[k].ess)){sum[k]+=R.values[k].ess;++count[k];}
            }
        }
        for(int k=0;k<K;++k)out[k][cell]=count[k]?sum[k]/count[k]:NA;
        const int finished=++done;
        if(finished==cells || finished%std::max(1,cells/c.progress_messages)==0){
            std::lock_guard<std::mutex> lock(mutex);
            std::cout<<"  "<<finished<<"/"<<cells<<" cells complete\n"<<std::flush;
        }
        }
        std::lock_guard<std::mutex> lock(mutex);
        for(int k=0;k<K;++k)method_seconds[k]+=local_seconds[k];
    }catch(...){std::lock_guard<std::mutex> lock(mutex);if(!error)error=std::current_exception();failed=true;}};
    const unsigned workers=worker_count(c,cells);
    std::cout<<"Section "<<section+1<<": "<<mus.size()<<" x "<<taus.size()
             <<" grid, "<<workers<<" workers\n"<<std::flush;
    std::vector<std::thread> threads;for(unsigned t=0;t<workers;++t)threads.emplace_back(worker);
    for(auto& t:threads)t.join();if(error)std::rethrow_exception(error);
    const double wall_seconds=std::chrono::duration<double>(Clock::now()-section_start).count();
    std::cout<<"  Wall time: "<<minutes(wall_seconds)<<'\n';
    timing<<(section==0?"heatmap":"line")<<" wall_time="<<minutes(wall_seconds)<<'\n';
    for(int k=0;k<K;++k){
        const Config mc=method_config(opt,k);
        std::cout<<"  "<<names[k]<<": "<<opt.draws[k]<<" draws, "
                 <<minutes(method_seconds[k])<<" accumulated worker time\n";
        timing<<"  "<<names[k]<<" draws="<<mc.draws<<" burn_in="<<mc.burn_in
              <<" worker_time="<<minutes(method_seconds[k])<<'\n';
    }
    return out;
}

void write_csv(const Options& opt,const Surface4& heat,const Surface4& line){
    const Config& c=opt.c;fs::create_directories(c.output_dir);
    std::ofstream out(c.output_dir/"mixture_gaussian_compare.csv");
    if(!out)throw std::runtime_error("Cannot create mixture_gaussian_compare.csv");
    out<<"panel,method,pseudo_data,mu0,tau0,ess\n"<<std::setprecision(12);
    for(int kind=0;kind<2;++kind){
        const int nm=kind?c.line_grid:c.grid,nt=kind?1:c.grid;
        for(int k=0;k<K;++k)for(int i=0;i<nm;++i)for(int j=0;j<nt;++j){
            const double mu=lin(c.mu_min,c.mu_max,i,nm);
            const double tau=kind?std::sqrt(c.line_tau2):lin(c.tau_min,c.tau_max,j,nt);
            const double v=(kind?line:heat)[k][size_t(i)*nt+j];
            constexpr std::array<const char*,K> pseudo={
                "resampling","two-sided posterior predictive",
                "baseline posterior predictive","posterior-mean likelihood"};
            out<<(kind?"line":"heatmap")<<','<<names[k]<<','<<pseudo[k]
               <<','<<mu<<','<<tau<<',';
            if(std::isfinite(v))out<<v;else out<<"NA";out<<'\n';
        }
    }
}

void plot(const Options& opt,const Surface4& heat,const Surface4& line){
    const Config& c=opt.c;const int ng=c.grid,nl=c.line_grid;
    const double left=92,pw=255,ph=225,gap=48,linegap=90,top=68;
    const double xline=left+4*pw+3*gap+linegap,W=xline+pw+45,H=top+ph+145;
    double hlo=INF,hhi=-INF,ylo=INF,yhi=-INF;
    for(const auto& v:heat)for(double x:v)if(std::isfinite(x)){hlo=std::min(hlo,x);hhi=std::max(hhi,x);}
    for(const auto& v:line)for(double x:v)if(std::isfinite(x)){ylo=std::min(ylo,x);yhi=std::max(yhi,x);}
    if(!(hhi>hlo)){hlo=std::isfinite(hlo)?hlo-1:0;hhi=hlo+2;}
    if(!(yhi>ylo)){ylo=std::isfinite(ylo)?ylo-1:0;yhi=ylo+2;}
    const double pad=std::max(.5,.06*(yhi-ylo));ylo-=pad;yhi+=pad;
    PdfCanvas pdf;pdf.begin(W,H);pdf.rect(0,0,W,H,"white");
    const auto xticks=nice_ticks(c.mu_min,c.mu_max,4),tauticks=nice_ticks(c.tau_min,c.tau_max,4);
    const std::array<std::string,K> colors={"#d62728","#1f77b4","#2ca02c","#9467bd"};
    for(int k=0;k<K;++k){
        const double x0=left+k*(pw+gap);
        auto X=[&](double v){return x0+pw*(v-c.mu_min)/(c.mu_max-c.mu_min);};
        auto Y=[&](double v){return top+ph*(c.tau_max-v)/(c.tau_max-c.tau_min);};
        pdf.text(x0+pw/2,top-22,names[k],13);
        const double cw=pw/(ng-1),ch=ph/(ng-1);
        pdf.clip(x0,top,pw,ph);
        for(int i=0;i<ng;++i)for(int j=0;j<ng;++j){
            const double v=heat[k][size_t(i)*ng+j];
            pdf.rect(X(lin(c.mu_min,c.mu_max,i,ng))-cw/2-.3,
                     Y(lin(c.tau_min,c.tau_max,j,ng))-ch/2-.3,cw+.6,ch+.6,
                     std::isfinite(v)?viridis((v-hlo)/(hhi-hlo)):"#d9d9d9");
        }
        pdf.unclip();
        pdf.line(x0,top,x0+pw,top,"#374151");pdf.line(x0,top+ph,x0+pw,top+ph,"#374151");
        pdf.line(x0,top,x0,top+ph,"#374151");pdf.line(x0+pw,top,x0+pw,top+ph,"#374151");
        for(double v:xticks){pdf.line(X(v),top+ph,X(v),top+ph+4,"#444444");pdf.text(X(v),top+ph+17,tick_label(v),11);}
        if(k==0)for(double v:tauticks){pdf.line(x0-4,Y(v),x0,Y(v),"#444444");pdf.text(x0-8,Y(v)+4,tick_label(v),11,"end");}
        pdf.text(x0+pw/2,top+ph+40,"Prior mean μ₀",13);
    }
    pdf.text(37,top+ph/2,"τ₀",13,"middle",true);
    auto LX=[&](double v){return xline+pw*(v-c.mu_min)/(c.mu_max-c.mu_min);};
    auto LY=[&](double v){return top+ph*(yhi-v)/(yhi-ylo);};
    pdf.text(xline+pw/2,top-22,"ESS at τ₀² = "+tick_label(c.line_tau2),13);
    pdf.clip(xline,top,pw,ph);
    if(c.true_theta>=c.mu_min&&c.true_theta<=c.mu_max)
        pdf.line(LX(c.true_theta),top,LX(c.true_theta),top+ph,"black",1,"5,4");
    for(int k=0;k<K;++k){
        std::vector<std::pair<double,double>> segment;
        auto flush=[&](){pdf.polyline(segment,colors[k],2.2);segment.clear();};
        for(int i=0;i<nl;++i){const double v=line[k][i];
            if(std::isfinite(v))segment.push_back({LX(lin(c.mu_min,c.mu_max,i,nl)),LY(v)});
            else flush();}
        flush();
    }
    pdf.unclip();
    pdf.line(xline,top,xline+pw,top,"#374151");pdf.line(xline,top+ph,xline+pw,top+ph,"#374151");
    pdf.line(xline,top,xline,top+ph,"#374151");pdf.line(xline+pw,top,xline+pw,top+ph,"#374151");
    for(double v:xticks){pdf.line(LX(v),top+ph,LX(v),top+ph+4,"#444444");pdf.text(LX(v),top+ph+17,tick_label(v),11);}
    for(double v:nice_ticks(ylo,yhi,6,true)){pdf.line(xline-4,LY(v),xline,LY(v),"#444444");pdf.text(xline-8,LY(v)+4,tick_label(v),11,"end");}
    pdf.text(xline+pw/2,top+ph+40,"Prior mean μ₀",13);
    pdf.text(xline-47,top+ph/2,"Estimated ESS",13,"middle",true);
    const double barx=left,bary=top+ph+67,barw=4*pw+3*gap;
    for(int z=0;z<240;++z)pdf.rect(barx+barw*z/240-.2,bary,barw/240+.4,14,viridis((z+.5)/240));
    for(double v:nice_ticks(hlo,hhi,8,true)){const double x=barx+barw*(v-hlo)/(hhi-hlo);
        pdf.line(x,bary+14,x,bary+18,"#444444");pdf.text(x,bary+32,tick_label(v),11);}
    pdf.text(barx+barw/2,bary+51,"Estimated ESS (heatmaps)",13);
    for(int k=0;k<K;++k){const double y=bary-5+k*20;
        pdf.line(xline,y,xline+24,y,colors[k],2.2);pdf.text(xline+32,y+4,names[k],10,"start");}
    fs::create_directories(c.output_dir);
    pdf.save(c.output_dir/"mixture_gaussian_compare.pdf");
}

Options parse(int argc,char** argv){
    Options out;Config& c=out.c;
    for(int i=1;i<argc;++i){
        std::string key=argv[i];if(key=="--help"||key=="-h"){
            std::cout<<"mixture_gaussian_compare: four ESS methods for a Gaussian mixture\n"
                <<"Options: --N --obs-reps --ess-reps --moment-reps (--sim-reps alias) --grid --line-grid\n"
                <<" --moment-draws 1000 --jones-draws 5000 --lin-draws 3000 --cp-draws 1000\n"
                <<" --draws (set all four) --burn-in (set all four) --thin\n"
                <<" --moment-burn-in --jones-burn-in --lin-burn-in --cp-burn-in\n"
                <<" --base-draws --base-burn --n-jobs\n"
                <<" --mu-min --mu-max --tau-min --tau-max --line-tau2\n"
                <<" --true-theta --base-mu --base-sd --alpha\n"
                <<" --data-seed --sampling-seed --output-dir --progress-messages\n";std::exit(0);}
        if(key.rfind("--",0)!=0)throw std::runtime_error("Expected --option: "+key);
        key=key.substr(2);std::replace(key.begin(),key.end(),'-','_');
        std::transform(key.begin(),key.end(),key.begin(),::tolower);
        if(i+1>=argc)throw std::runtime_error("Missing value for --"+key);
        const std::string v=argv[++i];
        if(key=="n")c.N=integer(v);else if(key=="obs_reps")c.obs_reps=integer(v);
        else if(key=="ess_reps")c.ess_reps=integer(v);
        else if(key=="moment_reps"||key=="sim_reps")out.moment_reps=integer(v);
        else if(key=="grid")c.grid=integer(v);else if(key=="line_grid")c.line_grid=integer(v);
        else if(key=="draws")out.shared_draws=integer(v);
        else if(key=="moment_draws")out.draw_overrides[0]=integer(v);
        else if(key=="jones_draws")out.draw_overrides[1]=integer(v);
        else if(key=="lin_draws")out.draw_overrides[2]=integer(v);
        else if(key=="cp_draws")out.draw_overrides[3]=integer(v);
        else if(key=="burn_in"){c.burn_in=integer(v);c.burn_in_explicit=true;}
        else if(key=="moment_burn_in")out.burn_overrides[0]=integer(v);
        else if(key=="jones_burn_in")out.burn_overrides[1]=integer(v);
        else if(key=="lin_burn_in")out.burn_overrides[2]=integer(v);
        else if(key=="cp_burn_in")out.burn_overrides[3]=integer(v);
        else if(key=="thin")c.thin=integer(v);else if(key=="base_draws")c.base_draws=integer(v);
        else if(key=="base_burn"){c.base_burn=integer(v);c.base_burn_explicit=true;}
        else if(key=="n_jobs")c.n_jobs=integer(v);else if(key=="progress_messages")c.progress_messages=integer(v);
        else if(key=="mu_min")c.mu_min=real(v);else if(key=="mu_max")c.mu_max=real(v);
        else if(key=="tau_min")c.tau_min=real(v);else if(key=="tau_max")c.tau_max=real(v);
        else if(key=="line_tau2")c.line_tau2=real(v);else if(key=="true_theta")c.true_theta=real(v);
        else if(key=="base_mu")c.base_mu=real(v);else if(key=="base_sd")c.base_sd=real(v);
        else if(key=="alpha")c.alpha=real(v);else if(key=="data_seed")c.data_seed=std::stoull(v);
        else if(key=="sampling_seed")c.sampling_seed=std::stoull(v);
        else if(key=="output_dir")c.output_dir=v;
        else throw std::runtime_error("Unknown option: --"+key);
    }
    if(out.shared_draws>=0)out.draws.fill(out.shared_draws);
    for(int k=0;k<K;++k){
        if(out.draw_overrides[k]>=0)out.draws[k]=out.draw_overrides[k];
        if(out.draws[k]<100)throw std::runtime_error("Each method needs at least 100 draws");
        if(out.burn_overrides[k]<-1)throw std::runtime_error("Method burn-in must be nonnegative");
    }
    c.draws=*std::max_element(out.draws.begin(),out.draws.end());
    validate(c);if(out.moment_reps<1)throw std::runtime_error("moment_reps must be positive");
    return out;
}
int run(int argc,char** argv){
    const Options opt=parse(argc,argv);const Config& c=opt.c;
    fs::create_directories(c.output_dir);
    std::ofstream timing(c.output_dir/"mixture_gaussian_compare.log");
    if(!timing)throw std::runtime_error("Cannot create mixture_gaussian_compare.log");
    std::cout<<"Method draws and burn-in iterations:\n";
    for(int k=0;k<K;++k){
        const Config mc=method_config(opt,k);
        std::cout<<"  "<<names[k]<<": "<<mc.draws<<" draws, "<<mc.burn_in<<" burn-in\n";
    }
    const auto baseline_start=Clock::now();
    const auto data=observations(c);
    std::vector<Baseline> base;for(int o=0;o<c.obs_reps;++o)base.push_back(make_baseline(c,data[o],o));
    const PathSet paths=build_paths(c,data,base);
    const auto cp_paths=build_cp_paths(c,base);
    const double preparation_seconds=std::chrono::duration<double>(Clock::now()-baseline_start).count();
    std::cout<<"Shared baseline posterior and pseudo-data preparation: "
             <<minutes(preparation_seconds)<<'\n';
    timing<<"shared baseline_draws="<<c.base_draws<<" burn_in="<<c.base_burn
          <<" preparation_time="<<minutes(preparation_seconds)<<'\n';
    std::vector<double> mus(c.grid),taus(c.grid),line_mus(c.line_grid);
    for(int i=0;i<c.grid;++i){mus[i]=lin(c.mu_min,c.mu_max,i,c.grid);taus[i]=lin(c.tau_min,c.tau_max,i,c.grid);}
    for(int i=0;i<c.line_grid;++i)line_mus[i]=lin(c.mu_min,c.mu_max,i,c.line_grid);
    const auto heat=run_grid(opt,data,base,paths,cp_paths,mus,taus,0,timing);
    const auto line=run_grid(opt,data,base,paths,cp_paths,line_mus,{std::sqrt(c.line_tau2)},1,timing);
    write_csv(opt,heat,line);plot(opt,heat,line);
    std::cout<<"Saved mixture_gaussian_compare.pdf, .csv, and .log in "
             <<fs::absolute(c.output_dir)<<'\n';
    return 0;
}
} // namespace methods

int main(int argc,char** argv){try{return methods::run(argc,argv);}
    catch(const std::exception& e){std::cerr<<"Error: "<<e.what()<<'\n';return 1;}}
