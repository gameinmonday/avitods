#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

struct WordMembers { std::vector<int> members; };
struct Candidate {
    double pctr, price, budget, age, z_age, z_price, z_pctr, z_budget, hours, views, count, logcat_hour;
};
static double nonnegative(double x) { return std::isfinite(x) && x>0? x : 0.; }
static double average(double sum,double weight) {return weight>0 ? sum/weight : NAN;}

extern "C" void build_context(int rows, int width, int tw, int qw, int vocab, int out_cols,
                              const int* group, const int* ti, const int* qi, const int* titles, const int* queries,
                              const int* cols, const float* X, float* output) {
    std::vector<WordMembers> index(vocab);
    for (int first=0;first<rows;) {
        int end=first+1;
        while(end<rows && group[end]==group[first]) ++end;
        int n=end-first;
        std::vector<Candidate> a(n);
        std::vector<int> touched;
        std::vector<double> total_weight(n), shared(static_cast<size_t>(n)*n,0);
        std::vector<double> hist_budget_dist;
        double price_pctr=0,age_pctr=0,age_price=0;
        int measured_pairs=0;
        for(int i=0;i<n;++i) {
            const float* x=X+static_cast<size_t>(first+i)*width;
            auto& c=a[i];
            c.pctr=x[cols[0]];
            c.price=std::isfinite(x[cols[1]]) ? std::log1p(nonnegative(x[cols[1]])) : NAN;
            c.budget=x[cols[2]];
            c.age=std::isfinite(x[cols[3]]) ? std::log1p(nonnegative(x[cols[3]])) : NAN;
            c.z_age=x[cols[4]]; c.z_price=x[cols[5]]; c.z_pctr=x[cols[6]];
            c.z_budget=std::abs(c.budget);
            c.hours=x[cols[7]]; c.views=nonnegative(x[cols[8]]);
            c.count=nonnegative(x[cols[9]]); c.logcat_hour=x[cols[10]];
            if(std::isfinite(c.z_budget)) hist_budget_dist.push_back(c.z_budget);
            if(std::isfinite(c.z_pctr)&&std::isfinite(c.z_age)&&std::isfinite(c.z_price)) {
                price_pctr+=c.z_price*c.z_pctr; age_pctr+=c.z_age*c.z_pctr; age_price+=c.z_age*c.z_price;
                ++measured_pairs;
            }
            const int* t=titles+static_cast<size_t>(ti[first+i])*tw;
            for(int j=0;j<tw && t[j];++j) {
                int word=t[j];
                if(word<2)continue;
                auto& members=index[word].members;
                if(members.empty())touched.push_back(word);
                if(members.empty()|| members.back()!=i)members.push_back(i);
            }
        }
        // A ridge fit within each query separates price and freshness effects
        // in the original retrieval score from other aspects of its ranking.
        double denom=measured_pairs+6.;
        price_pctr/=denom;age_pctr/=denom;age_price/=denom;
        double b_price=(price_pctr-age_price*age_pctr)/std::max(.05,1-age_price*age_price);
        double b_age=(age_pctr-age_price*price_pctr)/std::max(.05,1-age_price*age_price);
        std::sort(hist_budget_dist.begin(),hist_budget_dist.end());
        const int* query=queries+static_cast<size_t>(qi[first])*qw;
        for(int w:touched) {
            auto& v=index[w].members;
            double wt=1+std::log((1.+n)/(v.size()+1.));
            if(std::find(query,query+qw,w)!=query+qw) wt*=.55;
            for(auto i:v) {
                total_weight[i]+=wt;
                for(auto j:v) if(i!=j)shared[static_cast<size_t>(i)*n+j]+=wt;
            }
            v.clear();
        }
        for(int i=0;i<n;++i) {
            auto& c=a[i];
            float* out=output+static_cast<size_t>(first+i)*out_cols;
            double best=0, sw=0, sim_price=0, sim_price_w=0, sim_p=0, lower=0, crowded=0, dominates=0;
            double seen_sw=0, seen_sim=0, seen_recent_sim=0, seen_price=0, seen_price_w=0, seen_min_price_dist=INFINITY;
            double seen_same_logcat=0, same_logcat=0, pctr_max_in_budget=-INFINITY;
            for(int j=0;j<n;++j) if(i!=j) {
                auto& t=a[j];
                double common=shared[static_cast<size_t>(i)*n+j];
                double sim=common ? common/(total_weight[i]+total_weight[j]-common) : 0.;
                bool same=std::isfinite(c.logcat_hour) && t.logcat_hour==c.logcat_hour && c.count==t.count;
                same_logcat+=same;
                if(std::isfinite(c.budget) && std::isfinite(t.budget) && t.z_budget<=c.z_budget) {
                    pctr_max_in_budget=std::max(pctr_max_in_budget,t.z_pctr);
                }
                best=std::max(best,sim);
                if(sim>0) {
                    double w=sim*sim*sim;
                    sw+=w; sim_p+=w*t.z_pctr;
                    crowded+=sim>.35;
                    if(std::isfinite(t.price)) {
                        sim_price+=w*t.price;sim_price_w+=w;
                        lower+=w*(t.price<c.price);
                        if(t.price<=c.price && t.z_pctr>=c.z_pctr)dominates=std::max(dominates,sim);
                    }
                }
                if(t.views>0) {
                    double rec=(1+std::log1p(t.views))/(1+nonnegative(t.hours)/48.);
                    seen_sw+=rec; seen_sim=std::max(seen_sim,sim); seen_recent_sim+=rec*sim;
                    if(same) seen_same_logcat+=rec;
                    if(std::isfinite(t.price)) {
                        seen_price+=rec*t.price;seen_price_w+=rec;
                        if(std::isfinite(c.price))seen_min_price_dist=std::min(seen_min_price_dist,std::abs(t.price-c.price));
                    }
                }
            }
            out[0]=best; out[1]=std::log1p(crowded); out[2]=std::log1p(sw);
            out[3]=average(sim_p,sw);
            out[4]=c.z_pctr - average(sim_p,sw);
            out[5]=c.price - average(sim_price,sim_price_w);
            out[6]=average(lower,sim_price_w);
            out[7]=dominates;
            out[8]=seen_sw?seen_sim:NAN;
            out[9]=average(seen_recent_sim,seen_sw);
            out[10]=c.price-average(seen_price,seen_price_w);
            out[11]=std::isfinite(seen_min_price_dist)?seen_min_price_dist:NAN;
            out[12]=average(seen_same_logcat,seen_sw);
            out[13]=std::isfinite(c.logcat_hour) ? same_logcat/std::max(1,n-1):NAN;
            out[14]=std::isfinite(c.z_budget) ? static_cast<double>(std::lower_bound(hist_budget_dist.begin(),hist_budget_dist.end(),c.z_budget)-hist_budget_dist.begin())/hist_budget_dist.size():NAN;
            out[15]=std::isfinite(pctr_max_in_budget)?c.z_pctr-pctr_max_in_budget:NAN;
            out[16]=b_price; out[17]=b_age;
            out[18]=c.z_pctr-b_price*c.z_price-b_age*c.z_age;
            out[19]=seen_sw && seen_sim>0?seen_sim/(.1+best):NAN;
        }
        first=end;
    }
}
