#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>

// The NN tokenizer gives at most twelve integer word IDs per title.
// Padding and OOV markers do not carry evidence about the search intent.
extern "C" void consensus(
    int rows, int title_width, int query_width, int vocab,
    const int* groups, const int* title_id, const int* query_id,
    const int* titles, const int* queries, const float* pctr, const float* price,
    float* output) {
    struct Stats { int count=0, top=0, nprice=0; double pctr=0, price=0; };
    std::vector<Stats> word_stats(vocab);
    std::vector<int> order, touched;
    std::vector<float> adjusted_pctr, adjusted_price;
    std::vector<int> token_len;
    std::vector<std::array<int,12>> tokens;
    for (int first=0; first<rows; ) {
        int last=first+1;
        while (last<rows && groups[last]==groups[first]) ++last;
        int n=last-first;
        int top_size=std::max(1,(n+3)/4);
        order.resize(n); tokens.resize(n); token_len.assign(n,0);
        adjusted_pctr.resize(n); adjusted_price.resize(n); touched.clear();
        double sum=0, sum2=0;
        for (int j=0;j<n;++j) {
            order[j]=j;
            float p=std::isfinite(pctr[first+j])?pctr[first+j]:0;
            adjusted_pctr[j]=p;
            sum+=p; sum2+=p*p;
            adjusted_price[j]=std::isfinite(price[first+j]) && price[first+j]>=0?
                std::log1p(price[first+j]):NAN;
            const int* title=&titles[title_width*title_id[first+j]];
            int len=0;
            for (int k=0;k<title_width && title[k];++k) {
                int w=title[k];
                if(w>1 && std::find(tokens[j].begin(),tokens[j].begin()+len,w)==tokens[j].begin()+len)
                    tokens[j][len++]=w;
            }
            token_len[j]=len;
            std::sort(tokens[j].begin(),tokens[j].begin()+len);
        }
        double mean=sum/n;
        double scale=std::sqrt(std::max(1e-10,sum2/n-mean*mean));
        std::stable_sort(order.begin(),order.end(),[&](int a,int b){return adjusted_pctr[a]>adjusted_pctr[b];});
        int top_boundary=order[top_size-1];
        for (int rank=0;rank<n;++rank) {
            int j=order[rank];
            for(int k=0;k<token_len[j];++k) {
                auto w=tokens[j][k];
                auto &s=word_stats[w];
                if (!s.count) touched.push_back(w);
                ++s.count;
                s.top+=rank<top_size;
                s.pctr+=(adjusted_pctr[j]-mean)/scale;
                if(std::isfinite(adjusted_price[j])) {
                    ++s.nprice;
                    s.price+=adjusted_price[j];
                }
            }
        }
        for (int j=0;j<n;++j) {
            bool is_top=adjusted_pctr[j]>adjusted_pctr[top_boundary] ||
                (adjusted_pctr[j]==adjusted_pctr[top_boundary] && j<=top_boundary);
            int ktop=top_size-int(is_top);
            int best=n>1 && j==order[0]?order[1]:order[0];
            float *out=output+static_cast<size_t>(first+j)*12;
            const int* query=&queries[query_width*query_id[first+j]];
            double consensus=0, extra_consensus=0, top_consensus=0, weighted_pctr=0, coverage=0;
            double extra_max=0, price_sum=0,price_weight=0,price_gap_sum=0;
            int extra=0,intersect=0, shared=0;
            for(int t=0;t<token_len[j];++t) {
                int w=tokens[j][t];
                const auto& s=word_stats[w];
                int others=s.count-1;
                double frac=static_cast<double>(others)/std::max(n-1,1);
                consensus+=frac;
                if(std::find(query,query+query_width,w)==query+query_width) {
                    ++extra;
                    extra_consensus+=frac;
                    extra_max=std::max(extra_max,frac);
                }
                top_consensus+=static_cast<double>(s.top-is_top)/std::max(ktop,1);
                intersect+=std::binary_search(tokens[best].begin(),tokens[best].begin()+token_len[best],w);
                if (others) {
                    double p=(s.pctr-(adjusted_pctr[j]-mean)/scale)/(others+2.);
                    weighted_pctr+=p;
                    ++shared;
                    if (s.nprice>=2 && std::isfinite(adjusted_price[j])) {
                        double md=(s.price-adjusted_price[j])/(s.nprice-1);
                        // Common words carry weaker evidence of a shared product.
                        double weight=std::log1p(static_cast<double>(n)/s.count);
                        price_sum+=md*weight;
                        price_gap_sum+=std::abs(md-adjusted_price[j])*weight;
                        price_weight+=weight;
                    }
                }
            }
            int exact=0;
            for(int k=0;k<n;++k) if(k!=j && title_id[first+k]==title_id[first+j]) ++exact;
            int len=std::max(token_len[j],1);
            out[0]=consensus/len;
            out[1]=extra_consensus/std::max(extra,1);
            out[2]=extra_max;
            out[3]=top_consensus/len;
            out[4]=(top_consensus-consensus)/len;
            out[5]=weighted_pctr/std::max(shared,1);
            out[6]=static_cast<float>(shared)/len;
            out[7]=n>1?static_cast<float>(intersect)/std::max(1,token_len[j]+token_len[best]-intersect):0;
            out[8]=exact;
            out[9]=static_cast<float>(exact)/std::max(n-1,1);
            out[10]=price_weight?adjusted_price[j]-price_sum/price_weight:NAN;
            out[11]=price_weight?price_gap_sum/price_weight:NAN;
        }
        for (int w:touched) word_stats[w]=Stats{};
        first=last;
    }
}
