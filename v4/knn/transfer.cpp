#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

// Candidate descriptor columns: word bitset precomputed separately; log price,
// within-query log price, age percentile, pCTR percentile, user budget delta, seen.
static inline int pop(uint64_t a) { return __builtin_popcountll(a); }
extern "C" void transfer(int groups,int K,const int* ts,const int* ds,
        const int* neighbors,const float* similarities,const int* source_title,
        const int* dest_title,const uint64_t* title_bits,const uint64_t* query_bits,
        const int* source_query,const int* dest_query,const float* x,const float* z,
        const float* gain,const float* expected,float* out,float* effective) {
    // Look up exp(-distance) on a bounded fine grid.
    std::array<float,4097> kernel;
    for(int k=0;k<=4096;++k)kernel[k]=std::exp(-k/256.);
    auto smooth=[&kernel](float delta){return kernel[std::max(0,std::min(4096,static_cast<int>(delta*256.f)))];};
    for(int h=0;h<groups;++h) {
        const int l=ds[h],r=ds[h+1],n=r-l;
        std::vector<float> obs(n),exp(n),weight(n);
        std::vector<std::array<uint64_t,4>> targetbits(n);
        std::vector<float> counts(n),extra(n);
        const uint64_t* tq=query_bits+2LL*dest_query[h];
        for (int i=0;i<n;++i) {
            const uint64_t* t=title_bits+2LL*dest_title[l+i];auto& u=targetbits[i];
            u={t[0],t[1],t[0]&~tq[0],t[1]&~tq[1]};
            counts[i]=pop(u[0])+pop(u[1]);extra[i]=pop(u[2])+pop(u[3]);
        }
        double sumw=0,sumw2=0,evidence=0; int total_neighbors=0;
        for(int k=0;k<K;++k) {
            int m=neighbors[h*K+k];if(m<0)continue;
            const float sim=similarities[h*K+k];
            // Exact or near-exact lexical matches carry more evidence.
            const float qw=sim*sim*sim*sim;
            if(qw<=0)continue;
            int start=ts[m],end=ts[m+1];const uint64_t* sq=query_bits+2LL*source_query[m];
            sumw+=qw;sumw2+=qw*qw;++total_neighbors;
            for(int j=start;j<end;++j) {
                if(gain[j]==0 && expected[j]==0)continue;
                const uint64_t* t=title_bits+2LL*source_title[j];
                uint64_t e0=t[0]&~sq[0],e1=t[1]&~sq[1];
                int full_size=pop(t[0])+pop(t[1]), ext_size=pop(e0)+pop(e1);
                const float* desc=x+6LL*j;
                double total=0;
                for(int i=0;i<n;++i){
                    const float* tar=z+6LL*(l+i);auto& u=targetbits[i];
                    int shared=pop(t[0]&u[0])+pop(t[1]&u[1]);
                    int match=pop(e0&u[2])+pop(e1&u[3]);
                    float lexical=2.f*shared/(full_size+counts[i]+.5f);
                    float attribute=2.f*match/(ext_size+extra[i]+.5f);
                    float distance=4.8f*(1.f-lexical)+1.4f*(1.f-attribute);
                    distance+=.65f*std::min(2.5f,std::fabs(desc[0]-tar[0]));
                    distance+=.55f*std::min(2.5f,std::fabs(desc[1]-tar[1]));
                    distance+=1.0f*std::fabs(desc[2]-tar[2]);
                    distance+=1.0f*std::fabs(desc[3]-tar[3]);
                    if(std::isfinite(desc[4]) && std::isfinite(tar[4]))
                         distance+=.35f*std::min(2.5f,std::fabs(desc[4]-tar[4]));
                    distance+=1.4f*std::fabs(desc[5]-tar[5]);
                    weight[i]=smooth(distance);total+=weight[i];
                }
                float o=qw*gain[j]/std::max(1e-12,total), e=qw*expected[j]/std::max(1e-12,total);
                for(int i=0;i<n;++i){obs[i]+=o*weight[i];exp[i]+=e*weight[i];}
                evidence+=qw*gain[j];
            }
        }
        for(int i=0;i<n;++i){
            // Four unit-weight reference queries regularize sparse matches.
            float prior=4.f/std::max(1,n);
            out[2LL*(l+i)]=std::log((obs[i]+prior)/(exp[i]+prior));
            out[2LL*(l+i)+1]=std::log((obs[i]+prior)/(evidence/std::max(1,n)+prior));
        }
        effective[3LL*h]=sumw;effective[3LL*h+1]=sumw2 ? sumw*sumw/sumw2 : 0.;
        effective[3LL*h+2]=total_neighbors?similarities[h*K]:0;
    }
}
