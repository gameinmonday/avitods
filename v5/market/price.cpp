#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

// Signed feature hashing separates lexical/context namespaces in a bounded table.
static inline uint64_t mix(uint64_t a) {
    a^=a>>30;a*=0xbf58476d1ce4e5b9ULL;a^=a>>27;a*=0x94d049bb133111ebULL;return a^(a>>31);
}
static constexpr int HSIZE=1<<20;
struct Features {
    std::array<int,256> id; std::array<float,256> value; int n=0;
    void add(int tag,int a,int b,float amp) {
        uint64_t h=mix((uint64_t(a+1)*0x9E3779B185EBCA87ULL)^(uint64_t(b+1)*0xC2B2AE3D27D4EB4FULL)^(uint64_t(tag)*0x2545F4914F6CDD1DULL));
        id[n]=h&(HSIZE-1); value[n++]=(h>>63)?-amp:amp;
    }
};
static inline void encode(int row,const int* ti,const int* qi,const int* titles,const int* queries,
        int tw,int qw,const int* cat,const int* loc, Features& f) {
    const int* ts=titles+size_t(ti[row])*tw; const int* qs=queries+size_t(qi[row])*qw;
    int nt=0,nq=0;while(nt<tw && ts[nt])++nt;while(nq<qw && qs[nq])++nq;
    float ut=1/std::sqrt(std::max(1,nt)),uq=1/std::sqrt(std::max(1,nq));
    f.n=0;int c=cat[row],l=loc[row];
    f.add(1,0,0,1.);f.add(2,c,0,1.);f.add(3,l,0,.24);f.add(4,c,l,.35);
    f.add(5,ti[row],0,.55);f.add(6,qi[row],0,.42);
    f.add(7,nt,c,.25);
    for(int i=0;i<nt;++i){
        int w=ts[i];if(w<2)continue;
        f.add(11,w,0,ut*1.6f);f.add(12,w,c,ut*1.3f);
        if(i<2)f.add(13+i,w,c,.65f);
        if(i && ts[i-1]>1)f.add(15,ts[i-1],w,ut*1.1f);
        if(i>1 && ts[i-2]>1)f.add(16,ts[i-2],w,.72f*ut);
        if(i>1 && ts[0]>1)f.add(17,ts[0],w,.78f*ut);
        if(std::find(qs,qs+nq,w)!=qs+nq)f.add(18,w,c,.6f*ut);
        if(i<3 && nq && qs[0]>1)f.add(19,qs[0],w,.4f);
    }
    for(int i=0;i<nq;++i){
        int w=qs[i];if(w<2)continue;
        f.add(21,w,0,.75f*uq);f.add(22,w,c,.85f*uq);
        if(i && qs[i-1]>1)f.add(23,qs[i-1],w,.55f*uq);
    }
}
extern "C" void market_price(int nfit,int nall,int tw,int qw,int fold,
       const int* ti,const int* qi,const int* titles,const int* queries,const int* cat,const int* loc,
       const int* item_fold,const int* order,const float* logprice,const float* rowweight,
       float* prediction,float* scale){
    std::vector<float> beta(HSIZE,0.f),v(HSIZE,1.f);
    Features f;
    auto estimate=[&](){float y=7.6f;for(int k=0;k<f.n;++k)y+=beta[f.id[k]]*f.value[k];return y;};
    for(int epoch=0;epoch<4;++epoch){
        for(int p=0;p<nfit;++p){
            int row=order[((epoch%2)?nfit-1-p:p)];
            if(item_fold[row]==fold)continue;
            encode(row,ti,qi,titles,queries,tw,qw,cat,loc,f);
            float pred=estimate();
            float err=std::clamp(logprice[row]-pred,-1.6f,1.6f)*rowweight[row];
            for(int j=0;j<f.n;++j){
                int k=f.id[j];float grad=err*f.value[j]-.0008f*beta[k]*std::abs(f.value[j]);
                v[k]+=grad*grad;beta[k]+=.16f*grad/std::sqrt(v[k]);
            }
        }
    }
    // Estimate residual price dispersion from comparable offers in the same fit fold.
    static constexpr int SZ=1<<17;
    std::vector<float> dev(SZ,0.f),counts(SZ,0.f),catdev(1024,0.f),catcount(1024,0.f);
    auto scale_keys=[&](int row){
        int category=cat[row],first=titles[size_t(ti[row])*tw], second=titles[size_t(ti[row])*tw+1];
        return std::array<int,3>{int(mix((uint64_t(category)<<32)^uint32_t(first))&(SZ-1)),
                 int(mix(uint64_t(first)*0x9E3779B185EBCA87ULL^uint32_t(second))&(SZ-1)),
                 int(mix(uint64_t(qi[row])*0x2545F4914F6CDD1DULL+1)&(SZ-1))};
    };
    for(int i=0;i<nfit;++i)if(item_fold[i]!=fold){
        encode(i,ti,qi,titles,queries,tw,qw,cat,loc,f);
        float e=std::min(3.f,std::abs(estimate()-logprice[i]));int c=cat[i]&1023;
        catdev[c]+=e;catcount[c]++;
        for(int k:scale_keys(i)){dev[k]+=e;counts[k]++;}
    }
    for(int i=0;i<nall;++i)if(item_fold[i]==fold){
        encode(i,ti,qi,titles,queries,tw,qw,cat,loc,f);
        prediction[i]=estimate();int c=cat[i]&1023;float prior=(catdev[c]+20)/(catcount[c]+20);
        float s=0;for(int k:scale_keys(i))s+=(dev[k]+20*prior)/(counts[k]+20);
        scale[i]=std::clamp(s/3,.18f,2.2f);
    }
}
