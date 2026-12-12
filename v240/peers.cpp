#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>
#include <limits>
#include <utility>
#include <cassert>
using namespace std;
namespace {
constexpr unsigned TOK=12, LEN=14, MAX_PEERS=24, PROBES=3, TAKE=48, WIDTH=1U<<23;
struct Item {
    uint64_t id;
    uint32_t query;
    uint16_t cat;
    uint8_t day, nt;
    float price, click, relative, age;
    uint32_t location, words[TOK];
};
static_assert(sizeof(Item)==88);
struct Snapshot {
    const Item *r;
    float click, relative, norm;
};
inline uint64_t mix(uint64_t a) {
    a=(a^(a>>30))*0xbf58476d1ce4e5b9ull;
    a=(a^(a>>27))*0x94d049bb133111ebull;
    return a^(a>>31);
}
inline uint32_t token(const int *x){
    uint64_t key=uint32_t(x[0]) | (uint64_t(x[1])<<18) | (uint64_t(x[2])<<36);
    return uint32_t(mix(key));
}
inline unsigned slot(unsigned cat,unsigned word) {
    return ((cat*0x85ebca6bu)^word)&(WIDTH-1);
}
inline int fold(const Item &row){return (row.query*2654435761u)>>31;}
inline float median(float *x,int n) {
    // All callers have at most MAX_PEERS values. Sort in place.
    sort(x,x+n);
    return .5f*(x[(n-1)/2]+x[n/2]);
}
template<class F> void metric(float *out,int n,F f,float ref){
    float z[MAX_PEERS];
    double below=0;
    for(int k=0;k<n;k++){
        z[k]=f(k);below+=(z[k]<ref)+.5*(z[k]==ref);
    }
    float center=median(z,n);
    for(int k=0;k<n;k++)z[k]=abs(z[k]-center);
    out[0]=center;out[1]=median(z,n);out[2]=below/n;
}
struct Peer {float cos; unsigned j;};
struct Index {
    vector<Snapshot> items;
    vector<unsigned> offsets, postings;
    vector<float> idf;
    vector<unsigned> stamp;
    unsigned tic=0;
    float norm(const Item &x) const {
        float total=0;
        for(int p=0;p<x.nt;p++)total+=idf[slot(x.cat,x.words[p])];
        return sqrtf(total);
    }
    Index(const Item *train, unsigned n,int horizon,int split) {
        vector<unsigned> rows;
        rows.reserve(n);
        for(unsigned j=0;j<n;j++){
            auto &r=train[j];
            if(!(r.day<horizon && (split<0||fold(r)!=split) && r.price>0 && r.nt && isfinite(r.click)))continue;
            rows.push_back(j);
        }
        sort(rows.begin(),rows.end(),[&](unsigned i,unsigned j){
            return train[i].id==train[j].id ? i<j : train[i].id<train[j].id;
        });
        // Distinct other listings. For repeated impressions use the newest
        // metadata and only average pCTR on that snapshot's date.
        items.reserve(rows.size());
        for(size_t p=0;p<rows.size();){
            unsigned last=rows[p];
            size_t q=p+1;
            for(;q<rows.size()&&train[rows[q]].id==train[last].id;q++){
                const auto &s=train[rows[q]],&old=train[last];
                if(s.day>old.day||(s.day==old.day&&s.age>old.age))last=rows[q];
            }
            auto &r=train[last];
            double avg=0,center=0;unsigned count=0;
            for(size_t k=p;k<q;k++){
                const auto &v=train[rows[k]];
                if(v.day==r.day&&v.price==r.price){
                    avg+=v.click;center+=v.relative;count++;
                }
            }
            assert(count);
            items.push_back({&r,float(avg/count),float(center/count),0.f});
            p=q;
        }
        offsets.resize(WIDTH+1);
        for(const auto &item:items){
            const auto &x=*item.r;
            for(int i=0;i<x.nt;i++)offsets[slot(x.cat,x.words[i])+1]++;
        }
        idf.resize(WIDTH);
        for(unsigned i=0;i<WIDTH;i++){
            idf[i]=min(12.f,max(1.f,logf(1.f+float(items.size())/(2.f+offsets[i+1]))));
            offsets[i+1]+=offsets[i];
        }
        vector<unsigned> cursor(offsets);
        postings.resize(offsets.back());
        for(unsigned j=0;j<items.size();j++){
            auto &r=*items[j].r;
            items[j].norm=norm(r);
            for(int i=0;i<r.nt;i++)postings[cursor[slot(r.cat,r.words[i])]++]=j;
        }
        stamp.resize(items.size());
    }
    void neighbors(const Item &x,float *out){
        if(!x.nt||!(x.price>0)||!isfinite(x.click))return;
        ++tic;
        array<pair<unsigned,unsigned>,TOK> best;
        unsigned n=0;
        for(int p=0;p<x.nt;p++){
            unsigned s=slot(x.cat,x.words[p]),cnt=offsets[s+1]-offsets[s];
            if(cnt==0 || (cnt==1&&items[postings[offsets[s]]].r->id==x.id))continue;
            best[n++]={cnt,s};
        }
        partial_sort(best.begin(),best.begin()+min(PROBES,n),best.begin()+n);
        Peer candidates[PROBES*TAKE];
        const float qnorm=norm(x);
        unsigned found=0;
        for(unsigned i=0;i<min(n,PROBES);i++){
            auto [cnt,s]=best[i];
            unsigned count=min(cnt,TAKE),off=mix(s)%cnt;
            for(unsigned k=0;k<count;k++){
                unsigned j=postings[offsets[s]+(off+uint64_t(k)*cnt/count)%cnt];
                if(stamp[j]==tic)continue;
                stamp[j]=tic;
                auto &e=items[j];auto &r=*e.r;
                if(r.cat!=x.cat||r.id==x.id)continue;
                float matched=0;unsigned shared=0;
                for(int p=0,q=0;p<x.nt&&q<r.nt;){
                    unsigned a=x.words[p],b=r.words[q];
                    if(a==b){matched+=idf[slot(x.cat,a)];shared++;}
                    p+=(a<=b);q+=(b<=a);
                }
                if(shared<2 && !(shared==1&&x.nt==1&&r.nt==1))continue;
                float sim=matched/(e.norm*qnorm);
                if(sim<.40f)continue;
                candidates[found++]={sim,j};
            }
        }
        if(!found)return;
        unsigned m=min(found,MAX_PEERS);
        partial_sort(candidates,candidates+m,candidates+found,[](auto x,auto y){
            return x.cos==y.cos ? x.j<y.j : x.cos>y.cos;
        });
        auto peer=[&](unsigned k)->const Snapshot&{return items[candidates[k].j];};
        out[0]=m;out[1]=found;
        out[2]=candidates[0].cos;
        for(unsigned k=0;k<m;k++){
            const auto &r=*peer(k).r;
            assert(r.id!=x.id && r.cat==x.cat);
            out[3]+=candidates[k].cos/m;
            out[4]+=(candidates[k].cos>.99999f)/float(m);
            out[5]+=(r.query==x.query)/float(m);
            out[6]+=(r.location==x.location)/float(m);
            out[7]+=(r.price==x.price)/float(m);
        }
        metric(out+8,m,[&](int k){return logf(peer(k).r->price);},logf(x.price));
        metric(out+11,m,[&](int k){return peer(k).click;},x.click);
        metric(out+14,m,[&](int k){return peer(k).relative;},x.relative);
        metric(out+17,m,[&](int k){return log1pf(peer(k).r->age);},log1pf(x.age));
    }
};
}
extern "C" void encode(Item *rows,const int *title,unsigned n){
    for(unsigned i=0;i<n;i++){
        auto &x=rows[i];x.nt=0;
        for(unsigned j=0;j<LEN&&x.nt<TOK;j++){
            auto word=title+3*(LEN*i+j);
            if(!word[0])break;
            uint32_t h=token(word);
            bool before=false;
            for(unsigned p=0;p<x.nt;p++)before|=x.words[p]==h;
            if(!before)x.words[x.nt++]=h;
        }
        sort(x.words,x.words+x.nt);
    }
}
extern "C" int run(const Item *train,unsigned n,int h,int split,const Item *target,unsigned m,float *out){
    Index ref(train,n,h,split);
    for(unsigned i=0;i<m;i++)if(split<0||fold(target[i])==split)ref.neighbors(target[i],out+i*20);
    return int(ref.items.size());
}
