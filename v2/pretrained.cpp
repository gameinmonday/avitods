#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

// Memoize word-pair similarity in a fixed-size table. A collision replaces an
// entry. Checking the full key makes the results independent of input order.
static constexpr int CACHE = 1 << 20;
static constexpr int DIM = 300;
static std::vector<uint64_t> pair_ids(CACHE, 0);
static std::vector<float> pair_values(CACHE);

static float dot(const float* a, const float* b) {
    float x=0;
    for (int k=0;k<DIM;++k) x+=a[k]*b[k];
    return x;
}

static float similarity(int a, int b, const float* vectors) {
    if (a==b) return 1.f;
    if (a>b) std::swap(a,b);
    uint64_t key=(static_cast<uint64_t>(a)<<32) | static_cast<uint32_t>(b);
    size_t i=((a*2147483647u) ^ (b*198491317u)) & (CACHE-1);
    if(pair_ids[i]!=key) {
        pair_ids[i]=key;
        pair_values[i]=dot(vectors+static_cast<size_t>(a)*DIM,vectors+static_cast<size_t>(b)*DIM);
    }
    return pair_values[i];
}

extern "C" void project(int docs, int width, const int* words, const float* vec,
                        const float* importance, float* pooled) {
    for(int i=0;i<docs;++i) {
        float* v=pooled+static_cast<size_t>(i)*DIM;
        std::fill(v,v+DIM,0.f);
        for(int k=0;k<width;++k) {
            int w=words[i*width+k];
            if(w<=0) continue;
            const float* x=vec+static_cast<size_t>(w)*DIM;
            for (int d=0;d<DIM;++d) v[d]+=importance[w]*x[d];
        }
        float norm=1.f/std::sqrt(std::max(dot(v,v),1.e-12f));
        for (int d=0;d<DIM;++d) v[d]*=norm;
    }
}

extern "C" void compare(int rows, int qw, int tw, const int* qi, const int* ti,
                        const int* qwords,const int* twords,const float* qvec,const float* tvec,
                        const float* vec,const float* importance,float* out,int stride) {
    for(int i=0;i<rows;++i) {
        const int* q=qwords+qw*qi[i], *t=twords+tw*ti[i];
        float *o=out+stride*i;
        o[0]=dot(qvec+static_cast<size_t>(qi[i])*DIM,tvec+static_cast<size_t>(ti[i])*DIM);
        std::array<float,24> tbest{};
        float best=0,least=1,avg=0,mass=0,unmatched=0,unmatched_mass=0;
        int nquery=0,nq_seen=0,ntitle=0,nt_seen=0;
        for(int k=0;k<qw && q[k];++k) {
            ++nquery;
            if(q[k]<0) continue;
            ++nq_seen;
            float m=0;
            bool exact=false;
            for(int j=0;j<tw && t[j];++j) {
                if(t[j]<0) continue;
                float s=similarity(q[k],t[j],vec);
                m=std::max(m,s);
                tbest[j]=std::max(tbest[j],s);
                exact|=q[k]==t[j];
            }
            float w=importance[q[k]];
            avg+=w*m; mass+=w;
            best=std::max(best,m); least=std::min(least,m);
            if(!exact) {unmatched+=w*m;unmatched_mass+=w;}
        }
        float reverse=0,reverse_mass=0;
        for(int j=0;j<tw && t[j];++j) {
            ++ntitle;
            if(t[j]<0) continue;
            ++nt_seen;
            reverse+=importance[t[j]]*tbest[j];
            reverse_mass+=importance[t[j]];
        }
        o[1]=avg/std::max(mass,1e-6f);
        o[2]=reverse/std::max(reverse_mass,1e-6f);
        o[3]=best;
        o[4]=nq_seen?least:0;
        o[5]=unmatched_mass?unmatched/unmatched_mass:0;
        o[6]=tbest[0];
        o[7]=static_cast<float>(nq_seen)/std::max(nquery,1);
        o[8]=static_cast<float>(nt_seen)/std::max(ntitle,1);
    }
}
