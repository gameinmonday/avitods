#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

constexpr int D=33;
constexpr int BINS=13;
inline float dot(const float *a,const float *b){
    float out=0;
    for(int k=0;k<D;k++)out+=a[k]*b[k];
    return out;
}
inline void axpy(float *a,const float *b,float w){
    for(int k=0;k<D;k++)a[k]+=b[k]*w;
}

extern "C" double factors(int vocab,int groups,const int* offsets,
    const int* qt,const float* qtwt,const float* qvec,
    const int* tt,const float* ttwt,const float* tvec,
    const int* bins,const float* pctr,const float* y,
    const float* w,float* grad,float* scores,float* residual,bool fitting) {
    const int side=vocab*D, mpos=2*side, bpos=mpos+D*D;
    if(fitting)std::fill(grad,grad+bpos+BINS*16,0.f);
    double loss=0;
    for(int g=0;g<groups;g++){
        const float* qemb=qvec+g*D;
        std::array<float,D> query_weights{}, query_gradient{};
        int begin=offsets[g], end=offsets[g+1];
        for(int j=0;j<8;j++){
            int term=qt[g*8+j];
            if(term<2)continue;
            axpy(query_weights.data(),w+term*D,qtwt[g*8+j]);
        }
        for(int j=0;j<D;j++)axpy(query_weights.data(),w+mpos+j*D,qemb[j]);
        float largest=-1e30f,mass=0;
        for(int i=begin;i<end;i++){
            float s=dot(query_weights.data(),tvec+i*D);
            for(int j=0;j<12;j++){
                int term=tt[i*12+j];
                if(term<2)continue;
                s+=ttwt[i*12+j]*dot(qemb,w+side+term*D);
            }
            residual[i]=s;
            s+=pctr[i];
            for(int j=0;j<BINS;j++)s+=w[bpos+bins[i*BINS+j]];
            scores[i]=s;
            if(fitting){
                largest=std::max(largest,s);
                mass+=y[i];
            }
        }
        if(!fitting)continue;
        float denom=0;
        for(int i=begin;i<end;i++){
            loss-=y[i]*double(scores[i]);
            scores[i]=std::exp(scores[i]-largest);
            denom+=scores[i];
        }
        loss+=mass*(double(largest)+std::log(denom));
        for(int i=begin;i<end;i++){
            float delta=scores[i]*(mass/denom)-y[i];
            axpy(query_gradient.data(),tvec+i*D,delta);
            for(int j=0;j<12;j++){
                int term=tt[i*12+j];
                if(term>=2)axpy(grad+side+term*D,qemb,delta*ttwt[i*12+j]);
            }
            for(int j=0;j<BINS;j++)grad[bpos+bins[i*BINS+j]]+=delta;
        }
        for(int j=0;j<8;j++){
            int term=qt[g*8+j];
            if(term>=2)axpy(grad+term*D,query_gradient.data(),qtwt[g*8+j]);
        }
        for(int j=0;j<D;j++)axpy(grad+mpos+j*D,query_gradient.data(),qemb[j]);
    }
    return loss;
}
