#include <algorithm>
#include <cstdint>

constexpr int LEVELS = 11;
constexpr int INTERVALS = 6;
static inline int coarse(uint16_t encoded) {
    return std::min(int(encoded) >> 9, 4) + (encoded >= 2304);
}

// Linear splines use two adjacent basis functions per variable; both the
// global curve and the category-specific deviation are evaluated together.
extern "C" void scores(int n,int width,int extra,int nc,const uint16_t *x,
        const int32_t *cat,const int32_t *cross,const double *w,double *out) {
    const int block = width*LEVELS;
    const int table = (nc+1)*block;
    for(int i=0;i<n;i++,x+=width){
        double score=0;
        int offset=(cat[i]+1)*block;
        for(int j=0;j<width;j++){
            const int z=x[j], f=z&255, k=j*LEVELS+(z>>8);
            double a=w[k]+w[offset+k];
            double b=w[k+1]+w[offset+k+1];
            score+=a+(b-a)*(f*(1./256));
        }
        for(int j=0;j<extra;j++){
            int a=coarse(x[cross[2*j]]),b=coarse(x[cross[2*j+1]]);
            score+=w[table+(j*INTERVALS+a)*INTERVALS+b];
        }
        out[i]=score;
    }
}
extern "C" void accumulate(int n,int width,int extra,int nc,const uint16_t *x,
        const int32_t *cat,const int32_t *cross,const double *delta,double *grad,bool diagonal) {
    const int block = width*LEVELS;
    const int table = (nc+1)*block;
    for(int i=0;i<n;i++,x+=width){
        const double err = delta[i];
        if(err==0.)continue;
        int offset=(cat[i]+1)*block;
        for(int j=0;j<width;j++){
            const int z=x[j],k=j*LEVELS+(z>>8);
            const double b=(z&255)*(1./256),a=1.-b;
            const double left=err*(diagonal?a*a:a),right=err*(diagonal?b*b:b);
            grad[k]+=left;grad[k+1]+=right;
            grad[k+offset]+=left;grad[k+offset+1]+=right;
        }
        for(int j=0;j<extra;j++){
            int a=coarse(x[cross[2*j]]),b=coarse(x[cross[2*j+1]]);
            grad[table+(j*INTERVALS+a)*INTERVALS+b]+=err;
        }
    }
}
