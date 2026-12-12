#include <algorithm>
#include <cstdint>
#include <cmath>
extern "C" void count(int64_t nq,const int64_t* starts,const int32_t* mods,const uint64_t* title,const float* a,uint8_t* output){
    for(int64_t q=0;q<nq;q++){
        const int64_t lo=starts[q],hi=starts[q+1];
        for(int64_t i=lo;i<hi;i++)for(int64_t j=i+1;j<hi;j++){
            const float *l=a+4*i,*r=a+4*j;
            const int32_t *x=mods+12*i,*y=mods+12*j;
            if(!(l[1]>0&&r[1]>0&&l[0]>0&&r[0]>0))continue;
            if(std::min(l[0],r[0])<.8*std::max(l[0],r[0]))continue;
            int n=0,m=0,s=0;
            while(n<12&&x[n])++n;
            while(m<12&&y[m])++m;
            for(int u=0;u<n;u++)for(int v=0;v<m;v++)if(x[u]==y[v]){++s;break;}
            int cls=-1;
            if(title[i]&&title[i]==title[j])cls=0;
            else if(s>=1&&n==s&&m==s)cls=1;
            else if(s>=2&&s==n)cls=2;
            else if(s>=2&&s==m)cls=3;
            else if(s>=2&&s*2>=std::max(n,m))cls=4;
            else if(s==1&&s==std::min(n,m))cls=5;
            if(cls<0)continue;
            auto add=[&](int64_t row,int key,const float* here,const float* peer){
               if(here[3]>0)return;
               int price=peer[1]<here[1]?0:peer[1]==here[1]?1:2;
               bool newer=peer[2]<here[2];
               auto &out=output[row*36+key*6+price*2+newer];
               ++out;
            };
            add(i,cls,l,r);add(j,cls==2?3:cls==3?2:cls,r,l);
        }
    }
}
