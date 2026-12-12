#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
extern "C" void mass(int64_t queries, const int64_t* bound, const int32_t* mods, const int32_t* title,
                     const double* price, const double* score, double* out) {
  for (int64_t q=0;q<queries;++q) {
    auto end=bound[q+1];
    for(auto i=bound[q];i<end;++i){
      if(price[i]<=0)continue;
      for(auto j=i+1;j<end;++j) {
        auto delta=std::abs(price[i]-price[j]);
        if(price[j]<=0||delta>.55)continue;
        bool exact=title[i]==title[j];
        int common=0,left=0,right=0;
        if(!exact){
          auto a=mods+12*i,b=mods+12*j;
          while(left<12 && a[left])++left;
          while(right<12 && b[right])++right;
          if(std::min(left,right)<2)continue;
          for(int u=0;u<left;++u) {
            for (int w=0;w<right;++w) if(a[u]==b[w]){++common;break;}
          }
          if(common<2 || common*2 < left+right-common) continue;
        }
        double coverage=exact?1.:static_cast<double>(common)/(left+right-common);
        double sim=coverage*coverage*std::exp(-delta/.24);
        double p=1./(1.+std::exp(.65*(score[i]-score[j])));
        out[3*i]+=sim*p;
        out[3*j]+=sim*(1.-p);
        out[3*i+1]+=exact?sim*p:0;
        out[3*j+1]+=exact?sim*(1.-p):0;
        out[3*i+2]+=sim*.5;
        out[3*j+2]+=sim*.5;
      }
    }
  }
}
