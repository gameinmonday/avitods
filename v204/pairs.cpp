#include <array>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <vector>

// No user actions, item ids or row ordering enter a feature. Strings use native
// UTF-32 as passed by numpy. Ignore truncated titles and very short titles.
namespace {
constexpr int T=32, M=48, R=19, H=4;
uint64_t mix(uint64_t a,uint32_t b){return (a^b)*1099511628211ULL;}
struct Token{uint64_t text=1,shape=1;int length=0, first=0;bool num=false;};
struct Title{
  Token w[T];int n=0,chars=0,alpha=0,digits=0,lex=0,upper=0,latin=0,spaces=0,punct=0;
  uint64_t marks=1,layout=1,raw=1;
  bool eligible()const{return n>=4&&n<T&&lex>=2;}
  void init(const uint32_t *p,int width){
    bool inside=false;
    for(int k=0;k<width&&p[k];++k){
      uint32_t c=p[k];++chars;raw=mix(raw,c);
      const bool isnum=c>=48&&c<=57;
      const bool islat=(c>=65&&c<=90)||(c>=97&&c<=122);
      const bool iscyr=(c>=1040&&c<=1103)||c==1025||c==1105;
      const bool cap=(c>=65&&c<=90)||(c>=1040&&c<=1071)||c==1025;
      if(!isnum&&!islat&&!iscyr){
        inside=false;
        if(c==32)++spaces;
        else{marks=mix(marks,c);++punct;}
        layout=mix(layout,c);
        continue;
      }
      if(!inside){if(++n>=T)return;inside=true;layout=mix(layout,1);}
      auto &u=w[n-1];
      if(cap)c+=32;
      if(p[k]==1025)c=1077;
      if(c==1105)c=1077;
      int kind=isnum?1:islat?2+cap:4+cap;
      if(!u.length)u.first=kind;
      ++u.length;u.text=mix(u.text,c);u.shape=mix(u.shape,kind);u.num|=isnum;
      upper+=cap;alpha+=!isnum;latin+=islat;digits+=isnum;
    }
    for(int k=0;k<n;++k)lex+=(w[k].length>=3&&!w[k].num);
  }
};
struct Offer{float ctr,price,age,loc;};
using Features=std::array<float,M>;
void features(const Title&x,const Title&y,const Offer&a,const Offer&b,Features& f){
  int mn=std::min(x.n,y.n),mx=std::max(x.n,y.n);
  int prefix=0,suffix=0,match=0,exact_shape=0,starts=0,slot_len=0,samenum=0,order=0;
  while(prefix<mn&&x.w[prefix].text==y.w[prefix].text)++prefix;
  while(suffix<mn-prefix&&x.w[x.n-1-suffix].text==y.w[y.n-1-suffix].text)++suffix;
  for(int k=0;k<mn;++k){
    const Token &l=x.w[k],&r=y.w[k];
    match+=l.text==r.text;
    exact_shape+=l.shape==r.shape;
    starts+=l.first==r.first;
    slot_len+=l.length==r.length;
    samenum+=l.num==r.num;
    if(k&&x.w[k-1].text==y.w[k-1].text&&l.text==r.text)++order;
  }
  bool hasmarks=x.punct&&y.punct, same_marks=hasmarks&&x.marks==y.marks;
  bool sameprice=a.price==b.price;
  const auto ai=int64_t(a.price),bi=int64_t(b.price);
  float near=std::min(a.price,b.price)/std::max(a.price,b.price);
  int clen=std::abs(x.chars-y.chars);
  float frac=1.f/mx;
  f={
    float(mn==mx),float(mx-mn<=1),mn*frac,
    float(clen==0),float(clen<=2),float(clen<=6),
    float(x.spaces==y.spaces),float(x.upper==y.upper),float(x.upper==y.upper&&x.upper>1),float(x.latin==y.latin&&x.latin>0),
    float(x.digits==y.digits&&x.digits>0),float(x.digits>0&&y.digits>0),float(x.digits==0&&y.digits==0),
    float(x.punct==y.punct),float(hasmarks),float(same_marks),float(same_marks&&x.punct>1),float(x.layout==y.layout&&hasmarks),
    float(prefix>=1),float(prefix>=2),float(prefix>=3),float(prefix>=4),
    float(suffix>=1),float(suffix>=2),float(suffix>=3),
    float(prefix>0&&suffix>0),float(prefix+suffix==mx-1),float(prefix+suffix==mx-2),float(match==mx),float(x.raw==y.raw),
    match*frac,exact_shape*frac,starts*frac,slot_len*frac,samenum*frac,order*frac,
    float(exact_shape==mx),float(starts==mx),float(samenum==mx&&x.digits),float(slot_len==mx),
    float(sameprice),float(sameprice&&ai%100!=0),float(ai%100!=0&&bi%100!=0),float(ai%100==bi%100&&ai%100!=0),
    float(ai%1000==bi%1000&&ai%100!=0),near,float(near>=.75f),float(near>=.90f)
  };
}
using Row=uint8_t[R*H];
}
extern "C" int run(int64_t ng,const int32_t* st,const uint32_t* titles,int width,const Offer* data,const int32_t* model,const double* beta,Row* out,int capacity,Features* train,int32_t* group){
  int pairs=0;std::vector<Title>x(128);
  for(int64_t q=0;q<ng;++q){
    const int start=st[q],end=st[q+1],n=end-start;
    x.clear();x.resize(n);
    auto a=data+start;
    for(int i=0;i<n;++i)if(a[i].price>0&&a[i].price<1.e12f)x[i].init(titles+size_t(start+i)*width,width);
    for(int i=0;i<n;++i){
      if(!x[i].eligible())continue;
      for(int j=i+1;j<n;++j){
        if(!x[j].eligible()||a[i].loc!=a[j].loc)continue;
        float sec=std::abs(a[i].age-a[j].age)*86400.f;
        if(!beta){
          if(!(sec>0&&sec<=40))continue;
          // Corrupt one endpoint with a time-distant item from this same slate.
          for(int u:{i,j}){
            int k=-1;float best=1.e10f;
            for(int t=0;t<n;++t){
              if(t==i||t==j||!x[t].eligible()||a[u].loc!=a[t].loc)continue;
              float d=std::abs(a[u].age-a[t].age);
              if(d>=1&&d<best){best=d;k=t;}
            }
            if(k<0)continue;
            if(pairs==capacity)return -1;
            features(x[i],x[j],a[i],a[j],train[2*pairs]);
            features(x[u],x[k],a[u],a[k],train[2*pairs+1]);
            group[pairs]=q;
            ++pairs;
          }
          continue;
        }
        if(!(sec>90.f))continue;
        int band=sec<=3600.f?0:sec<=86400.f?1:sec<=86400.f*30?2:3;
        Features f;features(x[i],x[j],a[i],a[j],f);
        const double* coeff=beta+model[q]*(M+1);
        double z=coeff[M];for(int c=0;c<M;++c)z+=coeff[c]*f[c];
        uint8_t prob=std::clamp(int(20.*(z+3)+.5),0,255);
        if(!prob)continue;
        for(int u:{i,j}){
          int v=i+j-u;
          uint8_t* d=out[start+u]+band*R;
          auto add=[&](int k){d[k]=std::max(d[k],prob);};
          if(prob>d[0]){d[1]=d[0];d[0]=prob;}else add(1);
          bool cheaper=a[v].price<a[u].price, dearer=a[v].price>a[u].price, better=a[v].ctr>a[u].ctr, newer=a[v].age<a[u].age;
          add(cheaper?2:dearer?3:4);
          add(better?5:6);add(newer?7:8);
          if(cheaper)add(better?9:10);
          if(dearer)add(better?11:12);
          if(!cheaper&&!dearer)add(better?13:14);
          if(cheaper&&newer)add(15);
          if(dearer&&!newer)add(16);
          add(f[28]?17:18);
        }
      }
    }
  }
  return pairs;
}
