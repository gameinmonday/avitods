#include "../v204/pairs.cpp"
#include <bitset>

namespace {
constexpr int N=128, K=18;
enum Relation {
 burst=0, tied, tail, day, longgap, periodic,
 near_seed, far_seed, near_fan, far_fan, far_fold, faint, crowd,
 chain, triangle, tail_chain, narrow, both_edges
};
using Neighbors=std::bitset<N>;
using Edges=std::array<Neighbors,N>;
using Data=std::array<uint16_t,K>;
struct Pair {
    bool eq=false,weak=false,strong=false,very=false;
    bool tight=false,tie=false,tail=false,day=false,far=false,periodic=false;
    bool accept()const{return strong||(eq&&weak);}
};
struct Graph {
    Pair pairs[N][N];
    Edges batch,daily,seller,style,maybe,top,older;
    void add(int i,int j,const Title& x,const Title& y,const Offer& a,const Offer& b,const double* coeff){
        if(!x.eligible()||!y.eligible()||a.loc!=b.loc)return;
        float sec=std::abs(a.age-b.age)*86400.f;
        Features f;
        features(x,y,a,b,f);
        double z=coeff[M];
        for(int k=0;k<M;++k)z+=coeff[k]*f[k];
        int q=int(20*(z+3)+.5);
        Pair v;
        v.weak=q>=60;
        v.strong=q>=90;
        v.very=q>=110;
        v.eq=f[28];
        v.tight=sec>0&&sec<=40;
        v.tie=sec==0;
        v.tail=sec>40&&sec<=90;
        v.day=sec>90&&sec<=86400;
        v.far=sec>86400;
        v.periodic=v.far&&std::abs(std::remainder(sec,86400.f))<=900;
        pairs[i][j]=pairs[j][i]=v;
        auto link=[&](Edges& mat){mat[i].set(j);mat[j].set(i);};
        if(v.tight)link(batch);
        if(v.accept()&&v.day)link(daily);
        if(v.accept()&&v.far)link(older);
        if(v.accept()&&(v.day||v.far))link(style);
        if(v.tight||(v.accept()&&v.day))link(seller);
        if(v.very)link(top);
        if(v.weak)link(maybe);
    }
    void summarize(int i,int n,const Offer*a,Data&res){
        for(int j=0;j<n;++j){
            if(j==i)continue;
            const auto &v=pairs[i][j];
            const bool fresh=a[j].age<a[i].age,cheap=a[j].price<a[i].price,same=a[j].price==a[i].price;
            auto emit=[&](int kind){
                uint16_t &m=res[kind];
                m|=1|((m&1)<<1)|(v.strong<<2)|(v.very<<3)|(cheap<<4)|(fresh<<5)|((fresh&&cheap)<<6)|(same<<7)|
                   (v.eq<<8)|((a[j].ctr>a[i].ctr)<<9)|((v.strong&&fresh)<<10)|((v.strong&&cheap)<<11)|
                   ((v.strong&&same)<<12)|((v.eq&&v.weak)<<13)|((v.strong&&fresh&&cheap)<<14)|(v.weak<<15);
            };
            if(v.tight)emit(burst);
            if(v.tie)emit(tied);
            if(v.tail)emit(tail);
            if(v.day)emit(day);
            if(v.far&&v.accept())emit(longgap);
            if(v.periodic&&v.accept())emit(periodic);
            // i has a trusted link to j, j has a nearly simultaneous k.
            // If i also matches k this forms a triangle.
            if(v.accept()&&(v.day||v.far)){
                if(batch[j].any())emit(v.day?near_seed:far_seed);
                if((maybe[i]&batch[j]).any())emit(v.day?near_fan:far_fan);
                if(v.far&&(maybe[i]&daily[j]).any())emit(far_fold);
            }
            if(v.weak&&!v.accept()&&(v.day||v.far)&&(maybe[i]&seller[j]).any())emit(faint);
            if(v.very&&(top[i]&top[j]).any())emit(crowd);
            // Reach j through k. Only fill a missing trusted i--j link.
            if(!(v.day&&v.accept())&&!v.tight){
                bool through=(seller[i]&seller[j]).any();
                if(through){
                    emit(chain);
                    if(v.weak)emit(triangle);
                }
                if((older[i]&seller[j]).any())emit(tail_chain);
            }
            if(v.tight&&(maybe[i]&maybe[j]).any())emit(narrow);
            if(v.tight&&v.accept()&&(style[i]&style[j]).any())emit(both_edges);
        }
    }
};
}
extern "C" int graph(int64_t ng,const int32_t* st,const uint32_t* titles,int width,const Offer* data,
                    const int32_t* model,const double* beta,Data* out){
    std::vector<Title>x;
    for(int q=0;q<ng;++q){
        if(model[q]<0)continue;
        int start=st[q],end=st[q+1],n=end-start;
        if(n>N)return -1;
        const auto *a=data+start;
        Graph g{};
        x.clear();x.resize(n);
        for(int i=0;i<n;++i)if(a[i].price>0&&a[i].price<1.e12f)x[i].init(titles+size_t(start+i)*width,width);
        auto coeff=beta+model[q]*(M+1);
        for(int i=0;i<n;++i)for(int j=i+1;j<n;++j)g.add(i,j,x[i],x[j],a[i],a[j],coeff);
        for(int i=0;i<n;++i)g.summarize(i,n,a,out[start+i]);
    }
    return 0;
}
