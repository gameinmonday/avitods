#include "../v204/pairs.cpp"
// Export exactly the pairs eligible for the V204 directed correction.
extern "C" int export_pairs(int64_t ng,const int32_t* st,const uint32_t* titles,int width,const Offer* data,
                           int capacity,Features* buffer,int32_t* tags){
    std::vector<Title>x;
    int count=0;
    for(int q=0;q<ng;++q){
        const int start=st[q],end=st[q+1],n=end-start;
        auto a=data+start;
        x.clear();x.resize(n);
        for(int i=0;i<n;++i)if(a[i].price>0&&a[i].price<1.e12f)x[i].init(titles+size_t(start+i)*width,width);
        for(int i=0;i<n;++i){
            if(!x[i].eligible())continue;
            for(int j=i+1;j<n;++j){
                if(!x[j].eligible()||a[i].loc!=a[j].loc)continue;
                float sec=std::abs(a[i].age-a[j].age)*86400.f;
                if(!(sec>90.f && sec<=86400.f))continue;
                if(count>=capacity)return -1;
                features(x[i],x[j],a[i],a[j],buffer[count]);
                tags[count*4]=q;
                tags[count*4+1]=start+i;
                tags[count*4+2]=start+j;
                tags[count*4+3]=sec>3600.f;
                count++;
            }
        }
    }
    return count;
}
