#include "text_kernel.cpp"

static std::unordered_map<string,int> vocab;
extern "C" int freeze_vocab(int maximum){
    vector<std::pair<string,int>> counts(df.begin(), df.end());
    std::sort(counts.begin(),counts.end(),[](auto& a,auto& b){
        return a.second != b.second ? a.second > b.second : a.first < b.first;
    });
    for(auto& [key,count]:counts){
        if(count<4 || (int)vocab.size()>=maximum)break;
        int idx=vocab.size()+1;
        vocab.emplace(key,idx);
    }
    return vocab.size()+1;
}
extern "C" int token_rows(const char* data,size_t size,int32_t* out,int width){
    const char* end=data+size;
    int rows=0;
    while(data<end){
        const char* stop=(const char*)memchr(data,0,end-data);
        Doc d=make_doc(std::string_view(data,stop-data),true);
        int n=0;
        for(auto& w:d.words){
            auto it=vocab.find(w.stem);
            if(it!=vocab.end() && std::find(out,out+n,it->second)==out+n){
                out[n++]=it->second;
                if(n==width)break;
            }
        }
        out+=width;data=stop+1;rows++;
    }
    return rows;
}

constexpr int dims=40;
static float dot(const float* a,const float* b){
    float acc=0;
    for(int k=0;k<dims;k++)acc+=a[k]*b[k];
    return acc;
}
extern "C" void similarities(const int* q, int qw,const int* t,int tw,int rows,
                              const float* qvec,const float* tvec,
                              const float* qidf,const float* tidf,float* out){
    for(int row=0;row<rows;row++,q+=qw,t+=tw,out+=8){
        std::array<float,dims> a{},b{},aw{},bw{};
        int nq=0,nt=0;
        while(nt<tw && t[nt]){
            const float* e=tvec+t[nt]*dims;
            const float w=tidf[t[nt]];
            for(int k=0;k<dims;k++){b[k]+=e[k];bw[k]+=e[k]*w;}
            nt++;
        }
        float maxall=-1,soft=0,minbest=1,softw=0,qwgt=0;
        vector<float> tnearest(nt,-1.f);
        while(nq<qw && q[nq]){
            const float* e=qvec+q[nq]*dims;
            float w=qidf[q[nq]];
            for(int k=0;k<dims;k++){a[k]+=e[k];aw[k]+=e[k]*w;}
            float nearest=-1;
            for(int j=0;j<nt;j++){
                float cosine=dot(e,tvec+t[j]*dims);
                nearest=std::max(nearest,cosine);
                tnearest[j]=std::max(tnearest[j],cosine);
            }
            soft+=nearest;softw+=nearest*w;qwgt+=w;
            maxall=std::max(maxall,nearest);
            minbest=std::min(minbest,nearest);
            nq++;
        }
        if(!nq || !nt){std::fill(out,out+8,-2.f);continue;}
        float softt=0,twgt=0,softtw=0;
        for(int j=0;j<nt;j++){softt+=tnearest[j];softtw+=tnearest[j]*tidf[t[j]];twgt+=tidf[t[j]];}
        out[0]=dot(a.data(),b.data())/std::max(1e-8f,std::sqrt(dot(a.data(),a.data())*dot(b.data(),b.data())));
        out[1]=dot(aw.data(),bw.data())/std::max(1e-8f,std::sqrt(dot(aw.data(),aw.data())*dot(bw.data(),bw.data())));
        out[2]=soft/nq;out[3]=softw/qwgt;out[4]=softt/nt;out[5]=softtw/twgt;out[6]=minbest;out[7]=maxall;
    }
}
