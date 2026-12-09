#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

using std::string;
using std::vector;
using std::u32string;

static const std::unordered_map<string,string> aliases = {
    {"aifon","iphone"},{"aifone","iphone"},{"aipad","ipad"},{"aipod","ipod"},
    {"makbuk","macbook"},{"epl","apple"},{"eppl","apple"},{"eirpods","airpods"},
    {"ksiomi","xiaomi"},{"siaomi","xiaomi"},{"huavei","huawei"},{"soni","sony"},
    {"kenon","canon"},{"gefors","geforce"},{"raizen","ryzen"},
    {"folksvagen","volkswagen"},{"foltsvagen","volkswagen"},{"vw","volkswagen"},
    {"mersedes","mercedes"},{"mers","mercedes"},{"mersedesbenz","mercedes"},
    {"bmv","bmw"},{"shevrole","chevrolet"},{"hendai","hyundai"},{"hundai","hyundai"},
    {"henday","hyundai"},{"hende","hyundai"},{"reno","renault"},{"pezho","peugeot"},
    {"sitroen","citroen"},{"toiota","toyota"},{"toeta","toyota"},{"shkoda","skoda"},
    {"mitsubisi","mitsubishi"},{"naik","nike"},{"aiksboks","xbox"},
    {"pleisteishn","playstation"},{"pleisteishen","playstation"},
    {"dyuson","dyson"},{"daison","dyson"},{"bosh","bosch"},
    {"logitek","logitech"},{"lozhitek","logitech"},{"maks","max"}

};
static const vector<u32string> suffix = {
    U"иями",U"ями",U"ами",U"ого",U"его",U"ому",U"ему",U"ая",U"яя",U"ую",U"юю",U"ое",U"ее",
    U"ые",U"ие",U"ий",U"ый",U"ой",U"ым",U"им",U"ых",U"их",U"ов",U"ев",U"ей",U"ах",U"ях",
    U"ам",U"ям",U"ом",U"ем",U"а",U"я",U"ы",U"и",U"у",U"ю",U"е",U"о"
};
static u32string decode(std::string_view s) {
    u32string out; out.reserve(s.size());
    const unsigned char* a=(const unsigned char*)s.data();
    for(size_t i=0;i<s.size();){
        unsigned int c=a[i++];
        if(c>=0xf0 && i+3<=s.size()){ c=((c&7)<<18)|((a[i]&63)<<12)|((a[i+1]&63)<<6)|(a[i+2]&63);i+=3; }
        else if(c>=0xe0 && i+2<=s.size()){ c=((c&15)<<12)|((a[i]&63)<<6)|(a[i+1]&63);i+=2; }
        else if(c>=0xc0 && i<s.size()){ c=((c&31)<<6)|(a[i++]&63); }
        out.push_back(c);
    }
    return out;
}
static bool russian(char32_t c){ return c>=U'а' && c<=U'я'; }
static bool digit(char32_t c){ return c>=U'0' && c<=U'9'; }
static const char* tr[]={"a","b","v","g","d","e","zh","z","i","i","k","l","m","n","o","p","r","s","t","u","f","h","ts","ch","sh","shch","","y","","e","yu","ya"};
static string latin(const u32string &s,size_t count){
    string out;
    for(size_t i=0;i<count;i++){
        char32_t c=s[i];
        if(russian(c))out+=tr[c-U'а'];
        else out.push_back((char)c);
    }
    return out;
}
struct Token {string raw, stem; float weight=1;bool model=false;};
struct Doc {
    vector<Token> words;
    vector<string> nums;
    vector<uint32_t> grams;
    string flat;
    int chars=0, uppercase=0, numeric=0, cyr=0, alpha=0;
};
static std::unordered_map<string,int> df;
static int corpus=0;
static bool fitted=false;
static void tokenize(const u32string& w,Doc& d,bool for_fit){
    if(w.empty())return;
    Token t; t.raw=latin(w,w.size()); if(t.raw.empty())return;
    size_t stemlen=w.size();
    if(russian(w.back())){
        for(const auto& ending:suffix){
            if(w.size()>=3+ending.size() && w.compare(w.size()-ending.size(),ending.size(),ending)==0){
                stemlen-=ending.size();break;
            }
        }
    }
    auto alias=aliases.find(t.raw);
    t.stem=alias!=aliases.end()?alias->second:latin(w,stemlen);
    string num;
    for(auto c:w){if(digit(c))num.push_back((char)c);else if(!num.empty()){d.nums.push_back(num);num.clear();}}
    if(!num.empty())d.nums.push_back(num);
    t.model=std::any_of(w.begin(),w.end(),digit);
    if(fitted && !for_fit){
        auto it=df.find(t.stem);
        int freq=it==df.end()?0:it->second;
        t.weight=std::log(1.f+(corpus+1.f)/(freq+1.f));
    }
    d.words.push_back(t); d.flat+=t.raw; 
    if(!for_fit){
        string padded="^"+t.raw+"$";
        for(size_t i=2;i<padded.size();i++)
            d.grams.push_back((uint32_t(uint8_t(padded[i-2]))<<16)|(uint32_t(uint8_t(padded[i-1]))<<8)|uint8_t(padded[i]));
    }
}
static Doc make_doc(std::string_view bytes,bool for_fit=false){
    Doc d;u32string w;
    const auto src=decode(bytes);
    d.chars=src.size();
    for(auto cp:src){
        if(cp>=U'А' && cp<=U'Я'){cp+=32;d.uppercase++;}
        else if(cp>=U'A' && cp<=U'Z'){cp+=32;d.uppercase++;}
        else if(cp==U'Ё' || cp==U'ё'){d.uppercase+=cp==U'Ё';cp=U'е';}
        if(digit(cp))d.numeric++;else if(russian(cp)){d.cyr++;d.alpha++;}else if(cp>=U'a' && cp<=U'z')d.alpha++;
        if(digit(cp) || russian(cp) || (cp>=U'a'&&cp<=U'z'))w.push_back(cp);
        else if(!w.empty()){tokenize(w,d,for_fit);w.clear();}
    }
    tokenize(w,d,for_fit);
    if(!for_fit){std::sort(d.grams.begin(),d.grams.end());d.grams.erase(std::unique(d.grams.begin(),d.grams.end()),d.grams.end());}
    return d;
}
extern "C" void corpus_fit(const char *data,size_t size){
    const char* end=data+size;
    while(data<end){
        const char* z=(const char*)memchr(data,0,end-data);
        Doc d=make_doc(std::string_view(data,z-data),true);
        vector<string> uniq;
        for(auto& x:d.words){
            if(std::find(uniq.begin(),uniq.end(),x.stem)==uniq.end()){uniq.push_back(x.stem);++df[x.stem];}
        }
        corpus++;data=z+1;
    }
    fitted=true;
}
static float frac(float a,float b){return b>0?a/b:0;}
static bool has(const vector<string>& v,const string& s){return std::find(v.begin(),v.end(),s)!=v.end();}
static int calculate(const Doc& q,const Doc& t,float *out){
    int n=q.words.size(), m=t.words.size(), raw=0, matched=0,ordered=0, first=0, numeric_model=0, exact_model=0, nontrivial=0;
    float iw=0,mw=0, soft=0;
    size_t next=0;
    for(int i=0;i<n;i++){
        const Token& a=q.words[i];
        bool any=false,exact=false,seen=false;float best=0;
        for(int j=0;j<m;j++){
            const Token& b=t.words[j];
            if(a.raw==b.raw)exact=true;
            if(a.stem==b.stem){
                any=true;best=1;
                if(j>=int(next)&&!seen){next=j+1;ordered++;seen=true;}
                if(j==0)first=1;
            }else if(best<1 && a.stem.size()>=3 && b.stem.size()>=3){
                int prefix=0,sz=std::min(a.stem.size(),b.stem.size());
                while(prefix<sz && a.stem[prefix]==b.stem[prefix])prefix++;
                if(prefix>=3)best=std::max(best,2.f*prefix/(a.stem.size()+b.stem.size()));
            }
        }
        raw+=exact;matched+=any;iw+=a.weight;mw+=any*a.weight;soft+=a.weight*best;
        if(a.model){numeric_model++;exact_model+=any;}
        if(any&&a.raw.size()>3)nontrivial++;
    }
    int num=0;
    for(const string& s:q.nums)num+=has(t.nums,s);
    int tri=0;size_t i=0,j=0;
    while(i<q.grams.size() && j<t.grams.size()){
        if(q.grams[i]<t.grams[j])i++;
        else if(q.grams[i]>t.grams[j])j++;
        else {tri++;i++;j++;}
    }
    int best_pos=m;
    if(n){for(int j=0;j<m;j++)if(q.words[0].stem==t.words[j].stem){best_pos=j;break;}}
    const bool contained=!q.flat.empty() && t.flat.find(q.flat)!=string::npos;
    const bool same=!q.flat.empty() && q.flat==t.flat;
    float flags[5]={};
    for(auto& x:t.words){
        const auto& s=x.stem;
        if(s=="nov" || s=="novyi" || s=="novy" || s=="novink" || s=="new")flags[0]=1;
        if(s=="original" || s=="originaln" || s=="originalny" || s=="originalnyi")flags[1]=1;
        if(s=="komplekt" || s=="nabor")flags[2]=1;
        if(s=="zapchast" || s=="razbor" || s=="zapchasti" || s=="neispravn")flags[3]=1;
        if(s=="dostavk" || s=="sklad" || s=="nalichi")flags[4]=1;
    }
    float features[]={
        float(q.chars),float(t.chars),float(n),float(m),
        frac(t.uppercase,t.alpha),frac(t.cyr,t.alpha),frac(t.numeric,t.chars),frac(q.cyr,q.alpha),
        frac(raw,n),frac(matched,n),frac(matched,m),frac(mw,iw),frac(soft,iw),frac(ordered,n),
        float(first),float(best_pos),float(nontrivial),float(contained),float(same),float(matched==n && n>0),
        frac(tri,q.grams.size()),frac(tri,t.grams.size()),frac(tri,q.grams.size()+t.grams.size()-tri),
        float(q.nums.size()),float(t.nums.size()),q.nums.empty()?-1.f:frac(num,q.nums.size()),
        numeric_model?frac(exact_model,numeric_model):-1.f,
        flags[0],flags[1],flags[2],flags[3],flags[4]
    };
    memcpy(out,features,sizeof(features));
    return sizeof(features)/sizeof(float);
}
extern "C" int batch(const char* pairs,size_t size, float* scores){
    const char* end=pairs+size;
    string prev;
    Doc q;
    int rows=0;
    while(pairs<end){
        const char* sep=(const char*)memchr(pairs,0,end-pairs);
        const char* stop=(const char*)memchr(sep+1,0,end-sep-1);
        std::string_view query(pairs,sep-pairs),title(sep+1,stop-sep-1);
        if(query!=prev || !rows){q=make_doc(query);prev=query;}
        auto t=make_doc(title);scores+=calculate(q,t,scores);pairs=stop+1;rows++;
    }
    return rows;
}
