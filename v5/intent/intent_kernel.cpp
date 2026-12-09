#include "../../text_kernel.cpp"
#include <cctype>
#include <map>
#include <utility>

// Reuse the canonical Unicode decoder and Russian transliteration from the
// lexical baseline. Attribute dictionaries are authored in Russian in Python.
enum Field {BRAND, PRODUCT, ACCESSORY, CONDITION, VARIANT, GEN, CODE, CAPACITY, LENGTH,
            VOLUME, POWER, SIZE, YEAR, COLOR, AUDIENCE, SIDE, SEASON, MATERIAL, NF};
struct Rule {int field, value; string key; bool prefix;};
static std::unordered_map<string,vector<Rule>> exact_rules, prefix_rules;
static string norm(std::string_view s) {
    auto u=decode(s);
    for(auto& c:u) {
        if(c>=U'А' && c<=U'Я')c+=32;
        else if(c==U'Ё'||c==U'ё')c=U'е';
        else if(c>=U'A'&&c<=U'Z')c+=32;
    }
    return latin(u,u.size());
}
static bool number_char(char c){return c>='0'&&c<='9';}
static bool letters(char c){return c>='a'&&c<='z';}

struct Parsed {
    std::array<vector<int64_t>,NF> value;
    vector<string> words;
    std::vector<std::pair<string,int>> content;
    int compat=-1;
    int first_accessory=100000;
    int first_product=100000;
    int first_brand=100000;
    int family_pos=-100;
    int family=0;
};
static uint64_t hash_token(const string& s){
    uint64_t h=1469598103934665603ULL;
    for(unsigned char c:s){h^=c;h*=1099511628211ULL;}
    return h;
}
static void add(Parsed& p,int f,int64_t id){
    auto &v=p.value[f];
    if(std::find(v.begin(),v.end(),id)==v.end())v.push_back(id);
}
static const std::unordered_map<string,int> family={
 {"iphone",1},{"aifon",1},{"aifonchik",1},{"ipad",2},{"aipad",2},{"galaxy",3},{"galaksi",3},
 {"pixel",4},{"piksel",4},{"playstation",5},{"pleisteshn",5},{"ps",5},{"xbox",6},
 {"ryzen",7},{"raizen",7},{"rtx",8},{"gtx",9},{"geforce",10},{"gefors",10},{"rx",11},
 {"radeon",11},{"redmi",12},{"redmi",12},{"note",13},{"poco",14},{"pokofon",14},
 {"thinkpad",15},{"watch",16},{"votch",16},{"macbook",17},{"makbuk",17},
 {"golf",18},{"golf",18},{"focus",19},{"fokus",19},{"corolla",20},{"korolla",20},
 {"camry",21},{"kamri",21},{"rio",22},{"solaris",23},{"solyaris",23},{"logan",24},
 {"passat",25},{"passat",25},{"xperia",26},{"honor",27},{"road",28},{"r",29},
 {"core",30},{"quest",31},{"kvest",31},{"airpods",32},{"eirpods",32}
};
struct Unit {int field;double mul;};
static const std::unordered_map<string,Unit> units={
 {"gb",{CAPACITY,1}},{"gbait",{CAPACITY,1}},{"gigabait",{CAPACITY,1}},{"gigabaita",{CAPACITY,1}},{"gigabaitov",{CAPACITY,1}},
 {"tb",{CAPACITY,1024}},{"terabait",{CAPACITY,1024}},{"mb",{CAPACITY,1./1024}},
 {"mm",{LENGTH,1}},{"sm",{LENGTH,10}},{"cm",{LENGTH,10}},{"metr",{LENGTH,1000}},
 {"metra",{LENGTH,1000}},{"metrov",{LENGTH,1000}},{"dyuim",{LENGTH,25.4}},{"dyuima",{LENGTH,25.4}},{"inch",{LENGTH,25.4}},
 {"ml",{VOLUME,1}},{"l",{VOLUME,1000}},{"litrov",{VOLUME,1000}},{"litra",{VOLUME,1000}},{"litr",{VOLUME,1000}},
 {"w",{POWER,1}},{"vt",{POWER,1}},{"vatt",{POWER,1}},{"kw",{POWER,1000}},{"kvt",{POWER,1000}},
};
static const std::unordered_map<string,int> roman={{"ii",2},{"iii",3},{"iv",4},{"vi",6},{"vii",7},{"viii",8},{"ix",9},{"xi",11},{"xii",12}};
static const std::unordered_map<string,int> sizecode={{"xxs",1},{"xs",2},{"s",3},{"m",4},{"l",5},{"xl",6},{"xxl",7},{"xxxl",8},{"2xl",7},{"3xl",8}};
static const std::unordered_map<string,int> function_words={{"na",1},{"dlya",1},{"v",1},{"iz",1},{"ot",1},{"pod",1},{"s",1},{"za",1},{"i",1},{"po",1},{"k",1},{"novyi",1},{"novaya",1},{"kupit",1},{"prodazha",1}};
static void mark(Parsed& d,const Rule& r,int pos) {
    add(d,r.field,r.value);
    if(r.field==ACCESSORY)d.first_accessory=std::min(d.first_accessory,pos);
    if(r.field==PRODUCT)d.first_product=std::min(d.first_product,pos);
    if(r.field==BRAND)d.first_brand=std::min(d.first_brand,pos);
}
static vector<string> tokenize_text(std::string_view s){
    auto u=decode(s);vector<string> out;u32string current;
    for(size_t i=0;i<u.size();++i) {
        auto c=u[i];
        if(c>=U'А'&&c<=U'Я')c+=32;else if(c==U'Ё'||c==U'ё')c=U'е';else if(c>=U'A'&&c<=U'Z')c+=32;
        if(russian(c)||digit(c)||(c>=U'a'&&c<=U'z'))current.push_back(c);
        else if((c==U','||c==U'.')&&i&&i+1<u.size()&&digit(u[i-1])&&digit(u[i+1]))current.push_back(U'.');
        else if(!current.empty()){out.push_back(latin(current,current.size()));current.clear();}
    }
    if(!current.empty())out.push_back(latin(current,current.size()));
    return out;
}
static bool pure_number(const string& x){
    if(x.empty()||x.size()>11||!number_char(x[0]))return false;
    return std::all_of(x.begin(),x.end(),[](char c){return number_char(c)||c=='.';});
}
static void quantity(Parsed& d,const string& n,const string& unit) {
    if(!pure_number(n))return;
    auto u=units.find(unit);
    if(u==units.end())return;
    double v=std::strtod(n.c_str(),nullptr);
    if(v>0&&v<1e8)add(d,u->second.field,std::llround(v*u->second.mul*100));
}
static Parsed parse(std::string_view s){
    Parsed p;p.words=tokenize_text(s);
    auto& ws=p.words;
    for(int j=0;j<(int)ws.size();++j){
        const auto &w=ws[j]; if(w.empty())continue;
        if(p.compat<0 && j>0 && (w=="dlya"||w=="pod"||w=="na"||w=="ot"||w=="sovmestim"))p.compat=j;
        if(w.size()>=2 && function_words.find(w)==function_words.end() && !pure_number(w))p.content.emplace_back(w,j);
        auto e=exact_rules.find(w);
        if(e!=exact_rules.end())for(const auto& r:e->second)mark(p,r,j);
        if(w.size()>=3){
            auto pr=prefix_rules.find(w.substr(0,3));
            if(pr!=prefix_rules.end())for(auto& r:pr->second)if(w.compare(0,r.key.size(),r.key)==0)mark(p,r,j);
        }
        auto f=family.find(w);
        if(f!=family.end()){p.family_pos=j;p.family=f->second;}
        auto letter_end=w.find_first_of("0123456789");
        if(letter_end!=string::npos && letter_end>0){
            string pref=w.substr(0,letter_end);
            size_t end=letter_end;
            while(end<w.size()&&number_char(w[end]))++end;
            string n=w.substr(letter_end,end-letter_end);
            add(p,CODE,(int64_t)hash_token(w));
            auto h=family.find(pref);
            if(h!=family.end())add(p,GEN,((int64_t)h->second<<32)+std::strtoll(n.c_str(),nullptr,10));
        }
        if(number_char(w[0])){
            size_t t=0;while(t<w.size()&&(number_char(w[t])||w[t]=='.'))++t;
            if(t<w.size())quantity(p,w.substr(0,t),w.substr(t));
            if(pure_number(w)){
                auto n=std::strtoll(w.c_str(),nullptr,10);
                if(n>=1950&&n<=2030&&w.size()==4)add(p,YEAR,n);
                if(j+1<(int)ws.size())quantity(p,w,ws[j+1]);
                if(j-p.family_pos<=2 && n>=1 && n<=99999 && w.find('.')==string::npos && (j+1==(int)ws.size()||units.find(ws[j+1])==units.end()))
                    add(p,GEN,((int64_t)p.family<<32)+n);
                if(j>0&&(ws[j-1].find("razmer")==0||ws[j-1]=="r"||ws[j-1]=="eu"||ws[j-1]=="rost"))add(p,SIZE,n+100);
            }
        }
        auto rr=roman.find(w);
        if(rr!=roman.end() && j-p.family_pos<=2)add(p,GEN,((int64_t)p.family<<32)+rr->second);
        auto sz=sizecode.find(w);
        if(sz!=sizecode.end() && (w.size()>=2 || (j&&ws[j-1].find("razmer")==0)))add(p,SIZE,sz->second);
        if(w=="b" && j+1<(int)ws.size() && ws[j+1]=="u")add(p,CONDITION,2);
        if(w=="na" && j+1<(int)ws.size() && ws[j+1].find("zapchast")==0)add(p,CONDITION,3);
        if((w=="ne"||w=="net") && j+1<(int)ws.size() && ws[j+1].find("rabota")==0)add(p,CONDITION,3);
    }
    return p;
}
extern "C" int load_rules(const char* data,size_t n){
    exact_rules.clear();prefix_rules.clear();
    const char* end=data+n;int count=0;
    while(data<end) {
        const char* z=(const char*)memchr(data,0,end-data);
        int f,id,mode;
        if(sscanf(data,"%d %d %d",&f,&id,&mode)!=3)return -1;
        string key=norm(z+1);data=z+2+std::strlen(z+1);
        Rule r{f,id,key,(bool)mode};
        if(mode)prefix_rules[key.substr(0,3)].push_back(r);else exact_rules[key].push_back(r);
        ++count;
    }
    return count;
}
static int overlap(const vector<int64_t>& x,const vector<int64_t>& y){
    int n=0;
    for(auto a:x)n+=std::find(y.begin(),y.end(),a)!=y.end();
    return n;
}
static bool stem_match(const string& a,const string& b){
    if(a==b)return true;
    if(a.size()<5 || b.size()<5)return false;
    auto k=std::min(a.size(),b.size());size_t i=0;while(i<k&&a[i]==b[i])++i;
    return i>=4 && i*5>=4*k;
}
static int compare_intent(const Parsed& q,const Parsed& t,float* o){
    int at=0,requested=0,stated=0,match=0,conflict=0,silent=0;
    for(int f=0;f<NF;++f){
        auto &a=q.value[f],&b=t.value[f];int n=overlap(a,b);
        o[at++]=a.empty()?0: b.empty()?-1: n?(float)n/a.size():-2;
        o[at++]=std::min(4,(int)b.size());
        requested+=!a.empty();stated+=!b.empty();match+=n>0;
        conflict+=!a.empty()&&!b.empty()&&!n;silent+=!a.empty()&&b.empty();
    }
    o[at++]=requested;o[at++]=stated;o[at++]=match;
    o[at++]=conflict;o[at++]=silent;o[at++]=(match-1.6f*conflict-.22f*silent)/std::max(1,requested);
    int h=0,tail=0,onlytail=0,first_head=0,first_tail=0;
    for(size_t i=0;i<q.content.size();++i){
        auto& term=q.content[i].first;bool head=false,other=false;
        for(auto& v:t.content)if(stem_match(term,v.first)){
            if(t.compat<0||v.second<t.compat)head=true;else other=true;
        }
        h+=head;tail+=other;onlytail+=other&&!head;
        if(i==0){first_head=head;first_tail=other&&!head;}
    }
    int nq=std::max(1,(int)q.content.size());
    o[at++]=(float)h/nq;o[at++]=(float)tail/nq;o[at++]=(float)onlytail/nq;o[at++]=first_head;o[at++]=first_tail;
    o[at++]=q.compat>=0;o[at++]=t.compat>=0;
    o[at++]=q.first_accessory<100000;o[at++]=t.first_accessory<100000;
    o[at++]=(!q.value[PRODUCT].empty()&&q.value[ACCESSORY].empty()&&t.first_accessory<t.first_product);
    o[at++]=(t.compat>=0 && t.first_brand>t.compat && t.first_brand<100000);
    o[at++]=(q.compat>=0 && q.first_brand>q.compat && q.first_brand<100000);
    o[at++]=(t.compat>=0 && t.first_product>t.compat && t.first_product<100000);
    return at;
}
extern "C" int intent_batch(const char* data,size_t n,float* out,int width) {
    const char* end=data+n;string last;Parsed q;int rows=0;
    while(data<end){
        const char* a=(const char*)memchr(data,0,end-data);
        const char* b=(const char*)memchr(a+1,0,end-a-1);
        std::string_view qs(data,a-data);
        if(!rows||qs!=last){q=parse(qs);last=qs;}
        auto t=parse(std::string_view(a+1,b-a-1));
        if(compare_intent(q,t,out+width*rows)!=width)return -1;
        ++rows;data=b+1;
    }
    return rows;
}
