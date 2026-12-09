#include "../text_kernel.cpp"

namespace v9phrase {

struct Phrase {
    vector<string> tokens;
    int numbers = 0;
};

static bool number(const string &x) {
    return !x.empty() && x[0] >= '0' && x[0] <= '9';
}

static const std::unordered_map<string,string> aliases = {
    {"aifon","iphone"}, {"aifony","iphone"}, {"ifon","iphone"}, {"epl","apple"}, {"eppl","apple"},
    {"aipad","ipad"}, {"aipod","ipod"}, {"makbuk","macbook"},
    {"syaomi","xiaomi"}, {"ksiaomi","xiaomi"}, {"khiaomi","xiaomi"},
     {"galaksi","galaxy"}, {"khuavei","huawei"}, {"khonor","honor"},
    {"geifors","geforce"}, {"dzheifors","geforce"},
    {"mercedesbenz","mercedes"}, {"mersedes","mercedes"}, {"bmv","bmw"}, {"folksvagen","volkswagen"},
    {"pleistation","playstation"}, {"pleisteishn","playstation"}, {"iksboks","xbox"}, {"soni","sony"},
     {"maks","max"}, {"plyus","plus"},  {"lait","lite"},
    {"kh","x"}, {"iks","x"},  {"gbait","gb"}, {"tbait","tb"},
    {"dyuimov","inch"}, {"dyuima","inch"}
};

static Phrase parse(const std::string_view input) {
    Phrase result;
    u32string chunk;
    int kind = 0;
    auto flush = [&]() {
        if (chunk.empty()) return;
        string word = latin(chunk, chunk.size());
        auto it = aliases.find(word);
        if (it != aliases.end()) word = it->second;
        else {
            auto common = ::aliases.find(word);
            if (common != ::aliases.end()) word = common->second;
        }
        if (!word.empty()) {
            result.numbers += number(word);
            result.tokens.push_back(std::move(word));
        }
        chunk.clear();
    };
    for (char32_t c : decode(input)) {
        if (c >= U'А' && c <= U'Я') c += 32;
        if (c >= U'A' && c <= U'Z') c += 32;
        if (c == U'Ё' || c == U'ё') c = U'е';
        if (c == U'×' || c == U'*') c = U'x';
        const int next = digit(c) ? 2 : (russian(c) || (c >= U'a' && c <= U'z')) ? 1 : 0;
        if (next != kind || !next) flush();
        kind = next;
        if (next) chunk.push_back(c);
    }
    flush();
    // Sizes often mix Cyrillic х, Latin x and the multiplication sign.
    for (size_t i=1; i+1<result.tokens.size(); ++i) {
        if (result.tokens[i]=="h" && number(result.tokens[i-1]) && number(result.tokens[i+1])) result.tokens[i]="x";
    }
    return result;
}

static float relevance(const Phrase &query, const Phrase &title) {
    const auto &q = query.tokens, &t = title.tokens;
    if (q.size() < 2 || t.empty()) return 0;
    int longest = 0, number_matches = 0, conflicts = 0;
    for (size_t i = 0; i < q.size(); ++i) {
        bool correct = false, rival = false;
        for (size_t j = 0; j < t.size(); ++j) {
            if (q[i] == t[j]) {
                int matched = 1;
                while (i+matched < q.size() && j+matched < t.size() && q[i+matched] == t[j+matched]) ++matched;
                longest = std::max(longest,matched);
            }
            if (!number(q[i]) || !number(t[j])) continue;
            const bool left = i && j && q[i-1] == t[j-1];
            const bool right = i+1 < q.size() && j+1 < t.size() && q[i+1] == t[j+1];
            if (!(left || right)) continue;
            if (t[j] == q[i]) correct = true;
            // Volumes and generic units on the right can be duplicated. Only a shared
            // nonnumeric prefix makes an alternative number an explicit contradiction.
            if (left && !number(q[i-1]) && q[i-1].size() >= 2 && t[j] != q[i]) rival = true;
        }
        number_matches += correct;
        conflicts += rival && !correct;
    }
    const float coverage = longest >= 2 ? static_cast<float>(longest)/q.size() : 0.f;
    return .35f*coverage + .65f*number_matches/std::max(query.numbers,1)
           + .20f*(query.numbers && longest == static_cast<int>(q.size()))
           - .65f*conflicts/std::max(query.numbers,1);
}
}

extern "C" int v9_phrase_scores(const char *buf, size_t size, float *out, int rows) {
    const char *end = buf + size, *at = buf;
    std::string_view previous;
    v9phrase::Phrase query;
    for (int i=0; i<rows; ++i) {
        const char *qe = static_cast<const char*>(std::memchr(at,0,end-at));
        if (!qe) return -1;
        std::string_view q(at,qe-at);
        const char *ts = qe+1, *te = static_cast<const char*>(std::memchr(ts,0,end-ts));
        if (!te) return -1;
        if (q != previous) { query = v9phrase::parse(q); previous = q; }
        out[i] = v9phrase::relevance(query, v9phrase::parse(std::string_view(ts,te-ts)));
        at = te+1;
    }
    return at==end ? rows : -1;
}
