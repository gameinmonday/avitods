#include <algorithm>
#include <cmath>
#include <cstdint>

static uint32_t mix(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    return x ^ (x >> 16);
}

struct Writer {
    int *index;
    float *value;
    int pos = 0;
    void dense(int tag, int a, int b, float weight = 1.f) {
        uint32_t h = mix(tag * 0x9e3779b9U + a * 0x85ebca6bU + b);
        index[pos] = h & 16383;
        value[pos++] = h >> 31 ? -weight : weight;
    }
    void lexical(int tag, int a, int b, float weight = 1.f) {
        uint32_t h = mix(tag * 0x9e3779b9U + a * 0x85ebca6bU + b);
        index[pos] = 16384 + (h & 524287);
        value[pos++] = h >> 31 ? -weight : weight;
    }
};

extern "C" int encode(const int *q, const int *t, const int *query_id, const int* bins,
                      const int *category, int n, int n_bins,
                      int *indptr, int *index, float *value) {
    Writer f{index,value};
    indptr[0] = 0;
    for (int row = 0; row < n; row++, q += 8, t += 12, bins += n_bins) {
        int cat = category[row], id = query_id[row];
        for (int k = 0; k < n_bins; k++) {
            f.dense(3 + k, bins[k], 0);
            f.dense(80 + k, bins[k], cat, .65f);
        }
        // Calibrate the popularity prior jointly with relative price and textual match.
        f.dense(200, bins[0], bins[2]);
        f.dense(201, bins[0], bins[7]);
        f.dense(202, bins[0], bins[12]);
        int nt = 0, nq = 0;
        while (nt < 12 && t[nt]) nt++;
        while (nq < 8 && q[nq]) nq++;
        for (int j = 0; j < nt; j++) {
            int b = t[j];
            if (b < 2) continue;
            bool matched = std::find(q, q + nq, b) != q + nq;
            f.lexical(1,b,0);
            f.lexical(2,b,cat,.8f);
            f.lexical(3,b,matched,.75f);
            f.lexical(4,b,std::min(j,3),.45f);
            if (j) f.lexical(5,t[j-1],b,.8f);
            f.lexical(6,id,b,.5f);
            f.lexical(7,b,bins[2]/2,.45f);
        }
        for (int i = 0; i < nq; i++) {
            int a = q[i];
            if (a < 2) continue;
            bool matched = std::find(t, t + nt, a) != t + nt;
            if (matched) f.lexical(9,a,0,1.3f);
            for (int j = 0; j < nt; j++) {
                if(t[j]>=2) f.lexical(10,a,t[j],.7f);
            }
            // Query-specific price, recency and click-prior preferences.
            for (int k: {0,2,3,4,5,7,9,13}) {
                f.lexical(32+k,a,bins[k],.8f);
            }
        }
        for (int k: {0,2,3,4,5,7,9,13})
            f.lexical(55+k,id,bins[k],.6f);
        indptr[row+1] = f.pos;
    }
    return f.pos;
}
