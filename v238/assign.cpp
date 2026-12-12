// Two-colour subset partition and its exact marginals by reverse accumulation.
// Single-threaded. Tensor coordinates are [number of opens, number of contacts].
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
extern "C" int assign(
  int nq, const int32_t *end, const int32_t *counts,
  int maxo, int maxc, const double *weights,
  const double *lo, const double *lc,
  double *expected_o, double *expected_c, double *logz) {
  std::vector<double> table, adjoint, x, y;
  for (int q=0; q<nq; ++q) {
    const int base=q? end[q-1]:0;
    const int rows=end[q]-base;
    const bool prediction=maxo>0;
    const int O=prediction? std::min(maxo,rows) : counts[2*q];
    const int C=prediction? std::min(maxc,rows) : counts[2*q+1];
    if (O<0||C<0||(!prediction && O+C>rows)) return q+1;
    const int stride=C+1,size=(O+1)*stride;
    table.resize((rows+1)*size);
    std::fill_n(table.data(),size,0.);
    table[0]=1.;
    x.resize(rows); y.resize(rows);
    for (int i=0; i<rows; ++i) {
      x[i]=std::exp(lo[base+i]); y[i]=std::exp(lc[base+i]);
      const auto* prior=table.data()+i*size;
      auto* now=table.data()+(i+1)*size;
      for (int k=0; k<size; ++k) {
        double p=prior[k];
        if (k>=stride) p+=x[i]*prior[k-stride];
        if (k%stride)  p+=y[i]*prior[k-1];
        now[k]=p;
      }
    }
    const auto* normalizer=table.data()+rows*size;
    adjoint.assign(size,0.);
    if (!prediction) {
      const auto z=normalizer[size-1];
      if (!(z>0 && std::isfinite(z))) return q+1;
      logz[q]=std::log(z);
      adjoint[size-1]=1./z;
    } else {
      for (int o=0;o<=O;++o) {
        for (int c=0;c<=C && o+c<=rows;++c) {
          const auto prior=weights[(q*(maxo+1)+o)*(maxc+1)+c];
          if (prior==0.) continue;
          const auto z=normalizer[o*stride+c];
          if (!(z>0 && std::isfinite(z))) return q+1;
          adjoint[o*stride+c]=prior/z;
        }
      }
    }
    // Derivatives with respect to the two row log-weights. Traversing the
    // mixed state index in ascending order permits an in-place adjoint.
    for (int i=rows-1; i>=0; --i) {
      const auto* prior=table.data()+i*size;
      double o=0.,c=0.;
      for (int k=0;k<size;++k) {
        if (k+stride<size) {
          const double a=adjoint[k+stride]*x[i];
          o+=prior[k]*a;
          adjoint[k]+=a;
        }
        if (k%stride<C) {
          const double a=adjoint[k+1]*y[i];
          c+=prior[k]*a;
          adjoint[k]+=a;
        }
      }
      expected_o[base+i]=o; expected_c[base+i]=c;
    }
  }
  return 0;
}
