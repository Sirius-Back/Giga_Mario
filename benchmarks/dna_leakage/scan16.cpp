// Float32 selective scan for the fixed state width of Caduceus-PH.
#include <cmath>
#include <cstddef>

extern "C" void scan16(int batch, int length, int width, const float* step,
                       const float* a, const float* b, const float* c,
                       const float* u, float* out) {
    #pragma omp parallel for schedule(static)
    for (int i=0; i<batch*width; ++i) {
        const int offset=(i/width)*length;
        const float* ac=a+(i%width)*16;
        float h[16]={};
        for (int j=0; j<length; ++j) {
            const std::size_t p=std::size_t(i)*length+j;
            const int pos=(offset+j)*16;
            const float dt=step[p], x=u[p];
            float total=0;
            #pragma omp simd reduction(+:total)
            for (int k=0; k<16; ++k) {
                h[k]=std::exp(ac[k]*dt)*h[k]+(dt*b[pos+k])*x;
                total+=h[k]*c[pos+k];
            }
            out[p]=total;
        }
    }
}
