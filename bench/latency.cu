// M2: GPU pointer-chase latency over footprints (cudaMalloc, malloc via ATS, cudaMallocManaged) and strides.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <random>
#include <cuda_runtime.h>
#define CK(x) do{cudaError_t e=(x); if(e!=cudaSuccess){printf("ERR %s @%d: %s\n",#x,__LINE__,cudaGetErrorString(e)); exit(1);} }while(0)

__global__ void chase(const unsigned long long* a, long iters, unsigned long long* out, long long* cyc){
  unsigned long long j=0;
  for(long i=0;i<2048;i++) j=a[j];          // warm
  long long t0=clock64();
  for(long i=0;i<iters;i++) j=a[j];
  long long t1=clock64();
  out[0]=j; cyc[0]=t1-t0;
}
// random cyclic permutation over 'nodes' entries spaced 'stride' bytes apart
static void build(unsigned long long* h, size_t footprint, size_t stride){
  size_t nodes=footprint/stride, step=stride/8;
  std::vector<size_t> idx(nodes); for(size_t i=0;i<nodes;i++) idx[i]=i;
  std::mt19937_64 rng(42); std::shuffle(idx.begin()+1,idx.end(),rng);
  for(size_t i=0;i<nodes;i++) h[idx[i]*step]=idx[(i+1)%nodes]*step;
}
int main(){
  unsigned long long* out; long long* cyc; CK(cudaMalloc(&out,8)); CK(cudaMalloc(&cyc,8));
  int clk; cudaDeviceGetAttribute(&clk,cudaDevAttrClockRate,0);
  cudaEvent_t e0,e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
  struct Cfg{size_t fp, stride;};
  std::vector<Cfg> cf;
  for(size_t fp: {(size_t)16<<10,(size_t)128<<10,(size_t)1<<20,(size_t)8<<20,(size_t)16<<20,(size_t)32<<20,(size_t)64<<20,(size_t)256<<20,(size_t)1<<30,(size_t)4<<30})
    cf.push_back({fp,128});
  for(size_t st: {(size_t)4096,(size_t)65536,(size_t)2<<20}) cf.push_back({(size_t)4<<30,st});
  const char* kinds[]={"cudaMalloc","malloc_ATS","managed"};
  for(int k=0;k<3;k++) for(auto c:cf){
    if(k>0 && !(c.fp==((size_t)8<<20) || c.fp==((size_t)1<<30) || c.fp==((size_t)4<<30))) continue;
    unsigned long long *d=nullptr,*h=(unsigned long long*)malloc(c.fp);
    build(h,c.fp,c.stride);
    if(k==0){ CK(cudaMalloc(&d,c.fp)); CK(cudaMemcpy(d,h,c.fp,cudaMemcpyHostToDevice)); }
    else if(k==1){ d=h; }
    else { CK(cudaMallocManaged(&d,c.fp)); memcpy(d,h,c.fp); }
    long iters=200000;
    cudaEventRecord(e0); chase<<<1,1>>>(d,iters,out,cyc); cudaEventRecord(e1); CK(cudaEventSynchronize(e1));
    float ms; cudaEventElapsedTime(&ms,e0,e1); long long cy; CK(cudaMemcpy(&cy,cyc,8,cudaMemcpyDeviceToHost));
    printf("{\"test\":\"chase\",\"mem\":\"%s\",\"footprint_KiB\":%zu,\"stride\":%zu,\"ns\":%.1f,\"cycles\":%.0f,\"clk_mhz_attr\":%d}\n",
      kinds[k],c.fp>>10,c.stride,ms*1e6/iters,(double)cy/iters,clk/1000);
    fflush(stdout);
    if(k==0) cudaFree(d); else if(k==2) cudaFree(d);
    free(h);
  }
}
