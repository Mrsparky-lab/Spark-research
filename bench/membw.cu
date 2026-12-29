// M1: GPU memory bandwidth on GB10. Read / write / copy / triad streaming kernels + cudaMemcpy D2D/H2D/D2H.
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#define CK(x) do{cudaError_t e=(x); if(e!=cudaSuccess){printf("ERR %s @%d: %s\n",#x,__LINE__,cudaGetErrorString(e)); exit(1);} }while(0)

__global__ void k_read(const float4* __restrict__ a, size_t n, float* out){
  float4 acc = make_float4(0,0,0,0);
  for(size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x;i<n;i+=(size_t)gridDim.x*blockDim.x){
    float4 v=__ldg(&a[i]); acc.x+=v.x; acc.y+=v.y; acc.z+=v.z; acc.w+=v.w; }
  if(acc.x+acc.y+acc.z+acc.w==1234.5f) out[0]=acc.x;
}
__global__ void k_write(float4* a, size_t n){
  for(size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x;i<n;i+=(size_t)gridDim.x*blockDim.x) a[i]=make_float4(1,2,3,4);
}
__global__ void k_copy(const float4* __restrict__ a, float4* b, size_t n){
  for(size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x;i<n;i+=(size_t)gridDim.x*blockDim.x) b[i]=a[i];
}
__global__ void k_triad(const float4* __restrict__ a, const float4* __restrict__ b, float4* c, float s, size_t n){
  for(size_t i=blockIdx.x*(size_t)blockDim.x+threadIdx.x;i<n;i+=(size_t)gridDim.x*blockDim.x){
    float4 x=a[i], y=b[i]; c[i]=make_float4(x.x+s*y.x,x.y+s*y.y,x.z+s*y.z,x.w+s*y.w);} }

int main(int argc,char**argv){
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p,0));
  int pma=0, pmauhpt=0, l2=0, smpb=0;
  cudaDeviceGetAttribute(&pma,cudaDevAttrPageableMemoryAccess,0);
  cudaDeviceGetAttribute(&pmauhpt,cudaDevAttrPageableMemoryAccessUsesHostPageTables,0);
  cudaDeviceGetAttribute(&l2,cudaDevAttrL2CacheSize,0);
  cudaDeviceGetAttribute(&smpb,cudaDevAttrMaxSharedMemoryPerBlockOptin,0);
  printf("{\"dev\":\"%s\",\"sm\":%d,\"cc\":\"%d.%d\",\"l2_bytes\":%d,\"smem_optin\":%d,\"pageable_access\":%d,\"uses_host_pt\":%d,\"async_engines\":%d,\"clock_khz\":%d}\n",
    p.name,p.multiProcessorCount,p.major,p.minor,l2,smpb,pma,pmauhpt,p.asyncEngineCount,0);
  size_t sizesMiB[]={4,16,64,256,1024,4096,16384};
  float *out; CK(cudaMalloc(&out,4));
  cudaEvent_t e0,e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
  int blocks=p.multiProcessorCount*8, th=512;
  for(size_t mib: sizesMiB){
    size_t bytes=mib<<20, n=bytes/16;
    float4 *a,*b,*c; CK(cudaMalloc(&a,bytes)); CK(cudaMalloc(&b,bytes)); CK(cudaMalloc(&c,bytes));
    k_write<<<blocks,th>>>(a,n); k_write<<<blocks,th>>>(b,n); CK(cudaDeviceSynchronize());
    int reps = mib<=64? 200 : (mib<=1024? 20 : 5);
    auto run=[&](const char*name,int kind,double mult){
      double best=1e30;
      for(int t=0;t<3;t++){
        cudaEventRecord(e0);
        for(int r=0;r<reps;r++){
          if(kind==0) k_read<<<blocks,th>>>(a,n,out);
          else if(kind==1) k_write<<<blocks,th>>>(c,n);
          else if(kind==2) k_copy<<<blocks,th>>>(a,c,n);
          else if(kind==3) k_triad<<<blocks,th>>>(a,b,c,3.0f,n);
          else if(kind==4) cudaMemcpyAsync(c,a,bytes,cudaMemcpyDeviceToDevice);
        }
        cudaEventRecord(e1); cudaEventSynchronize(e1); float ms; cudaEventElapsedTime(&ms,e0,e1);
        if(ms<best) best=ms;
      }
      CK(cudaGetLastError());
      printf("{\"test\":\"gpu_%s\",\"MiB\":%zu,\"GBps\":%.1f}\n",name,mib,mult*bytes*reps/(best/1e3)/1e9);
    };
    run("read",0,1); run("write",1,1); run("copy",2,2); run("triad",3,3); run("memcpyD2D",4,2);
    cudaFree(a); cudaFree(b); cudaFree(c);
  }
  // H2D / D2H with pinned and pageable host buffers (1 GiB)
  size_t bytes=1ull<<30; void *d, *hp, *hu; CK(cudaMalloc(&d,bytes)); CK(cudaMallocHost(&hp,bytes)); hu=malloc(bytes); memset(hu,1,bytes); memset(hp,1,bytes);
  auto cp=[&](const char*nm, void*dst, void*src){ double best=1e30; for(int t=0;t<5;t++){ cudaEventRecord(e0); CK(cudaMemcpy(dst,src,bytes,cudaMemcpyDefault)); cudaEventRecord(e1); cudaEventSynchronize(e1); float ms; cudaEventElapsedTime(&ms,e0,e1); if(ms<best)best=ms;} printf("{\"test\":\"%s\",\"MiB\":1024,\"GBps\":%.1f}\n",nm,bytes/(best/1e3)/1e9); };
  cp("H2D_pinned",d,hp); cp("D2H_pinned",hp,d); cp("H2D_pageable",d,hu); cp("D2H_pageable",hu,d);
  // GPU kernel reading pageable malloc memory directly via ATS (1 GiB) and pinned host memory
  if(pma){ double best=1e30; for(int t=0;t<3;t++){ cudaEventRecord(e0); for(int r=0;r<5;r++) k_read<<<blocks,th>>>((float4*)hu,bytes/16,out); cudaEventRecord(e1); cudaEventSynchronize(e1); float ms; cudaEventElapsedTime(&ms,e0,e1); if(ms<best)best=ms;} CK(cudaGetLastError()); printf("{\"test\":\"gpu_read_pageable_malloc_ATS\",\"MiB\":1024,\"GBps\":%.1f}\n",5.0*bytes/(best/1e3)/1e9); }
  { double best=1e30; for(int t=0;t<3;t++){ cudaEventRecord(e0); for(int r=0;r<5;r++) k_read<<<blocks,th>>>((float4*)hp,bytes/16,out); cudaEventRecord(e1); cudaEventSynchronize(e1); float ms; cudaEventElapsedTime(&ms,e0,e1); if(ms<best)best=ms;} CK(cudaGetLastError()); printf("{\"test\":\"gpu_read_pinned_host\",\"MiB\":1024,\"GBps\":%.1f}\n",5.0*bytes/(best/1e3)/1e9); }
  return 0;
}
