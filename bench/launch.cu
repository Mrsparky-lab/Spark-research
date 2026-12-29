// M6: per-kernel cost of chains of tiny kernels: eager vs CUDA graph vs eager+PDL vs graph+PDL.
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#define CK(x) do{cudaError_t e=(x); if(e!=cudaSuccess){printf("ERR %s @%d: %s\n",#x,__LINE__,cudaGetErrorString(e)); exit(1);} }while(0)

__global__ void tiny(float* p, int pdl){
  if(pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
  if(threadIdx.x==0 && blockIdx.x==0) p[0]+=1.f;
  if(pdl) asm volatile("griddepcontrol.launch_dependents;");
}
// "work" kernel: ~5 us of ALU per block on all SMs, to show overlap of PDL prologue
__global__ void work(float* p, int pdl, int spin){
  float x=threadIdx.x;
  for(int i=0;i<spin;i++) x=x*1.0000001f+0.5f;
  if(pdl) asm volatile("griddepcontrol.launch_dependents;");
  if(pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
  if(x==-1.f) p[1]=x;
  if(threadIdx.x==0 && blockIdx.x==0) p[0]+=1.f;
}

static void launch(cudaStream_t s, float* p, bool pdl, int kind, int blocks, int spin){
  cudaLaunchConfig_t cfg={}; cfg.gridDim=dim3(blocks); cfg.blockDim=dim3(kind?256:32); cfg.stream=s;
  cudaLaunchAttribute at[1]; at[0].id=cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed=1;
  if(pdl){ cfg.attrs=at; cfg.numAttrs=1; }
  if(kind==0) CK(cudaLaunchKernelEx(&cfg,tiny,p,(int)pdl));
  else CK(cudaLaunchKernelEx(&cfg,work,p,(int)pdl,spin));
}

int main(){
  float* p; CK(cudaMalloc(&p,64)); cudaStream_t s; CK(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
  cudaEvent_t e0,e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
  int sms; cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,0);
  struct K{int kind,blocks,spin; const char* nm;} ks[]={{0,1,0,"empty_1blk"},{1,48,0,"empty_48blk_256t"},{1,96,2000,"work_96blk_~us"}};
  for(auto k: ks) for(int n: {100,1000}) for(int mode=0;mode<4;mode++){
    bool pdl = mode&1, graph = mode&2;
    cudaGraphExec_t ge=nullptr;
    if(graph){ cudaGraph_t g; CK(cudaStreamBeginCapture(s,cudaStreamCaptureModeGlobal)); for(int i=0;i<n;i++) launch(s,p,pdl,k.kind,k.blocks,k.spin); CK(cudaStreamEndCapture(s,&g)); CK(cudaGraphInstantiate(&ge,g,0)); cudaGraphDestroy(g); }
    float best=1e30;
    for(int t=0;t<7;t++){
      CK(cudaStreamSynchronize(s));
      cudaEventRecord(e0,s);
      if(graph) CK(cudaGraphLaunch(ge,s)); else for(int i=0;i<n;i++) launch(s,p,pdl,k.kind,k.blocks,k.spin);
      cudaEventRecord(e1,s); CK(cudaEventSynchronize(e1)); float ms; cudaEventElapsedTime(&ms,e0,e1); if(t>0&&ms<best) best=ms; }
    // host-side submit cost for eager
    printf("{\"test\":\"launch\",\"kernel\":\"%s\",\"n\":%d,\"mode\":\"%s%s\",\"us_per_kernel\":%.2f}\n",k.nm,n,graph?"graph":"eager",pdl?"+pdl":"",best*1e3/n);
    fflush(stdout);
    if(ge) cudaGraphExecDestroy(ge);
  }
  // single-kernel solo time (launch->complete) for a 1-block empty kernel, sync each time
  float best=1e30; for(int t=0;t<200;t++){ cudaEventRecord(e0,s); launch(s,p,false,0,1,0); cudaEventRecord(e1,s); cudaEventSynchronize(e1); float ms; cudaEventElapsedTime(&ms,e0,e1); if(ms<best)best=ms; }
  printf("{\"test\":\"launch\",\"kernel\":\"empty_1blk\",\"n\":1,\"mode\":\"solo_event_span\",\"us_per_kernel\":%.2f}\n",best*1e3);
  return 0;
}
