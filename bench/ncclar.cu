// M7b: 2-rank NCCL all-reduce / all-gather latency between the Sparks, no MPI.
// rank 0: ./ncclar 0 <idfile>   (writes unique id to idfile, waits for rank1)
// rank 1: ./ncclar 1 <idfile>   (reads id from idfile)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <nccl.h>
#define CK(x) do{cudaError_t e=(x); if(e!=cudaSuccess){printf("CUDA ERR %s @%d: %s\n",#x,__LINE__,cudaGetErrorString(e)); exit(1);} }while(0)
#define NK(x) do{ncclResult_t r=(x); if(r!=ncclSuccess){printf("NCCL ERR %s @%d: %s\n",#x,__LINE__,ncclGetErrorString(r)); exit(1);} }while(0)
int main(int argc,char**argv){
  int rank=atoi(argv[1]); ncclUniqueId id;
  if(rank==0){ NK(ncclGetUniqueId(&id)); FILE*f=fopen(argv[2],"wb"); fwrite(&id,sizeof(id),1,f); fclose(f); }
  else { FILE*f=fopen(argv[2],"rb"); if(!f||fread(&id,sizeof(id),1,f)!=1){printf("no id\n");return 1;} fclose(f); }
  CK(cudaSetDevice(0)); ncclComm_t comm; NK(ncclCommInitRank(&comm,2,id,rank));
  cudaStream_t s; CK(cudaStreamCreate(&s)); cudaEvent_t e0,e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
  size_t maxb=64<<20; void *a,*b; CK(cudaMalloc(&a,maxb)); CK(cudaMalloc(&b,maxb*2)); CK(cudaMemset(a,0,maxb));
  for(int op=0;op<2;op++){
    for(size_t bytes=256; bytes<=maxb; bytes*=4){
      size_t cnt=bytes/2; // bf16 elements
      int it = bytes<=(1<<20)? 500 : 50;
      for(int w=0;w<20;w++){ if(op==0) NK(ncclAllReduce(a,b,cnt,ncclBfloat16,ncclSum,comm,s)); else NK(ncclAllGather(a,b,cnt,ncclBfloat16,comm,s)); }
      CK(cudaStreamSynchronize(s));
      // eager
      cudaEventRecord(e0,s);
      for(int i=0;i<it;i++){ if(op==0) NK(ncclAllReduce(a,b,cnt,ncclBfloat16,ncclSum,comm,s)); else NK(ncclAllGather(a,b,cnt,ncclBfloat16,comm,s)); }
      cudaEventRecord(e1,s); CK(cudaEventSynchronize(e1)); float ms; cudaEventElapsedTime(&ms,e0,e1);
      // graph
      cudaGraph_t g; cudaGraphExec_t ge; CK(cudaStreamBeginCapture(s,cudaStreamCaptureModeGlobal));
      for(int i=0;i<it;i++){ if(op==0) NK(ncclAllReduce(a,b,cnt,ncclBfloat16,ncclSum,comm,s)); else NK(ncclAllGather(a,b,cnt,ncclBfloat16,comm,s)); }
      CK(cudaStreamEndCapture(s,&g)); CK(cudaGraphInstantiate(&ge,g,0));
      CK(cudaGraphLaunch(ge,s)); CK(cudaStreamSynchronize(s));
      cudaEventRecord(e0,s); CK(cudaGraphLaunch(ge,s)); cudaEventRecord(e1,s); CK(cudaEventSynchronize(e1)); float msg; cudaEventElapsedTime(&msg,e0,e1);
      cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
      if(rank==0) printf("{\"test\":\"nccl_%s\",\"bytes_per_rank\":%zu,\"us_eager\":%.1f,\"us_graph\":%.1f,\"busbw_GBps_eager\":%.2f}\n", op==0?"allreduce":"allgather", bytes, ms*1e3/it, msg*1e3/it,
         (op==0? bytes*1.0 : bytes*1.0)/(ms/it/1e3)/1e9);
      fflush(stdout);
    }
  }
  ncclCommDestroy(comm); return 0;
}
