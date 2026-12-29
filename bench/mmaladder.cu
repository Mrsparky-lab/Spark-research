// M4: tensor-core throughput ladder on sm_121a. Register-resident mma.sync, no memory traffic.
// Each warp runs CH independent accumulator chains; FLOPs = 2*M*N*K per mma.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cuda_runtime.h>
#include <ctime>
#define CK(x) do{cudaError_t e=(x); if(e!=cudaSuccess){printf("ERR %s @%d: %s\n",#x,__LINE__,cudaGetErrorString(e)); exit(1);} }while(0)
#ifndef CH
#define CH 8
#endif

template<int KIND> struct Op;
// 0 bf16 m16n8k16 f32 acc
template<> struct Op<0>{ static constexpr int M=16,N=8,K=16; static constexpr const char* name="bf16_m16n8k16_f32acc";
  __device__ static void run(float(&d)[4],const uint32_t(&a)[4],const uint32_t(&b)[2]){
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1])); } };
// 1 fp16 f32 acc
template<> struct Op<1>{ static constexpr int M=16,N=8,K=16; static constexpr const char* name="fp16_m16n8k16_f32acc";
  __device__ static void run(float(&d)[4],const uint32_t(&a)[4],const uint32_t(&b)[2]){
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1])); } };
// 2 fp16 f16 acc (d packed in 2 regs; reuse d[0],d[1] bit-cast)
template<> struct Op<2>{ static constexpr int M=16,N=8,K=16; static constexpr const char* name="fp16_m16n8k16_f16acc";
  __device__ static void run(float(&d)[4],const uint32_t(&a)[4],const uint32_t(&b)[2]){
    uint32_t* u=reinterpret_cast<uint32_t*>(d);
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
      :"+r"(u[0]),"+r"(u[1]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1])); } };
// 3 plain FP8 e4m3 (legacy sm_89 form)
template<> struct Op<3>{ static constexpr int M=16,N=8,K=32; static constexpr const char* name="fp8_e4m3_plain_m16n8k32";
  __device__ static void run(float(&d)[4],const uint32_t(&a)[4],const uint32_t(&b)[2]){
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1])); } };
// 4 kind::f8f6f4 (no block scale, sm_120a form)
template<> struct Op<4>{ static constexpr int M=16,N=8,K=32; static constexpr const char* name="fp8_e4m3_kind_f8f6f4_noscale";
  __device__ static void run(float(&d)[4],const uint32_t(&a)[4],const uint32_t(&b)[2]){
    asm volatile("mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1])); } };
// 5 kind::mxf8f6f4 block_scale with unit (ue8m0 = 0x7F) scales
template<> struct Op<5>{ static constexpr int M=16,N=8,K=32; static constexpr const char* name="fp8_e4m3_mxf8f6f4_blockscale_unit";
  __device__ static void run(float(&d)[4],const uint32_t(&a)[4],const uint32_t(&b)[2]){
    const uint32_t s=0x7F7F7F7Fu; const uint16_t z=0;
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
      :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]),"r"(s),"h"(z),"h"(z),"r"(s),"h"(z),"h"(z)); } };
// 6 mxf8f6f4 with e2m1 operands (FP4 stored one per byte)
template<> struct Op<6>{ static constexpr int M=16,N=8,K=32; static constexpr const char* name="fp4_e2m1_mxf8f6f4_blockscale_bytepadded";
  __device__ static void run(float(&d)[4],const uint32_t(&a)[4],const uint32_t(&b)[2]){
    const uint32_t s=0x7F7F7F7Fu; const uint16_t z=0;
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e2m1.f32.ue8m0 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
      :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]),"r"(s),"h"(z),"h"(z),"r"(s),"h"(z),"h"(z)); } };
// 7 mxf4nvf4 NVFP4 (ue4m3 scale, 4X) packed m16n8k64
template<> struct Op<7>{ static constexpr int M=16,N=8,K=64; static constexpr const char* name="nvfp4_mxf4nvf4_4X_ue4m3_m16n8k64";
  __device__ static void run(float(&d)[4],const uint32_t(&a)[4],const uint32_t(&b)[2]){
    const uint32_t s=0x38383838u; const uint16_t z=0;
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
      :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]),"r"(s),"h"(z),"h"(z),"r"(s),"h"(z),"h"(z)); } };
// 8 mxf4 (ue8m0 scale, 2X) packed m16n8k64
template<> struct Op<8>{ static constexpr int M=16,N=8,K=64; static constexpr const char* name="mxfp4_mxf4_2X_ue8m0_m16n8k64";
  __device__ static void run(float(&d)[4],const uint32_t(&a)[4],const uint32_t(&b)[2]){
    const uint32_t s=0x7F7F7F7Fu; const uint16_t z=0;
    asm volatile("mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%12},{%13},{%14,%15};"
      :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]),"r"(s),"h"(z),"h"(z),"r"(s),"h"(z),"h"(z)); } };
// 9 int8 m16n8k32 s32
template<> struct Op<9>{ static constexpr int M=16,N=8,K=32; static constexpr const char* name="int8_m16n8k32_s32acc";
  __device__ static void run(float(&d)[4],const uint32_t(&a)[4],const uint32_t(&b)[2]){
    uint32_t* u=reinterpret_cast<uint32_t*>(d);
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      :"+r"(u[0]),"+r"(u[1]),"+r"(u[2]),"+r"(u[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1])); } };
// 10 tf32 m16n8k8
template<> struct Op<10>{ static constexpr int M=16,N=8,K=8; static constexpr const char* name="tf32_m16n8k8_f32acc";
  __device__ static void run(float(&d)[4],const uint32_t(&a)[4],const uint32_t(&b)[2]){
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1])); } };

// 11 plain FP8 with f16 accumulate
template<> struct Op<11>{ static constexpr int M=16,N=8,K=32; static constexpr const char* name="fp8_e4m3_plain_m16n8k32_f16acc";
  __device__ static void run(float(&d)[4],const uint32_t(&a)[4],const uint32_t(&b)[2]){
    uint32_t* u=reinterpret_cast<uint32_t*>(d);
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
      :"+r"(u[0]),"+r"(u[1]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1])); } };

template<int KIND> __global__ void bench(int iters, float* out, uint32_t seed){
  uint32_t a[4], b[2]; float d[CH][4];
  // small, finite operand bit patterns (0x38 = 1.0 in e4m3-ish; keep values sane for all types)
  uint32_t v = 0x3C003C00u ^ (seed & 0x00010001u) ^ ((threadIdx.x&1)<<16);
  if(KIND==3||KIND==4||KIND==5||KIND==11) v=0x30303030u; if(KIND==6||KIND==7||KIND==8) v=0x22222222u; if(KIND==9) v=0x01010101u;
  #pragma unroll
  for(int i=0;i<4;i++) a[i]=v; b[0]=v; b[1]=v;
  #pragma unroll
  for(int c=0;c<CH;c++){ d[c][0]=d[c][1]=d[c][2]=d[c][3]=0.f; }
  for(int it=0;it<iters;it++){
    #pragma unroll
    for(int c=0;c<CH;c++) Op<KIND>::run(d[c],a,b);
  }
  float s=0; 
  #pragma unroll
  for(int c=0;c<CH;c++) s+=d[c][0]+d[c][1]+d[c][2]+d[c][3];
  if(s==-1.2345f) out[0]=s;
}

template<int KIND> void go(int sms, int wpb, int bps, int iters, float* out){
  cudaEvent_t e0,e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
  int blocks=sms*bps; int th=wpb*32;
  bench<KIND><<<blocks,th>>>(iters/10,out,1); CK(cudaDeviceSynchronize());
  float best=1e30;
  for(int t=0;t<5;t++){ cudaEventRecord(e0); bench<KIND><<<blocks,th>>>(iters,out,1); cudaEventRecord(e1); CK(cudaEventSynchronize(e1)); float ms; cudaEventElapsedTime(&ms,e0,e1); if(ms<best)best=ms; }
  double flops=2.0*Op<KIND>::M*Op<KIND>::N*Op<KIND>::K*(double)CH*iters*blocks*wpb;
  int clk=0; // report SM clock read via nvml separately
  double ns_per=best*1e6/((double)iters*CH);
  printf("{\"test\":\"mma\",\"kind\":\"%s\",\"blocks\":%d,\"warps_per_block\":%d,\"chains\":%d,\"TFLOPS\":%.2f,\"ms\":%.2f,\"ns_per_mma_per_warp\":%.2f}\n",Op<KIND>::name,blocks,wpb,CH,flops/(best/1e3)/1e12,best,ns_per);
  fflush(stdout);
}
int main(int argc,char**argv){
  float* out; CK(cudaMalloc(&out,4)); int sms; cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,0);
  int iters= argc>1? atoi(argv[1]) : 20000;
  if(argc>2 && argv[2][0]=='s'){ // soak mode: argv[3] seconds of FP8 (mxf8f6f4 unit) ~0.5 s kernels, print TFLOPS per kernel
    int secs=atoi(argv[3]); cudaEvent_t e0,e1; cudaEventCreate(&e0); cudaEventCreate(&e1); time_t t0=time(0);
    while(time(0)-t0<secs){ cudaEventRecord(e0); bench<5><<<sms*2,128>>>(iters,out,1); cudaEventRecord(e1); CK(cudaEventSynchronize(e1)); float ms; cudaEventElapsedTime(&ms,e0,e1);
      double fl=2.0*16*8*32*(double)CH*iters*sms*2*4; printf("{\"t\":%ld,\"TFLOPS\":%.1f}\n",(long)(time(0)-t0),fl/(ms/1e3)/1e12); fflush(stdout); }
    return 0; }
  if(argc>2){ // latency mode: 1 block, 1 warp
    go<0>(1,1,1,iters,out); go<1>(1,1,1,iters,out); go<2>(1,1,1,iters,out); go<10>(1,1,1,iters,out); go<3>(1,1,1,iters,out); go<11>(1,1,1,iters,out);
    go<4>(1,1,1,iters,out); go<5>(1,1,1,iters,out); go<6>(1,1,1,iters,out); go<7>(1,1,1,iters,out); go<8>(1,1,1,iters,out); go<9>(1,1,1,iters,out); return 0; }
  go<11>(sms,4,2,iters,out); go<11>(sms,4,4,iters,out);
  for(int bps: {1,2,4}){
    int wpb=4;
    go<0>(sms,wpb,bps,iters,out); go<1>(sms,wpb,bps,iters,out); go<2>(sms,wpb,bps,iters,out);
    go<10>(sms,wpb,bps,iters/2,out);
    go<3>(sms,wpb,bps,iters,out); go<4>(sms,wpb,bps,iters,out); go<5>(sms,wpb,bps,iters,out); go<6>(sms,wpb,bps,iters,out);
    go<7>(sms,wpb,bps,iters,out); go<8>(sms,wpb,bps,iters,out); go<9>(sms,wpb,bps,iters,out);
  }
  return 0;
}
