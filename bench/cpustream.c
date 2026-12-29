// M3: CPU STREAM (copy/scale/add/triad) with OpenMP and a single-thread pointer-chase latency test.
// Build: gcc -O3 -march=native -fopenmp cpustream.c -o cpustream
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <omp.h>
static double now(){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+t.tv_nsec*1e-9; }
int main(int argc,char**argv){
  size_t n = (size_t)(argc>1? atol(argv[1]) : 200000000); // 3 x 1.6 GB
  double *a=aligned_alloc(64,n*8),*b=aligned_alloc(64,n*8),*c=aligned_alloc(64,n*8);
  #pragma omp parallel for
  for(size_t i=0;i<n;i++){a[i]=1;b[i]=2;c[i]=0;}
  double best[4]={1e9,1e9,1e9,1e9};
  for(int k=0;k<6;k++){
    double t=now();
    #pragma omp parallel for
    for(size_t i=0;i<n;i++) c[i]=a[i];
    t=now()-t; if(t<best[0])best[0]=t; t=now();
    #pragma omp parallel for
    for(size_t i=0;i<n;i++) b[i]=3.0*c[i];
    t=now()-t; if(t<best[1])best[1]=t; t=now();
    #pragma omp parallel for
    for(size_t i=0;i<n;i++) c[i]=a[i]+b[i];
    t=now()-t; if(t<best[2])best[2]=t; t=now();
    #pragma omp parallel for
    for(size_t i=0;i<n;i++) a[i]=b[i]+3.0*c[i];
    t=now()-t; if(t<best[3])best[3]=t;
  }
  const char* nm[4]={"copy","scale","add","triad"}; double by[4]={16,16,24,24};
  printf("{\"test\":\"cpu_stream\",\"threads\":%d,\"bind\":\"%s\",\"cpus\":\"%s\"",omp_get_max_threads(),getenv("OMP_PROC_BIND")?getenv("OMP_PROC_BIND"):"none",getenv("OMP_PLACES")?getenv("OMP_PLACES"):"all");
  for(int i=0;i<4;i++) printf(",\"%s_GBps\":%.1f",nm[i],by[i]*n/best[i]/1e9);
  printf("}\n");
  // latency: single thread pointer chase over 1 GiB, 64 B stride random cycle (on whatever core we are pinned to)
  if(argc>2){
    size_t fp=(size_t)1<<30, nodes=fp/64; uint64_t* p=aligned_alloc(4096,fp);
    size_t* idx=malloc(nodes*sizeof(size_t)); for(size_t i=0;i<nodes;i++) idx[i]=i;
    srand(1); for(size_t i=nodes-1;i>1;i--){ size_t j=1+((size_t)rand()*RAND_MAX+rand())%i; size_t t=idx[i]; idx[i]=idx[j]; idx[j]=t; }
    for(size_t i=0;i<nodes;i++) p[idx[i]*8]=idx[(i+1)%nodes]*8;
    size_t sizes[]={(size_t)32<<10,(size_t)1<<20,(size_t)8<<20,(size_t)64<<20,(size_t)1<<30};
    for(int s=0;s<5;s++){
      size_t nn=sizes[s]/64; // build a sub-cycle for smaller footprints
      uint64_t* q=aligned_alloc(4096,sizes[s]); size_t* id2=malloc(nn*sizeof(size_t)); for(size_t i=0;i<nn;i++) id2[i]=i;
      for(size_t i=nn-1;i>1;i--){ size_t j=1+((size_t)rand()*RAND_MAX+rand())%i; size_t t=id2[i]; id2[i]=id2[j]; id2[j]=t; }
      for(size_t i=0;i<nn;i++) q[id2[i]*8]=id2[(i+1)%nn]*8;
      uint64_t j=0; long it=20000000; for(long i=0;i<1000000;i++) j=q[j];
      double t=now(); for(long i=0;i<it;i++) j=q[j]; t=now()-t;
      printf("{\"test\":\"cpu_chase\",\"KiB\":%zu,\"ns\":%.1f,\"sink\":%lu}\n",sizes[s]>>10,t*1e9/it,(unsigned long)(j&1));
      free(q); free(id2);
    }
  }
  return 0;
}
