/* build: gcc -O3 -march=native -fopenmp -ffp-contract=off -Iinclude -Iinclude/k3 tools/bench_expert_kernels.c build/src/core/k3_ops.o -lm */
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "k3.h"
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static uint32_t rs=3;static uint32_t rnd(void){rs^=rs<<13;rs^=rs>>17;rs^=rs<<5;return rs;}
static void*fill(size_t n){unsigned char*p=aligned_alloc(64,(n+63)&~63ul);for(size_t i=0;i<n;i++)p[i]=rnd();return p;}
int main(void){
  int sh[2][2]={{3584,3072},{3072,3584}}; const char*nm[2]={"gate/up latent->inter","down inter->latent"};
  {int th=omp_get_max_threads();
  for(int s=0;s<2;s++){int in=sh[s][0],out=sh[s][1];size_t n=(size_t)in*out;
    float*x=malloc(in*4),*y=malloc(out*4);for(int i=0;i<in;i++)x[i]=(rnd()%2001-1000)/1000.f;
    unsigned char*mp=fill(n/2),*ms=fill(n/32);for(size_t i=0;i<n/32;i++)ms[i]=120+(i&7);
    unsigned char*iq=fill(n/256*50);for(size_t b=0;b<n/256;b++){uint16_t h=0x2000;memcpy(iq+b*50,&h,2);}
    double bm=1e9,bi=1e9;
    for(int r=0;r<7;r++){double t=now();k3_matmul_mxfp4(y,x,mp,ms,in,out,32);t=now()-t;if(t<bm)bm=t;
                         t=now();k3_matmul_iq1s(y,x,iq,in,out);t=now()-t;if(t<bi)bi=t;}
    printf("thr=%d %-22s MXFP4 %6.2f ms (%5.2f GMAC/s, %5.2f MB) | IQ1_S %6.2f ms (%5.2f GMAC/s, %5.2f MB)  x%.2f\n",th,nm[s],
      bm*1e3,n/bm/1e9,(n/2+n/32)/1e6,bi*1e3,n/bi/1e9,n/256*50/1e6,bm/bi);
    free(x);free(y);free(mp);free(ms);free(iq);}}
  return 0;}
