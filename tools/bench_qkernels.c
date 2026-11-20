/* build: gcc -O3 -march=native -fopenmp -ffp-contract=off -Iinclude -Iinclude/k3 tools/bench_qkernels.c build/src/core/k3_ops.o -lm */
/* engine kernels at real K3 shapes: bf16 (shipped) vs Q8_0 / Q4_0 (new) */
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "k3.h"
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static uint32_t rs=1;static uint32_t rnd(void){rs^=rs<<13;rs^=rs>>17;rs^=rs<<5;return rs;}
static double best(void(*f)(void),int n){f();double b=1e9;for(int i=0;i<n;i++){double t=now();f();t=now()-t;if(t<b)b=t;}return b;}
static int IN,OUT;static float*X,*Y;static void*Wb,*W8,*W4;
static void fb(void){k3_matmul_bf16(Y,X,Wb,IN,OUT);} static void f8(void){k3_matmul_q8_0(Y,X,W8,IN,OUT);} static void f4(void){k3_matmul_q4_0(Y,X,W4,IN,OUT);}
static void*fill(size_t n){unsigned char*p=aligned_alloc(64,(n+63)&~63ul);for(size_t i=0;i<n;i++)p[i]=rnd();return p;}
static void shape(const char*nm,int in,int out,int th){
  IN=in;OUT=out;omp_set_num_threads(th);size_t n=(size_t)in*out;
  X=malloc(in*4);Y=malloc(out*4);for(int i=0;i<in;i++)X[i]=(rnd()%2001-1000)/1000.f;
  uint16_t*wb=fill(n*2);for(size_t i=0;i<n;i++)wb[i]=0x3c00^(wb[i]&0x80ff);Wb=wb;
  W8=fill(n/32*34);W4=fill(n/32*18);
  for(size_t b=0;b<n/32;b++){uint16_t h=0x2000;memcpy((char*)W8+b*34,&h,2);memcpy((char*)W4+b*18,&h,2);}
  double tb=best(fb,5),t8=best(f8,5),t4=best(f4,5);
  printf("%-26s %5dx%-5d thr=%d  bf16 %7.2f ms (%5.2f GB/s) | Q8_0 %7.2f ms (%5.2f GB/s) x%.2f | Q4_0 %7.2f ms (%5.2f GB/s) x%.2f\n",
    nm,out,in,th,tb*1e3,n*2/tb/1e9,t8*1e3,n/32*34.0/t8/1e9,tb/t8,t4*1e3,n/32*18.0/t4/1e9,tb/t4);
  free(X);free(Y);free(Wb);free(W8);free(W4);}
int main(void){int m=omp_get_max_threads();
  shape("KDA q/k/v proj",7168,12288,1);shape("KDA q/k/v proj",7168,12288,m);
  shape("shared expert down",6144,7168,m);shape("dense down",33792,7168,m);shape("MLA q_b",1536,18432,m);return 0;}
