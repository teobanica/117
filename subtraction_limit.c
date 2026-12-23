/* Quantiles of the limit in Theorem 10.1, divided by 16t^6/9, for the uniform spheroid with
   semiaxes 1,1,1/2, spin axis e1 and t=1. Here c=2, so r=Gamma^(1/3).
   gcc -O3 -march=native -ffast-math -fopenmp subtraction_limit.c -o subtraction_limit -lm
   ./subtraction_limit > subtraction_limit-rerun.csv */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <omp.h>
#define TAB 400000
typedef struct{uint64_t s;}R;
static inline double un(R*r){r->s+=0x9E3779B97F4A7C15ULL;uint64_t z=r->s;z=(z^(z>>30))*0xBF58476D1CE4E5B9ULL;z=(z^(z>>27))*0x94D049BB133111EBULL;z^=z>>31;return ((z>>11)+0.5)/9007199254740992.0;}
static double C[TAB+2],Sn[TAB+2];
static void ball(R*r,double*p){double n;do{for(int i=0;i<3;i++)p[i]=2*un(r)-1;n=p[0]*p[0]+p[1]*p[1]+p[2]*p[2];}while(n>1);}
static inline double phi(double s){ /* phi = s(1+cos psi) - sin psi, psi+sin psi = 4 s */
 if(s<0.02) return -4*s*s*s/3;  /* leading cubic approximation */
 double x=4*s; x-=2*M_PI*floor(x/(2*M_PI)); double y=x/(2*M_PI)*TAB; int i=(int)y; double w=y-i;
 return s*(C[i]+w*(C[i+1]-C[i]))-(Sn[i]+w*(Sn[i+1]-Sn[i]));}
static int cmp(const void*a,const void*b){double d=*(const double*)a-*(const double*)b;return (d>0)-(d<0);}
int main(void){
 for(int i=0;i<=TAB+1;i++){double x=2*M_PI*(i<=TAB?i:TAB)/TAB,lo=0,hi=2*M_PI;
  for(int k=0;k<60;k++){double m=(lo+hi)/2; if(m+sin(m)<x) lo=m; else hi=m;} C[i]=1+cos(lo); Sn[i]=sin(lo);}
 const int J=3000; const long M=200000; const double t=1.0;
 double *v=malloc(sizeof(double)*M);
 #pragma omp parallel for schedule(dynamic,4)
 for(long s=0;s<M;s++){R r={(uint64_t)s*0x2545F4914F6CDD1DULL+7};double G=0,h=0;
  for(int j=0;j<J;j++){G+=-log(un(&r));double p[3],e[3],n;ball(&r,p);p[2]*=0.5;
   do{ball(&r,e);n=e[0]*e[0]+e[1]*e[1]+e[2]*e[2];}while(n<1e-6);for(int i=0;i<3;i++)e[i]/=sqrt(n);
   double a=-p[1]*e[2]+p[2]*e[1];                       /* P.(e1 x e) */
   double w=2*(a*a+e[2]*e[2]/5+e[1]*e[1]/20);           /* u^t W u */
   double rr=cbrt(G), r32=rr*sqrt(rr), r5=r32*r32*rr*rr;
   double f=phi(t/r32); h+=r5*f*f*w;}
  v[s]=h*9/(16*pow(t,6))+1/cbrt(G);}                    /* asymptotic conditional mean of terms j>J */
 qsort(v,M,sizeof(double),cmp);
 printf("t,q10,q50,q90\n%.6f,%.6g,%.6g,%.6g\n",t,v[M/10],v[M/2],v[9*M/10]);
 return 0;}
