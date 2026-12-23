/* Law of u^t H(t) u, where S_t^2 = (16/9) t^6 u^t H(t) u is the limit of N^{4/3}|s^- - s^+|^2 at time t/sqrt(N).
   Writes quantiles (10, 50, 90 percent) and the mean over a grid of t.
   gcc -O3 -march=native -ffast-math -fopenmp limit_law.c -o limit_law -lm && ./limit_law > limit_law-rerun.csv */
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
 const int J=40000, NT=23; const long M=4000; double tt[23];
 for(int a=0;a<NT;a++) tt[a]=pow(10.0,-1.5+a*0.125);
 double *val=malloc(sizeof(double)*NT*M);
 #pragma omp parallel for schedule(dynamic,4)
 for(long s=0;s<M;s++){R r={(uint64_t)s*0x2545F4914F6CDD1DULL+99};double G=0,h[23]={0};
  for(int j=0;j<J;j++){G+=-log(un(&r));double p[3],e[3],n;ball(&r,p);
   do{ball(&r,e);n=e[0]*e[0]+e[1]*e[1]+e[2]*e[2];}while(n<1e-6);for(int i=0;i<3;i++)e[i]/=sqrt(n);
   double a=p[0]*e[1]-p[1]*e[0];                       /* P.(e x u), u=e3 */
   double w=cbrt(0.5)*(a*a+(e[0]*e[0]+e[1]*e[1])/5);   /* u^t W u */
   double rr=cbrt(2*G), r32=rr*sqrt(rr), r5=r32*r32*rr*rr;
   for(int k=0;k<NT;k++){double f=phi(tt[k]/r32); h[k]+=r5*f*f*w;}}
  for(int k=0;k<NT;k++){double t=tt[k], v=h[k]*9*pow(2.0,4.0/3)/16/pow(t,6);
   v+=3/cbrt(G)*4/(15*cbrt(2.0));                      /* asymptotic conditional mean of terms j>J */
   val[k*M+s]=v;}}
 printf("t,q10,q50,q90,sample_mean,theoretical_mean\n");
 for(int k=0;k<NT;k++){double*v=val+k*M,m=0;for(long s=0;s<M;s++)m+=v[s];qsort(v,M,sizeof(double),cmp);
  printf("%.6f,%.6g,%.6g,%.6g,%.6g,%.6g\n",tt[k],v[M/10],v[M/2],v[9*M/10],m/M,0.3*4.74722974338479*pow(tt[k],-2.0/3));}
 return 0;}
