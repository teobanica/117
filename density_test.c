/* Test of the theorem for general densities: uniform spheroid with semi-axes (1,1,1/2).
   The symmetry axis e3 lies in the kernel of M_nu, the direction e1 does not.
   Columns: E exp(-N^{-5/3}|Q e3|^2), E exp(-N^{-5/3}|Q_D e1|^2), median of N^{-2}|Q e1|^2,
   where Q_D is the fluctuation part of Q. Compile: gcc -O3 -march=native -ffast-math -fopenmp density_test.c -o density_test -lm */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <omp.h>
typedef struct{uint64_t s;}R;
static inline double un(R*r){r->s+=0x9E3779B97F4A7C15ULL;uint64_t z=r->s;z=(z^(z>>30))*0xBF58476D1CE4E5B9ULL;z=(z^(z>>27))*0x94D049BB133111EBULL;z^=z>>31;return ((z>>11)+0.5)/9007199254740992.0;}
static int cmp(const void*a,const void*b){double d=*(const double*)a-*(const double*)b;return (d>0)-(d<0);}
static void ball(R*r,double*p){double n;do{for(int i=0;i<3;i++)p[i]=2*un(r)-1;n=p[0]*p[0]+p[1]*p[1]+p[2]*p[2];}while(n>1);}
int main(void){
 const double c3=0.5, m=sqrt(3.0), nz=(1+m*m)/(m*m*m)*(m-atan(m)), nx=(1-nz)/2, V=c3;
 const double A1=3*nx/V, A3=3*nz/V;                 /* F(x)=diag(A1,A1,A3)x inside */
 /* limit constants c(u)=Gamma(1/4) E (u^t W u)^{3/4} */
 double g14=tgamma(0.25), s3=0, s1=0; const long M=20000000;
 #pragma omp parallel for reduction(+:s3,s1)
 for(long k=0;k<M;k++){R r={(uint64_t)k*0x2545F4914F6CDD1DULL+7};double p[3],e[3],n;ball(&r,p);p[2]*=c3;
  do{ball(&r,e);n=e[0]*e[0]+e[1]*e[1]+e[2]*e[2];}while(n<1e-6);for(int i=0;i<3;i++)e[i]/=sqrt(n);
  /* c_nu=1/(abc)=2, W form: 2 (c_nu/2)^{4/3} [ (P.w)^2 + w^t Cov w ], w=e x u */
  double w3[3]={e[1],-e[0],0}, w1[3]={0,e[2],-e[1]};
  double a=p[0]*w3[0]+p[1]*w3[1], b=p[1]*w1[1]+p[2]*w1[2];
  double q3=2*(a*a+(w3[0]*w3[0]+w3[1]*w3[1])/5), q1=2*(b*b+(w1[1]*w1[1]+c3*c3*w1[2]*w1[2])/5);
  s3+=pow(q3,0.75); s1+=pow(q1,0.75);}
 double L3=exp(-g14*s3/M), L1=exp(-g14*s1/M), M11=(A3-A1)*(A3-A1)*c3*c3*12.0/175;
 printf("F = diag(%.6f, %.6f, %.6f),  M_11 = %.6f\n",A1,A1,A3,M11);
 printf("     N samples   Lap_e3   Lap_D_e1  median_N^-2|Qe1|^2\n");
 int Ns[4]={256,1024,4096,16384}; long S[4]={20000,4000,800,100};
 for(int t=0;t<4;t++){int N=Ns[t];long ns=S[t];double l3=0,l1=0;double *M1=malloc(ns*sizeof(double));
  #pragma omp parallel for reduction(+:l3,l1) schedule(dynamic,1)
  for(long k=0;k<ns;k++){R r={(uint64_t)(k*1000003+t*999999937ULL+11)};
   double *x=malloc(N*sizeof(double)),*y=malloc(N*sizeof(double)),*z=malloc(N*sizeof(double)),
          *fx=calloc(N,sizeof(double)),*fy=calloc(N,sizeof(double)),*fz=calloc(N,sizeof(double));
   for(int i=0;i<N;i++){double p[3];ball(&r,p);x[i]=p[0];y[i]=p[1];z[i]=c3*p[2];}
   for(int i=0;i<N;i++){double xi=x[i],yi=y[i],zi=z[i],ax=0,ay=0,az=0;
    for(int j=i+1;j<N;j++){double dx=xi-x[j],dy=yi-y[j],dz=zi-z[j],r2=dx*dx+dy*dy+dz*dz,w=1.0/(r2*sqrt(r2))/N;
      ax+=w*dx;ay+=w*dy;az+=w*dz;fx[j]-=w*dx;fy[j]-=w*dy;fz[j]-=w*dz;}
    fx[i]+=ax;fy[i]+=ay;fz[i]+=az;}
   double q3=0,q1=0,d1=0;
   for(int i=0;i<N;i++){double xi=x[i],yi=y[i],zi=z[i],Zx=fx[i],Zy=fy[i],Zz=fz[i],Dx=Zx-A1*xi,Dy=Zy-A1*yi,Dz=Zz-A3*zi;
    for(int j=i+1;j<N;j++){double dx=xi-x[j],dy=yi-y[j],dz=zi-z[j];
      double a=dx*(Zy-fy[j])-dy*(Zx-fx[j]); q3+=a*a;
      double b=dy*(Zz-fz[j])-dz*(Zy-fy[j]); q1+=b*b;
      double d=dy*(Dz-(fz[j]-A3*z[j]))-dz*(Dy-(fy[j]-A1*y[j])); d1+=d*d;}}
   double s=pow((double)N,-5.0/3);
   l3+=exp(-q3*s); l1+=exp(-d1*s); M1[k]=q1/((double)N*N);
   free(x);free(y);free(z);free(fx);free(fy);free(fz);}
  qsort(M1,ns,sizeof(double),cmp);
  printf("%6d %7ld   %.4f     %.4f     %.5f\n",N,ns,l3/ns,l1/ns,M1[ns/2]);free(M1);fflush(stdout);}
 printf(" limit           %.4f     %.4f     %.5f\n",L3,L1,M11);
 return 0;}
