/* Double precision Newton field and 3 x 3 response Gram matrix.
   x, field, degree and out are C-contiguous. Only x is nonzero on entry. */
#include <math.h>
void pairs(int n, const double (*x)[3], double (*field)[3],
           double *degree, double *out) {
    double largest = 0, high = 0;
    for (int i=0;i<n;i++) for (int j=0;j<i;j++) {
        double a=x[i][0]-x[j][0], b=x[i][1]-x[j][1], c=x[i][2]-x[j][2];
        double d=a*a+b*b+c*c, w=1.0/(n*d*sqrt(d));
        if (w>largest) largest=w;
        degree[i]+=w; degree[j]+=w;
        field[i][0]+=a*w; field[i][1]+=b*w; field[i][2]+=c*w;
        field[j][0]-=a*w; field[j][1]-=b*w; field[j][2]-=c*w;
    }
    for (int i=0;i<n;i++) {
        if (degree[i]>high) high=degree[i];
        for (int j=0;j<i;j++) {
            double a=x[i][0]-x[j][0], b=x[i][1]-x[j][1], c=x[i][2]-x[j][2];
            double d=field[i][0]-field[j][0], e=field[i][1]-field[j][1], f=field[i][2]-field[j][2];
            double u=b*f-c*e,v=c*d-a*f,t=a*e-b*d;
            out[0]+=u*u; out[1]+=u*v; out[2]+=u*t;
            out[3]+=v*v; out[4]+=v*t; out[5]+=t*t;
        }
    }
    double scale=pow(n,-5.0/3);
    for (int k=0;k<6;k++) out[k]*=scale;
    out[6]=2*largest/n; out[7]=2*high/n;
}
