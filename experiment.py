"""Reproduce the Monte Carlo experiment or read the supplied data. See README."""
import sys, math, ctypes, subprocess, tempfile
from pathlib import Path
import numpy as np
from scipy.integrate import quad

SIZES = [(64,4000),(256,3000),(1024,1200),(4096,240)]
def points(g,n):
    x=g.normal(size=(n,3))
    return x*(g.random(n)**(1/3)/np.linalg.norm(x,axis=1))[:,None]

def kernel(fun,x):
    n=len(x)
    f=np.zeros_like(x); deg=np.zeros(n); out=np.zeros(8)
    fun(n,x,f,deg,out)
    H=out[[0,1,2,1,3,4,2,4,5]].reshape(3,3)
    return H,out[6],out[7],f

def validate(fun):
    # Independent computation of L, its full eigensystem and the distance derivatives.
    g=np.random.default_rng(128)
    for n in (4,7,23,71):
        x=points(g,n); v=g.normal(size=x.shape); u=g.normal(size=3)
        H,lo,hi,z=kernel(fun,x)
        i,j=np.triu_indices(n,1)
        def diff(a): return a[i]-a[j]
        def dot(a,b): return (a*b).sum(1)
        r=diff(x); d=np.linalg.norm(r,axis=1)
        def lap(w):
            m=np.zeros((n,n)); m[i,j]=m[j,i]=-w
            return m+np.diag(-m.sum(1))
        L=lap(d**-3/n); a=-L@x
        assert lo-1e-10 <= np.linalg.eigvalsh(L)[-1]/n <=hi+1e-10
        Q=np.cross(r,diff(-a))
        np.testing.assert_allclose(z,-a,rtol=2e-10,atol=2e-11)
        np.testing.assert_allclose(Q.T@Q/n**(5/3),H,rtol=2e-10,atol=2e-11)
        def derivatives(w):
            p=diff(w); s=dot(p,r)
            jerk=-L@w-lap(-3*s*d**-5/n)@x
            return np.array([2*s,2*(dot(p,p)+dot(r,diff(a))),6*dot(p,diff(a))+2*dot(r,diff(jerk))])
        delta=derivatives(v+np.cross(u,x))-derivatives(v)
        np.testing.assert_allclose(delta[0],0,atol=1e-11)
        np.testing.assert_allclose(delta[2],-4*Q@u,rtol=2e-9,atol=2e-10)
        np.testing.assert_allclose(np.linalg.lstsq(Q,-delta[2]/4,rcond=None)[0],u,rtol=2e-9,atol=2e-10)
        rev=derivatives(-np.cross(u,x))-derivatives(np.cross(u,x))
        np.testing.assert_allclose(rev[:2],0,atol=1e-11)
        np.testing.assert_allclose(rev[2],8*Q@u,rtol=2e-9,atol=2e-10)
    print("All field, spectral, Gram and derivative checks passed.",flush=True)

def simulate(fun):
    rows=[]
    for n,k in SIZES:
        g=np.random.default_rng(20261223+n)
        for rep in range(k):
            H,lo,hi,_=kernel(fun,points(g,n))
            a,b,c=np.linalg.eigvalsh(H)
            assert a>0
            rows.append([n,lo,hi,H[2,2],a,b,c])
        print(n,k,flush=True)
    np.savetxt('samples.csv',rows,delimiter=',',header='N,lower,upper,H33,weak,middle,strong',comments='',fmt=['%d']+['%.16g']*6)

def report():
    def integ(f): return quad(f,0,1,epsabs=1e-12,epsrel=1e-12)[0]
    a=.75
    h=integ(lambda z:(1-z*z)**a)*integ(lambda y:1.5*(1-y*y)*(.2+y*y)**a)
    b=integ(lambda z:3*z*z*(1.2-z*z)**a)
    c=2**(-.25)*math.gamma(.25)*h
    print('c, Laplace(1), P(max<=1), tail constant')
    print(c,math.exp(-c),math.exp(-1),math.sin(math.pi*a)/(math.pi*a)*b/h)
    data=np.loadtxt('samples.csv',delimiter=',',skiprows=1)
    assert np.isfinite(data).all() and len(data)==sum(m for n,m in SIZES)
    print('N samples lowerCDF upperCDF Laplace SE medianWeak medianStrong')
    for n,k in SIZES:
        sub=data[data[:,0]==n]; assert len(sub)==k
        _,lo,hi,h33,weak,mid,strong=sub.T; assert np.all(lo<=hi)
        y=np.exp(-h33)
        print(n,k,*['%.5f'%v for v in [(hi<=1).mean(),(lo<=1).mean(),y.mean(),y.std(ddof=1)/k**.5,np.median(weak),np.median(strong)]])
    _,lo,hi,_,weak,mid,strong=data[data[:,0]==1024].T
    print('Graph: lower edge, count, median log2 strongest, middle, weakest')
    for k in range(-2,7):
        idx=(lo>=2.**k)&(lo<2.**(k+1))
        print(k,idx.sum(),*['%.4f'%np.median(np.log2(z[idx])) for z in [strong,mid,weak]])

if __name__=='__main__':
    if '--run' in sys.argv or '--check' in sys.argv:
        with tempfile.TemporaryDirectory() as tmp:
            lib=str(Path(tmp)/'pairs.so')
            subprocess.run(['cc','-O3','-std=c99','-shared','-fPIC','pairs.c','-o',lib,'-lm'],check=True)
            fun=ctypes.CDLL(lib).pairs
            fun.argtypes=[ctypes.c_int]+[np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')]*4
            fun.restype=None
            validate(fun)
            if '--run' in sys.argv: simulate(fun)
    report()
