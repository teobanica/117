"""Small independent checks on the two-spin experiment by direct integration."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.spatial.distance import pdist
from experiment import points

def pair_test(n):
    x=points(np.random.default_rng(2027+n),n)
    u=np.array([0.,0.,1.])
    i,j=np.triu_indices(n,1)
    def field(y):
        r=y[:,None]-y[None,:]
        d2=np.sum(r*r,axis=2)
        np.fill_diagonal(d2,np.inf)
        return -np.einsum('ijk,ij->ik',r,d2**-1.5)/n
    def system(t,state):
        y,v=state.reshape(2,n,3)
        return np.stack((v,field(y))).ravel()
    z=-field(x)
    q=np.cross(x[i]-x[j],z[i]-z[j])@u
    ts=np.array([.025,.05,.1])/np.sqrt(n)
    def path(sign):
        sol=solve_ivp(system,[0,ts[-1]],np.stack((x,sign*np.cross(u,x))).ravel(),
                      t_eval=ts,method='DOP853',rtol=3e-13,atol=2e-15)
        assert sol.success
        return np.array([pdist(y[:3*n].reshape(n,3),'sqeuclidean') for y in sol.y.T])
    cubic=4/3*ts[:,None]**3*q
    actual=path(-1)-path(+1)
    err=np.linalg.norm(actual-cubic,axis=1)/np.linalg.norm(cubic,axis=1)
    assert err[0]<err[1]<err[2] and err[0]<.02
    print(n, 'errors at sqrt(N)h = 0.025, 0.05, 0.1:',err,'ratios:',err[1:]/err[:-1])

if __name__=='__main__':
    for n in (12,36,72):
        pair_test(n)
