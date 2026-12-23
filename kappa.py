"""Compute kappa, kappa_4 and the Gaussian covariance in Theorem 9.6.

For m=2 or 4 integrate phi(a)^m a^(-(5m+9)/3) over a > 0. Write
a = (p+sin p)/4 + k*pi/2 for 0 <= p <= 2*pi. The k=0 term is
evaluated separately. Expanding the other terms as powers of a
allows us to sum all k >= 1 with the Hurwitz zeta function.
"""
from math import comb, factorial

import numpy as np
from scipy.special import roots_legendre, zeta


def first_period_phi(p):
    """Stable evaluation of a*(1+cos p)-sin p when a=(p+sin p)/4."""
    p = np.asarray(p, dtype=float)
    y = (p*(1+np.cos(p)) + np.sin(p)*(np.cos(p)-3))/4
    # The linear terms cancel. The series starts at -p^3/6.
    x = np.where(p < 1, p, 0)
    series = sum((-1)**j*(2*j-2+4**j)*x**(2*j+1)/(4*factorial(2*j+1))
                 for j in range(1, 14))
    return np.where(p < 1, series, y)


def integral(m, order):
    """Apply Gauss-Legendre quadrature after p=v^3 at the lower endpoint."""
    nodes, weights = roots_legendre(order)
    vmax = (2*np.pi)**(1/3)
    v = vmax*(nodes+1)/2
    p = v**3
    a = (p+np.sin(p))/4
    c = 1+np.cos(p)
    weights = weights*(vmax/2)*(3*v**2*c/4)
    exponent = (5*m+9)/3
    first = first_period_phi(p)**m*a**(-exponent)
    period = np.pi/2
    tail = sum(comb(m, j)*c**j*(-np.sin(p))**(m-j)
               * period**(j-exponent)*zeta(exponent-j, 1+a/period)
               for j in range(m+1))
    return weights @ (first+tail)


def covariance(kappa4):
    """Return C[i,j,k,l] = E(Z_ij Z_kl) for the full Gaussian limit Z."""
    eye = np.eye(3)
    return 81*kappa4/(64*2625) * (
        166*np.einsum("ij,kl->ijkl", eye, eye) +
        61*(np.einsum("ik,jl->ijkl", eye, eye)+np.einsum("il,jk->ijkl", eye, eye))
    )


if __name__ == "__main__":
    print("order          kappa           kappa_4")
    values = []
    for order in (64, 96, 160, 320):
        k, k4 = integral(2, order), integral(4, order)
        values.append([k, k4])
        print(f"{order:5d} {k:17.12f} {k4:17.12f}")
    # Discretization check, not a rigorous quadrature error bound.
    np.testing.assert_allclose(values, np.tile(values[-1], (len(values), 1)), rtol=2e-12)
    C = covariance(k4)
    print(f"E H(t) coefficient (3/10)*kappa = {0.3*k:.12f}")
    print(f"E S_t^2 coefficient (8/15)*kappa = {8*k/15:.12f}")
    print(f"Var(Z_11) = {C[0,0,0,0]:.12f}")
    print(f"Var(Z_12) = {C[0,1,0,1]:.12f}")
    print(f"Cov(Z_11,Z_22) = {C[0,0,1,1]:.12f}")
    # GOE normalization: diagonal variance two, off-diagonal variance one.
    print(f"GOE scale = {np.sqrt(C[0,1,0,1]):.12f}")
    print(f"Independent scalar scale = {np.sqrt(C[0,0,1,1]):.12f}")
