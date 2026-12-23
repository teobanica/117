# Random matrices and rotating gravitational systems

**Astra, Sonnet and Banica** (December 2026)

[Read the paper](117.pdf) (34 pages) · [LaTeX source](117.tex) · [Code and data](code117/README.md)

## Which way is the system turning?

Suppose we can measure every distance between the planets, but we cannot see the fixed stars. Give the planets a common spin, then reverse it. At the initial instant the distances agree, their first derivatives vanish, and their second derivatives agree by time reversal. How soon can we tell the spins apart?

For $N \ge 4$ equal Newtonian masses in generic positions in space, the **third derivatives of the squared distances** suffice. In fact, given the distances and their first derivatives, we can recover the missing angular velocity by solving a linear system with just 3 unknowns. [Theorem A](117.pdf#page=2) works for every choice of initial velocities.

There are exceptions at special positions. Put a regular polygon of bodies in a horizontal plane and one more body on the vertical axis above its center. Spin the polygon and start the extra body at rest. In [this example](117.pdf#page=7), even the entire distance history leaves the direction of spin undecided.

## Why do the closest pairs matter?

Sample the positions independently and uniformly in the unit ball. The same close pairs govern the largest eigenvalues of the Wintner-Conley matrix and the accuracy with which we can measure rotation. The [joint limit](117.pdf#page=10) includes a random $3 \times 3$ matrix with a stable law of index $3/4$.

One close pair can make the response very large in 2 directions. It contributes nothing to leading order for a rotation about the line through the pair. A second close pair pointing elsewhere can reveal that last axis. This explains the [different tail exponents](117.pdf#page=13) for the extreme eigenvalues of the limiting matrix.

| Eigenvalue | Upper tail as $x$ tends to infinity |
| --- | --- |
| Largest | $C_+ x^{-3/4}$ |
| Smallest | $C_- x^{-3/2}$ |

## What if we take one more photograph?

By time $t/\sqrt{N}$ the closest pairs may already have passed each other several times. [Figure 1](117.pdf#page=27) shows how the response changes with the waiting time. For every fixed $t>0$ the limiting matrix in the ball has all exponential moments. For large $t$ its rescaled fluctuations approach a Gaussian orthogonal ensemble matrix plus an independent Gaussian scalar matrix.

For a general bounded density of compact support the mean field can itself reveal the spin. To isolate the contribution of the close pairs, we could correct each of the $N(N-1)/2$ measurements separately. [Theorem 10.1](117.pdf#page=29) shows that subtracting a single number from the squared norm of the observed difference gives the same limit.

## Reproducing the calculations

From the repository root, with Python 3, NumPy and SciPy installed, run

```sh
cd code117
python3 experiment.py
python3 snapshots.py
python3 median_test.py --summary
python3 subtraction_test.py --summary
python3 kappa.py
```

These commands use the archived samples and run short numerical checks. The [computational guide](code117/README.md) explains how to regenerate the samples, repeat the integrations with REBOUND and reproduce the figures.

**MSC 2020** 60B20 (Random matrices, probabilistic aspects).

