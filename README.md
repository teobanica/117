# Random matrices and rotating gravitational systems

Companion programs and data for paper 117. All masses are 1/N and the gravitational constant is 1. The experiments use independent positions uniform in the unit ball, except for the spheroid tests. The manuscript embeds both figures and compiles independently.

Run the commands below from the directory containing these programs, `code117` in the code archive or `anc` in the Hexagon archive. The supplied results use Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, GCC 14.2.0 and, for the full dynamical runs, REBOUND 5.2.5 on Linux. Compiler and library versions can affect the last digits.

## Quick checks

    python3 experiment.py
    python3 snapshots.py
    python3 median_test.py --summary
    python3 subtraction_test.py --summary
    python3 kappa.py

These commands read the supplied data or run short calculations. They need NumPy and SciPy. Only the full dynamical replay and timed runs require REBOUND.

## The uniform ball

The first command reports the constants of Section 5, the first table of Section 11 and the points in Figure 2. Each row of `samples.csv` represents an independent cloud. The columns give N, lower and upper deterministic bounds for the largest eigenvalue of L/N, the third diagonal entry of H_N and its three eigenvalues in increasing order.

The bounds are A_N and B_N. The table counts the fractions with upper bound at most 1 and lower bound at most 1, in that order. The plotted ordinates are the within-bin medians of the base-2 logarithms. Bins from -2 through 6 include 1,170 of the 1,200 samples at N = 1,024.

Two additional commands require a C99 compiler called `cc` and support for shared libraries.

    python3 experiment.py --check
    python3 experiment.py --run

The check builds `pairs.c` in a temporary directory, compares its field and Gram matrix with NumPy, verifies the eigenvalue bounds by diagonalization and checks spin recovery with the Newtonian jerk. The final command also regenerates all 8,440 samples, **replacing samples.csv**. Use a copy of the directory to preserve the supplied file. The loops enumerate the pairs twice, first for the field, then for the response. Runtime grows quadratically with N and workspace grows linearly per cloud.

Directions come from normalized Gaussian vectors. Radii are cube roots of uniform samples. NumPy's default_rng uses seed 20261223 + N, with 128 for the independent checks and 2027 + N for `snapshots.py`. The latter program integrates three pairs of opposite rotations with SciPy's DOP853. It reports the norm of the residual divided by the norm of the cubic term of Theorem 8.1.

## The spheroid and the Poisson series

The four C programs use GCC with OpenMP. To write fresh output files alongside the originals, run

    gcc -O3 -march=native -ffast-math -fopenmp density_test.c -o density_test -lm
    gcc -O3 -march=native -ffast-math -fopenmp limit_law.c -o limit_law -lm
    gcc -O3 -march=native -ffast-math -fopenmp limit_table.c -o limit_table -lm
    gcc -O3 -march=native -ffast-math -fopenmp subtraction_limit.c -o subtraction_limit -lm
    ./density_test > density_test-rerun.log
    ./limit_law > limit_law-rerun.csv
    ./limit_table > limit_table-rerun.csv
    ./subtraction_limit > subtraction_limit-rerun.csv

Each sample has its own deterministic seed. Allow several minutes on a two-core machine.

| Program | Calculation | Supplied results |
|---|---|---|
| density_test.c | All pairs in a uniform spheroid with semiaxes 1, 1, 1/2, for Theorem 7.1 | density_test.log |
| limit_law.c | Figure 1, with 4,000 samples and 40,000 terms per sample | limit_law.csv |
| limit_table.c | Limiting quantiles at t = 1 and 2, with 200,000 samples and 3,000 terms per sample | limit_table.csv |
| subtraction_limit.c | Spheroid quantiles at t = 1, with 200,000 samples and 3,000 terms per sample | subtraction_limit.csv |

The spheroid test estimates the two limiting Laplace transforms from 20 million independent marked pairs. It uses the analytic expression for the limiting median. For each finite sample size the reported median is the upper middle order statistic.

The uniform-ball programs `limit_law.c` and `limit_table.c` sample the same Poisson points at all times within a realization. They interpolate the phase functions on a grid of 400,000 intervals. Below argument 0.02 they use the leading cubic approximation to phi. For the omitted terms beyond J, the programs add the asymptotic conditional mean 3 Gamma_J^(-1/3) times 4/(15 cbrt(2)). The empirical quantiles use the zero-based indices M/10, M/2 and 9M/10 in a sorted sample of size M. The last two columns distinguish the sample mean from the theoretical mean (3/10) kappa t^(-2/3). The theoretical column uses the independent quadrature below.

## Subtracting the mean field

The test of Theorem 10.1 uses the uniform spheroid with semiaxes 1, 1, 1/2, spin axis the first coordinate axis and t = 1.

    python3 subtraction_test.py --summary
    python3 subtraction_test.py --replay --jobs 2 --output subtraction-rerun.csv

The file `subtraction.csv` has one row per initial cloud, with seeds starting at 5000 in each batch. The last two columns give the statistics of Theorem 10.1, both multiplied by 9/16. The first removes the predicted change in each squared distance before taking the squared norm. The second subtracts a single number from the squared norm. The median absolute difference between these columns gives the final column of the last table in Section 11. Excluded clouds have blank entries. The pericenter filter is the one described below, with the first coordinate in place of the third. The second command integrates everything again with REBOUND and takes roughly 40 minutes on two cores. The program `subtraction_limit.c` samples the limit law, with 200,000 samples and 3,000 terms per sample, and its output is `subtraction_limit.csv`. For this spheroid the program adds Gamma_J^(-1/3) as the asymptotic conditional mean of the omitted tail.

## The two constants and the Gaussian matrix

The script `kappa.py` computes kappa and kappa_4 of Theorem 9.6. It substitutes a = (p + sin p)/4 + k pi/2. For k = 0 it uses p = v^3 and a series near the origin to avoid cancellation. For k >= 1 an expansion of the second and fourth powers reduces the sum over periods to Hurwitz zeta functions. The program compares four Gauss–Legendre quadrature orders. It also reports the Gaussian covariance and scales, with diagonal variance 2 and off-diagonal variance 1 for the GOE.

## The two rotating motions at time t/sqrt(N)

The six finite rows in the penultimate table of Section 11 use REBOUND's IAS15 integrator and opposite initial spins around the third axis. The first command verifies the table against the archived raw quantiles without running an integrator. The last command replays all six batches and writes a new file, refusing to replace an existing one.

    python3 median_test.py --summary
    python3 -m pip install rebound==5.2.5
    python3 median_test.py --replay --jobs 4 --output trajectories-rerun.csv

The file `trajectories.csv` records one row per initial cloud, with seeds starting at 1000 in each batch. The last column stores N^(4/3) times the squared norm of the difference of the two squared-distance vectors. Its 1,466 filled entries come from fixed-seed runs. The 21 blank entries indicate clouds excluded before integration. The reported quantiles multiply the raw values by 9/(16 t^6). The last column of the printed summary compares the raw quantiles with the rounded entries of `median_test.log`.

The pericenter filter uses the initial positions. For each pair with r = N^(2/3) times its initial distance below 1.2 (4t/pi)^(2/3), let e be the direction of the pair. The isolated-pair estimate is r^4 (1 - e_3^2)/(4 N^(5/3)), where e_3 denotes the third component of e. The column `headon_estimate` gives the minimum of these estimates, capped at 1, and defaults to 1 if the set is empty. The whole cloud is excluded when the estimate is below 10^(-7). This is a prediction from initial data. No minimum over the integrated trajectory is used.

For the original timed experiment run `python3 median_test.py 1` or `python3 median_test.py 2`. Omitting the time runs both. Each size runs for up to 500 seconds or its maximum number of clouds. The original log retains the last output of each size.
