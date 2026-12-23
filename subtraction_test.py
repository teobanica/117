"""Theorem 10.1 for the uniform spheroid with semiaxes 1, 1, 1/2.

    python3 subtraction_test.py --summary
    python3 subtraction_test.py --replay --jobs 2 --output subtraction-rerun.csv

The spin axis is the first coordinate axis, and t = 1. Both motions are
integrated with REBOUND and IAS15. Reading the stored values only needs NumPy.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
FIELDS = ["N", "seed", "headon_estimate", "residual", "subtracted"]
CUTOFF = 1e-7
T = 1.0
AXES = np.array([1.0, 1.0, 0.5])
U = np.array([1.0, 0.0, 0.0])
# Number of bodies and number of initial clouds. Seeds start at 5000.
BATCHES = [(125, 1000), (250, 400), (500, 100)]


def field_constants():
    """Interior field F(x) = (A1 x1, A2 x2, A3 x3) of the oblate spheroid."""
    e = np.sqrt(1-AXES[2]**2)
    nz = (1-np.sqrt(1-e*e)/e*np.arcsin(e))/e**2
    depol = np.array([(1-nz)/2, (1-nz)/2, nz])
    return 3*depol/AXES.prod()


def cloud(n, seed):
    g = np.random.default_rng(seed)
    x = g.normal(size=(n, 3))
    return AXES * x * (g.random(n)**(1/3) / np.linalg.norm(x, axis=1))[:, None]


def run(x, v, time):
    import rebound
    n = len(x)
    sim = rebound.Simulation()
    sim.G = 1.0
    sim.integrator = "ias15"
    for i in range(n):
        sim.add(m=1.0/n, x=x[i, 0], y=x[i, 1], z=x[i, 2],
                vx=v[i, 0], vy=v[i, 1], vz=v[i, 2])
    sim.integrate(time, exact_finish_time=1)
    out = np.zeros((n, 3))
    sim.serialize_particle_data(xyz=out)
    return out


def one(job):
    """Return N, seed, pericenter estimate and both statistics of Theorem 10.1,
    divided by 16 t^6/9. The statistics are empty for excluded clouds."""
    from scipy.spatial.distance import pdist
    n, seed = job
    x = cloud(n, seed)
    h = T/np.sqrt(n)
    i, j = np.triu_indices(n, 1)
    d = x[i] - x[j]
    dist = np.linalg.norm(d, axis=1)
    r = n**(2/3)*dist
    near = r < 1.2*(4*T/np.pi)**(2/3)
    s2 = 1 - (d[near] @ U/dist[near])**2
    estimate = (r[near]**4*s2/(4*n)*n**(-2/3)).min(initial=1.0)
    if estimate < CUTOFF:
        return n, seed, estimate, "", ""
    a = field_constants()
    predicted = 4/3*h**3*(np.cross(d, d*a) @ U)
    w = np.cross(U, x)
    ds = pdist(run(x, -w, h), "sqeuclidean") - pdist(run(x, w, h), "sqeuclidean")
    m11 = 12/175*AXES[1]**2*AXES[2]**2*(a[2]-a[1])**2
    scale = n**(4/3)*9/(16*T**6)
    res = ds - predicted
    return (n, seed, estimate, scale*(res @ res),
            scale*(ds @ ds - 16*T**6/(9*n)*m11))


def replay(path, jobs):
    tasks = [(n, s) for n, m in BATCHES for s in range(5000, 5000+m)]
    with path.open("x", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(FIELDS)
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            for i, row in enumerate(pool.map(one, tasks), 1):
                writer.writerow(row)
                out.flush()
                if i % 100 == 0:
                    print(f"{i}/{len(tasks)} initial clouds done", flush=True)


def summary(path):
    with path.open(newline="") as f:
        rows = list(csv.reader(f))
    if rows[0] != FIELDS:
        raise ValueError(f"Unexpected columns in {path}")
    print("   N  used  excluded    q10    q50    q90  median gap")
    for n, m in BATCHES:
        group = [r for r in rows[1:] if int(r[0]) == n]
        if sorted(int(r[1]) for r in group) != list(range(5000, 5000+m)):
            raise ValueError(f"Unexpected seed range for N={n}")
        v = np.array([r[3:] for r in group if r[4] != ""], float)
        q = np.quantile(v[:, 1], [.1, .5, .9])
        gap = np.median(np.abs(v[:, 0]-v[:, 1]))
        print(f"{n:4} {len(v):5} {m-len(v):9} {q[0]:6.3f} {q[1]:6.3f} {q[2]:6.3f} {gap:11.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--summary", action="store_true", help="print the table from the stored values")
    group.add_argument("--replay", action="store_true", help="integrate all the clouds again")
    parser.add_argument("--jobs", type=int, default=2, help="number of workers")
    parser.add_argument("--output", type=Path, default=Path("subtraction-rerun.csv"), help="new CSV file")
    args = parser.parse_args()
    if args.summary:
        summary(HERE/"subtraction.csv")
    else:
        replay(args.output, args.jobs)
        summary(args.output)
