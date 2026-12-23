"""Two opposite initial spins under full Newtonian evolution.

    python3 median_test.py --summary
    python3 median_test.py --replay --jobs 4
    python3 median_test.py [t]

The first two modes use the sample sizes of the six finite rows in the paper.
The third mode reproduces the original timed experiment. The N-body integrations
use REBOUND with IAS15. Reading the archived statistics requires only NumPy.
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np


HERE = Path(__file__).resolve().parent
FIELDS = ["t", "N", "seed", "headon_estimate", "squared_statistic"]
CUTOFF = 1e-7
# Time, N, retained and excluded. Each seed range starts at 1000.
BATCHES = [(1, 125, 795, 5), (1, 250, 232, 7), (1, 500, 69, 4),
           (2, 125, 272, 0), (2, 250, 75, 3),
           (2, 500, 23, 2)]


def cloud(n, seed):
    g = np.random.default_rng(seed)
    x = g.normal(size=(n, 3))
    return x * (g.random(n)**(1/3) / np.linalg.norm(x, axis=1))[:, None]


def run(x, v, T):
    import rebound
    n = len(x)
    sim = rebound.Simulation()
    sim.G = 1.0
    sim.integrator = "ias15"
    for i in range(n):
        sim.add(m=1.0/n, x=x[i, 0], y=x[i, 1], z=x[i, 2],
                vx=v[i, 0], vy=v[i, 1], vz=v[i, 2])
    sim.integrate(T, exact_finish_time=1)
    out = np.zeros((n, 3))
    sim.serialize_particle_data(xyz=out)
    return out


def headon(n, tau, x):
    """Smallest estimated isolated-pair pericenter, capped at 1."""
    i, j = np.triu_indices(n, 1)
    d = x[i] - x[j]
    dist = np.linalg.norm(d, axis=1)
    r = n**(2/3)*dist
    k = r < 1.2*(4*tau/np.pi)**(2/3)
    s2 = 1 - (d[k, 2]/dist[k])**2
    return (r[k]**4*s2/(4*n)*n**(-2/3)).min(initial=1.0)


def stat(n, tau, x):
    """Return N^(4/3) times the squared norm, before scaling by 9/(16*t^6)."""
    from scipy.spatial.distance import pdist
    w = np.cross([0, 0, 1.], x)
    T = tau/np.sqrt(n)
    d = pdist(run(x, -w, T), 'sqeuclidean') - pdist(run(x, w, T), 'sqeuclidean')
    return n**(4/3)*(d@d)


def one(job):
    t, n, seed = job
    x = cloud(n, seed)
    a = headon(n, t, x)
    v = "" if a < CUTOFF else stat(n, t, x)
    return t, n, seed, a, v


def replay(path, jobs):
    tasks = [(t, n, s) for t, n, m, k in BATCHES for s in range(1000, 1000+m+k)]
    # Refuse to overwrite any existing data, including the archived trajectories.
    with path.open("x", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(FIELDS)
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            for i, row in enumerate(pool.map(one, tasks), 1):
                writer.writerow(row)
                if i % 100 == 0:
                    out.flush()
                    print(f"{i}/{len(tasks)} initial clouds checked", flush=True)


def summary(path, verify=True):
    with path.open(newline="") as f:
        reader = csv.reader(f)
        if next(reader) != FIELDS:
            raise ValueError(f"Unexpected columns in {path}")
        rows = list(reader)
    with (HERE/"median_test.log").open(newline="") as f:
        original = list(csv.reader(f))[1:7]
    if len(rows) != sum(m+k for _, _, m, k in BATCHES):
        raise ValueError("Incomplete series of seed ranges")
    print(" t    N    kept  excluded      q10      q50      q90       max raw difference")
    for j, (t, n, m, k) in enumerate(BATCHES):
        group = [r for r in rows if int(r[0]) == t and int(r[1]) == n]
        seeds = sorted(int(r[2]) for r in group)
        if seeds != list(range(1000, 1000+m+k)):
            raise ValueError(f"Unexpected seed range for t={t}, N={n}")
        if any((float(r[3]) >= CUTOFF) != (r[4] != "") for r in group):
            raise ValueError(f"Inconsistent pericenter filter for t={t}, N={n}")
        vals = [float(r[4]) for r in group if r[4] != ""]
        if len(vals) != m or not np.isfinite(vals).all():
            raise ValueError(f"Invalid retained sample for t={t}, N={n}")
        raw = np.quantile(vals, [.1, .5, .9])
        q = raw * 9/(16*t**6)
        ref = np.asarray(original[j], float)
        if not np.array_equal(ref[:4], [t, n, m, k]):
            raise ValueError("Batch metadata and log disagree")
        error = np.max(np.abs(raw-ref[4:]))
        print(f"{t:2} {n:4} {m:7} {k:9} {q[0]:8.4f} {q[1]:8.4f} {q[2]:8.4f} {error:17.7g}")
        if verify and error > 0.000500001:
            raise ValueError("The archived quantiles do not match the rounded raw log")


def timed(only):
    """Original timed batches, up to 500 seconds per row."""
    print('t,N,clouds,left_out,q10,q50,q90', flush=True)
    for tau in (1.0, 2.0):
        if only is not None and tau != only:
            continue
        for n, m in [(125, 800), (250, 600), (500, 300)]:
            res = []
            out = 0
            start = time.monotonic()
            for seed in range(1000, 1000+m):
                _, _, _, _, val = one((tau, n, seed))
                if val == "":
                    out += 1
                    continue
                res.append(val)
                done = time.monotonic()-start > 500
                if len(res) % 20 == 0 or seed == 999+m or done:
                    q = np.quantile(res, [.1, .5, .9])
                    print(f"{tau},{n},{len(res)},{out},{q[0]:.3f},{q[1]:.3f},{q[2]:.3f}", flush=True)
                if done:
                    break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("t", nargs="?", type=float, choices=(1., 2.), help="time for the timed experiment")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--summary", action="store_true", help="check the stored quantiles")
    group.add_argument("--replay", action="store_true", help="integrate exactly the six published batches")
    parser.add_argument("--jobs", type=int, default=2, help="number of workers for --replay")
    parser.add_argument("--output", type=Path, help="new CSV file for --replay")
    args = parser.parse_args()
    if args.jobs < 1 or (args.output and not args.replay):
        parser.error("--jobs must be positive, and --output needs --replay")
    if args.t and (args.summary or args.replay):
        parser.error("Choose a time only for the timed experiment")
    if args.summary:
        summary(HERE/"trajectories.csv")
    elif args.replay:
        dst = args.output or Path("trajectories-rerun.csv")
        replay(dst, args.jobs)
        summary(dst, verify=False)
    else:
        timed(args.t)
