"""
Mean-field (SK/TAP) quantum-annealing-like solver for the portfolio Ising problem
    E = - sum_{i<j} J_ij s_i s_j - sum_i h_i s_i

Install : pip install numpy numba        (numba is optional but ~100x faster; without it the code runs in pure Python)
Usage   : python sk_portfolio_1000.py [gamma_rel] [nrun] [seed] [topk] [full]
   gamma_rel : initial transverse field in units of the typical local field (default 1.0)
   nrun      : independent runs (default 1000)
   seed      : random seed (default: clock)
   topk      : number of lowest-energy UNIQUE states written to the file (default 50)
   full      : 0 = compact lines "E idx idx ..." (0-based indices of the +1 spins = chosen stocks) [default]
               1 = old format "E s_1 ... s_N"
In a notebook:  from sk_portfolio_1000 import run;  run(gamma_rel=1.0, nrun=1000, topk=50, full=0)
"""
import sys
import time
import numpy as np

try:
    from numba import njit, prange
    HAVE_NUMBA = True
except ImportError:                       # pure-python fallback
    HAVE_NUMBA = False
    prange = range
    def njit(*a, **k):
        if len(a) == 1 and callable(a[0]):
            return a[0]
        return lambda f: f

TAU = 125                                 # annealing steps
JFILE = "J_input.txt"
HFILE = "h_input.txt"
OUTFILE = "spins_output_1000.txt"


# ---------------- input ---------------------------------------------------------------------------------------
def read_inputs(jfile=JFILE, hfile=HFILE):
    h0 = np.loadtxt(hfile, dtype=np.float64).ravel()
    N = h0.size
    J = np.loadtxt(jfile, dtype=np.float64).reshape(N, N)
    if np.abs(J - J.T).max() > 1e-6:
        print("#Warning: J is not symmetric, it is symmetrised (J+J^T)/2")
    J = 0.5 * (J + J.T)
    np.fill_diagonal(J, 0.0)
    return np.ascontiguousarray(J), np.ascontiguousarray(J * J), h0


# ---------------- one mean-field annealing run (every spin updated once per step, random order) ----------------
@njit(cache=True)
def anneal(J, J2, h0, gamma0, tau):
    N = h0.shape[0]
    mz = np.empty(N)
    perm = np.arange(N)
    for i in range(N):
        mz[i] = 1.0 if np.random.random() < 0.5 else -1.0
    Fm = np.zeros(N)                      # Fm_i = sum_j J_ij mz_j
    V = np.zeros(N)                       # V_i  = sum_j J_ij^2 (1 - mz_j^2)   (both kept incrementally)
    for i in range(N):
        a = 0.0
        b = 0.0
        for j in range(N):
            a += J[i, j] * mz[j]
            b += J2[i, j] * (1.0 - mz[j] * mz[j])
        Fm[i] = a
        V[i] = b
    for t in range(tau + 1):
        gamma = gamma0 * (1.0 - t / tau)
        np.random.shuffle(perm)
        for ii in range(N):
            i = perm[ii]
            f = Fm[i] + h0[i] - mz[i] * V[i]          # TAP/Onsager reaction term
            heff = np.sqrt(f * f + gamma * gamma)
            if heff < 1e-300:
                continue
            nz = f / heff                               # T = 0: tanh(heff/T) = 1
            d = nz - mz[i]
            if d != 0.0:
                dv = mz[i] * mz[i] - nz * nz
                for j in range(N):
                    Fm[j] += J[i, j] * d
                    V[j] += J2[i, j] * dv
                mz[i] = nz
    s = np.empty(N, dtype=np.int8)
    for i in range(N):
        s[i] = 1 if mz[i] > 0 else -1
    return s


# ---------------- greedy local search: single flips + swaps (+1 <-> -1), keeps F_i = h_i + sum_j J_ij s_j -------
@njit(cache=True)
def _flip(s, F, J, i):
    d = -2.0 * s[i]
    for j in range(F.shape[0]):
        F[j] += J[i, j] * d
    s[i] = -s[i]


@njit(cache=True)
def polish(s, J, h0):
    N = h0.shape[0]
    F = np.empty(N)
    for i in range(N):
        a = h0[i]
        for j in range(N):
            a += J[i, j] * s[j]
        F[i] = a
    for it in range(10000):
        best = -1e-12
        bi = -1
        bk = -1
        for i in range(N):
            d = 2.0 * s[i] * F[i]
            if d < best:
                best = d
                bi = i
                bk = -1
        for i in range(N):
            if s[i] < 0:
                continue
            di = 2.0 * s[i] * F[i]
            for k in range(N):
                if s[k] > 0:
                    continue
                d = di + 2.0 * s[k] * F[k] - 4.0 * J[i, k] * s[i] * s[k]
                if d < best:
                    best = d
                    bi = i
                    bk = k
        if bi < 0:
            break
        _flip(s, F, J, bi)
        if bk >= 0:
            _flip(s, F, J, bk)
    return s


@njit(cache=True)
def energy(s, J, h0):
    N = h0.shape[0]
    E = 0.0
    for i in range(N):
        a = 0.0
        for j in range(i + 1, N):
            a += J[i, j] * s[j]
        E -= s[i] * (h0[i] + a)
    return E


@njit(parallel=True, cache=True)
def run_all(J, J2, h0, gamma0, tau, seeds):
    nrun = seeds.shape[0]
    N = h0.shape[0]
    S = np.empty((nrun, N), dtype=np.int8)
    E = np.empty(nrun)
    for n in prange(nrun):
        np.random.seed(seeds[n])          # one reproducible stream per run (independent of thread count)
        s = anneal(J, J2, h0, gamma0, tau)
        s = polish(s, J, h0)
        S[n] = s
        E[n] = energy(s, J, h0)
    return S, E


# ---------------- main driver -----------------------------------------------------------------------------------
def run(gamma_rel=1.0, nrun=1000, seed=None, topk=50, full=0, jfile=JFILE, hfile=HFILE, outfile=OUTFILE):
    if seed is None:
        seed = int(time.time())
    J, J2, h0 = read_inputs(jfile, hfile)
    N = h0.size

    # typical local field of a random state -> gamma0 = gamma_rel * median|F|   (J and h need no manual scaling)
    rng = np.random.default_rng(seed ^ 0xABCDEF)
    sp = np.where(rng.random(N) < 0.5, 1.0, -1.0)
    fs = float(np.median(np.abs(h0 + J @ sp)))
    gamma0 = gamma_rel * fs

    seeds = (np.random.SeedSequence(seed).generate_state(nrun, dtype=np.uint32)).astype(np.int64)
    t0 = time.perf_counter()
    S, E = run_all(J, J2, h0, gamma0, TAU, seeds)
    elapsed = time.perf_counter() - t0

    counts = (S > 0).sum(axis=1)
    hist = np.bincount(counts, minlength=N + 1)
    order = np.argsort(E, kind="stable")

    with open(outfile, "w") as fo:
        fo.write(f"#Execution took {elapsed:.3f} seconds.\n")
        fo.write(f"#runs {nrun} | gamma_rel {gamma_rel:g} (gamma0 {gamma0:g}) | seed {seed} | N {N} | format "
                 f"{'E s_1..s_N' if full else 'E then 0-based indices of +1 spins'} | best E {E[order[0]]:.10f}\n")
        fo.write("#chosen-stock counts (count:runs): " + " ".join(f"{c}:{hist[c]}" for c in np.nonzero(hist)[0]) + "\n")
        seen = set()
        written = 0
        for q in order:
            if written >= topk:
                break
            key = S[q].tobytes()
            if key in seen:
                continue
            seen.add(key)
            written += 1
            if full:
                fo.write(f"{E[q]:.10f} " + " ".join(str(int(v)) for v in S[q]) + "\n")
            else:
                fo.write(f"{E[q]:.10f} " + " ".join(str(i) for i in np.nonzero(S[q] > 0)[0]) + "\n")
    print(f"{nrun} runs in {elapsed:.2f} s | best E {E[order[0]]:.6f} | {written} unique states written to {outfile}"
          f"{'' if HAVE_NUMBA else '  (numba not found: pure Python, slow)'}")
    return S, E


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("-")]
    run(gamma_rel=float(a[0]) if len(a) > 0 else 1.0,
        nrun=int(a[1]) if len(a) > 1 else 1000,
        seed=int(a[2]) if len(a) > 2 else None,
        topk=int(a[3]) if len(a) > 3 else 50,
        full=int(a[4]) if len(a) > 4 else 0)
