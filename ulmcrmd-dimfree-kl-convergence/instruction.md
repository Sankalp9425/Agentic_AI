## Prompt

Save a function `solve(input_path, output_path) -> dict` in `/workspace/solve.py` that implements the Underdamped Langevin Monte Carlo (ULMC) and Randomized Midpoint Discretization (RMD) sampling algorithms, computes dimension-free convergence diagnostics, and returns the exact dictionary written to the output file.

```python
def solve(
    input_path: str = "/workspace/data/ulmc_rmd_input.json",
    output_path: str = "/workspace/output/ulmc_rmd_results.json",
) -> dict:
```

### Runtime file locations

| Path | Purpose |
|------|---------|
| `/workspace/data/ulmc_rmd_input.json` | Evaluation input |
| `/workspace/output/ulmc_rmd_results.json` | Output JSON artifact |
| `/workspace/resources/` | Research paper (PDF) on dimension-free ULD convergence |

A PDF-reading library (`PyMuPDF`) is pre-installed. Use it to consult the research paper for precise formulations of the algorithms, distributions, and convergence bounds.

## Input format

The input JSON describes a quadratic potential $V(x) = \frac{1}{2} x^\top Q x + c^\top x$ with sampling parameters. Top-level keys: `potential` (dimension, matrices $Q$, $H$, scalars $\alpha$, $\beta$), `dynamics` ($\gamma$), `ulmc` / `rmd` (step size, number of steps, RNG seed), `initial` (starting $x_0$, $p_0$), `convergence` ($\varepsilon$, $W_2$ init), and `round_decimals`.

## Task

Implement two discretization schemes for the underdamped Langevin diffusion (ULD) defined in Eq. 1.2 of the paper, simulate them on the given quadratic potential, and compute convergence diagnostics.

### 1. ULMC and RMD simulation

- **ULMC**: Implement the standard ULMC discretization (paper Section 3.1, Eq. 3.2). Simulate for the prescribed number of steps from the given initial state, recording all $N+1$ position and momentum iterates.

- **RMD**: Implement the Randomized Midpoint Discretization (paper Section 3.1, Eq. 3.3–3.4). At each step, sample midpoint fractions $(u_n, v_n)$ from the distributions in Eq. 3.3, compute midpoint positions via ULMC sub-steps, and perform the full update using midpoint gradients. Record all iterates and the sampled $u_n$, $v_n$ values.

Both algorithms require correlated Gaussian noise $(\xi^{(1)}, \xi^{(2)})$ derived from the Itô integral representation (Eq. 3.1). Derive the scalar covariance parameters and sample via Cholesky factorization.

Use `numpy.random.default_rng(seed)` for reproducibility with the seeds in the input.

### 2. Convergence diagnostics

Using the dimension-free results from the paper, compute at each iterate along each trajectory:

- **One-step error bounds**: ULMC strong/weak error (Lemma 4.1); RMD strong and weak errors (Lemma 5.1). These use the $H$-weighted norm $\|p\|_H = \sqrt{p^\top H p}$ for momentum and the Euclidean norm for $\nabla V$.

- **Cross-regularity** $b^2(x,p)$ at each ULMC iterate (Lemma 4.2).

### 3. Sample complexity

Compute sample complexity predictions from the paper's main theorems:

- **Strongly convex** (dimension-free): ULMC (Theorem 4.3), RMD (Theorem 5.2)
- **General convex** (dimension-free): ULMC (Theorem 4.4), RMD (Theorem 5.4)
- **Dimension-dependent** (prior work, Table 1): ULMC $N = \kappa^{3/2} \sqrt{d} / \varepsilon$; RMD $N = \kappa \, d^{1/3} / \varepsilon^{2/3}$

Also compute speedup ratios: $\text{dimfree\_speedup} = N_{\text{dim-dep}} / N_{\text{dimfree}}$ for both ULMC and RMD in the strongly convex case.

Dependencies: `numpy` only.

## Output format

Return and write a JSON dictionary with these top-level keys:

```python
{
    "noise_covariance": {
        "ulmc": {"sigma_xx": float, "sigma_xp": float, "sigma_pp": float},
        "rmd_full_step": {"sigma_xx": float, "sigma_xp": float, "sigma_pp": float}
    },
    "ulmc": {
        "x": [[float, ...], ...],   # N+1 position vectors
        "p": [[float, ...], ...]    # N+1 momentum vectors
    },
    "rmd": {
        "x": [[float, ...], ...],   # N+1 position vectors
        "p": [[float, ...], ...],   # N+1 momentum vectors
        "u_samples": [float, ...],  # N sampled u values
        "v_samples": [float, ...]   # N sampled v values
    },
    "error_bounds": {
        "ulmc": [float, ...],       # N values
        "rmd_strong": [float, ...], # N values
        "rmd_weak": [float, ...]    # N values
    },
    "cross_regularity": {
        "b_squared": [float, ...]   # N_ulmc values
    },
    "sample_complexity": {
        "strongly_convex": {"ulmc_h": float, "ulmc_N": float, "rmd_h": float, "rmd_N": float},
        "general_convex": {"ulmc_h": float, "ulmc_N": float, "rmd_h": float, "rmd_N": float},
        "dimension_dependent": {"ulmc_N_sc": float, "rmd_N_sc": float}
    },
    "potential_values": {
        "ulmc": [float, ...],       # N+1 values V(x_n)
        "rmd": [float, ...]         # N+1 values V(x_n)
    },
    "diagnostics": {
        "trace_H": float, "trace_Q": float, "kappa": float,
        "dimension": int, "alpha": float, "beta": float, "gamma": float,
        "x_star": [float, ...], "f_star": float,
        "dimfree_speedup_ulmc": float, "dimfree_speedup_rmd": float
    }
}
```

All numerical values rounded to `round_decimals` decimal places.
