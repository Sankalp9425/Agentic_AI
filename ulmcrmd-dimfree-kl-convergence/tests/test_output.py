import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

SOLUTION_PATH = Path("/workspace/solve.py")
INPUT_PATH = Path("/workspace/data/ulmc_rmd_input.json")
OUTPUT_PATH = Path("/workspace/output/ulmc_rmd_results.json")


def _load_solve():
    spec = importlib.util.spec_from_file_location("solve", str(SOLUTION_PATH))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run_solve():
    mod = _load_solve()
    return mod.solve(str(INPUT_PATH), str(OUTPUT_PATH))


@pytest.fixture(scope="session")
def result():
    return _run_solve()


@pytest.fixture(scope="session")
def cfg():
    with open(INPUT_PATH) as f:
        return json.load(f)


@pytest.fixture(scope="session")
def output_file():
    _run_solve()
    with open(OUTPUT_PATH) as f:
        return json.load(f)


# ────────────────────────────────────────────────
# Helpers: independently compute reference values from input data
# ────────────────────────────────────────────────

def _noise_cov(h, gamma):
    """Independently derive the scalar covariance parameters."""
    e_gh = np.exp(-gamma * h)
    e_2gh = np.exp(-2 * gamma * h)
    spp = 1.0 - e_2gh
    sxp = (1.0 - e_gh) ** 2 / gamma
    sxx = (2.0 / gamma) * (h - (2.0 / gamma) * (1.0 - e_gh) + (1.0 / (2.0 * gamma)) * (1.0 - e_2gh))
    return sxx, sxp, spp


def _cholesky_sample(d, sxx, sxp, spp, rng):
    """Sample correlated noise via Cholesky."""
    L11 = np.sqrt(sxx)
    L21 = sxp / L11
    L22 = np.sqrt(max(0.0, spp - L21 ** 2))
    z1 = rng.standard_normal(d)
    z2 = rng.standard_normal(d)
    return L11 * z1, L21 * z1 + L22 * z2


def _ulmc_one_step(x, p, h, gamma, Q, c_vec, sxx, sxp, spp, rng):
    """Independently compute one ULMC step from the formulas in instruction.md."""
    e_gh = np.exp(-gamma * h)
    coeff_p = (1.0 - e_gh) / gamma
    coeff_grad = (1.0 / gamma) * (h - coeff_p)
    grad = Q @ x + c_vec
    xi1, xi2 = _cholesky_sample(len(x), sxx, sxp, spp, rng)
    x_new = x + coeff_p * p + xi1 - coeff_grad * grad
    p_new = e_gh * p + xi2 - coeff_p * grad
    return x_new, p_new


def _error_bound_ulmc(x, p, h, beta, gamma, Q, c_vec, H):
    """Compute ULMC error bound from the formula."""
    p_H_norm = np.sqrt(max(0.0, float(p @ H @ p)))
    grad_norm = np.linalg.norm(Q @ x + c_vec)
    tr_H = np.trace(H)
    return (beta ** 0.5 * h ** 2 * p_H_norm
            + beta * h ** 3 * grad_norm
            + beta ** 0.5 * gamma ** 0.5 * h ** 2.5 * np.sqrt(tr_H))


def _error_bound_rmd_weak(x, p, h, beta, gamma, Q, c_vec, H):
    """Compute RMD weak error bound from the formula."""
    p_H_norm = np.sqrt(max(0.0, float(p @ H @ p)))
    grad_norm = np.linalg.norm(Q @ x + c_vec)
    tr_H = np.trace(H)
    return (beta ** 1.5 * h ** 4 * p_H_norm
            + beta ** 2 * h ** 5 * grad_norm
            + beta ** 1.5 * gamma ** 0.5 * h ** 4.5 * np.sqrt(tr_H))


def _cross_reg(x, p, h, beta, gamma, Q, c_vec, H):
    """Compute cross-regularity b^2 from the formula."""
    p_H_sq = max(0.0, float(p @ H @ p))
    grad_sq = float(np.linalg.norm(Q @ x + c_vec) ** 2)
    tr_H = np.trace(H)
    return (beta * h ** 3 / gamma * p_H_sq
            + beta * h ** 4 * tr_H
            + beta ** 2 * h ** 5 / gamma * grad_sq)


# ═══════════════════════════════════════════════
# CATEGORY 1: FILE AND STRUCTURE (3 tests)
# ═══════════════════════════════════════════════

def test_1_01_solve_py_exists():
    assert SOLUTION_PATH.exists(), "solve.py not found"


def test_1_02_output_file_created(output_file):
    assert OUTPUT_PATH.exists(), "Output JSON not created"


def test_1_03_top_level_keys(result):
    expected = {
        "noise_covariance", "ulmc", "rmd", "error_bounds",
        "cross_regularity", "sample_complexity",
        "potential_values", "diagnostics"
    }
    assert set(result.keys()) == expected


def test_1_04_return_matches_file(result, output_file):
    assert json.dumps(result, sort_keys=True) == json.dumps(output_file, sort_keys=True)


# ═══════════════════════════════════════════════
# CATEGORY 2: NOISE COVARIANCE — derived from formulas (5 tests)
# ═══════════════════════════════════════════════

def test_2_01_noise_cov_sigma_pp(result, cfg):
    """sigma_pp = 1 - exp(-2*gamma*h), derived from input."""
    gamma = cfg["dynamics"]["gamma"]
    h = cfg["ulmc"]["step_size"]
    expected = 1.0 - np.exp(-2 * gamma * h)
    assert abs(result["noise_covariance"]["ulmc"]["sigma_pp"] - expected) < 1e-8


def test_2_02_noise_cov_sigma_xp(result, cfg):
    """sigma_xp = (1 - exp(-gamma*h))^2 / gamma, derived from input."""
    gamma = cfg["dynamics"]["gamma"]
    h = cfg["ulmc"]["step_size"]
    expected = (1.0 - np.exp(-gamma * h)) ** 2 / gamma
    assert abs(result["noise_covariance"]["ulmc"]["sigma_xp"] - expected) < 1e-8


def test_2_03_noise_cov_sigma_xx(result, cfg):
    """sigma_xx derived from the full formula using input parameters."""
    gamma = cfg["dynamics"]["gamma"]
    h = cfg["ulmc"]["step_size"]
    expected, _, _ = _noise_cov(h, gamma)
    assert abs(result["noise_covariance"]["ulmc"]["sigma_xx"] - expected) < 1e-8


def test_2_04_noise_cov_positive_definite(result, cfg):
    """The 2x2 covariance matrix must be positive definite (det > 0)."""
    nc = result["noise_covariance"]["ulmc"]
    det = nc["sigma_xx"] * nc["sigma_pp"] - nc["sigma_xp"] ** 2
    assert det > 0, f"Covariance not PD: det={det}"


def test_2_05_noise_cov_rmd_matches_ulmc(result, cfg):
    """When h_ulmc == h_rmd, the full-step noise covariances must be identical."""
    h_ulmc = cfg["ulmc"]["step_size"]
    h_rmd = cfg["rmd"]["step_size"]
    if abs(h_ulmc - h_rmd) < 1e-12:
        for key in ["sigma_xx", "sigma_xp", "sigma_pp"]:
            assert abs(result["noise_covariance"]["ulmc"][key] -
                       result["noise_covariance"]["rmd_full_step"][key]) < 1e-10


# ═══════════════════════════════════════════════
# CATEGORY 3: ULMC TRAJECTORY — independently derived (7 tests)
# ═══════════════════════════════════════════════

def test_3_01_ulmc_lengths(result, cfg):
    N = cfg["ulmc"]["num_steps"]
    d = cfg["potential"]["d"]
    assert len(result["ulmc"]["x"]) == N + 1
    assert len(result["ulmc"]["p"]) == N + 1
    assert all(len(xi) == d for xi in result["ulmc"]["x"])


def test_3_02_ulmc_initial_conditions(result, cfg):
    """ULMC x[0] and p[0] must equal the input initial conditions."""
    for i, (a, b) in enumerate(zip(result["ulmc"]["x"][0], cfg["initial"]["x0"])):
        assert abs(a - b) < 1e-8
    for i, (a, b) in enumerate(zip(result["ulmc"]["p"][0], cfg["initial"]["p0"])):
        assert abs(a - b) < 1e-8


def test_3_03_ulmc_x1_derived(result, cfg):
    """Independently compute x[1] from the ULMC formula and verify.
    Uses the same RNG seed and step to derive the expected value."""
    Q = np.array(cfg["potential"]["Q"])
    c_vec = np.array(cfg["potential"]["c"])
    gamma = cfg["dynamics"]["gamma"]
    h = cfg["ulmc"]["step_size"]
    x0 = np.array(cfg["initial"]["x0"])
    p0 = np.array(cfg["initial"]["p0"])
    seed = cfg["ulmc"]["seed"]

    sxx, sxp, spp = _noise_cov(h, gamma)
    rng = np.random.default_rng(seed)
    x1, p1 = _ulmc_one_step(x0, p0, h, gamma, Q, c_vec, sxx, sxp, spp, rng)

    for i in range(len(x0)):
        assert abs(result["ulmc"]["x"][1][i] - x1[i]) < 1e-6, (
            f"ULMC x[1][{i}]: got {result['ulmc']['x'][1][i]}, independently derived {x1[i]}"
        )
    for i in range(len(p0)):
        assert abs(result["ulmc"]["p"][1][i] - p1[i]) < 1e-6, (
            f"ULMC p[1][{i}]: got {result['ulmc']['p'][1][i]}, independently derived {p1[i]}"
        )


def test_3_04_ulmc_x5_derived(result, cfg):
    """Independently compute the first 5 ULMC iterates and verify x[5]."""
    Q = np.array(cfg["potential"]["Q"])
    c_vec = np.array(cfg["potential"]["c"])
    gamma = cfg["dynamics"]["gamma"]
    h = cfg["ulmc"]["step_size"]
    x0 = np.array(cfg["initial"]["x0"])
    p0 = np.array(cfg["initial"]["p0"])
    seed = cfg["ulmc"]["seed"]

    sxx, sxp, spp = _noise_cov(h, gamma)
    rng = np.random.default_rng(seed)
    x, p = x0.copy(), p0.copy()
    for _ in range(5):
        x, p = _ulmc_one_step(x, p, h, gamma, Q, c_vec, sxx, sxp, spp, rng)

    for i in range(len(x0)):
        assert abs(result["ulmc"]["x"][5][i] - x[i]) < 1e-5, (
            f"ULMC x[5][{i}]: got {result['ulmc']['x'][5][i]}, independently derived {x[i]}"
        )


def test_3_05_ulmc_final_derived(result, cfg):
    """Independently run all N ULMC steps and verify the final iterate."""
    Q = np.array(cfg["potential"]["Q"])
    c_vec = np.array(cfg["potential"]["c"])
    gamma = cfg["dynamics"]["gamma"]
    h = cfg["ulmc"]["step_size"]
    N = cfg["ulmc"]["num_steps"]
    x0 = np.array(cfg["initial"]["x0"])
    p0 = np.array(cfg["initial"]["p0"])
    seed = cfg["ulmc"]["seed"]

    sxx, sxp, spp = _noise_cov(h, gamma)
    rng = np.random.default_rng(seed)
    x, p = x0.copy(), p0.copy()
    for _ in range(N):
        x, p = _ulmc_one_step(x, p, h, gamma, Q, c_vec, sxx, sxp, spp, rng)

    for i in range(len(x0)):
        assert abs(result["ulmc"]["x"][-1][i] - x[i]) < 1e-4, (
            f"ULMC x[N][{i}]: got {result['ulmc']['x'][-1][i]}, independently derived {x[i]}"
        )


def test_3_06_ulmc_potential_at_step_0(result, cfg):
    """V(x0) = 0.5*x0^T Q x0 + c^T x0, computed from input."""
    Q = np.array(cfg["potential"]["Q"])
    c_vec = np.array(cfg["potential"]["c"])
    x0 = np.array(cfg["initial"]["x0"])
    expected = 0.5 * float(x0 @ Q @ x0) + float(c_vec @ x0)
    assert abs(result["potential_values"]["ulmc"][0] - expected) < 1e-6


def test_3_07_ulmc_potential_at_step_1(result, cfg):
    """V(x1) computed from the independently-derived x1."""
    Q = np.array(cfg["potential"]["Q"])
    c_vec = np.array(cfg["potential"]["c"])
    gamma = cfg["dynamics"]["gamma"]
    h = cfg["ulmc"]["step_size"]
    x0 = np.array(cfg["initial"]["x0"])
    p0 = np.array(cfg["initial"]["p0"])
    seed = cfg["ulmc"]["seed"]

    sxx, sxp, spp = _noise_cov(h, gamma)
    rng = np.random.default_rng(seed)
    x1, _ = _ulmc_one_step(x0, p0, h, gamma, Q, c_vec, sxx, sxp, spp, rng)
    expected = 0.5 * float(x1 @ Q @ x1) + float(c_vec @ x1)
    assert abs(result["potential_values"]["ulmc"][1] - expected) < 1e-5


# ═══════════════════════════════════════════════
# CATEGORY 4: RMD TRAJECTORY — derived from formulas (8 tests)
# ═══════════════════════════════════════════════

def test_4_01_rmd_lengths(result, cfg):
    N = cfg["rmd"]["num_steps"]
    d = cfg["potential"]["d"]
    assert len(result["rmd"]["x"]) == N + 1
    assert len(result["rmd"]["p"]) == N + 1
    assert len(result["rmd"]["u_samples"]) == N
    assert len(result["rmd"]["v_samples"]) == N


def test_4_02_rmd_initial_conditions(result, cfg):
    for i, (a, b) in enumerate(zip(result["rmd"]["x"][0], cfg["initial"]["x0"])):
        assert abs(a - b) < 1e-8


def test_4_03_rmd_u_distribution_cdf_check(result, cfg):
    """Verify the first u sample satisfies the CDF bisection equation.
    Given u_0, check that F_u(u_0) is in (0,1) and matches the expected CDF formula."""
    gamma = cfg["dynamics"]["gamma"]
    h = cfg["rmd"]["step_size"]
    u0 = result["rmd"]["u_samples"][0]
    Z_u = h - (1.0 - np.exp(-gamma * h)) / gamma
    cdf_val = (h / Z_u) * (u0 - (np.exp(-gamma * (1 - u0) * h) - np.exp(-gamma * h)) / (gamma * h))
    assert 0 < cdf_val < 1, f"F_u(u_0) = {cdf_val}, should be in (0,1)"
    # u should be in (0, 1)
    assert 0 < u0 < 1


def test_4_04_rmd_v_inverse_cdf_check(result, cfg):
    """Verify the first v sample is consistent with the closed-form inverse CDF.
    Given v_0, recover p = (exp(-gamma*(1-v)*h) - exp(-gamma*h)) / (1 - exp(-gamma*h))
    and check p is in (0,1)."""
    gamma = cfg["dynamics"]["gamma"]
    h = cfg["rmd"]["step_size"]
    v0 = result["rmd"]["v_samples"][0]
    e_gh = np.exp(-gamma * h)
    # From inverse CDF: v = 1 + ln(e^{-gh} + p*(1-e^{-gh})) / (gamma*h)
    # => exp(gamma*h*(v-1)) = e^{-gh} + p*(1-e^{-gh})
    # => p = (exp(gamma*h*(v-1)) - e^{-gh}) / (1 - e^{-gh})
    p_recovered = (np.exp(gamma * h * (v0 - 1)) - e_gh) / (1 - e_gh)
    assert 0 < p_recovered < 1, (
        f"Recovered p={p_recovered} from v_0={v0}, should be in (0,1)"
    )


def test_4_05_rmd_u_distribution_not_uniform(result):
    """The u distribution is weighted toward 0 for large gamma*h.
    Mean of u_samples must be significantly less than 0.5."""
    u_mean = np.mean(result["rmd"]["u_samples"])
    assert u_mean < 0.35, (
        f"Mean of u_samples = {u_mean:.4f}, expected < 0.35 (non-uniform)"
    )


def test_4_06_rmd_x1_derived(result, cfg):
    """Independently compute the full first RMD step and verify x[1].
    This includes: sampling u_0, v_0, computing midpoints, evaluating gradients at midpoints."""
    Q = np.array(cfg["potential"]["Q"])
    c_vec = np.array(cfg["potential"]["c"])
    H = np.array(cfg["potential"]["H"])
    gamma = cfg["dynamics"]["gamma"]
    h = cfg["rmd"]["step_size"]
    d = cfg["potential"]["d"]
    x0 = np.array(cfg["initial"]["x0"])
    p0 = np.array(cfg["initial"]["p0"])
    seed = cfg["rmd"]["seed"]

    rng = np.random.default_rng(seed)

    # Sample u from f_u via bisection
    Z_u = h - (1.0 - np.exp(-gamma * h)) / gamma
    def cdf_u(u):
        return (h / Z_u) * (u - (np.exp(-gamma * (1 - u) * h) - np.exp(-gamma * h)) / (gamma * h))
    target_u = rng.uniform()
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if cdf_u(mid) < target_u:
            lo = mid
        else:
            hi = mid
    u_n = (lo + hi) / 2

    # Sample v from f_v via inverse CDF
    e_gh = np.exp(-gamma * h)
    p_val = rng.uniform()
    v_n = 1.0 + np.log(e_gh + p_val * (1 - e_gh)) / (gamma * h)

    # Verify u and v match
    assert abs(result["rmd"]["u_samples"][0] - u_n) < 1e-8, (
        f"u_0: got {result['rmd']['u_samples'][0]}, derived {u_n}"
    )
    assert abs(result["rmd"]["v_samples"][0] - v_n) < 1e-8, (
        f"v_0: got {result['rmd']['v_samples'][0]}, derived {v_n}"
    )

    grad_x0 = Q @ x0 + c_vec

    # Midpoint X_hat+ (ULMC sub-step of size u*h)
    uh = u_n * h
    sxx_u, sxp_u, spp_u = _noise_cov(uh, gamma)
    e_guh = np.exp(-gamma * uh)
    coeff_p_u = (1.0 - e_guh) / gamma
    coeff_grad_u = (1.0 / gamma) * (uh - coeff_p_u)
    xi1_u, _ = _cholesky_sample(d, sxx_u, sxp_u, spp_u, rng)
    x_mid_plus = x0 + coeff_p_u * p0 + xi1_u - coeff_grad_u * grad_x0

    # Midpoint X_hat++ (ULMC sub-step of size v*h)
    vh = v_n * h
    sxx_v, sxp_v, spp_v = _noise_cov(vh, gamma)
    e_gvh = np.exp(-gamma * vh)
    coeff_p_v = (1.0 - e_gvh) / gamma
    coeff_grad_v = (1.0 / gamma) * (vh - coeff_p_v)
    xi1_v, _ = _cholesky_sample(d, sxx_v, sxp_v, spp_v, rng)
    x_mid_pp = x0 + coeff_p_v * p0 + xi1_v - coeff_grad_v * grad_x0

    # Full step using midpoint gradients
    sxx_h, sxp_h, spp_h = _noise_cov(h, gamma)
    coeff_p_h = (1.0 - e_gh) / gamma
    coeff_grad_h = (1.0 / gamma) * (h - coeff_p_h)
    xi1_h, xi2_h = _cholesky_sample(d, sxx_h, sxp_h, spp_h, rng)
    grad_mid_plus = Q @ x_mid_plus + c_vec
    grad_mid_pp = Q @ x_mid_pp + c_vec
    x1 = x0 + coeff_p_h * p0 + xi1_h - coeff_grad_h * grad_mid_plus
    p1 = e_gh * p0 + xi2_h - coeff_p_h * grad_mid_pp

    for i in range(d):
        assert abs(result["rmd"]["x"][1][i] - x1[i]) < 1e-6, (
            f"RMD x[1][{i}]: got {result['rmd']['x'][1][i]}, independently derived {x1[i]}"
        )
        assert abs(result["rmd"]["p"][1][i] - p1[i]) < 1e-6, (
            f"RMD p[1][{i}]: got {result['rmd']['p'][1][i]}, independently derived {p1[i]}"
        )


def test_4_07_rmd_differs_from_ulmc(result):
    """RMD and ULMC x[1] must differ (different algorithms, different seeds)."""
    ulmc_x1 = np.array(result["ulmc"]["x"][1])
    rmd_x1 = np.array(result["rmd"]["x"][1])
    assert np.linalg.norm(ulmc_x1 - rmd_x1) > 1e-6


def test_4_08_rmd_potential_at_step_0(result, cfg):
    """V(x0) for RMD must equal V(x0) for ULMC (same initial point)."""
    assert abs(result["potential_values"]["rmd"][0] - result["potential_values"]["ulmc"][0]) < 1e-10


# ═══════════════════════════════════════════════
# CATEGORY 5: ERROR BOUNDS — formula verification (7 tests)
# ═══════════════════════════════════════════════

def test_5_01_ulmc_error_bound_step0_derived(result, cfg):
    """ULMC error bound at step 0, independently derived from the formula:
    E = beta^{1/2} h^2 ||p||_H + beta h^3 ||grad V|| + beta^{1/2} gamma^{1/2} h^{5/2} sqrt(tr(H))"""
    Q = np.array(cfg["potential"]["Q"])
    H = np.array(cfg["potential"]["H"])
    c_vec = np.array(cfg["potential"]["c"])
    beta = cfg["potential"]["beta"]
    gamma = cfg["dynamics"]["gamma"]
    h = cfg["ulmc"]["step_size"]
    x0 = np.array(cfg["initial"]["x0"])
    p0 = np.array(cfg["initial"]["p0"])

    expected = _error_bound_ulmc(x0, p0, h, beta, gamma, Q, c_vec, H)
    assert abs(result["error_bounds"]["ulmc"][0] - expected) < 1e-8, (
        f"ULMC error[0]: got {result['error_bounds']['ulmc'][0]}, derived {expected}"
    )


def test_5_02_ulmc_error_bound_uses_H_norm(result, cfg):
    """The error bound must use ||p||_H = sqrt(p^T H p), NOT ||p||.
    Compute both and verify the result matches H-norm version only."""
    Q = np.array(cfg["potential"]["Q"])
    H = np.array(cfg["potential"]["H"])
    c_vec = np.array(cfg["potential"]["c"])
    beta = cfg["potential"]["beta"]
    gamma = cfg["dynamics"]["gamma"]
    h = cfg["ulmc"]["step_size"]
    x0 = np.array(cfg["initial"]["x0"])
    p0 = np.array(cfg["initial"]["p0"])

    p_H_norm = np.sqrt(float(p0 @ H @ p0))
    p_eucl = np.linalg.norm(p0)
    grad_norm = np.linalg.norm(Q @ x0 + c_vec)
    tr_H = np.trace(H)

    correct = (beta ** 0.5 * h ** 2 * p_H_norm
               + beta * h ** 3 * grad_norm
               + beta ** 0.5 * gamma ** 0.5 * h ** 2.5 * np.sqrt(tr_H))

    wrong = (beta ** 0.5 * h ** 2 * p_eucl
             + beta * h ** 3 * grad_norm
             + beta ** 0.5 * gamma ** 0.5 * h ** 2.5 * np.sqrt(tr_H))

    actual = result["error_bounds"]["ulmc"][0]
    assert abs(actual - correct) < 1e-8
    assert abs(p_H_norm - p_eucl) > 0.01, "Test precondition: H-norm and Euclidean should differ"
    assert abs(actual - wrong) > 1e-6, "Error bound uses Euclidean norm instead of H-norm"


def test_5_03_ulmc_error_bound_uses_trH_not_trQ(result, cfg):
    """Error bound must use tr(H) in the noise term, not tr(Q)."""
    Q = np.array(cfg["potential"]["Q"])
    H = np.array(cfg["potential"]["H"])
    c_vec = np.array(cfg["potential"]["c"])
    beta = cfg["potential"]["beta"]
    gamma = cfg["dynamics"]["gamma"]
    h = cfg["ulmc"]["step_size"]
    x0 = np.array(cfg["initial"]["x0"])
    p0 = np.array(cfg["initial"]["p0"])

    p_H_norm = np.sqrt(float(p0 @ H @ p0))
    grad_norm = np.linalg.norm(Q @ x0 + c_vec)
    tr_H = np.trace(H)
    tr_Q = np.trace(Q)

    wrong = (beta ** 0.5 * h ** 2 * p_H_norm
             + beta * h ** 3 * grad_norm
             + beta ** 0.5 * gamma ** 0.5 * h ** 2.5 * np.sqrt(tr_Q))

    actual = result["error_bounds"]["ulmc"][0]
    assert abs(tr_H - tr_Q) > 0.1, "Test precondition: tr(H) must differ from tr(Q)"
    assert abs(actual - wrong) > 1e-8, "Error bound uses tr(Q) instead of tr(H)"


def test_5_04_rmd_weak_bound_derived(result, cfg):
    """RMD weak bound at step 0, independently derived:
    E_w = beta^{3/2} h^4 ||p||_H + beta^2 h^5 ||grad V|| + beta^{3/2} gamma^{1/2} h^{9/2} sqrt(tr(H))"""
    Q = np.array(cfg["potential"]["Q"])
    H = np.array(cfg["potential"]["H"])
    c_vec = np.array(cfg["potential"]["c"])
    beta = cfg["potential"]["beta"]
    gamma = cfg["dynamics"]["gamma"]
    h = cfg["rmd"]["step_size"]
    x0 = np.array(cfg["initial"]["x0"])
    p0 = np.array(cfg["initial"]["p0"])

    expected = _error_bound_rmd_weak(x0, p0, h, beta, gamma, Q, c_vec, H)
    assert abs(result["error_bounds"]["rmd_weak"][0] - expected) < 1e-10, (
        f"RMD weak[0]: got {result['error_bounds']['rmd_weak'][0]}, derived {expected}"
    )


def test_5_05_rmd_weak_smaller_than_strong(result, cfg):
    """RMD weak error (h^4 terms) must be smaller than strong error (h^2 terms) for small h."""
    h = cfg["rmd"]["step_size"]
    assert h < 0.1, "Test requires small h"
    for i in range(len(result["error_bounds"]["rmd_weak"])):
        weak = result["error_bounds"]["rmd_weak"][i]
        strong = result["error_bounds"]["rmd_strong"][i]
        ratio = weak / strong if strong > 0 else 0
        assert ratio < 1, (
            f"RMD weak/strong ratio at step {i}: {ratio:.6f}, expected < 1"
        )


def test_5_06_rmd_strong_equals_ulmc_formula_at_step0(result, cfg):
    """RMD strong bound should use the same formula as ULMC error bound."""
    Q = np.array(cfg["potential"]["Q"])
    H = np.array(cfg["potential"]["H"])
    c_vec = np.array(cfg["potential"]["c"])
    beta = cfg["potential"]["beta"]
    gamma = cfg["dynamics"]["gamma"]
    h = cfg["rmd"]["step_size"]
    x0 = np.array(cfg["initial"]["x0"])
    p0 = np.array(cfg["initial"]["p0"])

    expected = _error_bound_ulmc(x0, p0, h, beta, gamma, Q, c_vec, H)
    assert abs(result["error_bounds"]["rmd_strong"][0] - expected) < 1e-8


def test_5_07_error_bounds_at_multiple_steps(result, cfg):
    """Verify error bounds at steps 0, 1, and 2 for ULMC (derived from trajectory)."""
    Q = np.array(cfg["potential"]["Q"])
    H = np.array(cfg["potential"]["H"])
    c_vec = np.array(cfg["potential"]["c"])
    beta = cfg["potential"]["beta"]
    gamma = cfg["dynamics"]["gamma"]
    h = cfg["ulmc"]["step_size"]

    for step in [0, 1, 2]:
        x = np.array(result["ulmc"]["x"][step])
        p = np.array(result["ulmc"]["p"][step])
        expected = _error_bound_ulmc(x, p, h, beta, gamma, Q, c_vec, H)
        assert abs(result["error_bounds"]["ulmc"][step] - expected) < 1e-6, (
            f"ULMC error[{step}]: got {result['error_bounds']['ulmc'][step]}, derived {expected}"
        )


# ═══════════════════════════════════════════════
# CATEGORY 6: CROSS-REGULARITY — formula verification (5 tests)
# ═══════════════════════════════════════════════

def test_6_01_cross_reg_step0_derived(result, cfg):
    """b^2 at step 0, independently derived:
    b^2 = (beta*h^3/gamma)*||p||_H^2 + beta*h^4*tr(H) + (beta^2*h^5/gamma)*||grad V||^2"""
    Q = np.array(cfg["potential"]["Q"])
    H = np.array(cfg["potential"]["H"])
    c_vec = np.array(cfg["potential"]["c"])
    beta = cfg["potential"]["beta"]
    gamma = cfg["dynamics"]["gamma"]
    h = cfg["ulmc"]["step_size"]
    x0 = np.array(cfg["initial"]["x0"])
    p0 = np.array(cfg["initial"]["p0"])

    expected = _cross_reg(x0, p0, h, beta, gamma, Q, c_vec, H)
    assert abs(result["cross_regularity"]["b_squared"][0] - expected) < 1e-8, (
        f"cross_reg[0]: got {result['cross_regularity']['b_squared'][0]}, derived {expected}"
    )


def test_6_02_cross_reg_uses_H_norm_squared(result, cfg):
    """Must use ||p||_H^2 = p^T H p, not ||p||^2 = p^T p."""
    Q = np.array(cfg["potential"]["Q"])
    H = np.array(cfg["potential"]["H"])
    c_vec = np.array(cfg["potential"]["c"])
    beta = cfg["potential"]["beta"]
    gamma = cfg["dynamics"]["gamma"]
    h = cfg["ulmc"]["step_size"]
    x0 = np.array(cfg["initial"]["x0"])
    p0 = np.array(cfg["initial"]["p0"])

    p_H_sq = float(p0 @ H @ p0)
    p_eucl_sq = float(np.linalg.norm(p0) ** 2)
    assert abs(p_H_sq - p_eucl_sq) > 0.01, "Precondition: H-sq and Euclidean-sq should differ"

    grad_sq = float(np.linalg.norm(Q @ x0 + c_vec) ** 2)
    tr_H = np.trace(H)

    wrong = (beta * h ** 3 / gamma * p_eucl_sq
             + beta * h ** 4 * tr_H
             + beta ** 2 * h ** 5 / gamma * grad_sq)

    actual = result["cross_regularity"]["b_squared"][0]
    assert abs(actual - wrong) > 1e-10, "Uses ||p||^2 instead of ||p||_H^2"


def test_6_03_cross_reg_h_exponents(result, cfg):
    """Must use h^3, h^4, h^5 (not h^2, h^3, h^4)."""
    Q = np.array(cfg["potential"]["Q"])
    H = np.array(cfg["potential"]["H"])
    c_vec = np.array(cfg["potential"]["c"])
    beta = cfg["potential"]["beta"]
    gamma = cfg["dynamics"]["gamma"]
    h = cfg["ulmc"]["step_size"]
    x0 = np.array(cfg["initial"]["x0"])
    p0 = np.array(cfg["initial"]["p0"])

    p_H_sq = float(p0 @ H @ p0)
    grad_sq = float(np.linalg.norm(Q @ x0 + c_vec) ** 2)
    tr_H = np.trace(H)

    wrong = (beta * h ** 2 / gamma * p_H_sq
             + beta * h ** 3 * tr_H
             + beta ** 2 * h ** 4 / gamma * grad_sq)

    actual = result["cross_regularity"]["b_squared"][0]
    assert abs(actual - wrong) > 1e-10, "Cross-regularity uses h^(2,3,4) instead of h^(3,4,5)"


def test_6_04_cross_reg_at_multiple_steps(result, cfg):
    """Verify cross-regularity at steps 0, 5, 10 using trajectory values."""
    Q = np.array(cfg["potential"]["Q"])
    H = np.array(cfg["potential"]["H"])
    c_vec = np.array(cfg["potential"]["c"])
    beta = cfg["potential"]["beta"]
    gamma = cfg["dynamics"]["gamma"]
    h = cfg["ulmc"]["step_size"]

    for step in [0, 5, 10]:
        x = np.array(result["ulmc"]["x"][step])
        p = np.array(result["ulmc"]["p"][step])
        expected = _cross_reg(x, p, h, beta, gamma, Q, c_vec, H)
        assert abs(result["cross_regularity"]["b_squared"][step] - expected) < 1e-8, (
            f"cross_reg[{step}]: got {result['cross_regularity']['b_squared'][step]}, derived {expected}"
        )


def test_6_05_cross_reg_length(result, cfg):
    assert len(result["cross_regularity"]["b_squared"]) == cfg["ulmc"]["num_steps"]


# ═══════════════════════════════════════════════
# CATEGORY 7: SAMPLE COMPLEXITY — formula verification (9 tests)
# ═══════════════════════════════════════════════

def test_7_01_sc_ulmc_strongly_convex(result, cfg):
    """ULMC SC: h = eps/(kappa*sqrt(tr(H))), N = kappa^{3/2}*sqrt(tr(H))/(sqrt(beta)*eps)."""
    H = np.array(cfg["potential"]["H"])
    eps = cfg["convergence"]["epsilon"]
    alpha = cfg["potential"]["alpha"]
    beta = cfg["potential"]["beta"]
    kappa = beta / alpha
    tr_H = np.trace(H)

    exp_h = eps / (kappa * np.sqrt(tr_H))
    exp_N = kappa ** 1.5 * np.sqrt(tr_H) / (np.sqrt(beta) * eps)

    assert abs(result["sample_complexity"]["strongly_convex"]["ulmc_h"] - exp_h) < 1e-8
    assert abs(result["sample_complexity"]["strongly_convex"]["ulmc_N"] - exp_N) < 1e-4


def test_7_02_sc_rmd_strongly_convex(result, cfg):
    """RMD SC: h = beta^{-1/6}*tr(H)^{-1/3}*eps^{2/3},
    N = kappa*(tr(H)/beta)^{1/3}*eps^{-2/3}."""
    H = np.array(cfg["potential"]["H"])
    eps = cfg["convergence"]["epsilon"]
    alpha = cfg["potential"]["alpha"]
    beta = cfg["potential"]["beta"]
    kappa = beta / alpha
    tr_H = np.trace(H)

    exp_h = beta ** (-1.0 / 6) * tr_H ** (-1.0 / 3) * eps ** (2.0 / 3)
    exp_N = kappa * (tr_H / beta) ** (1.0 / 3) * eps ** (-2.0 / 3)

    assert abs(result["sample_complexity"]["strongly_convex"]["rmd_h"] - exp_h) < 1e-8
    assert abs(result["sample_complexity"]["strongly_convex"]["rmd_N"] - exp_N) < 1e-4


def test_7_03_sc_general_convex_ulmc(result, cfg):
    """ULMC GC: h = min(eps^2/(sqrt(beta)*sqrt(tr(H))*W), eps^2/(beta^{3/2}*W^2)),
    N = max(beta*sqrt(tr(H))*W/eps^4, beta^2*W^4/eps^4)."""
    H = np.array(cfg["potential"]["H"])
    eps = cfg["convergence"]["epsilon"]
    beta = cfg["potential"]["beta"]
    W = cfg["convergence"]["W2_init"]
    tr_H = np.trace(H)

    exp_h = min(eps ** 2 / (np.sqrt(beta) * np.sqrt(tr_H) * W),
                eps ** 2 / (beta ** 1.5 * W ** 2))
    exp_N = max(beta * np.sqrt(tr_H) * W / eps ** 4,
                beta ** 2 * W ** 4 / eps ** 4)

    assert abs(result["sample_complexity"]["general_convex"]["ulmc_h"] - exp_h) < 1e-10
    assert abs(result["sample_complexity"]["general_convex"]["ulmc_N"] - exp_N) < 1


def test_7_04_sc_general_convex_rmd(result, cfg):
    """RMD GC: h = eps/(sqrt(beta)*tr(H)^{1/4}*sqrt(W)),
    N = beta*tr(H)^{1/4}*W^{5/2}/eps^3."""
    H = np.array(cfg["potential"]["H"])
    eps = cfg["convergence"]["epsilon"]
    beta = cfg["potential"]["beta"]
    W = cfg["convergence"]["W2_init"]
    tr_H = np.trace(H)

    exp_h = eps / (np.sqrt(beta) * tr_H ** 0.25 * np.sqrt(W))
    exp_N = beta * tr_H ** 0.25 * W ** 2.5 / eps ** 3

    assert abs(result["sample_complexity"]["general_convex"]["rmd_h"] - exp_h) < 1e-8
    assert abs(result["sample_complexity"]["general_convex"]["rmd_N"] - exp_N) < 1


def test_7_05_sc_dimension_dependent_ulmc(result, cfg):
    """Prior work ULMC: N_dim = kappa^{3/2}*sqrt(d)/eps — NO beta^{-1/2}."""
    d = cfg["potential"]["d"]
    eps = cfg["convergence"]["epsilon"]
    alpha = cfg["potential"]["alpha"]
    beta = cfg["potential"]["beta"]
    kappa = beta / alpha
    exp = kappa ** 1.5 * np.sqrt(d) / eps
    assert abs(result["sample_complexity"]["dimension_dependent"]["ulmc_N_sc"] - exp) < 1e-4


def test_7_06_sc_dimension_dependent_rmd(result, cfg):
    """Prior work RMD: N_dim = kappa*d^{1/3}*eps^{-2/3}."""
    d = cfg["potential"]["d"]
    eps = cfg["convergence"]["epsilon"]
    alpha = cfg["potential"]["alpha"]
    beta = cfg["potential"]["beta"]
    kappa = beta / alpha
    exp = kappa * d ** (1.0 / 3) * eps ** (-2.0 / 3)
    assert abs(result["sample_complexity"]["dimension_dependent"]["rmd_N_sc"] - exp) < 1e-4


def test_7_07_rmd_fewer_steps_than_ulmc_sc(result):
    """RMD should require fewer steps than ULMC in both SC and GC settings."""
    sc = result["sample_complexity"]["strongly_convex"]
    assert sc["rmd_N"] < sc["ulmc_N"]
    gc = result["sample_complexity"]["general_convex"]
    assert gc["rmd_N"] < gc["ulmc_N"]


def test_7_08_dimfree_speedup_ulmc_derived(result, cfg):
    """speedup = N_dim_dep / N_dim_free = sqrt(beta*d/tr(H)). Must be > 1."""
    d = cfg["potential"]["d"]
    beta = cfg["potential"]["beta"]
    H = np.array(cfg["potential"]["H"])
    tr_H = np.trace(H)
    expected = np.sqrt(beta * d / tr_H)
    actual = result["diagnostics"]["dimfree_speedup_ulmc"]
    assert abs(actual - expected) < 1e-6
    assert actual > 1.0, f"Speedup should be > 1, got {actual}"


def test_7_09_dimfree_speedup_uses_beta(result, cfg):
    """The speedup formula includes beta: sqrt(beta*d/tr(H)), not sqrt(d/tr(H)).
    If agent omits beta, the speedup would be < 1 for our test case."""
    d = cfg["potential"]["d"]
    beta = cfg["potential"]["beta"]
    H = np.array(cfg["potential"]["H"])
    tr_H = np.trace(H)

    correct = np.sqrt(beta * d / tr_H)
    wrong = np.sqrt(d / tr_H)

    actual = result["diagnostics"]["dimfree_speedup_ulmc"]
    assert abs(actual - correct) < 1e-6
    assert wrong < 1.0, "Precondition: without beta, speedup < 1"
    assert abs(actual - wrong) > 0.1, "Speedup missing beta factor"


# ═══════════════════════════════════════════════
# CATEGORY 8: DIAGNOSTICS — derived from input (7 tests)
# ═══════════════════════════════════════════════

def test_8_01_trace_H(result, cfg):
    H = np.array(cfg["potential"]["H"])
    assert abs(result["diagnostics"]["trace_H"] - np.trace(H)) < 1e-6


def test_8_02_trace_Q(result, cfg):
    Q = np.array(cfg["potential"]["Q"])
    assert abs(result["diagnostics"]["trace_Q"] - np.trace(Q)) < 1e-6


def test_8_03_kappa(result, cfg):
    expected = cfg["potential"]["beta"] / cfg["potential"]["alpha"]
    assert abs(result["diagnostics"]["kappa"] - expected) < 1e-6


def test_8_04_x_star_is_minimizer(result, cfg):
    """x_star must satisfy Q*x_star + c = 0."""
    Q = np.array(cfg["potential"]["Q"])
    c_vec = np.array(cfg["potential"]["c"])
    x_star = np.array(result["diagnostics"]["x_star"])
    grad = Q @ x_star + c_vec
    assert np.linalg.norm(grad) < 1e-6


def test_8_05_x_star_exact(result, cfg):
    """x_star = -Q^{-1} c, independently computed."""
    Q = np.array(cfg["potential"]["Q"])
    c_vec = np.array(cfg["potential"]["c"])
    expected = np.linalg.solve(Q, -c_vec)
    for i in range(len(expected)):
        assert abs(result["diagnostics"]["x_star"][i] - expected[i]) < 1e-6


def test_8_06_f_star(result, cfg):
    """f_star = V(x_star), derived."""
    Q = np.array(cfg["potential"]["Q"])
    c_vec = np.array(cfg["potential"]["c"])
    x_star = np.linalg.solve(Q, -c_vec)
    expected = 0.5 * float(x_star @ Q @ x_star) + float(c_vec @ x_star)
    assert abs(result["diagnostics"]["f_star"] - expected) < 1e-6


def test_8_07_loewner_ordering(result, cfg):
    """tr(H) >= tr(Q) since H >= Q in Loewner order."""
    assert result["diagnostics"]["trace_H"] >= result["diagnostics"]["trace_Q"] - 1e-6


# ═══════════════════════════════════════════════
# CATEGORY 9: POTENTIAL VALUES — derived (4 tests)
# ═══════════════════════════════════════════════

def test_9_01_potential_lengths(result, cfg):
    assert len(result["potential_values"]["ulmc"]) == cfg["ulmc"]["num_steps"] + 1
    assert len(result["potential_values"]["rmd"]) == cfg["rmd"]["num_steps"] + 1


def test_9_02_potential_initial_derived(result, cfg):
    """V(x0) = 0.5*x0^T Q x0 + c^T x0, derived."""
    Q = np.array(cfg["potential"]["Q"])
    c_vec = np.array(cfg["potential"]["c"])
    x0 = np.array(cfg["initial"]["x0"])
    expected = 0.5 * float(x0 @ Q @ x0) + float(c_vec @ x0)
    assert abs(result["potential_values"]["ulmc"][0] - expected) < 1e-6
    assert abs(result["potential_values"]["rmd"][0] - expected) < 1e-6


def test_9_03_potential_consistent_with_trajectory(result, cfg):
    """V(x_n) at step 5 of ULMC, computed from the reported trajectory."""
    Q = np.array(cfg["potential"]["Q"])
    c_vec = np.array(cfg["potential"]["c"])
    x5 = np.array(result["ulmc"]["x"][5])
    expected = 0.5 * float(x5 @ Q @ x5) + float(c_vec @ x5)
    assert abs(result["potential_values"]["ulmc"][5] - expected) < 1e-5


def test_9_04_potential_all_finite(result):
    for v in result["potential_values"]["ulmc"]:
        assert math.isfinite(v)
    for v in result["potential_values"]["rmd"]:
        assert math.isfinite(v)


# ═══════════════════════════════════════════════
# CATEGORY 10: CONSISTENCY AND FINITENESS (3 tests)
# ═══════════════════════════════════════════════

def test_10_01_all_values_finite(result):
    def check(obj, path=""):
        if isinstance(obj, (int, float)):
            assert math.isfinite(obj), f"Non-finite at {path}: {obj}"
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                check(v, f"{path}[{i}]")
        elif isinstance(obj, dict):
            for k, v in obj.items():
                check(v, f"{path}.{k}")
    check(result)


def test_10_02_ulmc_rmd_same_initial(result):
    for i in range(len(result["ulmc"]["x"][0])):
        assert abs(result["ulmc"]["x"][0][i] - result["rmd"]["x"][0][i]) < 1e-10
        assert abs(result["ulmc"]["p"][0][i] - result["rmd"]["p"][0][i]) < 1e-10


def test_10_03_noise_is_correlated(result):
    """sigma_xp > 0 confirms noise vectors are correlated, not independent."""
    assert result["noise_covariance"]["ulmc"]["sigma_xp"] > 0


# ═══════════════════════════════════════════════
# CATEGORY 11: ADVANCED TRAPS — discriminating tests (7 tests)
# ═══════════════════════════════════════════════

def test_11_01_ulmc_x10_independently_derived(result, cfg):
    """Verify ULMC x[10] by running 10 independent ULMC steps."""
    Q = np.array(cfg["potential"]["Q"])
    c_vec = np.array(cfg["potential"]["c"])
    gamma = cfg["dynamics"]["gamma"]
    h = cfg["ulmc"]["step_size"]
    x0 = np.array(cfg["initial"]["x0"])
    p0 = np.array(cfg["initial"]["p0"])
    seed = cfg["ulmc"]["seed"]

    sxx, sxp, spp = _noise_cov(h, gamma)
    rng = np.random.default_rng(seed)
    x, p = x0.copy(), p0.copy()
    for _ in range(10):
        x, p = _ulmc_one_step(x, p, h, gamma, Q, c_vec, sxx, sxp, spp, rng)
    for i in range(len(x0)):
        assert abs(result["ulmc"]["x"][10][i] - x[i]) < 1e-5


def test_11_02_rmd_trajectory_diverges_from_ulmc(result, cfg):
    """After multiple steps, RMD and ULMC should diverge significantly
    (different discretization, different seed). This catches agents that
    just run ULMC and label it as RMD."""
    N = min(cfg["ulmc"]["num_steps"], cfg["rmd"]["num_steps"])
    ulmc_final = np.array(result["ulmc"]["x"][N])
    rmd_final = np.array(result["rmd"]["x"][N])
    diff = np.linalg.norm(ulmc_final - rmd_final)
    assert diff > 0.01, (
        f"RMD and ULMC final x are too similar (diff={diff}), likely same algorithm"
    )


def test_11_03_error_bound_weak_exponents_differ(result, cfg):
    """RMD weak bound uses h^{4,5,4.5}, not h^{2,3,2.5} like the strong bound.
    If agent uses the same exponents for both, they'd be equal."""
    assert len(result["error_bounds"]["rmd_weak"]) > 0
    assert len(result["error_bounds"]["rmd_strong"]) > 0
    # For any reasonable h < 1, weak << strong
    ratio = result["error_bounds"]["rmd_weak"][0] / result["error_bounds"]["rmd_strong"][0]
    assert ratio < 0.01, (
        f"weak/strong ratio = {ratio:.6f}, expected << 1 (weak uses higher h powers)"
    )


def test_11_04_sc_dimfree_has_beta_in_denominator(result, cfg):
    """Dim-free ULMC N has sqrt(beta) in denominator. Dim-dep does NOT.
    If agent puts sqrt(beta) in both, the speedup would be exactly sqrt(d/tr(H))."""
    d = cfg["potential"]["d"]
    beta = cfg["potential"]["beta"]
    H = np.array(cfg["potential"]["H"])
    tr_H = np.trace(H)

    # Wrong: if both have same beta treatment, speedup = sqrt(d/tr(H)) < 1
    wrong_speedup = np.sqrt(d / tr_H)
    actual = result["diagnostics"]["dimfree_speedup_ulmc"]
    assert abs(actual - wrong_speedup) > 0.1, (
        "Speedup formula incorrect — missing asymmetry in beta factor"
    )


def test_11_05_rmd_gc_much_fewer_than_ulmc(result):
    """RMD general convex N ~ O(1/eps^3) << ULMC N ~ O(1/eps^4)."""
    gc = result["sample_complexity"]["general_convex"]
    ratio = gc["rmd_N"] / gc["ulmc_N"]
    assert ratio < 0.1, (
        f"RMD/ULMC GC ratio = {ratio:.4f}, expected << 1 (O(1/eps^3) vs O(1/eps^4))"
    )


def test_11_06_error_bound_rmd_weak_at_multiple_steps(result, cfg):
    """Verify RMD weak error at steps 0, 5, 10 from RMD trajectory values."""
    Q = np.array(cfg["potential"]["Q"])
    H = np.array(cfg["potential"]["H"])
    c_vec = np.array(cfg["potential"]["c"])
    beta = cfg["potential"]["beta"]
    gamma = cfg["dynamics"]["gamma"]
    h = cfg["rmd"]["step_size"]

    for step in [0, 5, 10]:
        x = np.array(result["rmd"]["x"][step])
        p = np.array(result["rmd"]["p"][step])
        expected = _error_bound_rmd_weak(x, p, h, beta, gamma, Q, c_vec, H)
        assert abs(result["error_bounds"]["rmd_weak"][step] - expected) < 1e-8, (
            f"RMD weak[{step}]: got {result['error_bounds']['rmd_weak'][step]}, derived {expected}"
        )


def test_11_07_cross_reg_at_final_step(result, cfg):
    """Cross-regularity at the last ULMC step, derived from final trajectory values."""
    Q = np.array(cfg["potential"]["Q"])
    H = np.array(cfg["potential"]["H"])
    c_vec = np.array(cfg["potential"]["c"])
    beta = cfg["potential"]["beta"]
    gamma = cfg["dynamics"]["gamma"]
    h = cfg["ulmc"]["step_size"]
    N = cfg["ulmc"]["num_steps"]

    x = np.array(result["ulmc"]["x"][N - 1])
    p = np.array(result["ulmc"]["p"][N - 1])
    expected = _cross_reg(x, p, h, beta, gamma, Q, c_vec, H)
    assert abs(result["cross_regularity"]["b_squared"][N - 1] - expected) < 1e-8
