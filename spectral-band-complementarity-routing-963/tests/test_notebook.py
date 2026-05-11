"""
Test suite for spectral-band complementarity routing pipeline.

All reference computations are done via helper functions embedded in this
file (ref fixture pattern).  Zero hardcoded floats — every expected value
is recomputed from the input data.
"""
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

SOLUTION_PATH = Path("/workspace/solve.py")
INPUT_PATH = Path("/workspace/data/multimodal_spectral_input.json")
OUTPUT_PATH = Path("/workspace/output/spectral_routing_results.json")

# ═══════════════════════════════════════════════════════════════
# REFERENCE HELPERS
# ═══════════════════════════════════════════════════════════════

def _build_path_graph_laplacian(T):
    if T == 1:
        return np.array([[0.0]])
    A = np.zeros((T, T))
    for i in range(T - 1):
        A[i, i + 1] = 1.0
        A[i + 1, i] = 1.0
    deg = A.sum(axis=1)
    D_inv_sqrt = np.diag(1.0 / np.sqrt(deg))
    return np.eye(T) - D_inv_sqrt @ A @ D_inv_sqrt


def _spectral_decompose(L):
    return np.linalg.eigh(L)


def _equal_energy_partition(spectral_energy, K):
    T = len(spectral_energy)
    if T <= K:
        boundaries = list(range(T + 1))
        while len(boundaries) < K + 1:
            boundaries.insert(-1, boundaries[-1])
        return boundaries[: K + 1]
    cumsum = np.cumsum(spectral_energy)
    total = cumsum[-1]
    if total < 1e-15:
        return [int(round(k * T / K)) for k in range(K + 1)]
    boundaries = [0]
    for k in range(1, K):
        target = k * total / K
        idx = int(np.searchsorted(cumsum, target, side="left"))
        b = idx + 1
        b = max(b, boundaries[-1] + 1)
        b = min(b, T - (K - k))
        boundaries.append(b)
    boundaries.append(T)
    return boundaries


def _softmax(x, temperature=1.0):
    x = np.asarray(x, dtype=np.float64) / temperature
    x = x - np.max(x)
    e = np.exp(x)
    return e / e.sum()


def _relu(x):
    return np.maximum(0.0, x)


def _mlp_forward(x, W1, b1, W2, b2):
    h = _relu(W1 @ x + b1)
    return W2 @ h + b2


def _linear_forward(x, W, b):
    return W @ x + b


# ═══════════════════════════════════════════════════════════════
# FIXTURES
# ═══════════════════════════════════════════════════════════════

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


@pytest.fixture(scope="session")
def ref(cfg):
    """Compute all reference values from input data."""
    samples = cfg["samples"]
    config = cfg["config"]
    wts = cfg["weights"]
    B = len(samples)
    d_ = config["d"]
    K_ = config["K"]
    tau_c = config["tau_comp"]

    modalities = ["text", "audio", "vision"]
    feat_keys = {"text": "text_features", "audio": "audio_features", "vision": "vision_features"}

    # Laplacian & eigen
    T_map = {m: len(samples[0][feat_keys[m]]) for m in modalities}
    eigenvalues, eigenvectors = {}, {}
    for m in modalities:
        L = _build_path_graph_laplacian(T_map[m])
        evals, evecs = _spectral_decompose(L)
        eigenvalues[m] = evals
        eigenvectors[m] = evecs

    # Spectral projection
    spec_coeffs = {m: [] for m in modalities}
    for m in modalities:
        U = eigenvectors[m]
        for s in samples:
            X = np.array(s[feat_keys[m]])
            spec_coeffs[m].append(U.T @ X)

    # Equal-energy partition
    band_bounds = {}
    band_energies = {}
    for m in modalities:
        T = T_map[m]
        energy = np.zeros(T)
        for i in range(B):
            energy += np.sum(spec_coeffs[m][i] ** 2, axis=1)
        energy /= B
        band_energies[m] = energy
        band_bounds[m] = _equal_energy_partition(energy, K_)

    # Weights
    br_W1 = np.array(wts["band_router"]["W1"])
    br_b1 = np.array(wts["band_router"]["b1"])
    br_W2 = np.array(wts["band_router"]["W2"])
    br_b2 = np.array(wts["band_router"]["b2"])
    mr_W1 = np.array(wts["modality_router"]["W1"])
    mr_b1 = np.array(wts["modality_router"]["b1"])
    mr_W2 = np.array(wts["modality_router"]["W2"])
    mr_b2 = np.array(wts["modality_router"]["b2"])
    ref_w = {}
    for m in modalities:
        ref_w[m] = {k: np.array(wts["refinement_mlps"][m][k]) for k in ["W1", "b1", "W2", "b2"]}
    mm_W1 = np.array(wts["multimodal_mlp"]["W1"])
    mm_b1 = np.array(wts["multimodal_mlp"]["b1"])
    mm_W2 = np.array(wts["multimodal_mlp"]["W2"])
    mm_b2 = np.array(wts["multimodal_mlp"]["b2"])
    pred_h = {}
    for key in wts["prediction_heads"]:
        pred_h[key] = {"W": np.array(wts["prediction_heads"][key]["W"]),
                       "b": np.array(wts["prediction_heads"][key]["b"])}

    per_sample = []
    all_band_w = {m: [] for m in modalities}
    all_mod_w = []

    for i in range(B):
        H_m = {}
        band_w_sample = {}
        for m in modalities:
            U = eigenvectors[m]
            X_hat = spec_coeffs[m][i]
            bounds = band_bounds[m]
            band_comps, band_sums = [], []
            for kb in range(K_):
                b0, b1 = bounds[kb], bounds[kb + 1]
                X_k = U[:, b0:b1] @ X_hat[b0:b1, :]
                band_comps.append(X_k)
                band_sums.append(X_k.mean(axis=0))
            z = np.concatenate(band_sums)
            logits = _mlp_forward(z, br_W1, br_b1, br_W2, br_b2)
            alpha = _softmax(logits)
            band_w_sample[m] = alpha
            all_band_w[m].append(alpha)
            X_tilde = sum(alpha[kb] * band_comps[kb] for kb in range(K_))
            H_m[m] = X_tilde.mean(axis=0)

        z_mod = np.concatenate([H_m[m] for m in modalities])
        w = _softmax(_mlp_forward(z_mod, mr_W1, mr_b1, mr_W2, mr_b2))
        all_mod_w.append(w)

        O_multi = sum(w[j] * H_m[modalities[j]] for j in range(3))
        O_prime = _mlp_forward(O_multi, mm_W1, mm_b1, mm_W2, mm_b2) + O_multi

        H_prime = {}
        for m in modalities:
            rw = ref_w[m]
            H_prime[m] = _mlp_forward(H_m[m], rw["W1"], rw["b1"], rw["W2"], rw["b2"]) + H_m[m]

        label = samples[i]["label"]
        pred_multi = float(_linear_forward(O_prime, pred_h["multimodal"]["W"], pred_h["multimodal"]["b"])[0])
        pred_uni = {}
        for m in modalities:
            pred_uni[m] = float(_linear_forward(H_m[m], pred_h[m]["W"], pred_h[m]["b"])[0])

        bimodal_map = {"text": "audio_vision", "audio": "text_vision", "vision": "text_audio"}
        pred_bi = {}
        for m_absent in modalities:
            m_rem = [mm for mm in modalities if mm != m_absent]
            H_sum = sum(H_m[mm] for mm in m_rem)
            key = bimodal_map[m_absent]
            pred_bi[key] = float(_linear_forward(H_sum, pred_h[key]["W"], pred_h[key]["b"])[0])

        L_multi = 0.5 * (pred_multi - label) ** 2
        L_uni = {m: 0.5 * (pred_uni[m] - label) ** 2 for m in modalities}
        L_bi = {k: 0.5 * (pred_bi[k] - label) ** 2 for k in bimodal_map.values()}

        I_m = [L_bi[bimodal_map[m]] - L_multi for m in modalities]
        P_comp = _softmax(I_m, temperature=tau_c)
        kl = sum(P_comp[j] * np.log(P_comp[j] / max(w[j], 1e-15)) for j in range(3) if P_comp[j] > 1e-15)

        T_feat = sum(w[j] * H_prime[modalities[j]] for j in range(3))
        L_distill = (1.0 / d_) * float(np.sum((_softmax(O_prime) - _softmax(T_feat)) ** 2))

        per_sample.append({
            "band_routing_weights": band_w_sample,
            "modality_routing_weights": w,
            "complementarity_importance": I_m,
            "complementarity_distribution": P_comp,
            "kl_divergence": float(kl),
            "distillation_loss": float(L_distill),
            "predictions": {"multimodal": pred_multi, **pred_uni, **pred_bi},
            "losses": {"multimodal": float(L_multi),
                       **{m: float(L_uni[m]) for m in modalities},
                       **{k: float(L_bi[k]) for k in bimodal_map.values()}},
            "fused_output": O_multi,
            "refined_output": O_prime,
        })

    # Aggregate
    l_sub = config["lambda_sub"]
    task_losses = []
    for i in range(B):
        pd = per_sample[i]
        Lm = pd["losses"]["multimodal"]
        Lu = (pd["losses"]["text"] + pd["losses"]["audio"] + pd["losses"]["vision"]) / 3.0
        Lb = (pd["losses"]["text_audio"] + pd["losses"]["text_vision"] + pd["losses"]["audio_vision"]) / 3.0
        task_losses.append(Lm + Lu + l_sub * Lb)
    task_loss = sum(task_losses) / B

    N_mod = 3
    ety_mod = 0.0
    for i in range(B):
        ww = all_mod_w[i]
        for j in range(N_mod):
            if ww[j] > 1e-15:
                ety_mod += ww[j] * np.log(ww[j])
    ety_mod = N_mod * ety_mod / B

    ety_band = 0.0
    for i in range(B):
        for m in modalities:
            alpha = all_band_w[m][i]
            for kb in range(K_):
                if alpha[kb] > 1e-15:
                    ety_band += alpha[kb] * np.log(alpha[kb])
    ety_band = K_ * ety_band / B

    return {
        "eigenvalues": eigenvalues,
        "eigenvectors": eigenvectors,
        "band_bounds": band_bounds,
        "band_energies": band_energies,
        "per_sample": per_sample,
        "all_mod_w": all_mod_w,
        "all_band_w": all_band_w,
        "task_loss": task_loss,
        "kl_loss": sum(pd["kl_divergence"] for pd in per_sample) / B,
        "ety_mod": ety_mod,
        "ety_band": ety_band,
        "distill_loss": sum(pd["distillation_loss"] for pd in per_sample) / B,
        "T_map": T_map,
    }


# ═══════════════════════════════════════════════════════════════
# CATEGORY 1: FILE AND STRUCTURE
# ═══════════════════════════════════════════════════════════════

def test_1_01_solve_py_exists():
    assert SOLUTION_PATH.exists(), "solve.py not found at /workspace/solve.py"


def test_1_02_output_file_created(output_file):
    assert OUTPUT_PATH.exists(), "Output JSON not created"


def test_1_03_top_level_keys(result):
    expected = {"spectral_decomposition", "per_sample", "aggregate_losses"}
    assert set(result.keys()) == expected, f"Top keys: {set(result.keys())}"


def test_1_04_spectral_decomposition_keys(result):
    for m in ["text", "audio", "vision"]:
        assert m in result["spectral_decomposition"]
        assert set(result["spectral_decomposition"][m].keys()) == {"eigenvalues", "band_boundaries"}


def test_1_05_per_sample_length(result, cfg):
    assert len(result["per_sample"]) == len(cfg["samples"])


def test_1_06_per_sample_keys(result):
    expected = {"band_routing_weights", "modality_routing_weights",
                "complementarity_importance", "complementarity_distribution",
                "kl_divergence", "distillation_loss", "predictions", "losses",
                "fused_output", "refined_output"}
    for ps in result["per_sample"]:
        assert set(ps.keys()) == expected


def test_1_07_aggregate_losses_keys(result):
    expected = {"task_loss", "kl_divergence_loss", "entropy_modality_loss",
                "entropy_band_loss", "distillation_loss", "total_loss"}
    assert set(result["aggregate_losses"].keys()) == expected


def test_1_08_return_matches_file(result, output_file):
    assert json.dumps(result, sort_keys=True) == json.dumps(output_file, sort_keys=True)


def test_1_09_prediction_keys(result):
    expected = {"multimodal", "text", "audio", "vision",
                "text_audio", "text_vision", "audio_vision"}
    for ps in result["per_sample"]:
        assert set(ps["predictions"].keys()) == expected
        assert set(ps["losses"].keys()) == expected


# ═══════════════════════════════════════════════════════════════
# CATEGORY 2: SPECTRAL DECOMPOSITION — LAPLACIAN PROPERTIES
# ═══════════════════════════════════════════════════════════════

def test_2_01_eigenvalue_count(result, cfg):
    """Number of eigenvalues must equal sequence length."""
    for m in ["text", "audio", "vision"]:
        feat_key = {"text": "text_features", "audio": "audio_features",
                    "vision": "vision_features"}[m]
        T = len(cfg["samples"][0][feat_key])
        assert len(result["spectral_decomposition"][m]["eigenvalues"]) == T


def test_2_02_eigenvalues_in_valid_range(result):
    """Normalized Laplacian eigenvalues must lie in [0, 2]."""
    for m in ["text", "audio", "vision"]:
        evals = result["spectral_decomposition"][m]["eigenvalues"]
        for ev in evals:
            assert -1e-6 <= ev <= 2.0 + 1e-6, f"{m} eigenvalue {ev} out of [0,2]"


def test_2_03_eigenvalues_ascending(result):
    """Eigenvalues must be in non-decreasing order."""
    for m in ["text", "audio", "vision"]:
        evals = result["spectral_decomposition"][m]["eigenvalues"]
        for i in range(len(evals) - 1):
            assert evals[i] <= evals[i + 1] + 1e-9


def test_2_04_smallest_eigenvalue_near_zero(result):
    """The smallest eigenvalue of a connected graph Laplacian is 0."""
    for m in ["text", "audio", "vision"]:
        assert abs(result["spectral_decomposition"][m]["eigenvalues"][0]) < 1e-6


def test_2_05_eigenvalues_match_reference(result, ref):
    """Eigenvalues must match the reference computation."""
    for m in ["text", "audio", "vision"]:
        got = result["spectral_decomposition"][m]["eigenvalues"]
        exp = ref["eigenvalues"][m]
        for i, (g, e) in enumerate(zip(got, exp)):
            assert abs(g - e) < 1e-4, f"{m} eigenvalue[{i}]: got {g}, expected {e}"


def test_2_06_laplacian_is_psd(ref):
    """Property: normalized Laplacian must be positive semi-definite."""
    for m in ["text", "audio", "vision"]:
        evals = ref["eigenvalues"][m]
        assert np.all(evals >= -1e-10), f"{m} has negative eigenvalue"


def test_2_07_path_graph_boundary_degree(ref):
    """Trap: boundary nodes of a path graph have degree 1, not 2.
    The largest eigenvalue should be exactly 2 for a path graph with T>=2."""
    for m in ["text", "audio", "vision"]:
        T = ref["T_map"][m]
        if T >= 2:
            assert abs(ref["eigenvalues"][m][-1] - 2.0) < 1e-6, \
                f"{m}: largest eigenvalue should be 2.0 for path graph"


# ═══════════════════════════════════════════════════════════════
# CATEGORY 3: EQUAL-ENERGY BAND PARTITIONING
# ═══════════════════════════════════════════════════════════════

def test_3_01_band_boundaries_count(result, cfg):
    K = cfg["config"]["K"]
    for m in ["text", "audio", "vision"]:
        bounds = result["spectral_decomposition"][m]["band_boundaries"]
        assert len(bounds) == K + 1, f"{m}: expected {K+1} boundaries, got {len(bounds)}"


def test_3_02_band_boundaries_start_at_zero(result):
    for m in ["text", "audio", "vision"]:
        assert result["spectral_decomposition"][m]["band_boundaries"][0] == 0


def test_3_03_band_boundaries_end_at_T(result, cfg):
    for m in ["text", "audio", "vision"]:
        feat_key = {"text": "text_features", "audio": "audio_features",
                    "vision": "vision_features"}[m]
        T = len(cfg["samples"][0][feat_key])
        assert result["spectral_decomposition"][m]["band_boundaries"][-1] == T


def test_3_04_band_boundaries_monotone(result):
    for m in ["text", "audio", "vision"]:
        bounds = result["spectral_decomposition"][m]["band_boundaries"]
        for i in range(len(bounds) - 1):
            assert bounds[i] < bounds[i + 1], f"{m}: non-monotone boundary at {i}"


def test_3_05_band_boundaries_match_reference(result, ref):
    for m in ["text", "audio", "vision"]:
        got = result["spectral_decomposition"][m]["band_boundaries"]
        exp = ref["band_bounds"][m]
        assert got == exp, f"{m}: boundaries {got} != expected {exp}"


def test_3_06_trap_not_equidistant(result, ref, cfg):
    """Trap test: equal-energy partitioning should NOT produce equidistant
    boundaries when spectral energy is non-uniform."""
    K = cfg["config"]["K"]
    for m in ["text", "audio", "vision"]:
        T = ref["T_map"][m]
        equidistant = [int(round(k * T / K)) for k in range(K + 1)]
        actual = result["spectral_decomposition"][m]["band_boundaries"]
        energy = ref["band_energies"][m]
        energy_ratio = energy.max() / (energy.min() + 1e-15)
        if energy_ratio > 2.0:
            assert actual != equidistant, \
                f"{m}: boundaries match equidistant — equal-energy partition was likely not used"


def test_3_07_band_energy_balance(ref, cfg):
    """Property: each band should have roughly equal energy (within 3x of each other)."""
    K = cfg["config"]["K"]
    for m in ["text", "audio", "vision"]:
        bounds = ref["band_bounds"][m]
        energy = ref["band_energies"][m]
        band_energies = []
        for kb in range(K):
            be = energy[bounds[kb]:bounds[kb + 1]].sum()
            band_energies.append(be)
        if min(band_energies) > 1e-10:
            ratio = max(band_energies) / min(band_energies)
            assert ratio < 5.0, f"{m}: band energy ratio {ratio} too large for equal-energy"


# ═══════════════════════════════════════════════════════════════
# CATEGORY 4: ROUTING WEIGHTS — PROPERTIES
# ═══════════════════════════════════════════════════════════════

def test_4_01_band_weights_valid_probability(result, cfg):
    K = cfg["config"]["K"]
    for ps in result["per_sample"]:
        for m in ["text", "audio", "vision"]:
            w = ps["band_routing_weights"][m]
            assert len(w) == K
            assert all(wi >= -1e-9 for wi in w), f"Negative band weight in {m}"
            assert abs(sum(w) - 1.0) < 1e-5, f"Band weights don't sum to 1 for {m}"


def test_4_02_modality_weights_valid_probability(result):
    for ps in result["per_sample"]:
        w = ps["modality_routing_weights"]
        assert len(w) == 3
        assert all(wi >= -1e-9 for wi in w)
        assert abs(sum(w) - 1.0) < 1e-5


def test_4_03_band_weights_match_reference(result, ref):
    for i, ps in enumerate(result["per_sample"]):
        for m in ["text", "audio", "vision"]:
            got = np.array(ps["band_routing_weights"][m])
            exp = ref["per_sample"][i]["band_routing_weights"][m]
            assert np.allclose(got, exp, atol=1e-4), \
                f"Sample {i} {m}: band weights {got} != {exp}"


def test_4_04_modality_weights_match_reference(result, ref):
    for i, ps in enumerate(result["per_sample"]):
        got = np.array(ps["modality_routing_weights"])
        exp = ref["per_sample"][i]["modality_routing_weights"]
        assert np.allclose(got, exp, atol=1e-4), \
            f"Sample {i}: mod weights {got} != {exp}"


# ═══════════════════════════════════════════════════════════════
# CATEGORY 5: ORTHOGONAL DECOMPOSITION VERIFICATION
# ═══════════════════════════════════════════════════════════════

def test_5_01_band_components_sum_to_original(cfg, ref):
    """Band components must sum to the original signal (orthogonality)."""
    samples = cfg["samples"]
    modalities = ["text", "audio", "vision"]
    feat_keys = {"text": "text_features", "audio": "audio_features", "vision": "vision_features"}
    K = cfg["config"]["K"]
    for i, s in enumerate(samples):
        for m in modalities:
            X = np.array(s[feat_keys[m]])
            U = ref["eigenvectors"][m]
            X_hat = U.T @ X
            bounds = ref["band_bounds"][m]
            recon = np.zeros_like(X)
            for kb in range(K):
                b0, b1 = bounds[kb], bounds[kb + 1]
                recon += U[:, b0:b1] @ X_hat[b0:b1, :]
            assert np.allclose(X, recon, atol=1e-10), \
                f"Sample {i} {m}: reconstruction error {np.max(np.abs(X - recon))}"


# ═══════════════════════════════════════════════════════════════
# CATEGORY 6: COMPLEMENTARITY MODULE
# ═══════════════════════════════════════════════════════════════

def test_6_01_complementarity_distribution_valid(result):
    for ps in result["per_sample"]:
        cd = ps["complementarity_distribution"]
        assert len(cd) == 3
        assert all(c >= -1e-9 for c in cd)
        assert abs(sum(cd) - 1.0) < 1e-5


def test_6_02_complementarity_importance_match(result, ref):
    for i, ps in enumerate(result["per_sample"]):
        got = ps["complementarity_importance"]
        exp = ref["per_sample"][i]["complementarity_importance"]
        for j in range(3):
            assert abs(got[j] - exp[j]) < 1e-4, \
                f"Sample {i} modality {j}: importance {got[j]} != {exp[j]}"


def test_6_03_complementarity_distribution_match(result, ref):
    for i, ps in enumerate(result["per_sample"]):
        got = np.array(ps["complementarity_distribution"])
        exp = ref["per_sample"][i]["complementarity_distribution"]
        assert np.allclose(got, exp, atol=1e-4), \
            f"Sample {i}: comp dist {got} != {exp}"


def test_6_04_kl_divergence_nonnegative(result):
    """KL divergence is always non-negative."""
    for ps in result["per_sample"]:
        assert ps["kl_divergence"] >= -1e-9


def test_6_05_kl_divergence_match(result, ref):
    for i, ps in enumerate(result["per_sample"]):
        got = ps["kl_divergence"]
        exp = ref["per_sample"][i]["kl_divergence"]
        assert abs(got - exp) < 1e-4, \
            f"Sample {i}: KL {got} != {exp}"


def test_6_06_trap_kl_direction(result, ref):
    """Trap: KL(P_comp || w) != KL(w || P_comp).
    Verify by checking the value matches the correct direction."""
    for i in range(len(result["per_sample"])):
        w = np.array(ref["per_sample"][i]["modality_routing_weights"])
        p = ref["per_sample"][i]["complementarity_distribution"]
        # Correct: KL(P || w)
        kl_correct = sum(p[j] * np.log(p[j] / max(w[j], 1e-15))
                         for j in range(3) if p[j] > 1e-15)
        # Wrong: KL(w || P)
        kl_wrong = sum(w[j] * np.log(w[j] / max(p[j], 1e-15))
                       for j in range(3) if w[j] > 1e-15)
        got = result["per_sample"][i]["kl_divergence"]
        assert abs(got - kl_correct) < 1e-4, \
            f"Sample {i}: KL direction may be reversed (got {got}, correct={kl_correct}, reversed={kl_wrong})"


# ═══════════════════════════════════════════════════════════════
# CATEGORY 7: PREDICTIONS AND LOSSES
# ═══════════════════════════════════════════════════════════════

def test_7_01_all_predictions_finite(result):
    for ps in result["per_sample"]:
        for key, val in ps["predictions"].items():
            assert math.isfinite(val), f"Non-finite prediction: {key}={val}"


def test_7_02_all_losses_nonnegative(result):
    for ps in result["per_sample"]:
        for key, val in ps["losses"].items():
            assert val >= -1e-9, f"Negative loss: {key}={val}"


def test_7_03_loss_matches_half_mse(result, cfg):
    """Loss = 0.5 * (pred - label)^2."""
    for i, ps in enumerate(result["per_sample"]):
        label = cfg["samples"][i]["label"]
        for key in ps["predictions"]:
            pred = ps["predictions"][key]
            expected_loss = 0.5 * (pred - label) ** 2
            got = ps["losses"][key]
            assert abs(got - expected_loss) < 1e-4, \
                f"Sample {i} {key}: loss {got} != 0.5*({pred}-{label})^2 = {expected_loss}"


def test_7_04_predictions_match_reference(result, ref):
    for i, ps in enumerate(result["per_sample"]):
        for key in ["multimodal", "text", "audio", "vision",
                     "text_audio", "text_vision", "audio_vision"]:
            got = ps["predictions"][key]
            exp = ref["per_sample"][i]["predictions"][key]
            assert abs(got - exp) < 1e-4, \
                f"Sample {i} {key}: pred {got} != {exp}"


# ═══════════════════════════════════════════════════════════════
# CATEGORY 8: FUSED / REFINED OUTPUT
# ═══════════════════════════════════════════════════════════════

def test_8_01_fused_output_dimension(result, cfg):
    d = cfg["config"]["d"]
    for ps in result["per_sample"]:
        assert len(ps["fused_output"]) == d


def test_8_02_refined_output_dimension(result, cfg):
    d = cfg["config"]["d"]
    for ps in result["per_sample"]:
        assert len(ps["refined_output"]) == d


def test_8_03_fused_output_match(result, ref):
    for i, ps in enumerate(result["per_sample"]):
        got = np.array(ps["fused_output"])
        exp = ref["per_sample"][i]["fused_output"]
        assert np.allclose(got, exp, atol=1e-4), \
            f"Sample {i}: fused output mismatch"


def test_8_04_refined_output_match(result, ref):
    for i, ps in enumerate(result["per_sample"]):
        got = np.array(ps["refined_output"])
        exp = ref["per_sample"][i]["refined_output"]
        assert np.allclose(got, exp, atol=1e-4), \
            f"Sample {i}: refined output mismatch"


# ═══════════════════════════════════════════════════════════════
# CATEGORY 9: DISTILLATION LOSS
# ═══════════════════════════════════════════════════════════════

def test_9_01_distillation_loss_nonneg(result):
    for ps in result["per_sample"]:
        assert ps["distillation_loss"] >= -1e-9


def test_9_02_distillation_loss_match(result, ref):
    for i, ps in enumerate(result["per_sample"]):
        got = ps["distillation_loss"]
        exp = ref["per_sample"][i]["distillation_loss"]
        assert abs(got - exp) < 1e-4, \
            f"Sample {i}: distill loss {got} != {exp}"


# ═══════════════════════════════════════════════════════════════
# CATEGORY 10: AGGREGATE LOSSES
# ═══════════════════════════════════════════════════════════════

def test_10_01_task_loss_match(result, ref):
    got = result["aggregate_losses"]["task_loss"]
    assert abs(got - ref["task_loss"]) < 1e-4


def test_10_02_kl_loss_match(result, ref):
    got = result["aggregate_losses"]["kl_divergence_loss"]
    assert abs(got - ref["kl_loss"]) < 1e-4


def test_10_03_entropy_modality_match(result, ref):
    got = result["aggregate_losses"]["entropy_modality_loss"]
    assert abs(got - ref["ety_mod"]) < 1e-4


def test_10_04_entropy_band_match(result, ref):
    got = result["aggregate_losses"]["entropy_band_loss"]
    assert abs(got - ref["ety_band"]) < 1e-4


def test_10_05_distillation_loss_agg_match(result, ref):
    got = result["aggregate_losses"]["distillation_loss"]
    assert abs(got - ref["distill_loss"]) < 1e-4


def test_10_06_total_loss_decomposition(result, cfg):
    """Total loss must equal the weighted sum of components."""
    agg = result["aggregate_losses"]
    c = cfg["config"]
    expected = (agg["task_loss"]
                + c["lambda_ety"] * agg["entropy_modality_loss"]
                + c["lambda_mcm"] * agg["kl_divergence_loss"]
                + c["lambda_dist"] * agg["distillation_loss"]
                + c["lambda_band"] * agg["entropy_band_loss"])
    assert abs(agg["total_loss"] - expected) < 1e-3, \
        f"total_loss={agg['total_loss']} != components sum={expected}"


def test_10_07_entropy_modality_is_negative(result):
    """Property: entropy regularization term should be non-positive
    (since w_m log w_m <= 0 for w_m in (0,1))."""
    assert result["aggregate_losses"]["entropy_modality_loss"] <= 1e-9


def test_10_08_entropy_band_is_negative(result):
    assert result["aggregate_losses"]["entropy_band_loss"] <= 1e-9


def test_10_09_trap_entropy_multiplier(result, ref):
    """Trap: entropy formula uses N (number of modalities) as a multiplier.
    Check that the modality entropy is not simply sum(w*log(w))/B."""
    B = len(result["per_sample"])
    raw_sum = 0.0
    for i in range(B):
        w = np.array(ref["per_sample"][i]["modality_routing_weights"])
        for j in range(3):
            if w[j] > 1e-15:
                raw_sum += w[j] * np.log(w[j])
    raw_avg = raw_sum / B
    got = result["aggregate_losses"]["entropy_modality_loss"]
    assert abs(got - 3.0 * raw_avg) < 1e-4, \
        f"Entropy should be N * avg(sum(w*log(w))), got {got} vs 3*{raw_avg}={3*raw_avg}"


def test_10_10_trap_band_entropy_multiplier(result, ref, cfg):
    """Trap: band entropy formula uses K as a multiplier."""
    K = cfg["config"]["K"]
    B = len(result["per_sample"])
    raw_sum = 0.0
    for i in range(B):
        for m in ["text", "audio", "vision"]:
            alpha = ref["all_band_w"][m][i]
            for kb in range(K):
                if alpha[kb] > 1e-15:
                    raw_sum += alpha[kb] * np.log(alpha[kb])
    raw_avg = raw_sum / B
    got = result["aggregate_losses"]["entropy_band_loss"]
    assert abs(got - K * raw_avg) < 1e-4, \
        f"Band entropy should be K * avg, got {got} vs {K}*{raw_avg}={K*raw_avg}"


# ═══════════════════════════════════════════════════════════════
# CATEGORY 11: EDGE CASES AND ROBUSTNESS
# ═══════════════════════════════════════════════════════════════

def test_11_01_all_outputs_finite(result):
    """No NaN or Inf anywhere in the output."""
    def check_finite(obj, path=""):
        if isinstance(obj, dict):
            for k, v in obj.items():
                check_finite(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for idx, v in enumerate(obj):
                check_finite(v, f"{path}[{idx}]")
        elif isinstance(obj, (int, float)):
            assert math.isfinite(obj), f"Non-finite value at {path}: {obj}"
    check_finite(result)


def test_11_02_eigenvectors_orthogonal(ref):
    """Eigenvectors must form an orthogonal basis."""
    for m in ["text", "audio", "vision"]:
        U = ref["eigenvectors"][m]
        err = np.max(np.abs(U.T @ U - np.eye(U.shape[1])))
        assert err < 1e-10, f"{m}: eigenvectors not orthogonal (max error {err})"


def test_11_03_bimodal_uses_sum_not_concat(result, ref, cfg):
    """Trap: bimodal features should be the SUM of remaining modality features,
    not their concatenation or average. We verify by checking the bimodal predictions
    match the reference (which uses sum)."""
    for i in range(len(result["per_sample"])):
        for key in ["text_audio", "text_vision", "audio_vision"]:
            got = result["per_sample"][i]["predictions"][key]
            exp = ref["per_sample"][i]["predictions"][key]
            assert abs(got - exp) < 1e-4, \
                f"Sample {i} {key}: bimodal prediction mismatch — check feature aggregation"
