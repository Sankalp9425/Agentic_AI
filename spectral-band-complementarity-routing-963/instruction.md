## Prompt

Save a function `solve(input_path, output_path) -> dict` in `/workspace/solve.py` that implements a spectral-band complementarity routing pipeline for multimodal temporal features. The function must return the exact dictionary written to the output file.

### Runtime file locations

The evaluation input file is present at:

```text
/workspace/data/multimodal_spectral_input.json
```

Write the final JSON artifact to:

```text
/workspace/output/spectral_routing_results.json
```

## Input format

The input JSON describes multimodal temporal features together with all network weight matrices needed for a spectral-band routing pipeline with complementarity supervision. Top-level keys:

| Key | Description |
|-----|-------------|
| `samples` | List of $ B $ data samples, each containing `text_features` ( $ T_l \times d $ matrix), `audio_features` ( $ T_a \times d $ matrix), `vision_features` ( $ T_v \times d $ matrix), and a scalar `label` |
| `config` | Pipeline parameters: `d` (feature dimension), `K` (number of frequency bands), `tau_comp` (complementarity temperature), `lambda_ety`, `lambda_mcm`, `lambda_dist`, `lambda_band`, `lambda_sub` (loss weights) |
| `weights` | Network weights: `band_router` (shared two-layer MLP), `modality_router` (two-layer MLP), `refinement_mlps` (per-modality two-layer MLPs), `multimodal_mlp` (two-layer MLP), `prediction_heads` (linear layers for multimodal, three unimodal, three bimodal configurations) |
| `round_decimals` | Number of decimal places for rounding all floating-point outputs |

All two-layer MLPs have keys `W1`, `b1`, `W2`, `b2` and use ReLU activation between layers. Refinement MLPs and the multimodal MLP include a residual connection (output = MLP(x) + x). Prediction heads are single linear layers with keys `W`, `b`.

## Background

Multimodal temporal signals carry emotional cues at distinct frequency scales. This pipeline decomposes each modality's temporal features into orthogonal spectral bands using graph signal processing on the temporal adjacency structure, then routes information through dynamic band-level and modality-level weighting guided by marginal complementarity supervision.

### Spectral-Band Decomposition

Each modality's temporal feature matrix $ X_m \in \mathbb{R}^{T_m \times d} $ is treated as a signal on a temporal path graph — an undirected chain where consecutive time steps are connected. The normalized graph Laplacian of this path graph provides an orthogonal spectral basis ordered by frequency: smaller eigenvalues correspond to smoother (low-frequency) patterns while larger eigenvalues capture rapid oscillations.

Spectral coefficients are obtained by projecting features onto this eigenvector basis. Signal energy is typically concentrated in low frequencies, so an energy-based partitioning criterion determines $ K $ band boundaries from the batch-averaged spectral energy, ensuring each band captures comparable signal energy. Band components are reconstructed from their respective spectral sub-matrices; the decomposition is orthogonal, meaning band components sum exactly to the original signal.

### Band and Modality Routing

A shared band router evaluates each band's relevance per modality. The time-averaged summary of each band component is computed, all $ K $ summaries are concatenated, and the shared two-layer MLP produces band routing weights via softmax. The band-enhanced feature is the weighted combination of band components.

The modality router operates on mean-pooled band-enhanced features from all three modalities. These pooled features are concatenated and passed through a separate two-layer MLP to produce modality routing weights via softmax. The fused multimodal representation is the weighted sum of these semantic features (mean-pooled band-enhanced features), subsequently refined through a residual MLP.

### Marginal Complementarity Module

Each modality's marginal contribution is quantified by comparing the prediction loss when that modality is absent (bimodal scenario using the remaining two modalities) versus the full multimodal loss. Each modality's semantic feature is also refined through a dedicated residual MLP.

Bimodal features are formed by summing the semantic features of the two present modalities. Prediction heads are linear layers producing scalar predictions for: the full multimodal configuration (using the refined fused output), each unimodal configuration (using the corresponding semantic feature), and each bimodal configuration.

Complementarity importance for modality $ m $ is the per-sample difference between the bimodal loss (when $ m $ is absent) and the full multimodal loss. These raw scores are normalized via softmax with the complementarity temperature into a target distribution. The KL divergence from this complementarity distribution to the modality routing weights provides the supervision signal.

### Loss Components

All prediction losses use half mean squared error: $ 0.5 \times (\hat{y} - y)^2 $.

The **task loss** aggregates the multimodal prediction loss, the mean of unimodal losses, and a weighted mean of bimodal losses:

$$ L_{\text{task}} = \frac{1}{B} \sum_i \left[ L_{\text{multi}}^{(i)} + \frac{1}{3} \sum_m L_m^{(i)} + \lambda_{\text{sub}} \cdot \frac{1}{3} \sum_{\neg m} L_{\neg m}^{(i)} \right] $$

**Entropy regularization** for the modality routing weights and band routing weights encourages balanced utilization across routing dimensions. **Feature distillation** aligns the softmax distribution of the refined fused output with the softmax distribution of the complementarity-weighted teacher feature (the routing-weight-weighted sum of refined per-modality features). The total loss is the weighted combination of all components.

## Output format

The output JSON must contain exactly these top-level keys:

| Key | Type | Description |
|-----|------|-------------|
| `spectral_decomposition` | object | Per-modality eigenvalues and band boundaries |
| `per_sample` | list | $ B $ objects with per-sample results |
| `aggregate_losses` | object | Batch-averaged loss components and total loss |

### `spectral_decomposition`

For each modality key (`text`, `audio`, `vision`):

| Key | Type | Description |
|-----|------|-------------|
| `eigenvalues` | list | $ T_m $ floats — ascending eigenvalues of the normalized graph Laplacian |
| `band_boundaries` | list | $ K + 1 $ integers defining the frequency band partition |

### `per_sample[i]`

| Key | Type | Description |
|-----|------|-------------|
| `band_routing_weights` | object | Per-modality keys (`text`, `audio`, `vision`), each a list of $ K $ floats |
| `modality_routing_weights` | list | 3 floats in text, audio, vision order |
| `complementarity_importance` | list | 3 floats — raw marginal importance scores in text, audio, vision order |
| `complementarity_distribution` | list | 3 floats — softmax-normalized complementarity target |
| `kl_divergence` | float | KL divergence from the complementarity distribution to the routing weights |
| `distillation_loss` | float | Feature distillation loss for this sample |
| `predictions` | object | 7 scalar predictions keyed `multimodal`, `text`, `audio`, `vision`, `text_audio`, `text_vision`, `audio_vision` |
| `losses` | object | 7 half-MSE losses with the same keys as predictions |
| `fused_output` | list | $ d $ floats — the weighted multimodal fusion vector before the residual MLP |
| `refined_output` | list | $ d $ floats — the post-residual-MLP fusion vector |

### `aggregate_losses`

| Key | Type | Description |
|-----|------|-------------|
| `task_loss` | float | Batch-averaged task loss |
| `kl_divergence_loss` | float | Batch-averaged KL divergence |
| `entropy_modality_loss` | float | Modality-level entropy regularization |
| `entropy_band_loss` | float | Band-level entropy regularization |
| `distillation_loss` | float | Batch-averaged distillation loss |
| `total_loss` | float | $ L_{\text{task}} + \lambda_{\text{ety}} \cdot L_{\text{ety}} + \lambda_{\text{mcm}} \cdot L_{\text{KL}} + \lambda_{\text{dist}} \cdot L_{\text{distill}} + \lambda_{\text{band}} \cdot L_{\text{band}} $ |

## Dependencies

```
numpy, scipy
```
