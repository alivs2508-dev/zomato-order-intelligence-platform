# Part B — Stage 3: PyTorch neural-network challenger

## Architecture and parameter count

- Input features: **34**.
- Architecture: Linear(input,64) → BatchNorm(64) → ReLU → Linear(64,32) → BatchNorm(32) → ReLU → Linear(32,1) logits.
- He/Kaiming initialisation is applied to all linear layers; output has no batch norm or ReLU.
- Formula count: **4,545** = (input×64+64) + (64×32+32) + (32×1+1) + BN scale/shift 2×(64+32).
- `sum(p.numel() ...)`: **4,545**; equality assertion passed.

## Training protocol

- Same fitted feature builder and preprocessing from `models/cancel_pipeline.joblib`; sparse preprocessing output is converted to dense float32 arrays.
- Stratified 80/20 training/validation split, seed 42; DataLoader batch size 256, shuffle=True; positive class weighted by negative/positive ratio; Adam optimiser.
- Each batch performs zero_grad → forward → BCEWithLogitsLoss → backward → optimiser.step. Validation uses `torch.no_grad()`.
- ReduceLROnPlateau scheduler; early stopping on validation PR-AUC, patience 8, maximum 60 epochs.

| Epoch | Training loss | Validation PR-AUC | Learning rate |
|---:|---:|---:|---:|
| 1 | 1.288305 | 0.202856 | 0.001 |
| 2 | 1.134759 | 0.233371 | 0.001 |
| 3 | 1.071292 | 0.248321 | 0.001 |
| 4 | 1.027418 | 0.262073 | 0.001 |
| 5 | 1.007378 | 0.261098 | 0.001 |
| 6 | 0.987543 | 0.275287 | 0.001 |
| 7 | 0.968525 | 0.279084 | 0.001 |
| 8 | 0.952900 | 0.279253 | 0.001 |
| 9 | 0.944353 | 0.276238 | 0.001 |
| 10 | 0.929173 | 0.279612 | 0.001 |
| 11 | 0.915649 | 0.276795 | 0.001 |
| 12 | 0.892888 | 0.284074 | 0.001 |
| 13 | 0.889109 | 0.274691 | 0.001 |
| 14 | 0.876163 | 0.277456 | 0.001 |
| 15 | 0.859573 | 0.277180 | 0.001 |
| 16 | 0.844480 | 0.274343 | 0.0005 |
| 17 | 0.825627 | 0.275241 | 0.0005 |
| 18 | 0.820802 | 0.280135 | 0.0005 |
| 19 | 0.824810 | 0.281257 | 0.0005 |
| 20 | 0.815020 | 0.276582 | 0.00025 |

- Best epoch: **12**; best validation PR-AUC: **0.284074**; stopped after epoch **20**.
- Fresh-checkpoint validation-logit maximum absolute difference: **0**; assertion <1e-6 passed.

## Held-out test comparison

- Shared Stage 2 cost-optimised threshold: **0.10** (not tuned on the test set).

| Model | PR-AUC | Recall | Precision | Cost INR / 1,000 orders | Confusion matrix |
|---|---:|---:|---:|---:|---|
| Stage 2 best model | 0.3372 | 0.6051 | 0.2184 | 5242.47 | [[1895, 340], [62, 95]] |
| PyTorch MLP | 0.3252 | 0.9554 | 0.0752 | 11914.72 | [[391, 1844], [7, 150]] |

## Recommendation (under 150 words)

Serve the Stage 2 model: the neural network does not improve both ranking quality and cost at the fixed business threshold. The Stage 2 model is simpler to explain and audit; retain the neural network as a challenger rather than adding deployment complexity.
